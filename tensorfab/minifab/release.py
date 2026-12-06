"""
release — the rule dispatches, a release PLAN decides how many lots enter the line (phase RQ).

The plan is q[k] >= 0 lots for each of the window's shifts k (56 at W = 14). By tick t of shift k the line may have
started at most

    allowed(t) = floor( q[0] + ... + q[k-1] + q[k] * (tau + 1) / shift_ticks ),   tau = tick within shift k

lots at step 1 (spread evenly through the shift; unused allowance carries over). Everything else is a base dispatch
rule (priority, A/B min batch, E campaign; its own release gate is replaced by the plan), reacting to the fab each tick.
The integer table `allowed_table(q)` is computed once, in float64, and read by both the reference policy
(`minifab.policies.QuotaPolicy`) and the tensor rule (`tensorfab.minifab.policies.QuotaRule`), so they agree exactly.

Two ways to get the slope of profit with respect to q:

  A  `DiffQuota`: the rule runs INSIDE the differentiable sim. The forward pass is exactly the rule. In the backward
     pass the plan's allowance is linear in q (straight-through over the floor), and the rule's every "are there
     enough lots for this option" test is relaxed like diffsim's lots gate: each free machine's choice is the rule's
     priority order over sigmoid feasibilities, sigmoid((lots waiting - lots needed + 0.5) / tau_q). Without that
     relaxation an extra allowed lot gets zero slope: when the plan blocks a release the rule chooses idle (or step 5),
     and a hard choice carries no tangent.
  B  `perturbation_grad`: antithetic Gaussian perturbations of q, each plan run EXACTLY (batched tensor sim), slope
     = mean((f(q + s e) - f(q - s e)) e) / (2 s). It sees every knock-on effect but estimates the slope from samples.

    from tensorfab.minifab.release import QuotaRunner, rule_plan, allowed_table, DiffQuota
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tensorfab.minifab.demand import Problem, tile_state
from tensorfab.minifab.diffsim import DiffMiniFab, Relax, straight_through
from tensorfab.minifab.policies import QuotaRule, make_quota_rule, make_rule
from tensorfab.minifab.tensor_sim import window_breakdown


# ----------------------------------------------------------------------
# plans
# ----------------------------------------------------------------------
def n_shifts(pb: Problem) -> int:
    return (pb.H - pb.t_s) // pb.spec.shift_ticks


SPREAD = "start"            # "start": shift k's lots are allowed from its first tick; "even": spread through the shift


def _frac(shift_ticks: int, spread: str) -> np.ndarray:
    if spread == "start":
        return np.ones(shift_ticks)
    if spread == "even":
        return (np.arange(shift_ticks) + 1.0) / shift_ticks
    raise ValueError(spread)


def allowed_table(q: np.ndarray, shift_ticks: int, spread: str = SPREAD) -> np.ndarray:
    """q [N, nS] lots per shift -> [N, nS * shift_ticks] int32 cumulative step-1 starts allowed by each tick."""
    q = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    if q.ndim == 1:
        q = q[None, :]
    prev = np.concatenate([np.zeros((q.shape[0], 1)), np.cumsum(q, axis=1)[:, :-1]], axis=1)      # [N, nS]
    frac = _frac(shift_ticks, spread)                                                              # [S]
    cum = prev[:, :, None] + q[:, :, None] * frac[None, None, :]
    return np.floor(cum.reshape(q.shape[0], -1) + 1e-9).astype(np.int32)


def soft_allowed(q: jnp.ndarray, shift_ticks: int, spread: str = SPREAD) -> jnp.ndarray:
    """The same curve without the floor, differentiable in q [B, nS] -> [B, Hw]."""
    q = jnp.maximum(q, 0.0)
    prev = jnp.concatenate([jnp.zeros_like(q[:, :1]), jnp.cumsum(q, axis=1)[:, :-1]], axis=1)
    frac = jnp.asarray(_frac(shift_ticks, spread), dtype=q.dtype)
    return (prev[:, :, None] + q[:, :, None] * frac[None, None, :]).reshape(q.shape[0], -1)


def step1_lots(spec, actions: np.ndarray) -> np.ndarray:
    """[H, B, M] options -> [H, B] lots started at step 1 (A/B options on step 1)."""
    a = np.asarray(actions)
    out = np.zeros(a.shape[:2], dtype=np.int64)
    for m in range(spec.M):
        slot = spec.opt_slot[m][a[:, :, m]]
        lots = spec.opt_lots[m][a[:, :, m]]
        is1 = (slot >= 0) & (spec.step_of[m][np.maximum(slot, 0)] == 0)
        out += np.where(is1, lots, 0)
    return out


def rule_plan(pb: Problem, rule_name: str) -> np.ndarray:
    """[nS] the rule's own step-1 starts per shift of the window (its gate, as it actually released)."""
    _, tr = pb.run_rule(make_rule(pb.spec, rule_name), pb.open_state(1), trace=True)
    per_tick = step1_lots(pb.spec, np.asarray(tr.action))[:, 0]
    S = pb.spec.shift_ticks
    return per_tick[: n_shifts(pb) * S].reshape(-1, S).sum(axis=1).astype(np.float64)


# ----------------------------------------------------------------------
# B: the exact batched runner
# ----------------------------------------------------------------------
class QuotaRunner:
    """Window profit of many release plans at once, exactly (tensor sim), with one compiled function per batch size."""

    def __init__(self, pb: Problem, base_name: str):
        self.pb, self.base_name = pb, base_name
        self.rule = make_quota_rule(pb.spec, base_name, np.zeros((1, 1), np.int32), pb.t_s)
        self._fns: Dict[Tuple[int, bool], Any] = {}

    def _fn(self, B: int, trace: bool):
        if (B, trace) not in self._fns:
            pb, fab, rule = self.pb, self.pb.fab, self.rule
            s1 = pb.open_state(1)
            t, rel = pb.window_xs()

            def run(allowedT):                                             # [Hw, B]
                s0 = tile_state(s1, B)
                p0 = rule.init(fab, B, t0=pb.t_s)

                def body(carry, x):
                    s, pst = carry
                    tt, r, a = x
                    s = fab.prepare(s, tt, r)
                    act, pst = rule.step_with(fab, s, pst, a)
                    s = fab.start(s, act)
                    s = fab.accrue(s, tt)
                    out = fab._snapshot(s, act, tt) if trace else None
                    return (fab.shift(s), pst), out
                (fin, _), ys = lax.scan(body, (s0, p0), (t, rel, allowedT))
                return (fin, ys) if trace else fin
            self._fns[(B, trace)] = jax.jit(run)
        return self._fns[(B, trace)]

    def run(self, allowed: np.ndarray, trace: bool = False):
        a = np.asarray(allowed, dtype=np.int32)
        return self._fn(a.shape[0], trace)(jnp.asarray(a.T))

    def profit(self, allowed: np.ndarray) -> np.ndarray:
        fin = self.run(allowed)
        B = np.asarray(allowed).shape[0]
        return np.asarray(window_breakdown(self.pb.spec, self.pb.open_state(B), fin)["profit"], np.float64)


def perturbation_grad(runner: QuotaRunner, q: np.ndarray, n_pairs: int, sigma: float, seed: int) -> Dict[str, Any]:
    """Method B: antithetic Gaussian slope estimate of window profit at plan q [nS], from 2 x n_pairs exact runs."""
    rng = np.random.default_rng(seed)
    S = runner.pb.spec.shift_ticks
    eps = rng.standard_normal((n_pairs, q.shape[0]))
    plans = np.concatenate([q[None, :] + sigma * eps, q[None, :] - sigma * eps], axis=0)
    f = runner.profit(allowed_table(plans, S))
    fp, fm = f[:n_pairs], f[n_pairs:]
    g = ((fp - fm)[:, None] * eps).mean(axis=0) / (2 * sigma)
    return {"grad": g, "n_runs": 2 * n_pairs, "f_mean": float(f.mean())}


# ----------------------------------------------------------------------
# reference replay
# ----------------------------------------------------------------------
def reference_quota(cfg: Dict[str, Any], base_name: str, allowed_row: np.ndarray, t_s: int) -> Tuple[float, Dict, Any]:
    """The plan through the REFERENCE simulator: the fixed warm-up, then QuotaPolicy. (window profit, costs, fab)."""
    from minifab.policies import QuotaPolicy, Switch, make_policy, parse_rule_name
    from minifab.sim import MiniFab
    p = parse_rule_name(base_name)
    pol = QuotaPolicy(cfg, allowed_row, t_s, priority=p["priority"], min_batch=p["min_batch"],
                      e_campaign=p["e_campaign"])
    fab = MiniFab(cfg, policy=Switch(make_policy(cfg, "lbfs-full"), pol, t_s))
    fab.run(horizon=t_s)
    c0, p0 = dict(fab.costs), fab.profit_total()
    fab.run()
    return fab.profit_total() - p0, {k: fab.costs[k] - c0[k] for k in c0}, fab


# ----------------------------------------------------------------------
# A: the rule inside the differentiable sim
# ----------------------------------------------------------------------
class DiffQuota:
    """The quota rule in `DiffMiniFab`: forward exactly the rule; backward the relaxed rule (module docstring)."""

    def __init__(self, pb: Problem, base_name: str, relax: Relax = Relax(mode="st")):
        if relax.setup_grad or relax.setup_price:
            raise NotImplementedError("the quota rule runs on the default relaxation")
        self.pb, self.relax = pb, relax
        sp = self.spec = pb.spec
        self.dfab = DiffMiniFab(sp, relax)
        self.rule: QuotaRule = make_quota_rule(sp, base_name, np.zeros((1, 1), np.int32), pb.t_s)
        self.S = sp.shift_ticks
        self.ab = [m for m in range(sp.M) if int(sp.step_of[m][0]) == 0 or int(sp.step_of[m][1]) == 0]
        self.k1 = [int(np.nonzero(sp.step_of[m] == 0)[0][0]) for m in self.ab]
        self._vg = jax.jit(self._value_and_grad)
        self._fwd = jax.jit(self._forward, static_argnames=("trace",))

    # the relaxed rule: each free machine's choice over its rule's priority order of sigmoid feasibilities
    def soft_choice(self, avail: jnp.ndarray, busy: jnp.ndarray, acts: jnp.ndarray, run_k, run_n) -> jnp.ndarray:
        sp, rule, dt = self.spec, self.rule, self.dfab.dtype
        B = avail.shape[0]
        O = sp.n_opts
        tau = self.relax.tau_q
        avail_h = lax.stop_gradient(avail)
        cols = []
        for m in range(sp.M):
            mb = int(sp.max_batch[m])
            need = rule.min_batch if mb > 1 else 1
            p0, p1 = rule.order[m]
            first = jnp.full((B,), p0, dtype=jnp.int32)
            second = jnp.full((B,), p1, dtype=jnp.int32)
            steps_m = jnp.asarray(sp.step_of[m], dtype=jnp.int32)
            if m == rule.e_idx and rule.e_campaign is not None:          # campaign order: hard, as in the rule
                c = jnp.maximum(run_k - 1, 0).astype(jnp.int32)
                avail_c = jnp.take_along_axis(avail_h, steps_m[c][:, None], axis=1)[:, 0]
                active = (run_k > 0) & (avail_c > 0) & (run_n < rule.e_campaign)
                swap = active & (c == p1)
                first = jnp.where(swap, p1, p0)
                second = jnp.where(swap, p0, p1)
            st1, st2 = steps_m[first], steps_m[second]
            a1 = jnp.take_along_axis(avail, st1[:, None], axis=1)[:, 0]
            a2 = jnp.take_along_axis(avail, st2[:, None], axis=1)[:, 0]
            free = (~busy[:, m]).astype(dt)
            f1 = jax.nn.sigmoid((a1 - need + 0.5) / tau)
            f2 = jax.nn.sigmoid((a2 - need + 0.5) / tau)
            P1, P2 = free * f1, free * (1.0 - f1) * f2
            l1 = jnp.clip(lax.stop_gradient(a1), need, mb).astype(jnp.int32)  # the batch it would start
            l2 = jnp.clip(lax.stop_gradient(a2), need, mb).astype(jnp.int32)
            o1, o2 = 1 + first * mb + l1 - 1, 1 + second * mb + l2 - 1
            soft = (P1[:, None] * jax.nn.one_hot(o1, O, dtype=dt) + P2[:, None] * jax.nn.one_hot(o2, O, dtype=dt)
                    + (1.0 - P1 - P2)[:, None] * jax.nn.one_hot(jnp.zeros((B,), jnp.int32), O, dtype=dt))
            hard = jax.nn.one_hot(acts[:, m], O, dtype=dt)
            ch = hard if self.relax.mode == "hard" else straight_through(hard, soft)
            cols.append(ch)
            # lots taken: exactly the rule's in the forward pass (twins see what is left), relaxed in the backward
            avail = avail - jnp.einsum("bo,o,os->bs", ch, self.dfab._opt_lots[m], self.dfab._opt_step_oh[m])
        return jnp.stack(cols, axis=1)                                     # [B, M, O]

    def _released(self, s) -> jnp.ndarray:
        return sum(s.lots_in[:, m, k] for m, k in zip(self.ab, self.k1))

    def _forward(self, q, allowed_hard, s0, trace: bool = False):
        pb, dfab, rule = self.pb, self.dfab, self.rule
        dt = dfab.dtype
        B = q.shape[0]
        allowed = (allowed_hard.astype(dt) if self.relax.mode == "hard"           # [B, Hw]
                   else straight_through(allowed_hard.astype(dt), soft_allowed(q, self.S)))
        t, rel = pb.window_xs()
        rel = rel.astype(dt)
        r0 = self._released(s0)
        z = jnp.zeros((B,), jnp.int32)
        p0 = (z, z)

        def body(carry, x):
            s, (run_k, run_n) = carry
            tt, r, a = x
            s = dfab.prepare(s, tt, r)
            cap = jnp.maximum(a - (self._released(s) - r0), 0.0)
            avail = s.b.at[:, 0].set(jnp.minimum(s.b[:, 0], cap))
            busy = lax.stop_gradient(dfab.occupied(s)) > 0.5
            acts, run_k2, run_n2, _ = rule.core(lax.stop_gradient(avail).astype(jnp.int32), busy, run_k, run_n,
                                                jnp.int32)
            choice = self.soft_choice(avail, busy, acts, run_k, run_n)
            s = dfab.start(s, None, choice=choice, lots_gate=False)
            s = dfab.accrue(s, tt)
            return (dfab.shift(s), (run_k2, run_n2)), (acts if trace else None)
        (fin, _), ys = lax.scan(body, (s0, p0), (t, rel, allowed.T))
        return dfab.profit(fin) - dfab.profit(s0), fin, ys

    def _value_and_grad(self, q, allowed_hard, s0):
        def total(qq):
            p, _, _ = self._forward(qq, allowed_hard, s0)
            return p.sum(), p
        (_, p), g = jax.value_and_grad(total, has_aux=True)(q)
        return p, g

    def start_state(self, B: int):
        return self.dfab.from_exact(self.pb.open_state(B))

    def value_and_grad(self, q: np.ndarray):
        """q [B, nS] -> (window profit [B], d profit / d q [B, nS])."""
        q = np.atleast_2d(np.asarray(q, np.float64))
        a = allowed_table(q, self.S)
        return self._vg(jnp.asarray(q, jnp.float32), jnp.asarray(a), self.start_state(q.shape[0]))

    def forward(self, q: np.ndarray, trace: bool = False):
        q = np.atleast_2d(np.asarray(q, np.float64))
        a = allowed_table(q, self.S)
        return self._fwd(jnp.asarray(q, jnp.float32), jnp.asarray(a), self.start_state(q.shape[0]), trace=trace)
