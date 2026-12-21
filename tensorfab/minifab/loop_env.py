"""
loop_env — the agent environment with the policy INSIDE the compiled tick loop (publication plan §3.5.20, stage 6).

`AgentEnv.step` returns to Python at every decision of any fab: 80-150 ms a step at 4,000-16,000 fabs on the RTX 4080
(run 20261219-173547_minifab_env_speed), and with decisions after events a batch would stop almost every tick. Here one
compiled `lax.while_loop` runs a whole month for B fabs: at each tick where any fab is due (a shift start, or right after
its own event), every fab's observation is computed on the device, the policy picks a rule for the due fabs, and the
month runs on. Nothing returns to Python until the month ends.

Semantics are `AgentEnv.step`'s with `Timing(every_shifts=1, on_events=True, latency_ticks=0)`: a fab decides at the
window start, at every shift start and right after each of its own events; the rule decided takes effect at once.
Checks L1-L3 and L5 (`verify_learner.py`) hold it to the teacher's months, the reference simulator and `env.observe`.

Rewards are exact: the loop records each fab's integer profit accumulators at every decision, and `rewards()` turns
them into dollars on the host in float64 (as `AgentEnv.profit_of` does), so a month's rewards sum to its profit.

    roll = Rollout(env, lay, D=192)                         # compiled once per (B, policy)
    out = roll.run(params, norm, key, scens, policy=agent_policy(lay, "A0"))
    r = roll.rewards(out)                                    # [B, D] $ per interval; zero after each fab's last decision
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from tensorfab.minifab import agent_net as N
from tensorfab.minifab.agent_env import AgentEnv
from tensorfab.minifab.flexrule import decide, settings_rows

ACC_FIELDS = ("outs", "sum_wip", "lots_in", "sum_fg", "sum_late", "sum_b", "cum_ship", "fg", "backlog")


# ---------------------------------------------------------------------------------------------------------------------
# what the agent sees, on the device (AgentEnv.observe, ported; check L1 holds it equal)
# ---------------------------------------------------------------------------------------------------------------------
NT = 1 << 16          # integer numerators up to 65,535 lots (a month's orders are a few hundred)


def obs_consts(env: AgentEnv):
    """The observation's divisions as lookup tables, made on the host with numpy's arithmetic and passed to the
    compiled loop as data. XLA's float32 division is not always correctly rounded (it may multiply by a reciprocal),
    which differs from `AgentEnv.observe` in the last bit; every numerator here is a bounded integer, so a table is
    exact by construction on any device."""
    S, span, H = int(env.S), int(env.H - env.t_s), int(env.H)
    i = np.arange(NT)
    t10 = (i / 10).astype(np.float32)
    assert np.array_equal(t10, i.astype(np.float32) / np.float32(10))        # float32 and float64 paths agree
    return (jnp.asarray(t10), jnp.asarray((i / 100).astype(np.float32)), jnp.asarray((i / 2.0).astype(np.float32)),
            jnp.asarray((np.arange(H + 1) / S).astype(np.float32)),
            jnp.asarray(np.array([(t / span) for t in range(span + 1)], dtype=np.float32)))


def make_observe(env: AgentEnv) -> Callable:
    """observe(s, p, t, k) -> [B, 42] float32, equal to `AgentEnv.observe`; k = `obs_consts(env)`."""
    sp = env.spec
    S, t_s, H = int(env.S), int(env.t_s), int(env.H)
    W = 14 * S
    setup_m = [m for m in range(sp.M) if np.asarray(sp.setup[m]).max() > 0]

    def observe(s, p, t, k):
        t10, t100, t2, tS, tH = k
        lk = lambda tab, x: tab[jnp.clip(jnp.asarray(x).astype(jnp.int32), 0, tab.shape[0] - 1)]
        B = s.b.shape[0]
        reg = s.reg.sum(axis=(2, 3))                                             # [B, M, L]
        L = reg.shape[-1]
        busy_left = ((reg > 0) * jnp.arange(L)[None, None, :]).max(axis=-1)
        started = s.b[:, 1:, :].sum(axis=(1, 2)) + s.reg.sum(axis=(1, 2, 3, 4))
        down_left = jnp.maximum(p.down_until - t, 0)
        f = lambda x: jnp.asarray(x).astype(jnp.float32)
        cols = [lk(t10, s.b[:, :, 0]), lk(t10, s.fg)[:, None], lk(t10, s.backlog)[:, None], lk(t10, started)[:, None]]
        per_m = jnp.stack([f(busy_left > 0), lk(tS, busy_left), f(down_left > 0), lk(tS, down_left), f(p.pending)],
                          axis=-1)
        cols.append(per_m.reshape(B, -1))
        for m in setup_m:
            cols += [lk(t2, s.last[:, m:m + 1]), lk(t10, p.run_n[:, m:m + 1])]
        at, old, new, ann = p.book
        q = jnp.where((t >= ann)[:, None], new, old)
        cum = lambda u: (q * (at <= jnp.minimum(u, H - 1))).sum(axis=-1)
        cols.append(jnp.stack([lk(t100, cum(t + w * W) - cum(t + (w - 1) * W)) for w in range(1, 5)], axis=1))
        tt = jnp.full((B,), t)
        cols.append(jnp.stack([lk(tH, tt - t_s), lk(tS, (tt - t_s) % S)], axis=1))
        return jnp.concatenate(cols, axis=1)
    return observe


def acc_of(s) -> Any:
    """[B, NA] the integer accumulators the profit is computed from."""
    B = s.outs.shape[0]
    return jnp.concatenate([jnp.asarray(getattr(s, k)).reshape(B, -1).astype(jnp.int32) for k in ACC_FIELDS], axis=1)


class Out(NamedTuple):
    obs: Any        # [B, D, 42] observations at each decision
    cur: Any        # [B, D, 11] the rule in force before it (the placeholder at the first decision)
    flags: Any      # [B, D, 2] shift start, after an event
    a: Any          # [B, D, 11] the rule chosen (A2 actions)
    logp: Any       # [B, D] its log-probability under the policy that chose it
    v: Any          # [B, D] the value output
    acc: Any        # [B, D, NA] profit accumulators at the decision
    t: Any          # [B, D] tick of the decision
    nd: Any         # [B] decisions taken
    acc_end: Any    # [B, NA] accumulators at the month's end
    overflow: Any   # [B] decisions beyond the buffer (must be 0)


# ---------------------------------------------------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------------------------------------------------
def agent_policy(lay: N.Layout, level: str = "A0", greedy: bool = False) -> Callable:
    """The network: (params, normalised x, key, nd) -> (a, logp, v). `greedy` at A0 takes the exact most probable of
    the 768 A0 rules."""
    if greedy and level == "A0":
        E = jnp.asarray(lay.E)

        def pol(params, x, key, nd):
            lp = N.logp_set(params, lay, x, E, "A0")
            i = jnp.argmax(lp, axis=-1)
            return E[i], jnp.take_along_axis(lp, i[:, None], axis=-1)[:, 0], N.value(params, N.body(params, x))
        return pol
    return lambda params, x, key, nd: N.sample(params, lay, x, key, level, greedy)


def script_policy() -> Callable:
    """Replays given actions: params = [B, D, 11]; decision k of fab b takes params[b, k] (checks L2, L3, L5)."""
    def pol(script, x, key, nd):
        B, D = script.shape[0], script.shape[1]
        a = script[jnp.arange(B), jnp.minimum(nd, D - 1)]
        z = jnp.zeros(B, jnp.float32)
        return a, z, z
    return pol


# ---------------------------------------------------------------------------------------------------------------------
# the rollout
# ---------------------------------------------------------------------------------------------------------------------
class Rollout:
    """A whole month for B fabs in one compiled loop, the policy inside it. One compiled program per (B, policy)."""

    def __init__(self, env: AgentEnv, lay: N.Layout, D: int = 192):
        self.env, self.lay, self.D = env, lay, int(D)
        self.space = lay.a2
        self.observe = make_observe(env)
        self._fns: Dict[Any, Callable] = {}

    def _build(self, policy: Callable) -> Callable:
        env, lay, D, space, observe = self.env, self.lay, self.D, self.space, self.observe
        fab, rule = env.fab, env.rule
        rel = jnp.asarray(fab.releases_for())
        S, t_s, H = int(env.S), int(env.t_s), int(env.H)
        ph = jnp.asarray(lay.placeholder, dtype=jnp.int32)

        def run(params, mu, sd, kc, key, s, p):
            B = s.outs.shape[0]
            NA = acc_of(s).shape[1]
            buf = Out(obs=jnp.zeros((B, D, N.N_OBS), jnp.float32), cur=jnp.zeros((B, D, lay.H), jnp.int32),
                      flags=jnp.zeros((B, D, 2), bool), a=jnp.zeros((B, D, lay.H), jnp.int32),
                      logp=jnp.zeros((B, D), jnp.float32), v=jnp.zeros((B, D), jnp.float32),
                      acc=jnp.zeros((B, D, NA), jnp.int32), t=jnp.zeros((B, D), jnp.int32),
                      nd=jnp.zeros(B, jnp.int32), acc_end=jnp.zeros((B, NA), jnp.int32),
                      overflow=jnp.zeros(B, jnp.int32))
            cur = jnp.broadcast_to(ph, (B, lay.H))
            rows = jnp.arange(B)

            def decide_fn(c):
                s, p, t, due, cur, key, buf = c
                obs = observe(s, p, t, kc)
                shift = jnp.full((B,), (t - t_s) % S == 0)
                flags = jnp.stack([shift, p.event], axis=1)
                x = (lay.features(obs, cur, shift, p.event) - mu) / sd
                key, k1 = jax.random.split(key)
                a, lp, v = policy(params, x, k1, buf.nd)
                a = jnp.where(due[:, None], a, cur)
                p = decide(p, due, space.decode(a), 0)
                i = jnp.where(due & (buf.nd < D), buf.nd, D)                     # D: dropped
                put = lambda arr, val: arr.at[rows, i].set(val, mode="drop")
                buf = buf._replace(obs=put(buf.obs, obs), cur=put(buf.cur, cur), flags=put(buf.flags, flags),
                                   a=put(buf.a, a), logp=put(buf.logp, lp), v=put(buf.v, v),
                                   acc=put(buf.acc, acc_of(s)), t=put(buf.t, jnp.full((B,), t, jnp.int32)),
                                   overflow=buf.overflow + (due & (buf.nd >= D)).astype(jnp.int32),
                                   nd=buf.nd + due.astype(jnp.int32))
                return s, p, t, due, a, key, buf

            def body(c):
                c = lax.cond(c[3].any(), decide_fn, lambda c: c, c)
                s, p, t, due, cur, key, buf = c
                s = fab.prepare(s, t, rel[t])
                act, p = rule(fab, s, p)
                s = fab.start(s, act)
                s = fab.accrue(s, t)
                ev = p.event
                s = fab.shift(s)
                t = t + 1
                boundary = ((t - t_s) % S == 0)
                due = (boundary | ev) & (t < H)
                return s, p, t, due, cur, key, buf

            c = (s, p, jnp.int32(t_s), jnp.ones(B, bool), cur, key, buf)
            s, p, t, due, cur, key, buf = lax.while_loop(lambda c: c[2] < H, body, c)
            return buf._replace(acc_end=acc_of(s))
        return jax.jit(run)

    def start(self, scens: Sequence) -> Any:
        """The fabs at the window start, each with its own month (AgentEnv.reset in A2's representation)."""
        from tensorfab.minifab.baselines import SHIFT_EVENTS
        return self.env.reset(len(scens), self.space, SHIFT_EVENTS, record=False, scenarios=list(scens))

    def run(self, params, norm: Optional[N.Norm], key, scens: Sequence, policy: Callable, es0=None) -> Dict[str, Any]:
        es = self.start(scens) if es0 is None else es0
        B = len(scens)
        k = (id(policy), B)
        if k not in self._fns:
            self._fns[k] = self._build(policy)
        mu = jnp.zeros(self.lay.n_in, jnp.float32) if norm is None else jnp.asarray(norm.mu)
        sd = jnp.ones(self.lay.n_in, jnp.float32) if norm is None else jnp.asarray(norm.sd)
        out = self._fns[k](params, mu, sd, obs_consts(self.env), key, es.s, es.p)
        return {"out": jax.device_get(out), "es": es, "scens": list(scens)}

    # -- money, on the host --------------------------------------------------------------------------------------------
    def _unpack(self, acc: np.ndarray, like) -> SimpleNamespace:
        B = acc.shape[0]
        out, j = {}, 0
        for k in ACC_FIELDS:
            shape = np.asarray(getattr(like, k)).shape[1:]
            n = int(np.prod(shape)) if shape else 1
            out[k] = acc[:, j:j + n].reshape((B,) + tuple(shape)).astype(np.int64)
            j += n
        return SimpleNamespace(**out)

    def profit_at(self, res: Dict[str, Any], acc: np.ndarray) -> np.ndarray:
        """[B] window profit ($, float64) at accumulators `acc` [B, NA] (AgentEnv.profit_of's arithmetic)."""
        es = res["es"]
        o = self._unpack(np.asarray(acc_of(es.open)), es.open)
        z = self._unpack(np.asarray(acc), es.open)
        return np.asarray(self.env.pb.score(o, z)["profit"], dtype=np.float64)

    def profits(self, res: Dict[str, Any]) -> np.ndarray:
        """[B] each month's profit."""
        return self.profit_at(res, res["out"].acc_end)

    def rewards(self, res: Dict[str, Any]) -> np.ndarray:
        """[B, D] $ earned from each decision to the next (the last to the month's end); 0 past a fab's decisions."""
        o = res["out"]
        B, D = o.t.shape
        at = np.stack([self.profit_at(res, o.acc[:, k]) for k in range(D)], axis=1)          # [B, D]
        end = self.profits(res)
        nd = np.asarray(o.nd)
        k = np.arange(D)[None, :]
        nxt = np.concatenate([at[:, 1:], np.zeros((B, 1))], axis=1)
        nxt = np.where(k + 1 < nd[:, None], nxt, end[:, None])
        return np.where(k < nd[:, None], nxt - at, 0.0)

    # -- the reference simulator ---------------------------------------------------------------------------------------
    def schedules(self, res: Dict[str, Any]) -> List[List]:
        """Each fab's settings schedule [(tick, settings)], as `AgentEnv.reset/step` would have recorded it."""
        o, env = res["out"], self.env
        base = self.space.base_settings(1)
        out = []
        for b in range(o.t.shape[0]):
            sch = [(env.t_s, settings_rows(base, 0, env.machines))]
            n = int(o.nd[b])
            if n:
                st = self.space.decode(o.a[b, :n])
                sch += [(int(o.t[b, k]), settings_rows(st, k, env.machines)) for k in range(n)]
            out.append(sch)
        return out

    def reference_profit(self, res: Dict[str, Any], b: int) -> float:
        es = res["es"]
        fake = SimpleNamespace(schedule=self.schedules(res), trig=es.trig, rep=es.rep, scen=res["scens"])
        return float(self.env.reference_profit(fake, b))
