"""
diffsim — the differentiable Mini-Fab: exact forward, straight-through backward.

The same tick as `tensor_sim.TensorMiniFab`, written in float and driven by
per-tick option scores `theta[B, H, M, NOPT]` instead of integer option indices.
Each machine takes its highest-scoring option, so in the forward pass this IS the
exact simulator (checked by `verify_diff.py`). In the backward pass, three gates
are replaced by smooth surrogates (straight-through), so autodiff returns the
slope of profit with respect to every score.

--------------------------------------------------------------------------------
The three gates
--------------------------------------------------------------------------------
  (a) which option           argmax          -> softmax over the machine's REAL
                                                options (padding is masked out)
  (b) enough lots waiting    b[step] >= lots -> sigmoid((b - lots + 0.5) / tau_q);
                                                the threshold is the batch size
  (c) machine free           jobs == 0       -> 1 - jobs.sum(): exact AND linear

(c) needs a register the exact sim does not have. The exact register counts LOTS,
so a busy A holds 1, 2 or 3 and `1 - reg.sum` is not a free flag. `jobs[B, M, L]`
counts jobs, 0 or 1, completing in l ticks, beside the lots register. A machine
runs one job at a time, so its jobs row sums to 0 or 1 and the gate is exact.

--------------------------------------------------------------------------------
Where the gradient does not flow
--------------------------------------------------------------------------------
* E's setup state (default). A job's completion slot is `setup[m, last, k] +
  occ[m, k]`, and `last` (the last completed step) is discrete. Each option's
  slot is computed from the current `last`, so a start's tangent lands where that
  option really would complete, setup included. But `last` itself is held fixed:
  the gradient does not see that switching E's step changes the setups of LATER
  jobs (it sees the setup into a switch, not the one back out of it). Tier 1 has
  setup time and no setup cost, so unlike the two-product line no cost term
  carries that signal either.
  `Relax(setup_grad=True)` (off by default) closes this gap; see below.
* Preventive maintenance is a rule, not a decision. It is decided on hard state;
  its occupancy enters gate (c), so a PM job blocks starts in both passes.

--------------------------------------------------------------------------------
Relax(setup_grad=True): a differentiable last step
--------------------------------------------------------------------------------
On every machine whose setup table is not all zero (Mini-Fab: E only), the state
also carries `last_soft[B, Ms, K+1]`, the one-hot of the last STARTED step. Such
a machine runs one job at a time, so whenever it is free to start, the last step
started is the last step completed, `last`. At each start phase:

  blend    eff = onehot(last) + (last_soft - stop_grad(last_soft))
           slot_soft[k, l] = sum_j eff[j] 1[l == setup[j, k] + occ[k]]
           slot = hard slot + (slot_soft - stop_grad(slot_soft))
  update   J_k = jobs of step k started, = choice x stop_grad(gates)
           last_soft <- (1 - sum_k J_k) last_soft + sum_k J_k e_{k+1}

The forward pass is unchanged to the bit (the hard slot; `eff` is the exact last
step). In the backward pass a started job's completion slot, and so its lots and
its hold on the machine, is a blend over the previous step, and the previous step
carries the tangent of the score that chose it; so a choice's tangent reaches the
setups it causes on later jobs. The update takes its tangent from the choice only
(the gates are stop-gradiented): a first version updated `last_soft` from the job
completions, and the gradient blew up (|g| 6e5 -> 4e11 on ALTERNATING_92), because
a tentative start's completion made the next same-step job shorter, which freed
the machine for more tentative starts — positive feedback. Taking the tangent from
the scores alone leaves no loop. Machines with no setups are left out (their blend
would be the hard slot anyway). When off, `last_soft` has Ms = 0 and the
computation is the default one.

--------------------------------------------------------------------------------
Relax(setup_price=X): a training-only price per setup
--------------------------------------------------------------------------------
The gradient climbs  profit - X * setup_soft  instead of profit. `setup_soft[B]`
counts the setups on machines with setups (E), one per job started on a step
other than the previous one:

  setup_soft += sum_k jobs_k * sum_j eff[j] 1[setup[j, k] > 0]

where `eff` is the previous step as above (`last_soft` is tracked whenever the
price is set, with or without setup_grad's slot blend). In the forward pass it is
exactly the setup count; in the backward pass a switch is charged twice, as it
costs: once through the choice that switches (jobs_k), once through the choice
that set the previous step (last_soft), so the setup back out is priced too. The
count never enters the dynamics or `profit()`: every score is unchanged, and
`value_and_grad` still returns the true profit; only the gradient sees the price.
--------------------------------------------------------------------------------
Demand mode (SimpleFab's ledger)
--------------------------------------------------------------------------------
No new surrogate. Matching finished goods against demand, shipping against
demand, and counting late lots are `min(fg, backlog)`, `min(arrivals, backlog)`
and `max(0, D(t - interval) - shipped)`: piecewise linear, with subgradients
that route a lot's credit to whichever side binds (as in tensorfab/diffsim.py).
A step-1 start on A or B is the decision to start a lot, so the existing option
scores already cover release timing. Production cost is linear in lots started,
WIP by step linear in waiting lots, so both carry exact slopes.

--------------------------------------------------------------------------------
Exactness
--------------------------------------------------------------------------------
Straight-through is written `hard + (soft - stop_gradient(soft))`, grouped so the
forward value is `hard` to the bit (the ungrouped form invented $230 of profit on
the four-machine line). All forward quantities are then small integers held in
float32, which is exact up to 2**24; `verify_diff.py` keeps WIP-tick totals well
below that. Starts are vectorised in two stages ({A, C, E}, then {B, D}), which
gives exactly the sequential A..E result because only twins share buffers.

    from tensorfab.minifab.diffsim import DiffMiniFab, Relax
    dfab = DiffMiniFab(spec, Relax(mode="st"))
    profit, grad = dfab.value_and_grad(theta)          # theta [B, H, M, NOPT]
    options = dfab.decode(theta)                       # [H, B, M] for the exact sim
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tensorfab.minifab.spec import MiniFabSpec
from tensorfab.minifab.tensor_sim import NEVER, FabState

NEG = -1e9          # score given to padding options: never chosen, zero gradient


@dataclass(frozen=True)
class Relax:
    mode: str = "st"       # "hard" (exact, zero gradient) | "st" (straight-through)
    tau_a: float = 1.0     # softmax temperature of the option choice (score units)
    tau_q: float = 1.0     # sigmoid temperature of the lots-waiting gate (lots)
    setup_grad: bool = False   # carry a differentiable last step on machines with setups
    setup_price: float = 0.0   # TRAINING ONLY: the gradient climbs profit - setup_price x setups (both setups of a
                               # switch priced, via the last step); profit() and every score are unchanged

    def __post_init__(self) -> None:
        if self.mode not in ("hard", "st"):
            raise ValueError(f"mode must be hard|st, got {self.mode!r}")


def straight_through(hard: jnp.ndarray, soft: jnp.ndarray) -> jnp.ndarray:
    """Forward exactly `hard`, backward the derivative of `soft`. Keep the grouping."""
    return hard + (soft - lax.stop_gradient(soft))


class DState(NamedTuple):
    """Carry for the differentiable tick. Counts are float, bookkeeping is int."""

    b: jnp.ndarray              # [B, S]  lots waiting for each step
    reg: jnp.ndarray            # [B, M, K, L] lots in flight, by slot, completing in l
    jobs: jnp.ndarray           # [B, M, L] jobs in flight (0/1), completing in l
    pmreg: jnp.ndarray          # [B, M, LP] PM in progress, completing in l
    last: jnp.ndarray           # [B, M] int, last COMPLETED slot + 1; 0 = never run
    last_pm: jnp.ndarray        # [B, M] int, tick of the last PM start
    pm_shift: jnp.ndarray       # [B, M] int, shift of the last PM
    outs: jnp.ndarray           # [B]
    sum_wip: jnp.ndarray        # [B]  sum over ticks of lots in the system
    runs: jnp.ndarray           # [B, M, K]
    lots_in: jnp.ndarray        # [B, M, K]
    setups: jnp.ndarray         # [B, M]
    pm_jobs: jnp.ndarray        # [B, M]
    pm_violations: jnp.ndarray  # [B]
    n_invalid: jnp.ndarray      # [B]  requests refused
    fg: jnp.ndarray             # [B]  finished goods on hand
    backlog: jnp.ndarray        # [B]  unmet demand
    cum_ship: jnp.ndarray       # [B]  lots shipped
    sum_fg: jnp.ndarray         # [B]
    sum_late: jnp.ndarray       # [B]
    sum_b: jnp.ndarray          # [B, S] lot-ticks waiting in each buffer
    last_soft: jnp.ndarray      # [B, Ms, K+1] one-hot of the last STARTED step on machines
                                #   with setups (Relax.setup_grad or setup_price; Ms = 0 when off)
    setup_soft: jnp.ndarray     # [B] setups on those machines, counted differentiably (Relax.setup_price)


class DTrace(NamedTuple):
    """End-of-tick state, before the register shift (same fields as FabTrace)."""

    b: jnp.ndarray              # [H, B, S]
    inside: jnp.ndarray         # [H, B, M, K]
    outs: jnp.ndarray           # [H, B] cumulative
    n_invalid: jnp.ndarray      # [H, B] cumulative
    option: jnp.ndarray         # [H, B, M] option taken (argmax)
    fg: jnp.ndarray             # [H, B]
    backlog: jnp.ndarray        # [H, B]
    cum_ship: jnp.ndarray       # [H, B]


def stages_from_spec(spec: MiniFabSpec) -> np.ndarray:
    """Start stage of each machine: machines sharing a buffer start in machine
    order, the rest together. Mini-Fab: A, C, E in stage 0; B, D in stage 1."""
    stage = np.zeros(spec.M, dtype=np.int32)
    for m in range(spec.M):
        mine = set(spec.step_of[m].tolist())
        before = [stage[j] + 1 for j in range(m) if mine & set(spec.step_of[j].tolist())]
        stage[m] = max(before, default=0)
    return stage


class DiffMiniFab:
    def __init__(self, spec: MiniFabSpec, relax: Relax = Relax(), dtype: Any = jnp.float32):
        if spec.n_products != 1:
            raise NotImplementedError("the relaxation is written for Tier 1 (one product)")
        self.spec, self.relax, self.dtype = spec, relax, dtype
        M, K, S, L, O = spec.M, spec.n_slots, spec.n_steps, spec.reg_len, spec.n_opts
        self.M, self.K, self.S, self.L, self.O = M, K, S, L, O
        self.LP = spec.pm_duration + 1 if spec.pm_on else 1

        step_oh = np.zeros((M, K, S), dtype=np.float32)
        opt_slot_oh = np.zeros((M, O, K), dtype=np.float32)
        for m in range(M):
            for k in range(K):
                step_oh[m, k, spec.step_of[m, k]] = 1
            for o in range(O):
                if spec.opt_slot[m, o] >= 0:
                    opt_slot_oh[m, o, spec.opt_slot[m, o]] = 1
        real = np.arange(O)[None, :] < spec.n_valid_opts[:, None]          # [M, O]

        self._step_oh = jnp.asarray(step_oh, dtype=dtype)                  # [M, K, S]
        self._opt_slot_oh = jnp.asarray(opt_slot_oh, dtype=dtype)          # [M, O, K]
        self._opt_step_oh = jnp.asarray(np.einsum("mok,mks->mos", opt_slot_oh, step_oh),
                                        dtype=dtype)                       # [M, O, S]
        self._opt_lots = jnp.asarray(spec.opt_lots, dtype=dtype)           # [M, O]
        self._requests = jnp.asarray(spec.opt_lots > 0, dtype=dtype)       # [M, O]
        self._real = jnp.asarray(real)                                     # [M, O] bool
        self._occ = jnp.asarray(spec.occ, dtype=jnp.int32)                 # [M, K]
        self._setup = jnp.asarray(spec.setup, dtype=jnp.int32)             # [M, K+1, K]
        self._releases = jnp.asarray(spec.releases, dtype=dtype)           # [H]
        zH = np.zeros(spec.H)
        self._demand = jnp.asarray(spec.demand if spec.demand_on else zH, dtype=dtype)
        self._dlag = jnp.asarray(spec.demand_lag_cum if spec.demand_on else zH, dtype=dtype)
        pc = spec.prod_cost if spec.prod_cost is not None else np.zeros(S)
        wc = spec.wip_cost if spec.wip_cost is not None else np.zeros(S)
        self._prod_mk = jnp.asarray(np.asarray(pc)[spec.step_of], dtype=dtype)   # [M, K]
        self._wip_cost = jnp.asarray(wc, dtype=dtype)                      # [S]
        self._slots = jnp.arange(L, dtype=jnp.int32)
        self._pm_slots = jnp.arange(self.LP, dtype=jnp.int32)
        self._last_idx = jnp.arange(K + 1, dtype=jnp.int32)
        self._kidx = jnp.arange(1, K + 1, dtype=jnp.int32)
        st = stages_from_spec(spec)
        self._stage_masks = [jnp.asarray(st == k, dtype=dtype) for k in range(int(st.max()) + 1)]

        # Relax.setup_grad: machines whose setups depend on the previous step, and each
        # one's completion slot for (previous step j, new step k) as a one-hot over l
        has_setup = spec.setup.reshape(M, -1).any(axis=1)
        track = relax.setup_grad or relax.setup_price != 0.0
        sg = np.nonzero(has_setup)[0] if track else np.zeros(0, dtype=np.int64)
        self._sg_m = sg                                                    # static indices
        tab = np.zeros((len(sg), K + 1, K, L), dtype=np.float32)
        for i, m in enumerate(sg):
            for j in range(K + 1):
                for k in range(K):
                    tab[i, j, k, spec.setup[m, j, k] + spec.occ[m, k]] = 1
        self._slot_tab = jnp.asarray(tab, dtype=dtype)                     # [Ms, K+1, K, L]
        self._setup_ind = jnp.asarray(spec.setup[sg] > 0, dtype=dtype)     # [Ms, K+1, K] 1 = needs a setup

        self._vg = jax.jit(self._value_and_grad, static_argnames=("remat",))
        self._fwd = jax.jit(self._forward, static_argnames=("trace", "remat"))

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    def init_state(self, batch: int = 1) -> DState:
        dt, M, K, S, L = self.dtype, self.M, self.K, self.S, self.L
        zf = jnp.zeros((batch,), dtype=dt)
        zmf = jnp.zeros((batch, M), dtype=dt)
        zmk = jnp.zeros((batch, M, K), dtype=dt)
        zmi = jnp.zeros((batch, M), dtype=jnp.int32)
        return DState(
            b=jnp.zeros((batch, S), dtype=dt),
            reg=jnp.zeros((batch, M, K, L), dtype=dt),
            jobs=jnp.zeros((batch, M, L), dtype=dt),
            pmreg=jnp.zeros((batch, M, self.LP), dtype=dt),
            last=zmi,
            last_pm=jnp.full((batch, M), NEVER, dtype=jnp.int32),
            pm_shift=jnp.full((batch, M), -1, dtype=jnp.int32),
            outs=zf, sum_wip=zf, runs=zmk, lots_in=zmk, setups=zmf, pm_jobs=zmf,
            pm_violations=zf, n_invalid=zf,
            fg=jnp.full((batch,), float(self.spec.init_fg if self.spec.demand_on else 0), dtype=dt),
            backlog=zf, cum_ship=zf, sum_fg=zf, sum_late=zf,
            sum_b=jnp.zeros((batch, S), dtype=dt),
            last_soft=self._last_onehot(zmi), setup_soft=zf,
        )

    def _last_onehot(self, last: jnp.ndarray) -> jnp.ndarray:
        """[B, M] int last -> [B, Ms, K+1] one-hot on the setup-gradient machines."""
        return jax.nn.one_hot(last[:, self._sg_m], self.K + 1, dtype=self.dtype)

    def from_exact(self, s: FabState) -> DState:
        """An exact-sim state (after its register shift) as a differentiable one,
        for starting a window mid-run."""
        dt = self.dtype
        reg = s.reg[:, :, :, 0, :].astype(dt)                              # [B, M, K, L]
        return DState(
            b=s.b[:, :, 0].astype(dt), reg=reg,
            jobs=(reg.sum(axis=2) > 0).astype(dt),
            pmreg=s.pmreg.astype(dt),
            last=s.last.astype(jnp.int32), last_pm=s.last_pm.astype(jnp.int32),
            pm_shift=s.pm_shift.astype(jnp.int32),
            outs=s.outs.astype(dt), sum_wip=s.sum_wip.astype(dt),
            runs=s.runs.astype(dt), lots_in=s.lots_in.astype(dt),
            setups=s.setups.astype(dt), pm_jobs=s.pm_jobs.astype(dt),
            pm_violations=s.pm_violations.astype(dt), n_invalid=s.n_invalid.astype(dt),
            fg=s.fg.astype(dt), backlog=s.backlog.astype(dt), cum_ship=s.cum_ship.astype(dt),
            sum_fg=s.sum_fg.astype(dt), sum_late=s.sum_late.astype(dt), sum_b=s.sum_b.astype(dt),
            last_soft=self._last_onehot(self._last_started(s)),
            setup_soft=jnp.zeros(s.outs.shape, dtype=dt),
        )

    def _last_started(self, s: FabState) -> jnp.ndarray:
        """[B, M] last STARTED slot + 1: the in-flight job's slot on a busy machine,
        else `last`. Exact on machines that run one job at a time (where it is used)."""
        inflight = s.reg.sum(axis=(-2, -1)) > 0                            # [B, M, K]
        k = (inflight.astype(jnp.int32) * self._kidx).sum(axis=-1)
        return jnp.where(inflight.any(axis=-1), k, s.last.astype(jnp.int32))

    def occupied(self, s: DState) -> jnp.ndarray:
        """[B, M] jobs + PM in progress: exactly 0 or 1 in the forward pass."""
        return s.jobs.sum(axis=-1) + s.pmreg.sum(axis=-1)

    # ------------------------------------------------------------------
    # gates
    # ------------------------------------------------------------------
    def gate_option(self, logit: jnp.ndarray) -> jnp.ndarray:
        """[B, M, O] scores -> [B, M, O] one-hot choice (straight-through)."""
        z = jnp.where(self._real, logit, NEG)
        hard = jax.nn.one_hot(jnp.argmax(z, axis=-1), self.O, dtype=self.dtype)
        if self.relax.mode == "hard":
            return hard
        return straight_through(hard, jax.nn.softmax(z / self.relax.tau_a, axis=-1))

    def gate_lots(self, have: jnp.ndarray) -> jnp.ndarray:
        """[B, M, O] lots waiting at each option's step -> 1[have >= lots]."""
        hard = (have >= self._opt_lots).astype(self.dtype)
        if self.relax.mode == "hard":
            return hard
        soft = jax.nn.sigmoid((have - self._opt_lots + 0.5) / self.relax.tau_q)
        return straight_through(hard, soft)

    def gate_free(self, s: DState) -> jnp.ndarray:
        """[B, M] 1[machine free]: exact and linear in the job register."""
        occ = self.occupied(s)
        hard = (occ < 0.5).astype(self.dtype)
        if self.relax.mode == "hard":
            return hard
        return straight_through(hard, 1.0 - occ)

    # ------------------------------------------------------------------
    # phases 1-3: release, completions, preventive maintenance
    # ------------------------------------------------------------------
    def prepare(self, s: DState, t: jnp.ndarray, rel: jnp.ndarray) -> DState:
        sp = self.spec
        b = s.b.at[:, 0].add(rel.astype(self.dtype))
        fg, backlog, cum_ship = s.fg, s.backlog, s.cum_ship
        if sp.demand_on:                       # demand arrives; FG meets it at once
            backlog = backlog + self._demand[t]
            matched = jnp.minimum(fg, backlog)
            fg, backlog, cum_ship = fg - matched, backlog - matched, cum_ship + matched

        done = s.reg[..., 0]                                               # [B, M, K]
        per_step = jnp.einsum("bmk,mks->bs", done, self._step_oh)          # [B, S]
        b = b + jnp.concatenate([jnp.zeros_like(per_step[:, :1]), per_step[:, :-1]], axis=1)
        newout = per_step[:, -1]
        if sp.demand_on:                       # ship against demand, else stock
            arrive = newout * (t >= sp.demand_start).astype(self.dtype)
            shipped = jnp.minimum(arrive, backlog)
            fg, backlog, cum_ship = fg + arrive - shipped, backlog - shipped, cum_ship + shipped
        fin = lax.stop_gradient(done) > 0.5
        newlast = (fin.astype(jnp.int32) * self._kidx).sum(axis=-1)
        s = s._replace(
            b=b, reg=s.reg.at[..., 0].set(0.0), jobs=s.jobs.at[..., 0].set(0.0),
            pmreg=s.pmreg.at[..., 0].set(0.0),
            last=jnp.where(fin.any(axis=-1), newlast, s.last),
            outs=s.outs + newout, fg=fg, backlog=backlog, cum_ship=cum_ship)

        if self.spec.pm_on:                    # a rule on hard state, as in the exact sim
            sp = self.spec
            S_ = sp.shift_ticks
            shift = t // S_
            opens = jnp.maximum(shift * S_, s.last_pm + sp.pm_min_gap)
            due = (s.pm_shift != shift) & (t >= opens)
            go = due & (lax.stop_gradient(self.occupied(s)) < 0.5)
            pm_oh = (self._pm_slots == sp.pm_duration).astype(self.dtype)
            late = go & (t + sp.pm_duration > (shift + 1) * S_)
            s = s._replace(
                pmreg=s.pmreg + go.astype(self.dtype)[..., None] * pm_oh,
                last_pm=jnp.where(go, t, s.last_pm),
                pm_shift=jnp.where(go, shift, s.pm_shift),
                pm_jobs=s.pm_jobs + go.astype(self.dtype),
                pm_violations=s.pm_violations + late.astype(self.dtype).sum(axis=-1))
        return s

    # ------------------------------------------------------------------
    # phase 5: starts, vectorised over machines in two stages
    # ------------------------------------------------------------------
    def start(self, s: DState, logit: Optional[jnp.ndarray], choice: Optional[jnp.ndarray] = None,
              lots_gate: bool = True) -> DState:
        """Starts. `choice` [B, M, O] replaces the scores' softmax when a policy decides (release.DiffQuota); a
        policy that only picks feasible options passes lots_gate=False, as its choice already carries the lots test
        (forward: identical, every chosen option has its lots; backward: the policy's own relaxation)."""
        if choice is None:
            choice = self.gate_option(logit)                               # [B, M, O]
        free = self.gate_free(s)[..., None]                                # [B, M, 1]
        b = s.b
        start_o = jnp.zeros_like(choice)
        ok_own = jnp.zeros_like(choice)
        for mask in self._stage_masks:                                     # [M]
            have = jnp.einsum("bs,mos->bmo", b, self._opt_step_oh)
            ok = free * (self.gate_lots(have) if lots_gate else 1.0) * mask[None, :, None]
            st = choice * ok
            b = b - jnp.einsum("bmo,mo,mos->bs", st, self._opt_lots, self._opt_step_oh)
            start_o = start_o + st
            ok_own = ok_own + ok

        lots_k = jnp.einsum("bmo,mo,mok->bmk", start_o, self._opt_lots, self._opt_slot_oh)
        jobs_k = jnp.einsum("bmo,mok->bmk", start_o, self._opt_slot_oh)
        last_oh = (self._last_idx[None, None, :] == s.last[..., None]).astype(jnp.int32)
        su = jnp.einsum("bmj,mjk->bmk", last_oh, self._setup)              # [B, M, K]
        slot_oh = (self._slots == (su + self._occ)[..., None]).astype(self.dtype)
        last_soft, setup_soft = s.last_soft, s.setup_soft
        if len(self._sg_m):                    # the previous step, differentiably (setup_grad / setup_price)
            sg = self._sg_m
            eff = (straight_through(self._last_onehot(s.last), s.last_soft) if self.relax.mode == "st"
                   else self._last_onehot(s.last))                         # forward: the exact last step
            if self.relax.setup_grad and self.relax.mode == "st":   # slot blended over the previous step
                soft = jnp.einsum("bij,ijkl->bikl", eff, self._slot_tab)       # [B, Ms, K, L]
                slot_oh = slot_oh.at[:, sg].set(straight_through(slot_oh[:, sg], soft))
            if self.relax.setup_price != 0.0:  # count setups: started job x needs a setup given the last step
                need = jnp.einsum("bij,ijk->bik", eff, self._setup_ind)        # [B, Ms, K]
                setup_soft = s.setup_soft + (jobs_k[:, sg] * need).sum(axis=(1, 2))
            J = jnp.einsum("bmo,mok->bmk", choice * lax.stop_gradient(ok_own), self._opt_slot_oh)[:, sg]
            last_soft = ((1.0 - J.sum(axis=-1, keepdims=True)) * s.last_soft
                         + jnp.concatenate([jnp.zeros_like(J[..., :1]), J], axis=-1))
        return s._replace(
            last_soft=last_soft, setup_soft=setup_soft,
            b=b,
            reg=s.reg + lots_k[..., None] * slot_oh,
            jobs=s.jobs + (jobs_k[..., None] * slot_oh).sum(axis=2),
            runs=s.runs + jobs_k, lots_in=s.lots_in + lots_k,
            setups=s.setups + (jobs_k * (su > 0).astype(self.dtype)).sum(axis=-1),
            n_invalid=s.n_invalid + (choice * self._requests * (1.0 - ok_own)).sum(axis=(1, 2)))

    # ------------------------------------------------------------------
    # phase 6: accruals; then the register shift
    # ------------------------------------------------------------------
    def late(self, s: DState, t: jnp.ndarray) -> jnp.ndarray:
        return jnp.maximum(self._dlag[t] - s.cum_ship, 0.0)

    def accrue(self, s: DState, t: jnp.ndarray) -> DState:
        s = s._replace(sum_wip=s.sum_wip + s.b.sum(axis=-1) + s.reg.sum(axis=(1, 2, 3)),
                       sum_b=s.sum_b + s.b)
        if self.spec.demand_on:
            s = s._replace(sum_fg=s.sum_fg + s.fg, sum_late=s.sum_late + self.late(s, t))
        if self.spec.pm_on:
            S_ = self.spec.shift_ticks
            missed = (((t + 1) % S_) == 0) & (s.pm_shift != t // S_)
            s = s._replace(pm_violations=s.pm_violations
                           + missed.astype(self.dtype).sum(axis=-1))
        return s

    @staticmethod
    def shift(s: DState) -> DState:
        def sh(x):
            return jnp.concatenate([x[..., 1:], jnp.zeros_like(x[..., :1])], axis=-1)
        return s._replace(reg=sh(s.reg), jobs=sh(s.jobs), pmreg=sh(s.pmreg))

    def tick(self, s: DState, t, rel, logit) -> DState:
        s = self.prepare(s, t, rel)
        s = self.start(s, logit)
        return self.accrue(s, t)

    # ------------------------------------------------------------------
    # objective and rollouts
    # ------------------------------------------------------------------
    TERMS = ("revenue", "production", "wip", "fg", "backorder")

    def terms(self, s: DState) -> jnp.ndarray:
        """[B, 5] cumulative revenue, production, WIP (all-lot holding + waiting by
        step), FG holding and backorder, each in dollars; profit = r - the rest.
        Revenue is on shipments in demand mode, on outs otherwise."""
        sp = self.spec
        rev = sp.revenue_per_lot * (s.cum_ship if sp.demand_on else s.outs)
        prod = (s.lots_in * self._prod_mk).sum(axis=(1, 2))
        wip = sp.wip_holding * s.sum_wip + s.sum_b @ self._wip_cost
        return jnp.stack([rev, prod, wip, sp.fg_holding * s.sum_fg, sp.backorder * s.sum_late], axis=-1)

    def profit(self, s: DState) -> jnp.ndarray:
        """[B] revenue minus every cost (release mode: revenue on outs minus holding)."""
        tm = self.terms(s)
        return tm[:, 0] - tm[:, 1:].sum(axis=-1)

    def releases_for(self, releases: Optional[jnp.ndarray], t0: int = 0) -> jnp.ndarray:
        """Releases from tick t0 on: the config's schedule by default, or a given
        tape that already starts at t0 ([H] shared or [H, B])."""
        if releases is None:
            return self._releases[int(t0):]
        return jnp.asarray(releases, dtype=self.dtype)

    def _forward(self, theta, rel, s0, t0, trace: bool = False, remat: bool = False):
        def body(s, x):
            t, r, logit = x
            s = self.tick(s, t, r, logit)
            out = None
            if trace:
                out = DTrace(b=s.b, inside=s.reg.sum(axis=-1), outs=s.outs,
                             n_invalid=s.n_invalid,
                             option=jnp.argmax(jnp.where(self._real, logit, NEG), axis=-1),
                             fg=s.fg, backlog=s.backlog, cum_ship=s.cum_ship)
            return self.shift(s), out
        step = jax.checkpoint(body) if remat else body
        H = theta.shape[1]
        xs = (t0 + jnp.arange(H, dtype=jnp.int32), rel[:H], jnp.swapaxes(theta, 0, 1))
        final, ys = lax.scan(step, s0, xs)
        return self.profit(final), final, ys

    def rollout(self, theta: jnp.ndarray, releases: Optional[jnp.ndarray] = None,
                s0: Optional[DState] = None, t0: int = 0, trace: bool = False,
                remat: bool = False):
        """theta [B, H, M, O] -> (profit [B], final state, trace or None).
        releases: [H] shared or [H, B]; s0: start state (default empty fab)."""
        s0 = self.init_state(theta.shape[0]) if s0 is None else s0
        return self._fwd(theta, self.releases_for(releases, t0), s0, jnp.int32(t0),
                         trace=trace, remat=remat)

    def _value_and_grad(self, theta, rel, s0, t0, remat: bool = False):
        def total(th):
            p, fin, _ = self._forward(th, rel, s0, t0, trace=False, remat=remat)
            obj = p - self.relax.setup_price * fin.setup_soft if self.relax.setup_price != 0.0 else p
            return obj.sum(), p                # the gradient sees the price; the value returned is true profit
        (_, p), g = jax.value_and_grad(total, has_aux=True)(theta)
        return p, g

    def value_and_grad(self, theta: jnp.ndarray, releases: Optional[jnp.ndarray] = None,
                       s0: Optional[DState] = None, t0: int = 0, remat: bool = False):
        """(profit [B], d profit / d theta [B, H, M, O]); rows are independent."""
        s0 = self.init_state(theta.shape[0]) if s0 is None else s0
        return self._vg(theta, self.releases_for(releases, t0), s0, jnp.int32(t0), remat=remat)

    def decode(self, theta: jnp.ndarray) -> jnp.ndarray:
        """[B, H, M, O] scores -> [H, B, M] int32 option indices for the exact sim."""
        z = jnp.where(self._real, theta, NEG)
        return jnp.swapaxes(jnp.argmax(z, axis=-1), 0, 1).astype(jnp.int32)

    def encode(self, options: jnp.ndarray, scale: float = 1.0) -> jnp.ndarray:
        """[H, B, M] option indices -> [B, H, M, O] scores whose argmax is that tape."""
        oh = jax.nn.one_hot(jnp.swapaxes(jnp.asarray(options), 0, 1), self.O, dtype=self.dtype)
        return scale * oh
