"""
Dispatching rules for the tensor Mini-Fab, matching `minifab/policies.py`.

A rule turns the state after release, completions and PM into one option per
machine. Machines are considered in the fab's order, and the rule keeps a running
count of the lots it has already handed to an earlier machine this tick, so twins
never claim the same lots — exactly as the reference does.

Supported: priority "lbfs" or "fbfs", a minimum batch on A/B, and E campaigns.
Not supported: priority "fifo". It ranks buffers by the age of their head lot,
which a count-only state does not carry. FIFO runs are still verified exactly, by
recording the reference's decisions and replaying them open-loop.

Campaign state (E's current step and run count) is policy state, carried through
the scan next to the fab state, together with the current tick.

Release gate (demand mode), identical to `minifab/policies.py`: step-1 starts
(raw material -> line) are limited this tick to
    allow = max(0, min(ahead - IP, wip_cap - started)),
    IP = fg + started - backlog, ahead = D(min(t + lookahead, H - 1)) - D(t).
`lookahead` and `wip_cap` may be per-row arrays [B], so one compiled rollout
scores a whole grid of gate settings; -1 / BIG mean "no limit from this term".
"""

from __future__ import annotations

from typing import Optional, Tuple

import jax.numpy as jnp
import numpy as np

from tensorfab.minifab.spec import MiniFabSpec

BIG = 10 ** 6           # "no limit", as in minifab/policies.py


class DispatchRule:
    def __init__(self, spec: MiniFabSpec, priority: str = "lbfs", min_batch: int = 1,
                 e_campaign: Optional[int] = None, lookahead=None, wip_cap=None):
        if priority == "fifo":
            raise NotImplementedError(
                "fifo ranks buffers by head-lot age, which the count-only state does "
                "not carry; replay a reference fifo run open-loop instead")
        if priority not in ("lbfs", "fbfs"):
            raise ValueError(f"unknown priority {priority!r}")
        self.spec = spec
        self.priority = priority
        self.min_batch = int(min_batch)
        self.e_campaign = e_campaign
        self.e_idx = spec.machines.index("E")
        # release gate: lookahead in ticks (-1 = none), WIP cap in lots (BIG = none)
        self.gated = lookahead is not None or wip_cap is not None
        la = np.asarray(-1 if lookahead is None else lookahead, dtype=np.int64)
        wc = np.asarray(BIG if wip_cap is None else wip_cap, dtype=np.int64)
        self.lookahead = np.where(la < 0, -1, la).astype(np.int32)
        self.wip_cap = np.where(wc < 0, BIG, wc).astype(np.int32)
        dcum = spec.demand_cum if spec.demand_on else np.zeros(spec.H, dtype=np.int32)
        self._dcum = np.asarray(dcum, dtype=np.int32)
        # static priority order of each machine's two slots
        self.order = []
        for m in range(spec.M):
            steps = spec.step_of[m]
            idx = np.argsort(steps)
            self.order.append(tuple(int(i) for i in (idx[::-1] if priority == "lbfs" else idx)))

    def init(self, fab, batch: int, t0: int = 0):
        z = jnp.zeros((batch,), dtype=fab.dtype)
        # E's campaign slot + 1 (0 = none), its run count, and the current tick
        return z, z, jnp.full((batch,), t0, dtype=fab.dtype)

    def allowance(self, fab, s, t):
        """[B] lots that may start step 1 this tick (BIG when ungated)."""
        dt = fab.dtype
        started = s.b[:, 1:, :].sum(axis=(1, 2)) + s.reg.sum(axis=(1, 2, 3, 4))
        H = self._dcum.shape[0]
        dcum = jnp.asarray(self._dcum, dtype=dt)
        la = jnp.asarray(self.lookahead, dtype=dt)
        ahead = dcum[jnp.minimum(t + jnp.maximum(la, 0), H - 1)] - dcum[t]
        ip = s.fg + started - s.backlog
        dem_term = jnp.where(la >= 0, ahead - ip, BIG)
        cap_term = jnp.asarray(self.wip_cap, dtype=dt) - started
        return jnp.maximum(0, jnp.minimum(dem_term, cap_term)).astype(dt)

    def __call__(self, fab, s, pst):
        dt = fab.dtype
        run_k, run_n, t = pst
        avail = s.b[:, :, 0]                                    # [B, S]
        if self.gated:
            avail = avail.at[:, 0].set(jnp.minimum(avail[:, 0], self.allowance(fab, s, t)))
        acts, run_k, run_n, _ = self.core(avail, fab.busy(s), run_k, run_n, dt)
        return acts, (run_k, run_n, t + 1)

    def core(self, avail, busy, run_k, run_n, dt):
        """The dispatch decision on given lot counts [B, S] and busy flags [B, M]:
        (options [B, M], E's campaign state, step-1 lots started [B])."""
        sp = self.spec
        B = avail.shape[0]
        steps_all = jnp.asarray(sp.step_of, dtype=dt)           # [M, K]
        step1 = jnp.zeros((B,), dtype=dt)
        acts = []
        for m in range(sp.M):
            mb = int(sp.max_batch[m])
            need = self.min_batch if mb > 1 else 1
            p0, p1 = self.order[m]
            first = jnp.full((B,), p0, dtype=dt)
            second = jnp.full((B,), p1, dtype=dt)
            if m == self.e_idx and self.e_campaign is not None:
                c = jnp.maximum(run_k - 1, 0)
                avail_c = jnp.take_along_axis(avail, steps_all[m][c][:, None], axis=1)[:, 0]
                active = (run_k > 0) & (avail_c > 0) & (run_n < self.e_campaign)
                swap = active & (c == p1)
                first = jnp.where(swap, p1, p0)
                second = jnp.where(swap, p0, p1)
            st1, st2 = steps_all[m][first], steps_all[m][second]
            a1 = jnp.take_along_axis(avail, st1[:, None], axis=1)[:, 0]
            a2 = jnp.take_along_axis(avail, st2[:, None], axis=1)[:, 0]
            free = ~busy[:, m]
            pick1 = free & (a1 >= need)
            pick2 = free & ~pick1 & (a2 >= need)
            chosen = pick1 | pick2
            slot = jnp.where(pick1, first, second)
            lots = jnp.minimum(mb, jnp.where(pick1, a1, a2)) * chosen.astype(dt)
            acts.append(jnp.where(chosen, 1 + slot * mb + lots - 1, 0).astype(dt))
            st = jnp.where(pick1, st1, st2)
            avail = avail - (jnp.arange(sp.n_steps, dtype=dt)[None, :] == st[:, None]).astype(dt) * lots[:, None]
            step1 = step1 + jnp.where(st == 0, lots, 0).astype(dt)
            if m == self.e_idx:
                same = chosen & (slot + 1 == run_k)
                run_n = jnp.where(same, run_n + 1, jnp.where(chosen, 1, run_n))
                run_k = jnp.where(chosen, slot + 1, run_k)
        return jnp.stack(acts, axis=1), run_k, run_n, step1


class QuotaRule(DispatchRule):
    """A dispatch rule whose release gate is a release PLAN: by tick t of the window it may have started at most
    `allowed[b, t - t0]` lots at step 1 (an integer table, `release.allowed_table`), counting only its own step-1
    starts from t0. Everything else (priority, batching, E campaigns) is the base rule, reacting to the fab each tick.
    Matches `minifab.policies.QuotaPolicy` (the reference) exactly, as both read the same integer table."""

    def __init__(self, spec: MiniFabSpec, allowed, t0: int, priority: str = "fbfs", min_batch: int = 1,
                 e_campaign: Optional[int] = None):
        super().__init__(spec, priority=priority, min_batch=min_batch, e_campaign=e_campaign)
        self.gated = True
        self.allowed = jnp.asarray(allowed, dtype=jnp.int32)               # [B, Hw] or [Hw]
        if self.allowed.ndim == 1:
            self.allowed = self.allowed[None, :]
        self.t0 = int(t0)

    def init(self, fab, batch: int, t0: int = 0):
        z = jnp.zeros((batch,), dtype=fab.dtype)
        return z, z, jnp.full((batch,), t0, dtype=fab.dtype), z

    def __call__(self, fab, s, pst):
        Hw = self.allowed.shape[1]
        i = jnp.clip(pst[2][0] - self.t0, 0, Hw - 1).astype(jnp.int32)
        return self.step_with(fab, s, pst, self.allowed[:, i])

    def step_with(self, fab, s, pst, allowed_t):
        """One tick with this tick's allowance `allowed_t` [B] (cumulative step-1 starts allowed so far)."""
        dt = fab.dtype
        run_k, run_n, t, released = pst
        cap = jnp.maximum(0, jnp.broadcast_to(allowed_t, released.shape).astype(dt) - released)
        avail = s.b[:, :, 0]
        avail = avail.at[:, 0].set(jnp.minimum(avail[:, 0], cap))
        acts, run_k, run_n, step1 = self.core(avail, fab.busy(s), run_k, run_n, dt)
        return acts, (run_k, run_n, t + 1, released + step1)


def make_quota_rule(spec: MiniFabSpec, base_name: str, allowed, t0: int) -> QuotaRule:
    """The base rule's dispatch (priority, min batch, E campaign) with its release gate replaced by a plan."""
    from minifab.policies import parse_rule_name
    p = parse_rule_name(base_name)
    return QuotaRule(spec, allowed, t0, priority=p["priority"], min_batch=p["min_batch"], e_campaign=p["e_campaign"])


def make_rule(spec: MiniFabSpec, name: str) -> DispatchRule:
    """Names as in `minifab.policies.make_policy`: 'lbfs', 'lbfs-full', 'fbfs-camp4',
    'lbfs-mb3-L14-N18' (lookahead 14 shifts, WIP cap 18)..."""
    from minifab.policies import parse_rule_name
    p = parse_rule_name(name)
    look = p.pop("lookahead_shifts")
    look = None if look is None else int(round(look * spec.shift_ticks))
    return DispatchRule(spec, lookahead=look, **p)
