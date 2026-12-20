"""
flexrule — one dispatching rule whose settings live in the data, per row, and can change mid-run (plan §3.5.13).

`DispatchRule` compiles its priority, minimum batch and campaign into the program, so switching rules meant switching
compiled programs (Steps 0-0e ran 12 of them). `FlexRule` reads every setting from its policy state instead:
`choices.Settings`, one rule per row and per machine. One compiled rollout then serves any choice space (768 rules,
1,382,400, per-machine priorities, release quantities), and a decision is just new numbers in the state.

What a FlexRule does each tick, in order:
  1. the settings in force: the previous ones until `switch_at`, the decided ones from then on (thinking time);
  2. disruptions: a machine that is down looks busy (same non-preemptive model as `disrupt.DisruptedRule`);
  3. release: step-1 starts are limited by every release setting that is on (gate: look-ahead and WIP cap; plan:
     this shift's quota of lots, allowed from the shift's first tick ("start", phase RO's default) or spread evenly
     through it ("even"), unused allowance carried over — phase RQ's rule; a decision mid-shift resets this
     shift's quota);
  4. dispatch: per machine, its own priority, minimum batch and campaign (exactly `DispatchRule.core` per row);
  5. events: whether, after this tick, a machine has just gone down, comes back up, or the order book changes.

Order books: by default every row reads the books given to the constructor. A state whose `book` field holds a
`RowBook` gives each row its own (orders before and after its own announcement tick), the rule's half of per-row
demand (the fab's half is `tensor_sim.RowDemand`). `book=None` leaves the original code path untouched.

Its reference twin `FlexPolicy` (bottom) is written separately on the reference simulator's dict state, so the two can
be checked against each other (`verify_env.py`).
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from tensorfab.minifab.choices import BIG, PRIORITIES, Settings
from tensorfab.minifab.disrupt import CALENDAR, K_SLOTS, RUNNING
from tensorfab.minifab.spec import MiniFabSpec


class RowBook(NamedTuple):
    """Each row's own order book: lots `old[b, e]` (as known before tick `ann[b]`) or `new[b, e]` (from `ann[b]` on)
    arriving at tick `at[b, e]`. The book at tick u is the cumulative orders arriving at or before u."""

    at: Any                 # [B, E]
    old: Any                # [B, E]
    new: Any                # [B, E]
    ann: Any                # [B] announcement tick


class FlexState(NamedTuple):
    """Policy state carried through the tick loop. Leading dimension B."""

    cur: Settings           # settings in force
    new: Settings           # settings decided, in force from `switch_at`
    switch_at: Any          # [B] tick the decided settings take effect
    run_k: Any              # [B, M] campaign: current slot + 1 (0 = none)
    run_n: Any              # [B, M] campaign: consecutive runs on it
    released: Any           # [B] step-1 starts in the window so far
    allowed: Any            # [B] release-plan allowance up to this shift's start (= `released` while the plan is off)
    t: Any                  # [B] tick
    trig: Any               # [B, M, K] disruption script: failure triggers
    rep: Any                # [B, M, K] repair ticks
    idx: Any                # [B, M] failures used
    clock: Any              # [B, M] running clock (implant breakdowns)
    pending: Any            # [B, M] failure requested, job still running
    down_until: Any         # [B, M] down while t < down_until
    event: Any              # [B] after this tick: a machine went down or comes back, or the order book changes
    book: Any = None        # RowBook: each row's own order book; None = the constructor's books on every row


def _bcast(flag, arr):
    return flag.reshape(flag.shape + (1,) * (arr.ndim - flag.ndim))


def select_settings(use_new, cur: Settings, new: Settings) -> Settings:
    return Settings(*[jnp.where(_bcast(use_new, a), n, a) for a, n in zip(cur, new)])


class FlexRule:
    """The tensor rule. `books` = (order book before `ann`, after) as cumulative demand per tick [H]."""

    def __init__(self, spec: MiniFabSpec, kinds: np.ndarray, books: Tuple[np.ndarray, np.ndarray], ann: int,
                 t_s: int, spread: str = "start"):
        if spread not in ("start", "even"):
            raise ValueError(spread)
        self.spread = spread
        self.spec = spec
        self.kinds = np.asarray(kinds, dtype=np.int32)
        self.books = tuple(np.asarray(b, dtype=np.int32) for b in books)
        self.ann = int(ann)
        self.t_s = int(t_s)
        self.gated = True
        lohi = []
        for m in range(spec.M):
            idx = np.argsort(spec.step_of[m])
            lohi.append((int(idx[0]), int(idx[-1])))            # slot of the earlier step, slot of the later step
        self._lohi = lohi
        self._setup_tool = [bool(np.asarray(spec.setup[m]).max() > 0) for m in range(spec.M)]

    # -- state ---------------------------------------------------------------------------------------------------------
    def init(self, fab, B: int, t0: int, settings: Settings, trig=None, rep=None, book: Optional[RowBook] = None
             ) -> FlexState:
        dt, M = fab.dtype, self.spec.M
        st = Settings(*[jnp.asarray(x, dtype=dt) for x in settings])
        if trig is None:
            trig = np.full((M, K_SLOTS), 10 ** 8, dtype=np.int32)
            rep = np.zeros((M, K_SLOTS), dtype=np.int32)
        trig = jnp.broadcast_to(jnp.asarray(trig, dtype=dt), (B, M, K_SLOTS))
        rep = jnp.broadcast_to(jnp.asarray(rep, dtype=dt), (B, M, K_SLOTS))
        zb, zbm = jnp.zeros((B,), dt), jnp.zeros((B, M), dt)
        return FlexState(cur=st, new=st, switch_at=jnp.full((B,), t0, dt), run_k=zbm, run_n=zbm, released=zb,
                         allowed=zb, t=jnp.full((B,), t0, dt), trig=trig, rep=rep, idx=zbm, clock=zbm,
                         pending=zbm.astype(bool), down_until=zbm - 1, event=zb.astype(bool),
                         book=None if book is None else RowBook(*[jnp.asarray(x, dtype=dt) for x in book]))

    # -- one tick ------------------------------------------------------------------------------------------------------
    def __call__(self, fab, s, p: FlexState):
        dt, sp = fab.dtype, self.spec
        t = p.t
        tb = t[:, None]
        cur = select_settings(t >= p.switch_at, p.cur, p.new)

        # disruptions (identical to disrupt.DisruptedRule)
        kinds = jnp.asarray(self.kinds)[None, :]
        busy = fab.busy(s)
        ii = jnp.minimum(p.idx, K_SLOTS - 1)[..., None]
        trig_now = jnp.take_along_axis(p.trig, ii, axis=2)[..., 0]
        rep_now = jnp.take_along_axis(p.rep, ii, axis=2)[..., 0]
        has = p.idx < K_SLOTS
        req = has & (((kinds == RUNNING) & (p.clock >= trig_now)) | ((kinds == CALENDAR) & (tb >= trig_now)))
        pending = p.pending | req
        down = tb < p.down_until
        start_rep = pending & ~busy & ~down
        down_until = jnp.where(start_rep, tb + rep_now, p.down_until)
        pending = pending & ~start_rep
        idx = p.idx + start_rep.astype(dt)
        clock = jnp.where(start_rep, 0, p.clock)
        down = tb < down_until

        # release allowance: gate and plan
        started = s.b[:, 1:, :].sum(axis=(1, 2)) + s.reg.sum(axis=(1, 2, 3, 4))
        gate = self.gate(cur, s, t, started, dt, p.book)
        q = cur.release_qty
        S = sp.shift_ticks
        tau = (t - self.t_s) % S
        qq = jnp.maximum(q, 0)
        this_shift = qq if self.spread == "start" else (qq * (tau + 1)) // S
        plan = jnp.where(q >= 0, jnp.maximum(0, p.allowed + this_shift - p.released), BIG)
        avail = s.b[:, :, 0]
        avail = avail.at[:, 0].set(jnp.minimum(avail[:, 0], jnp.minimum(gate, plan)))

        acts, run_k, run_n, step1 = self.core(cur, avail, busy | down, p.run_k, p.run_n, dt)
        released = p.released + step1
        allowed = jnp.where(tau == S - 1, jnp.where(q >= 0, p.allowed + qq, released), p.allowed)
        running = busy | (acts > 0)
        clock = clock + ((kinds == RUNNING) & running).astype(dt)

        t1 = t + 1
        ann = self.ann if p.book is None else p.book.ann
        event = start_rep.any(axis=1) | (down_until == t1[:, None]).any(axis=1) | (t1 == ann)
        return acts, FlexState(cur=cur, new=p.new, switch_at=p.switch_at, run_k=run_k, run_n=run_n,
                               released=released, allowed=allowed, t=t1, trig=p.trig, rep=p.rep, idx=idx, clock=clock,
                               pending=pending, down_until=down_until, event=event, book=p.book)

    def gate(self, cur: Settings, s, t, started, dt, book: Optional[RowBook] = None):
        """[B] step-1 starts the look-ahead and WIP cap allow this tick (as `DispatchRule.allowance`, per row)."""
        la = cur.lookahead
        if book is None:
            old, new = (jnp.asarray(b, dtype=dt) for b in self.books)
            H = old.shape[0]
            i = jnp.minimum(t + jnp.maximum(la, 0), H - 1)
            ahead = jnp.where(t >= self.ann, new[i] - new[t], old[i] - old[t])
        else:
            i = jnp.minimum(t + jnp.maximum(la, 0), int(self.spec.H) - 1)
            q = jnp.where((t >= book.ann)[:, None], book.new, book.old)                 # [B, E] the book in force
            ahead = (q * ((book.at <= i[:, None]) & (book.at > t[:, None]))).sum(axis=-1)
        ip = s.fg + started - s.backlog
        dem = jnp.where(la >= 0, ahead - ip, BIG)
        return jnp.maximum(0, jnp.minimum(dem, cur.wip_cap - started)).astype(dt)

    def core(self, cur: Settings, avail, busy, run_k, run_n, dt):
        """Dispatch on lot counts [B, S] and busy flags [B, M] with per-row, per-machine settings:
        (options [B, M], campaign state, step-1 lots started [B]). Same decisions as `DispatchRule.core`."""
        sp = self.spec
        B = avail.shape[0]
        steps_all = jnp.asarray(sp.step_of, dtype=dt)
        step_ids = jnp.arange(sp.n_steps, dtype=dt)[None, :]
        step1 = jnp.zeros((B,), dtype=dt)
        acts = []
        for m in range(sp.M):
            mb = int(sp.max_batch[m])
            need = cur.min_batch[:, m] if mb > 1 else jnp.ones((B,), dt)
            lo, hi = self._lohi[m]
            lbfs = cur.priority[:, m] == PRIORITIES.index("lbfs")
            p0 = jnp.where(lbfs, hi, lo).astype(dt)
            p1 = jnp.where(lbfs, lo, hi).astype(dt)
            first, second = p0, p1
            rk, rn = run_k[:, m], run_n[:, m]
            if self._setup_tool[m]:
                camp = cur.campaign[:, m]
                c = jnp.maximum(rk - 1, 0)
                avail_c = jnp.take_along_axis(avail, steps_all[m][c][:, None], axis=1)[:, 0]
                active = (camp > 0) & (rk > 0) & (avail_c > 0) & (rn < camp)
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
            avail = avail - (step_ids == st[:, None]).astype(dt) * lots[:, None]
            step1 = step1 + jnp.where(st == 0, lots, 0).astype(dt)
            same = chosen & (slot + 1 == rk)
            run_n = run_n.at[:, m].set(jnp.where(same, rn + 1, jnp.where(chosen, 1, rn)))
            run_k = run_k.at[:, m].set(jnp.where(chosen, slot + 1, rk))
        return jnp.stack(acts, axis=1), run_k, run_n, step1


def decide(p: FlexState, rows, settings: Settings, latency) -> FlexState:
    """Rows where `rows` is True adopt `settings`, in force `latency` ticks from now (scalar or [B])."""
    rows = jnp.asarray(rows, dtype=bool)
    new = select_settings(rows, p.new, Settings(*[jnp.asarray(x, dtype=p.t.dtype) for x in settings]))
    # what was in force until now stays in force until the switch (a pending decision is overwritten)
    cur = select_settings(p.t >= p.switch_at, p.cur, p.new)
    cur = select_settings(rows, p.cur, cur)
    switch_at = jnp.where(rows, p.t + jnp.asarray(latency, dtype=p.t.dtype), p.switch_at)
    return p._replace(cur=cur, new=new, switch_at=switch_at)


def nominal(p: FlexState, exp_rep: np.ndarray) -> FlexState:
    """The disruption state with every FUTURE failure removed and current repairs ending at their EXPECTED time
    (`exp_rep` [M] ticks): what a method without foresight assumes (Step 0c's `nominal`, on FlexState)."""
    t = p.t[:, None]
    K = p.trig.shape[2]
    slots = jnp.arange(K)[None, None, :]
    exp = jnp.asarray(exp_rep, dtype=p.trig.dtype)[None, :]
    trig_n = jnp.where(slots >= p.idx[..., None], 10 ** 8, p.trig)
    rep_n = jnp.where((slots == p.idx[..., None]) & p.pending[..., None], exp[..., None], p.rep)
    prev = jnp.maximum(p.idx - 1, 0)[..., None]
    start = p.down_until - jnp.take_along_axis(p.rep, prev, axis=2)[..., 0]
    down = t < p.down_until
    du_n = jnp.where(down, jnp.maximum(start + exp, t + 1), p.down_until)
    return p._replace(trig=trig_n, rep=rep_n, down_until=du_n)


def settings_rows(st: Settings, b: int, machines: Sequence[str]) -> Dict[str, Any]:
    """Row b of Settings as plain values for the reference policy: per-machine dicts and release integers."""
    g = lambda x: np.asarray(x)
    return {"priority": {m: PRIORITIES[int(g(st.priority)[b, i])] for i, m in enumerate(machines)},
            "min_batch": {m: int(g(st.min_batch)[b, i]) for i, m in enumerate(machines)},
            "campaign": {m: int(g(st.campaign)[b, i]) for i, m in enumerate(machines)},
            "lookahead": int(g(st.lookahead)[b]), "wip_cap": int(g(st.wip_cap)[b]),
            "release_qty": int(g(st.release_qty)[b])}


# ---------------------------------------------------------------------------------------------------------------------
# reference twin
# ---------------------------------------------------------------------------------------------------------------------
class FlexPolicy:
    """Reference-simulator twin of one FlexRule row: settings change at given ticks.

    schedule: [(tick, row)] with rows from `settings_rows`, sorted; the row with the largest tick <= now is in force.
    books: (cumulative demand before `ann`, after), lists of length H. Disruptions are added by wrapping this in
    `disrupt.DisruptedPolicy`, which presents down machines as busy."""

    def __init__(self, cfg: Dict[str, Any], schedule: List[Tuple[int, Dict[str, Any]]], t_s: int,
                 books: Tuple[Sequence[int], Sequence[int]], ann: int, spread: str = "start"):
        self.spread = spread
        self.cfg = cfg
        self.schedule = sorted(schedule, key=lambda x: x[0])
        self.t_s, self.ann = int(t_s), int(ann)
        self.books = tuple(list(int(x) for x in b) for b in books)
        self.S = int(cfg["shift_ticks"])
        self.setup_tool = {m: any(v > 0 for row in tab.values() for v in row.values())
                           for m, tab in cfg["setup_times"].items()}
        self.run: Dict[str, Tuple[Optional[int], int]] = {}       # machine -> (step of its current run, count)
        self.released = 0
        self.allowed = 0                                           # plan allowance up to this shift's start

    def _row(self, t: int) -> Dict[str, Any]:
        row = self.schedule[0][1]
        for tick, r in self.schedule:
            if tick <= t:
                row = r
            else:
                break
        return row

    def _gate(self, row, state, t: int) -> int:
        la, cap = row["lookahead"], row["wip_cap"]
        dem = capt = BIG
        if la >= 0:
            book = self.books[1] if t >= self.ann else self.books[0]
            ahead = book[min(t + la, len(book) - 1)] - book[t]
            dem = ahead - (state["fg"] + state["wip_started"] - state["backlog"])
        if cap < BIG:
            capt = cap - state["wip_started"]
        if la < 0 and cap >= BIG:
            return BIG
        return max(0, min(dem, capt))

    def decide(self, state: Dict[str, Any]) -> Dict[str, Optional[Tuple[int, int]]]:
        t = int(state["Time"])
        row = self._row(t)
        q = row["release_qty"]
        tau = (t - self.t_s) % self.S
        plan = BIG
        if q >= 0:
            this_shift = q if self.spread == "start" else (q * (tau + 1)) // self.S
            plan = max(0, self.allowed + this_shift - self.released)
        avail = {s: n[0] for s, n in state["buffers"].items()}
        first_step = min(avail)
        avail[first_step] = min(avail[first_step], self._gate(row, state, t), plan)

        actions: Dict[str, Optional[Tuple[int, int]]] = {}
        step1 = 0
        for m in state["order"]:
            tool = state["tools"][m]
            actions[m] = None
            if not tool["free"]:
                continue
            cands = [s for s in tool["steps"] if avail[s] > 0]
            ranked = sorted(cands, reverse=(row["priority"][m] == "lbfs"))
            cur_step, count = self.run.get(m, (None, 0))
            camp = row["campaign"][m]
            if self.setup_tool[m] and camp > 0 and cur_step is not None and avail.get(cur_step, 0) > 0 \
                    and count < camp:
                ranked = [cur_step] + [x for x in ranked if x != cur_step]
            need = row["min_batch"][m] if tool["max_batch"] > 1 else 1
            for s in ranked:
                if avail[s] < need:
                    continue
                k = min(tool["max_batch"], avail[s])
                actions[m] = (s, k)
                avail[s] -= k
                if s == first_step:
                    step1 += k
                self.run[m] = (s, count + 1) if s == cur_step else (s, 1)
                break
        self.released += step1
        if tau == self.S - 1:                                      # shift ends: bank this shift's quota
            self.allowed = self.allowed + q if q >= 0 else self.released
        return actions
