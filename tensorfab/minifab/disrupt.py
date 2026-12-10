"""
disrupt — machine disruptions and demand changes for the Mini-Fab, identically in the tensor and reference simulators
(publication plan §3.5.5, set 2026-12-06).

Machine side, non-preemptive (spec ambiguity A1, option b): a failure is REQUESTED (by a clock), the machine finishes
its current job, then is down for its repair time; it starts nothing while down. Nothing is scrapped.

  D1  implant breakdowns (C, D), Kempf's EM: time to failure uniform on [24, 76] h of RUNNING time, repair uniform on
      [360, 480] min, independent per machine. The running clock counts ticks in which the machine is busy or starts a
      job; it restarts at 0 when a repair starts.
  D2  litho (E) outages: requests at the times of a Poisson process (rate lam per week) over the scored window,
      durations uniform on [d/2, 3d/2] h.

Both are implemented as a POLICY WRAPPER: before the rule decides, a down machine is presented as busy, so the rule
neither starts it nor hands it lots (its twin still can). The simulators themselves are untouched. A script is a pair
of integer arrays per machine — trig [M, K] (running ticks to failure for kind 1, absolute request tick for kind 2) and
rep [M, K] (repair ticks) — carried in the policy state, so one compiled rollout serves every script.

Demand side: the order book a rule's release gate reads can differ from the demand the fab receives. A change announced
at tick a is modelled by running the ACTUAL (changed) demand in the simulator from the start (orders only matter once
they arrive, after a) and switching the rule's book from the original to the changed one at a (`book=` on the rule).

  Q1  week k's order changes by a fraction f in +-[0.2, 0.4], rounded to whole lots
  Q2  week k's orders move to week k - 1 (arrive and fall due one week earlier); total unchanged
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from tensorfab.minifab.policies import DispatchRule

NONE, RUNNING, CALENDAR = 0, 1, 2
NEVER = 10 ** 8
K_SLOTS = 40                   # failures per machine a script can hold (D1 can fire at most ~28 times in 4 weeks)


def kinds_for(machines: Sequence[str]) -> np.ndarray:
    """C, D: running clock (D1); E: calendar (D2); A, B: never."""
    return np.array([RUNNING if m in ("C", "D") else CALENDAR if m == "E" else NONE for m in machines], dtype=np.int32)


def empty_script(M: int) -> Tuple[np.ndarray, np.ndarray]:
    return np.full((M, K_SLOTS), NEVER, dtype=np.int32), np.zeros((M, K_SLOTS), dtype=np.int32)


def sample_script(machines: Sequence[str], t_s: int, H: int, tick_min: int, rng: np.random.Generator,
                  d1: bool = False, d2: Optional[Tuple[float, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """trig, rep [M, K] in ticks. d2 = (outages per week, mean duration in hours)."""
    M = len(machines)
    trig, rep = empty_script(M)
    per_h = 60 // tick_min
    for i, m in enumerate(machines):
        if d1 and m in ("C", "D"):
            ttf = rng.integers(24 * per_h, 76 * per_h + 1, size=K_SLOTS)            # running ticks, uniform
            rr = rng.integers(360 // tick_min, 480 // tick_min + 1, size=K_SLOTS)    # 72..96 ticks
            trig[i], rep[i] = ttf, rr
        if d2 is not None and m == "E":
            lam, d = d2
            weeks = (H - t_s) / (7 * 24 * per_h)
            n = min(int(rng.poisson(lam * weeks)), K_SLOTS)
            starts = np.sort(rng.integers(t_s, H, size=n))
            dur = rng.integers(int(round(d / 2 * per_h)), int(round(1.5 * d * per_h)) + 1, size=n)
            trig[i, :n], rep[i, :n] = starts, dur
    return trig, rep


# ---------------------------------------------------------------------------------------------------------------------
# tensor side
# ---------------------------------------------------------------------------------------------------------------------
class DisruptedRule:
    """A DispatchRule under a disruption script. Policy state = (base state, (trig, rep, idx, clock, pending, down))."""

    def __init__(self, base: DispatchRule, kinds: np.ndarray):
        self.base = base
        self.kinds = np.asarray(kinds, dtype=np.int32)
        self.gated = base.gated

    def init(self, fab, batch: int, t0: int, trig, rep):
        M = self.kinds.shape[0]
        z = jnp.zeros((batch, M), dtype=fab.dtype)
        trig = jnp.broadcast_to(jnp.asarray(trig, dtype=fab.dtype), (batch, M, K_SLOTS))
        rep = jnp.broadcast_to(jnp.asarray(rep, dtype=fab.dtype), (batch, M, K_SLOTS))
        return self.base.init(fab, batch, t0=t0), (trig, rep, z, z, z.astype(bool), z - 1)

    def __call__(self, fab, s, pst):
        dt = fab.dtype
        (run_k, run_n, t), (trig, rep, idx, clock, pending, down_until) = pst
        kinds = jnp.asarray(self.kinds)[None, :]
        busy = fab.busy(s)
        tb = t[:, None]
        ii = jnp.minimum(idx, K_SLOTS - 1)[..., None]
        trig_now = jnp.take_along_axis(trig, ii, axis=2)[..., 0]
        rep_now = jnp.take_along_axis(rep, ii, axis=2)[..., 0]
        has = idx < K_SLOTS
        req = has & (((kinds == RUNNING) & (clock >= trig_now)) | ((kinds == CALENDAR) & (tb >= trig_now)))
        pending = pending | req
        down = tb < down_until
        start_rep = pending & ~busy & ~down
        down_until = jnp.where(start_rep, tb + rep_now, down_until)
        pending = pending & ~start_rep
        idx = idx + start_rep.astype(dt)
        clock = jnp.where(start_rep, 0, clock)
        down = tb < down_until
        b = self.base
        avail = s.b[:, :, 0]
        if b.gated:
            avail = avail.at[:, 0].set(jnp.minimum(avail[:, 0], b.allowance(fab, s, t)))
        acts, run_k, run_n, _ = b.core(avail, busy | down, run_k, run_n, dt)
        running = busy | (acts > 0)
        clock = clock + ((kinds == RUNNING) & running).astype(dt)
        return acts, ((run_k, run_n, t + 1), (trig, rep, idx, clock, pending, down_until))


def with_book(rule: DispatchRule, dcum: np.ndarray) -> DispatchRule:
    """The rule reading `dcum` (cumulative demand per tick) as its order book instead of the simulated demand."""
    rule._dcum = np.asarray(dcum, dtype=np.int32)
    return rule


# ---------------------------------------------------------------------------------------------------------------------
# reference side
# ---------------------------------------------------------------------------------------------------------------------
class DisruptedPolicy:
    """Reference twin of DisruptedRule: wraps any reference policy (`decide(state)`), same clock, same order."""

    def __init__(self, inner, machines: Sequence[str], trig: np.ndarray, rep: np.ndarray):
        self.inner = inner
        self.machines = list(machines)
        self.kinds = kinds_for(self.machines)
        self.trig = np.asarray(trig, dtype=np.int64)
        self.rep = np.asarray(rep, dtype=np.int64)
        M = len(self.machines)
        self.idx = [0] * M
        self.clock = [0] * M
        self.pending = [False] * M
        self.down_until = [-1] * M
        self.log: List[Tuple[int, str, int, int]] = []           # (tick, machine, repair ticks, failure index)

    def decide(self, state: Dict[str, Any]):
        t = int(state["Time"])
        tools = state["tools"]
        busy = [not tools[m]["free"] for m in self.machines]
        down = [False] * len(self.machines)
        for i, m in enumerate(self.machines):
            k = self.kinds[i]
            j = min(self.idx[i], self.trig.shape[1] - 1)
            if self.idx[i] < self.trig.shape[1] and ((k == RUNNING and self.clock[i] >= self.trig[i, j])
                                                    or (k == CALENDAR and t >= self.trig[i, j])):
                self.pending[i] = True
            if self.pending[i] and not busy[i] and not t < self.down_until[i]:
                self.down_until[i] = t + int(self.rep[i, j])
                self.pending[i] = False
                self.log.append((t, m, int(self.rep[i, j]), self.idx[i]))
                self.idx[i] += 1
                self.clock[i] = 0
            down[i] = t < self.down_until[i]
        st = dict(state)
        st["tools"] = {m: (dict(v, free=False) if down[self.machines.index(m)] else v) for m, v in tools.items()}
        acts = self.inner.decide(st)
        for i, m in enumerate(self.machines):
            if self.kinds[i] == RUNNING and (busy[i] or (acts.get(m) is not None)):
                self.clock[i] += 1
        return acts


# ---------------------------------------------------------------------------------------------------------------------
# demand changes
# ---------------------------------------------------------------------------------------------------------------------
def changed_weekly(weekly: Sequence[int], kind: str, k: int, f: float = 0.0) -> List[int]:
    """Q1: week k (1-based) scaled by (1 + f), rounded; Q2: week k's orders moved into week k - 1."""
    w = [int(x) for x in weekly]
    if kind == "Q1":
        w[k - 1] = max(0, int(round(w[k - 1] * (1.0 + f))))
    elif kind == "Q2":
        w[k - 2] += w[k - 1]
        w[k - 1] = 0
    else:
        raise ValueError(kind)
    return w


def announce_tick(t_s: int, week_ticks: int, kind: str, k: int, notice_ticks: int) -> int:
    """When the change is announced: `notice` before the affected orders arrive (Q2: their NEW arrival week)."""
    arrive = t_s + (k - 1 if kind == "Q1" else k - 2) * week_ticks
    return arrive - notice_ticks
