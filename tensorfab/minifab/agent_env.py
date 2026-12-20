"""
agent_env — the environment the agent acts in (publication plan §3.5.13).

Three things are configurable, independently:

  WHAT it chooses   a `choices.ChoiceSpace`: which rule settings, which options, for which machines
                    (presets A0 768 / A1 46,080 / A2 1,382,400 / B / release_only / dispatch_only, or your own knobs)
  WHEN it chooses   `Timing`: every n-th shift start, and/or right after an event (a machine goes down or comes
                    back up, or the order book changes)
  HOW LONG it takes `Timing.latency_ticks`: thinking time charged as fab time; the previous settings keep running
                    until the decision takes effect (5-minute ticks; a row that is still thinking does not decide)

One episode is the scored month of a demand scenario (warm-up fixed, as in every Mini-Fab experiment). Rows are B
fabs in lockstep, each with its own settings. By default every row runs the environment's scenario (its pattern, order
change and disruption script); `reset(..., scenarios=[...])` gives each row its own instead: its own orders, order
book and announcement, disruption script and warm-up (demand per row: one batch can hold many demand scenarios). A
step runs the fab until the next decision of ANY row; `es.due` marks the rows that decide then (others ignore their
action).
Reward = each row's exact profit earned during the step (dollars, float64 from the integer accumulators); a row's
rewards sum to its window profit.

    from tensorfab.minifab.agent_env import AgentEnv, Timing
    from tensorfab.minifab.choices import preset
    env = AgentEnv("PEAK_120", cond="D1", seed=0)                 # demand pattern + disruption scenario
    space = preset(env.spec, "A0", base="lbfs-full")
    es = env.reset(B=4, space=space, timing=Timing(every_shifts=1, on_events=True, latency_ticks=0))
    while not es.done:
        obs = env.observe(es)                                      # [B, 42] floats, names in env.obs_names
        actions = policy(obs)                                      # [B, space.n_heads] option indices
        es, reward = env.step(es, actions)                         # rows not in es.due ignore their action
    env.profit(es)                                                 # [B] window profit
    env.reference_profit(es, row=0)                                # the same row replayed in the reference sim

    scens = [env.scenario("SHAPE_PPLL", "Q1", 0), env.scenario([60, 80, 120, 82], "D2", 3)]   # named or custom
    es = env.reset(B=2, space=space, scenarios=scens)              # one scenario per row

    env.score(es, row, space.all_actions())                        # enumeration: every choice, held to the end,
                                                                   # from row's state, no foresight (nominal future)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from minifab.config import (DEMAND_PATTERNS, E_CAPACITY_PER_SHIFT_PM_OFF, SHIFTS_PER_WEEK,  # noqa: E402
                            constant_rate_schedule, make_demand_config)
from tensorfab.minifab.choices import ChoiceSpace, Settings  # noqa: E402
from tensorfab.minifab.demand import WARM_RULE, Problem, tile_state  # noqa: E402
from tensorfab.minifab.disrupt import DisruptedPolicy, empty_script, kinds_for  # noqa: E402
from tensorfab.minifab.flexrule import (FlexPolicy, FlexRule, FlexState, RowBook, decide, nominal,  # noqa: E402
                                       settings_rows)
from tensorfab.minifab.policies import make_rule  # noqa: E402
from tensorfab.minifab.tensor_sim import FabState, RowDemand  # noqa: E402

WARMUP = 14                                              # shifts of fixed warm-up, as in Steps 0-0e
EXP_REP = {"C": 84, "D": 84, "E": 96}                    # expected repair ticks (Step 0c): what no-foresight assumes


@dataclass(frozen=True)
class Timing:
    """When the agent decides and how long it takes."""

    every_shifts: int = 1          # a decision at the start of every n-th shift of the window
    on_events: bool = True         # and right after an event (machine down / back up / order book change)
    latency_ticks: int = 0         # thinking time: a decision takes effect this many 5-minute ticks later


@dataclass(eq=False)
class Scenario:
    """One row's demand scenario. Made by `AgentEnv.scenario(pattern, cond, seed)` (Steps 0b-0f's generator)."""

    label: str                      # pattern name, or "custom:<orders per week>"
    cond: str                       # none | D1 | D2 | Q1 | Q2
    seed: int
    weekly_known: Tuple[int, ...]   # orders per week as known at the window start
    weekly: Tuple[int, ...]         # orders per week that actually arrive (differs under Q1 / Q2)
    ann: int                        # tick the change is announced (the window start if there is none)
    trig: np.ndarray                # [M, K] disruption script: failure triggers
    rep: np.ndarray                 # [M, K] repair ticks
    rate: float                     # warm-up release rate, lots per shift (the known pattern's mean)
    desc: Dict[str, Any]


@dataclass
class EnvState:
    s: FabState                    # the fabs, B rows
    p: FlexState                   # the rules' state (settings, campaign, release counters, disruptions)
    t: int                         # tick (all rows in lockstep)
    due: np.ndarray                # [B] rows that decide now
    done: bool
    space: ChoiceSpace
    timing: Timing
    record: bool = True
    schedule: List[List[Tuple[int, Dict[str, Any]]]] = field(default_factory=list)   # per row: (tick, settings)
    decisions: np.ndarray = None   # [B] decisions taken
    trig: np.ndarray = None        # [B, M, K] disruption scripts (for the reference replay)
    rep: np.ndarray = None
    open: Optional[FabState] = None   # [B] each row's fab at the window start (profit is earned from here)
    scen: Optional[List[Scenario]] = None   # each row's scenario


RAW_PER_WEEK = int(E_CAPACITY_PER_SHIFT_PM_OFF * SHIFTS_PER_WEEK // 3) * 3   # raw lots a week = capacity (93)


def _base_rate(pattern) -> float:
    """Warm-up release rate (lots per shift): the pattern's mean weekly orders / 14 shifts, capped at the fab's
    capacity (the raw material delivered a week), so a month above 100% does not flood the line before it starts.
    The cap binds only above 100% load; every pattern at or below it keeps its warm-up."""
    w = DEMAND_PATTERNS[pattern] if isinstance(pattern, str) else pattern
    return min(sum(w) / len(w), RAW_PER_WEEK) / SHIFTS_PER_WEEK


def _take(tree, b: int, n: int):
    """Row b of a batched pytree, repeated n times."""
    return jax.tree_util.tree_map(lambda x: jnp.repeat(x[b:b + 1], n, axis=0), tree)


class AgentEnv:
    """The Mini-Fab under a FlexRule. Its own scenario (pattern, optional order change Q1/Q2, machine disruptions
    D1/D2 by seed) is the default for every row; `reset(..., scenarios=...)` gives rows their own."""

    def __init__(self, pattern="PEAK_120", cond: str = "none", seed: int = 0, d2: Tuple[float, float] = (1.0, 8.0),
                 warmup: int = WARMUP, release_spread: str = "start"):
        self.pattern, self.cond, self.seed = pattern, cond, seed
        self.d2, self.warmup = d2, warmup
        self.orig_cfg = make_demand_config(pattern if isinstance(pattern, str) else list(pattern),
                                           warmup_shifts=warmup, warmup_rate=_base_rate(pattern))
        self.pb_known = Problem(self.orig_cfg)
        spec0 = self.pb_known.spec
        self.t_s, self.H = int(self.pb_known.t_s), int(self.pb_known.H)
        self.machines = list(spec0.machines)
        self.week = 14 * spec0.shift_ticks
        self.scen0 = sc = self.scenario(pattern, cond, seed)
        self.desc = sc.desc
        changed = sc.weekly != sc.weekly_known
        self.cfg = self.cfg_for(sc) if changed else self.orig_cfg
        self.pb = Problem(self.cfg) if changed else self.pb_known
        self.fab, self.spec = self.pb.fab, self.pb.spec
        self.S = self.spec.shift_ticks
        # order book: as originally known before the announcement `ann`, the actual one from then on
        self.ann = sc.ann
        old = np.asarray(list(accumulate(self.orig_cfg["demand"]["schedule"])), dtype=np.int32)
        new = np.asarray(self.spec.demand_cum, dtype=np.int32)
        self.books = (old, new)
        self.trig, self.rep = sc.trig, sc.rep
        self.kinds = kinds_for(self.machines)
        self.exp_rep = np.array([EXP_REP.get(m, 0) for m in self.machines], dtype=np.int32)
        self.spread = release_spread
        self.rule = FlexRule(self.spec, self.kinds, self.books, self.ann, self.t_s, release_spread)
        # what a no-foresight method scores with before the announcement: the original demand and book
        self.rule_known = FlexRule(self.pb_known.spec, self.kinds, (old, old), self.H + 1, self.t_s, release_spread)
        self._adv = {}
        self.open1 = self.pb.open_state(1)
        self._open_idx = {sc.rate: 0}          # warm-up rate -> row of _open_stack (the warmed fab at t_s)
        self._open_stack = self.open1
        self._warm_fn = None
        self.obs_names = self._obs_names()

    # -- scenarios (demand per row) -------------------------------------------------------------------------------------
    def scenario(self, pattern, cond: str = "none", seed: int = 0, d2: Optional[Tuple[float, float]] = None
                 ) -> Scenario:
        """A scenario on this environment's timeline: `pattern` is a name in DEMAND_PATTERNS or a list of orders per
        week (as many weeks as the window has); `cond` none | D1 | D2 | Q1 | Q2, drawn by `seed` exactly as in Steps
        0b-0f (named patterns give the same draws as those steps)."""
        from tensorfab.minifab.step0b import scenario as draw
        named = isinstance(pattern, str)
        known = tuple(int(x) for x in (DEMAND_PATTERNS[pattern] if named else pattern))
        if self.t_s + len(known) * self.week != self.H:
            raise ValueError(f"{len(known)} weeks of orders; this window has {(self.H - self.t_s) // self.week}")
        label = pattern if named else "custom:" + ",".join(map(str, known))
        if cond == "none":
            weekly, ann, (trig, rep), desc = None, None, empty_script(len(self.machines)), {"cond": "none"}
        else:
            weekly, ann, trig, rep, desc = draw(label, cond, seed, self.t_s, self.H, self.machines, self.week,
                                                d2=self.d2 if d2 is None else d2, weekly=None if named else known)
        return Scenario(label=label, cond=cond, seed=seed, weekly_known=known,
                        weekly=known if weekly is None else tuple(int(x) for x in weekly),
                        ann=self.t_s if (ann is None or ann <= self.t_s) else int(ann),
                        trig=np.asarray(trig, dtype=np.int32), rep=np.asarray(rep, dtype=np.int32),
                        rate=_base_rate(known), desc=desc)

    def cfg_for(self, sc: Scenario) -> Dict[str, Any]:
        """The reference simulator's config for a scenario: its actual orders, warmed at its known pattern's rate."""
        if sc is getattr(self, "scen0", None) and hasattr(self, "cfg"):
            return self.cfg
        return make_demand_config(list(sc.weekly), warmup_shifts=self.warmup, warmup_rate=sc.rate)

    def books_for(self, sc: Scenario) -> Tuple[np.ndarray, np.ndarray]:
        """(book before the announcement, after) as cumulative orders per tick [H], as the reference twin reads them."""
        if sc is self.scen0:
            return self.books
        at = self.t_s + np.arange(len(sc.weekly)) * self.week

        def dense(w):
            d = np.zeros(self.H, dtype=np.int64)
            d[at] = w
            return np.cumsum(d).astype(np.int32)
        return dense(sc.weekly_known), dense(sc.weekly)

    def row_data(self, scens: Sequence[Scenario]) -> Tuple[RowDemand, RowBook]:
        """Each row's orders for the fab, and its order book for the rule."""
        B, W = len(scens), len(scens[0].weekly)
        at = np.broadcast_to(self.t_s + np.arange(W, dtype=np.int32) * self.week, (B, W))
        qty = np.asarray([sc.weekly for sc in scens], dtype=np.int32)
        old = np.asarray([sc.weekly_known for sc in scens], dtype=np.int32)
        ann = np.asarray([sc.ann for sc in scens], dtype=np.int32)
        return RowDemand(jnp.asarray(at), jnp.asarray(qty)), RowBook(at, old, qty, ann)

    def open_states(self, scens: Sequence[Scenario]) -> FabState:
        """[B] the warmed fab at the window start, each row warmed at its own scenario's rate. Warm-ups not yet cached
        run together as one batch (each row with its own release tape), padded to a power of two rows."""
        rates = [sc.rate for sc in scens]
        new = [r for r in dict.fromkeys(rates) if r not in self._open_idx]
        if new:
            U = len(new)
            pad = new + [new[0]] * ((1 << (U - 1).bit_length()) - U)
            if self._warm_fn is None:
                rule = make_rule(self.spec, WARM_RULE)
                self._warm_fn = (self.fab.compile_policy_rollout(rule), rule)
            fn, rule = self._warm_fn
            tape = np.stack([constant_rate_schedule(r, self.t_s, self.S) for r in pad], axis=1)   # [t_s, U']
            xs = (jnp.arange(self.t_s, dtype=jnp.int32), jnp.asarray(tape, dtype=jnp.int32))
            sU = fn(self.fab.init_state(len(pad)), rule.init(self.fab, len(pad)), xs)
            sU = jax.tree_util.tree_map(lambda x: x[:U], sU)
            base = len(self._open_idx)
            self._open_stack = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), self._open_stack, sU)
            for j, r in enumerate(new):
                self._open_idx[r] = base + j
        idx = jnp.asarray([self._open_idx[r] for r in rates], dtype=jnp.int32)
        return jax.tree_util.tree_map(lambda x: x[idx], self._open_stack)

    # -- the compiled tick loop ----------------------------------------------------------------------------------------
    def _advance(self, known: bool, on_events: bool):
        """jit(s, p, t, t_stop) -> (s, p, t): run until t_stop or, if `on_events`, until any row has an event."""
        key = (known, on_events)
        if key not in self._adv:
            fab = self.pb_known.fab if known else self.fab
            rule = self.rule_known if known else self.rule
            rel = jnp.asarray(fab.releases_for())

            def run(s, p, t, t_stop):
                def cond(c):
                    return (c[2] < t_stop) & ~c[3]

                def body(c):
                    s, p, t, _ = c
                    s = fab.prepare(s, t, rel[t])
                    a, p = rule(fab, s, p)
                    s = fab.start(s, a)
                    s = fab.accrue(s, t)
                    ev = p.event.any() if on_events else jnp.array(False)
                    return fab.shift(s), p, t + 1, ev
                s, p, t, _ = lax.while_loop(cond, body, (s, p, t, jnp.array(False)))
                return s, p, t
            self._adv[key] = jax.jit(run)
        return self._adv[key]

    # -- episode -------------------------------------------------------------------------------------------------------
    def reset(self, B: int, space: ChoiceSpace, timing: Timing = Timing(), trig=None, rep=None,
              record: bool = True, scenarios: Optional[Sequence[Scenario]] = None) -> EnvState:
        """B fabs at the window start, every row due to decide. `scenarios` (B of them, from `scenario()`) gives each
        row its own demand scenario; default: this environment's on every row. trig/rep [B, M, K] override the rows'
        disruption scripts. Until the first decision rows run `space`'s base."""
        scens = [self.scen0] * B if scenarios is None else list(scenarios)
        if len(scens) != B:
            raise ValueError(f"{len(scens)} scenarios for {B} rows")
        trig = np.stack([sc.trig for sc in scens]) if trig is None else \
            np.broadcast_to(trig, (B,) + self.trig.shape).copy()
        rep = np.stack([sc.rep for sc in scens]) if rep is None else np.broadcast_to(rep, (B,) + self.rep.shape).copy()
        dem, book = self.row_data(scens)
        open_ = self.open_states(scens)
        p = self.rule.init(self.fab, B, self.t_s, space.base_settings(B), trig, rep, book=book)
        es = EnvState(s=open_._replace(dem=dem), p=p, t=self.t_s, due=np.ones(B, dtype=bool), done=False,
                      space=space, timing=timing, record=record, schedule=[[] for _ in range(B)],
                      decisions=np.zeros(B, dtype=np.int64), trig=trig, rep=rep, open=open_, scen=scens)
        if record:
            base = space.base_settings(B)
            for b in range(B):
                es.schedule[b].append((self.t_s, settings_rows(base, b, self.machines)))
        return es

    def next_boundary(self, t: int, every: int) -> int:
        L = every * self.S
        return min(self.H, self.t_s + ((t - self.t_s) // L + 1) * L)

    def step(self, es: EnvState, actions) -> Tuple[EnvState, np.ndarray]:
        """Due rows adopt `actions` [B, n_heads]; the fab runs to the next decision. Returns (state, reward [B])."""
        if es.done:
            raise RuntimeError("episode is over")
        tm = es.timing
        rows = np.asarray(es.due, dtype=bool)
        st = es.space.decode(actions)
        p = decide(es.p, rows, st, tm.latency_ticks)
        if es.record:
            for b in np.flatnonzero(rows):
                es.schedule[b].append((es.t + tm.latency_ticks, settings_rows(st, int(b), self.machines)))
        before = self.profit_of(es.s, es.open)
        t_stop = self.next_boundary(es.t, tm.every_shifts)
        s, p, t = self._advance(False, tm.on_events)(es.s, p, jnp.int32(es.t), jnp.int32(t_stop))
        t = int(t)
        thinking = np.asarray(p.t < p.switch_at)
        due = np.full(rows.shape, t == t_stop) | (np.asarray(p.event) if tm.on_events else False)
        due &= ~thinking
        es2 = EnvState(s=s, p=p, t=t, due=due if t < self.H else np.zeros_like(due), done=t >= self.H,
                       space=es.space, timing=tm, record=es.record, schedule=es.schedule,
                       decisions=es.decisions + rows, trig=es.trig, rep=es.rep, open=es.open, scen=es.scen)
        return es2, self.profit_of(s, es.open) - before

    # -- money ---------------------------------------------------------------------------------------------------------
    def profit_of(self, s: FabState, open_: Optional[FabState] = None) -> np.ndarray:
        """[B] window profit so far (exact: float64 from the integer accumulators), earned since `open_` (each row's
        fab at the window start; default this scenario's). Prices are the same in every scenario."""
        B = s.outs.shape[0]
        o = tile_state(self.open1, B) if open_ is None else open_
        return np.asarray(self.pb.score(o, s)["profit"], dtype=np.float64)

    def profit(self, es: EnvState) -> np.ndarray:
        return self.profit_of(es.s, es.open)

    # -- what the agent sees -------------------------------------------------------------------------------------------
    def _obs_names(self) -> List[str]:
        sp = self.spec
        n = [f"waiting_step{k + 1}" for k in range(sp.n_steps)] + ["finished_goods", "backlog", "lots_in_line"]
        for m in self.machines:
            n += [f"{m}_busy", f"{m}_busy_left", f"{m}_down", f"{m}_down_left", f"{m}_failure_pending"]
        for m in range(sp.M):
            if np.asarray(sp.setup[m]).max() > 0:
                n += [f"{self.machines[m]}_last_step", f"{self.machines[m]}_run_count"]
        return n + [f"orders_week{w}" for w in range(1, 5)] + ["month_elapsed", "shift_elapsed"]

    def observe(self, es: EnvState) -> np.ndarray:
        """[B, len(obs_names)] float32, roughly unit scale (lots / 10, ticks / shift, orders / 100)."""
        s, p, sp, t = es.s, es.p, self.spec, es.t
        S = float(self.S)
        b = np.asarray(s.b[:, :, 0], dtype=np.float32)
        reg = np.asarray(s.reg).sum(axis=(2, 3))                                        # [B, M, L]
        L = reg.shape[-1]
        busy_left = ((reg > 0) * np.arange(L)[None, None, :]).max(axis=-1)
        started = np.asarray(s.b[:, 1:, :]).sum(axis=(1, 2)) + np.asarray(s.reg).sum(axis=(1, 2, 3, 4))
        down_left = np.maximum(np.asarray(p.down_until) - t, 0)
        cols = [b / 10, np.asarray(s.fg)[:, None] / 10, np.asarray(s.backlog)[:, None] / 10, started[:, None] / 10]
        per_m = np.stack([(busy_left > 0), busy_left / S, down_left > 0, down_left / S, np.asarray(p.pending)],
                         axis=-1).astype(np.float32)                                     # [B, M, 5]
        cols.append(per_m.reshape(per_m.shape[0], -1))
        for m in range(sp.M):
            if np.asarray(sp.setup[m]).max() > 0:
                cols += [np.asarray(s.last)[:, m:m + 1] / 2.0, np.asarray(p.run_n)[:, m:m + 1] / 10.0]
        W = 14 * self.S
        B = b.shape[0]
        if p.book is None:
            book = self.books[1] if t >= self.ann else self.books[0]
            wk = [(book[min(t + w * W, self.H - 1)] - book[min(t + (w - 1) * W, self.H - 1)]) / 100.0
                  for w in range(1, 5)]
            cols.append(np.tile(np.array(wk, dtype=np.float32), (B, 1)))
        else:           # each row's own book: the orders arriving in each of the next four weeks
            at, old, new, ann = (np.asarray(x) for x in p.book)
            q = np.where((t >= ann)[:, None], new, old)
            cum = lambda u: (q * (at <= min(u, self.H - 1))).sum(axis=-1)
            cols.append(np.stack([(cum(t + w * W) - cum(t + (w - 1) * W)) / 100.0 for w in range(1, 5)], axis=1))
        cols.append(np.tile(np.array([(t - self.t_s) / (self.H - self.t_s), ((t - self.t_s) % self.S) / S],
                                     dtype=np.float32), (B, 1)))
        return np.concatenate([np.asarray(c, dtype=np.float32) for c in cols], axis=1)

    # -- enumeration ---------------------------------------------------------------------------------------------------
    def score(self, es: EnvState, row: int, actions: np.ndarray, foresight: bool = False) -> np.ndarray:
        """[N] window profit if row `row` held each choice in `actions` [N, n_heads] from now to the end.

        No foresight (default): future failures removed, current repairs at their expected length, and the order book
        and demand as known now (the original ones before the announcement). This is rolling re-selection's scoring
        (Step 0c), for any choice space. `foresight=True` scores on the true future instead (a yardstick)."""
        N = int(actions.shape[0])
        s = _take(es.s, row, N)
        p = _take(es.p, row, N)
        open_ = None if es.open is None else _take(es.open, row, N)
        if not foresight:
            p = nominal(p, self.exp_rep)
        p = decide(p, np.ones(N, dtype=bool), es.space.decode(actions), 0)
        if p.book is None:
            known = (not foresight) and es.t < self.ann
            s, p, _ = self._advance(known, False)(s, p, jnp.int32(es.t), jnp.int32(self.H))
            return self.profit_of(s, open_)
        if (not foresight) and es.t < int(np.asarray(es.p.book.ann)[row]):
            # before the announcement: the orders and book as originally known, and no change coming
            s = s._replace(dem=s.dem._replace(qty=p.book.old))
            p = p._replace(book=p.book._replace(new=p.book.old, ann=jnp.full_like(p.book.ann, self.H + 1)))
        s, p, _ = self._advance(False, False)(s, p, jnp.int32(es.t), jnp.int32(self.H))
        return self.profit_of(s, open_)

    def score_rows(self, es: EnvState, rows: Sequence[int], actions: np.ndarray, foresight: bool = False
                   ) -> np.ndarray:
        """[len(rows), N] the same as `score(es, row, actions)` for each row, in ONE batch of len(rows) x N fabs, so
        many fabs' decisions (e.g. many months in lockstep) fill the GPU together. Rows before their own announcement
        are scored with their orders and book as known (per row), exactly as `score` does for one row.
        `actions` [N, n_heads] scores the same N choices for every row; [len(rows), N, n_heads] gives each row its own N
        choices (e.g. changes around each row's rule in force)."""
        rows = np.asarray(rows, dtype=np.int64)
        actions = np.asarray(actions)
        per_row = actions.ndim == 3
        if es.p.book is None:                       # the shared path (no per-row data): one row at a time
            return np.stack([self.score(es, int(r), actions[i] if per_row else actions, foresight)
                             for i, r in enumerate(rows)])
        R, N = len(rows), int(actions.shape[1] if per_row else actions.shape[0])
        idx = jnp.asarray(np.repeat(rows, N))
        take = lambda tree: jax.tree_util.tree_map(lambda x: x[idx], tree)
        s, p = take(es.s), take(es.p)
        open_ = None if es.open is None else take(es.open)
        if not foresight:
            p = nominal(p, self.exp_rep)
        flat = actions.reshape(R * N, -1) if per_row else np.tile(actions, (R, 1))
        p = decide(p, np.ones(R * N, dtype=bool), es.space.decode(flat), 0)
        if not foresight:
            known = jnp.asarray(np.repeat(es.t < np.asarray(es.p.book.ann)[rows], N))           # [R x N]
            s = s._replace(dem=s.dem._replace(qty=jnp.where(known[:, None], p.book.old, s.dem.qty)))
            p = p._replace(book=p.book._replace(new=jnp.where(known[:, None], p.book.old, p.book.new),
                                                ann=jnp.where(known, self.H + 1, p.book.ann)))
        s, p, _ = self._advance(False, False)(s, p, jnp.int32(es.t), jnp.int32(self.H))
        return self.profit_of(s, open_).reshape(R, N)

    # -- reference -----------------------------------------------------------------------------------------------------
    def _scen_of(self, es: EnvState, row: int) -> Scenario:
        return self.scen0 if es.scen is None else es.scen[row]

    def reference_policy(self, es: EnvState, row: int, mutate: bool = False):
        sc = self._scen_of(es, row)
        books = tuple(list(map(int, b)) for b in self.books_for(sc))
        sched = es.schedule[row]
        if mutate:      # a deliberately wrong twin: every machine takes machine A's priority
            sched = [(t, dict(r, priority={m: r["priority"][self.machines[0]] for m in r["priority"]}))
                     for t, r in sched]
        inner = FlexPolicy(self.cfg_for(sc), sched, self.t_s, books, sc.ann, self.spread)
        return DisruptedPolicy(inner, self.machines, es.trig[row], es.rep[row])

    def reference_profit(self, es: EnvState, row: int, mutate: bool = False) -> float:
        """The row's realised settings schedule replayed in the reference simulator: its window profit."""
        from minifab import cpsat
        profit, _, _ = cpsat.replay(self.cfg_for(self._scen_of(es, row)), self.reference_policy(es, row, mutate))
        return float(profit)


# ---------------------------------------------------------------------------------------------------------------------
def rolling(env: AgentEnv, space: ChoiceSpace, start: Sequence[int], eps: float = 0.01,
            timing: Timing = Timing(every_shifts=1, on_events=False)) -> Dict[str, Any]:
    """Rolling re-selection (Step 0c's method) over any choice space: at each decision score every choice with no
    foresight, switch if the best beats the current one by more than `eps` dollars. One row."""
    import time
    allA = space.all_actions()
    index = {tuple(a): i for i, a in enumerate(allA)}
    cur = np.asarray(start, dtype=np.int32)
    es = env.reset(1, space, timing)
    seq, switches, secs = [], 0, []
    while not es.done:
        if es.due[0]:
            t0 = time.perf_counter()
            prof = env.score(es, 0, allA)
            secs.append(time.perf_counter() - t0)
            j = int(np.argmax(prof))
            if prof[j] > prof[index[tuple(cur)]] + eps:
                cur, switches = allA[j].copy(), switches + 1
        seq.append((es.t, tuple(int(x) for x in cur)))
        es, _ = env.step(es, cur[None, :])
    return {"profit": float(env.profit(es)[0]), "seq": seq, "switches": switches,
            "decision_s": float(np.mean(secs)) if secs else 0.0, "env_state": es}
