"""
cpsat — the demand problem's scored window as a time-indexed CP-SAT model,
exact against the reference simulator's tick contract (Tier 1, PM off).

    from minifab.cpsat import open_window, WindowModel
    w, fab = open_window(cfg)                   # the warmed fab at t_s (reference sim, Commander)
    res = WindowModel(w).solve(600, hint=starts_of(...))
    res.profit, res.bound, res.starts           # $ over the window; starts per tick

Aggregate formulation. Tier 1 has one product and lots carry no identity that
prices see, so the model counts lots and jobs per tick, not lots:
  - A/B (no setups, identical) are one station of capacity 2. Per tick and step
    s in {1, 5}: J jobs and L lots started, J <= L <= 3J. Any such (J, L) splits
    into J batches of 1-3 lots, and occupancy does not depend on the batch size.
  - C/D likewise, capacity 2, one lot per job (steps 2, 4).
  - E: per tick, step s in {3, 6}, with or without a 2-tick setup: z[s][u] in {0,1}.
    sigma = "E is configured for step 3". A start without a setup needs the
    matching configuration, a start with one needs the other; a setup flips it.
    E's configuration is the step of its last run (the last COMPLETED run in the
    sim, which is the last started one, as E runs one job at a time).
  - Tick contract (minifab/sim.py run_step): raw and demand arrive, finished goods
    meet demand, completions (lots enter the next buffer; a machine is free at
    its finish tick), starts, then end-of-tick accrual on WAITING lots, finished
    goods and late demand.
  - Buffers: b[s][i] = b[s][i-1] + completions of step s-1 at i - starts of s at i >= 0.
  - Shipping: shipped(i) = min(D(i), FG0 + C(i)), C = window outs. The objective
    rises with every shipped(i) (revenue at the end, FG holding and backorder on
    the way), so S <= D and S <= FG0 + C suffice: the optimum takes the min.
    late(i) = max(0, D(i - interval) - shipped(i)) (FIFO), likewise via >=.
  - Prices are scaled by SCALE = 30,000, which makes each one an integer
    (FG $0.04/3 per tick -> 400); the scale is checked, never assumed.

Twins are assigned to machines afterwards (`to_tape`): a capacity-2 station with
interval jobs can always be split over two machines.

Verification is `python -m minifab.verify_cpsat`: fixed to the jobs a reference
run executed, the model must reproduce that run's window profit exactly; a
solved schedule, replayed through the reference sim, must refuse no request and
score the model's objective.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from ortools.sat.python import cp_model

from minifab.policies import Switch, make_policy
from minifab.sim import MiniFab, action_space

SCALE = 30_000
WARM_RULE = "lbfs-full"
# per-tick decision arrays of a schedule ("starts")
START_KEYS = ("J1", "L1", "J5", "L5", "J2", "J4", "z30", "z31", "z60", "z61")
AB, CD = ("A", "B"), ("C", "D")


# ----------------------------------------------------------------------
# the window: everything the model needs, read from the reference sim
# ----------------------------------------------------------------------
@dataclass
class Window:
    t0: int                                  # first tick decided
    H: int                                   # ticks t0 .. H-1
    raw: np.ndarray                          # [n] lots joining b1 at each tick
    demand: np.ndarray                       # [n] demand lots arriving at each tick
    interval: int                            # demand is late this many ticks after arrival
    buffers: Dict[int, int]                  # lots waiting per step at the start of t0
    inflight: List[Tuple[str, int, int, int, int]]   # (machine, step, lots, setup, finish)
    e_config: int                            # E's step for setup purposes
    fg: int                                  # finished goods at the start of t0
    occupancy: Dict[int, int]
    e_setup: int
    prices: Dict[str, Any]                   # integer, x SCALE
    cfg: Dict[str, Any] = field(repr=False, default=None)
    backlog: List[int] = field(default_factory=list)   # arrival ticks of demand unshipped at t0 (FIFO)

    @property
    def n(self) -> int:
        return self.H - self.t0


def _scaled(x: float, what: str) -> int:
    v = x * SCALE
    r = int(round(v))
    if abs(v - r) > 1e-6 * max(1.0, abs(v)):
        raise ValueError(f"{what} = {x} is not a multiple of 1/{SCALE}")
    return r


def scaled_prices(econ: Dict[str, Any]) -> Dict[str, Any]:
    if econ.get("wip_holding_per_lot_tick", 0.0) != 0.0:
        raise ValueError("the model prices waiting lots per step only (wip_holding_per_lot_tick must be 0)")
    return {"revenue": _scaled(econ["revenue_per_lot"], "revenue"),
            "prod": {s: _scaled(v, f"production S{s}") for s, v in econ["production_cost_per_step"].items()},
            "wip": {s: _scaled(v, f"WIP S{s}") for s, v in econ["wip_cost_per_step"].items()},
            "fg": _scaled(econ["fg_holding_per_lot_tick"], "FG holding"),
            "backorder": _scaled(econ["backorder_per_lot_tick"], "backorder")}


def warm_fab(cfg: Dict[str, Any], after=None, warm_rule: str = WARM_RULE) -> MiniFab:
    """The reference fab with the warm-up rule before demand_start and `after` from then on."""
    t_s = int(cfg["demand"]["start"])
    before = make_policy(cfg, warm_rule)
    return MiniFab(cfg, policy=before if after is None else Switch(before, after, t_s))


def window_from_fab(cfg: Dict[str, Any], fab: MiniFab, H: Optional[int] = None) -> Window:
    """The model's window from the reference fab's state at the start of tick fab._t,
    ending at H (default: the run's horizon). Works mid-run: outstanding demand and
    its arrival ticks are carried in `backlog`."""
    t0 = int(fab._t)
    if cfg.get("pm") is not None:
        raise NotImplementedError("PM on is not modelled")
    if fab.fg and fab.demand_q:
        raise AssertionError("finished goods and unmet demand at once: the sim's FG match failed")
    dem = cfg["demand"]
    if t0 < int(dem["start"]):
        raise NotImplementedError("a window must open at or after demand_start (lots out before it leave the model)")
    inflight = []
    for m, tool in fab.tools.items():
        if tool.busy:
            j = tool.job
            if j.kind != "RUN":
                raise NotImplementedError("PM job in flight")
            inflight.append((m, int(j.step), len(j.lots), int(j.setup), int(j.finish)))
    e = fab.tools["E"]
    e_config = e.job.step if e.busy else e.last_step
    if e_config is None:
        raise NotImplementedError("E has never run (cold start): give the window a warm-up")
    setups = cfg["setup_times"]["E"]
    if setups[3][3] or setups[6][6] or setups[3][6] != setups[6][3]:
        raise NotImplementedError("E setups other than a symmetric step change")
    Hr = int(cfg["horizon"])
    H = Hr if H is None else min(int(H), Hr)
    if H <= t0:
        raise ValueError(f"empty window [{t0}, {H})")
    return Window(
        t0=t0, H=H,
        raw=np.asarray(cfg["release_schedule"][t0:H], dtype=np.int64),
        demand=np.asarray(dem["schedule"][t0:H], dtype=np.int64),
        interval=int(dem["interval"]),
        buffers={s: sum(len(q) for q in fab.buffers[s]) for s in fab.steps},
        inflight=inflight, e_config=int(e_config), fg=len(fab.fg),
        occupancy={s: int(cfg["steps"][s]["occupancy"]) for s in cfg["steps"]},
        e_setup=int(setups[3][6]), prices=scaled_prices(cfg["econ"]), cfg=cfg,
        backlog=[int(a) for a in fab.demand_q])


def open_window(cfg: Dict[str, Any], warm_rule: str = WARM_RULE) -> Tuple[Window, MiniFab]:
    """Run the fixed warm-up in the reference sim; the window opens at demand_start."""
    fab = warm_fab(cfg, warm_rule=warm_rule)
    fab.run(horizon=int(cfg["demand"]["start"]))
    return window_from_fab(cfg, fab), fab


# ----------------------------------------------------------------------
# schedules <-> reference jobs <-> option tapes
# ----------------------------------------------------------------------
def empty_starts(n: int) -> Dict[str, np.ndarray]:
    return {k: np.zeros(n, dtype=np.int64) for k in START_KEYS}


def starts_from_jobs(fab: MiniFab, w: Window) -> Dict[str, np.ndarray]:
    """The runs a reference fab STARTED in the window, as the model's per-tick decisions."""
    st = empty_starts(w.n)
    for m, tool in fab.tools.items():
        for j in tool.event_log:
            if j.kind != "RUN" or not (w.t0 <= j.start < w.H):
                continue
            i, s, k = j.start - w.t0, int(j.step), len(j.lots)
            if m in AB:
                st[f"J{s}"][i] += 1
                st[f"L{s}"][i] += k
            elif m in CD:
                st[f"J{s}"][i] += 1
            else:
                st[f"z{s}{1 if j.setup else 0}"][i] += 1
    return st


def option_index(cfg: Dict[str, Any]) -> Dict[str, Dict[Any, int]]:
    """machine -> {(step, lots) or None: option index}, the sim's action_space order."""
    return {m: {a: o for o, a in enumerate(opts)} for m, opts in action_space(cfg).items()}


def to_tape(w: Window, st: Dict[str, np.ndarray]) -> np.ndarray:
    """Per-tick decisions -> option tape [n, 5] (machine order A..E). Twins: the
    first free machine of the pair (A before B, C before D) takes the job."""
    cfg = w.cfg
    order = list(cfg["machine_order"])
    idx = option_index(cfg)
    free = {m: w.t0 for m in order}
    for m, s, k, setup, fin in w.inflight:
        free[m] = fin
    tape = np.zeros((w.n, len(order)), dtype=np.int32)
    occ, se = w.occupancy, w.e_setup

    def put(pair, t, action, dur):
        for m in pair:
            if free[m] <= t:
                tape[t - w.t0, order.index(m)] = idx[m][action]
                free[m] = t + dur
                return
        raise ValueError(f"no free machine in {pair} at tick {t}")

    for i in range(w.n):
        t = w.t0 + i
        for s in (1, 5):
            J, L = int(st[f"J{s}"][i]), int(st[f"L{s}"][i])
            if not (J <= L <= 3 * J):
                raise ValueError(f"tick {t}: {L} lots in {J} jobs at step {s}")
            for j in range(J):
                k = L // J + (1 if j < L % J else 0)
                put(AB, t, (s, k), occ[s])
        for s in (2, 4):
            for _ in range(int(st[f"J{s}"][i])):
                put(CD, t, (s, 1), occ[s])
        for s in (3, 6):
            for u in (0, 1):
                if st[f"z{s}{u}"][i]:
                    put(("E",), t, (s, 1), occ[s] + u * se)
    return tape


class TapePolicy:
    """Reference policy that plays an option tape from tick t0 on (machine order A..E)."""

    def __init__(self, cfg: Dict[str, Any], tape: np.ndarray, t0: int):
        self.opts = action_space(cfg)
        self.order = list(cfg["machine_order"])
        self.tape, self.t0 = np.asarray(tape), int(t0)

    def decide(self, state):
        row = self.tape[state["Time"] - self.t0]
        return {m: self.opts[m][int(row[j])] for j, m in enumerate(self.order)}


def replay(cfg: Dict[str, Any], policy) -> Tuple[float, Dict[str, float], MiniFab]:
    """Warm-up, then `policy` over the window, in the reference sim: window profit,
    window cost terms, and the fab."""
    t_s = int(cfg["demand"]["start"])
    fab = warm_fab(cfg, after=policy)
    fab.run(horizon=t_s)
    c0, p0 = dict(fab.costs), fab.profit_total()
    fab.run()
    return fab.profit_total() - p0, {k: fab.costs[k] - c0[k] for k in c0}, fab


# ----------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------
@dataclass
class Result:
    status: str
    profit: Optional[float]                  # $ over the window (incumbent)
    bound: Optional[float]                   # $ upper bound (dual)
    wall: float
    starts: Optional[Dict[str, np.ndarray]]
    terms: Optional[Dict[str, float]]
    curve: List[Tuple[float, float, float]]  # (wall s, incumbent $, bound $) at each new incumbent
    values: Optional[Dict[str, np.ndarray]] = None   # every variable, for a full hint


class _Curve(cp_model.CpSolverSolutionCallback):
    def __init__(self):
        super().__init__()
        self.t0 = time.perf_counter()
        self.points: List[Tuple[float, float, float]] = []

    def on_solution_callback(self):
        self.points.append((time.perf_counter() - self.t0, self.ObjectiveValue() / SCALE,
                            self.BestObjectiveBound() / SCALE))


class WindowModel:
    """The window as a CP-SAT model. `fixed` pins every per-tick decision (to
    evaluate a given schedule with the model's own dynamics and prices)."""

    def __init__(self, w: Window, fixed: Optional[Dict[str, np.ndarray]] = None):
        self.w = w
        n, occ, se, P = w.n, w.occupancy, w.e_setup, w.prices
        m = self.m = cp_model.CpModel()
        lots_total = sum(w.buffers.values()) + sum(k for _, _, k, _, _ in w.inflight) + int(w.raw.sum())
        # D[i]: demand lots that have arrived by tick t0+i (outstanding at t0, then new);
        # Dlag[i]: of those, the ones that arrived at or before t0+i-interval (late if unshipped,
        # as shipping is FIFO). The sim's late count is #{a in queue: t >= a + interval}.
        D = len(w.backlog) + np.cumsum(w.demand)
        arrivals = np.sort(np.concatenate([np.asarray(w.backlog, dtype=np.int64),
                                           np.repeat(w.t0 + np.arange(n), w.demand)]))
        Dlag = np.searchsorted(arrivals, w.t0 + np.arange(n) - w.interval, side="right").astype(np.int64)
        self.D, self.Dlag = D, Dlag

        # completions from runs in flight at t0: lots finishing step s at tick i; machines freed
        comp = {s: np.zeros(n, dtype=np.int64) for s in range(1, 7)}
        freed = {"AB": np.zeros(n, dtype=np.int64), "CD": np.zeros(n, dtype=np.int64),
                 "E": np.zeros(n, dtype=np.int64)}
        busy0 = {"AB": 0, "CD": 0, "E": 0}
        for mach, s, k, setup, fin in w.inflight:
            st = "AB" if mach in AB else ("CD" if mach in CD else "E")
            busy0[st] += 1
            i = fin - w.t0
            if i < 0:
                raise ValueError("job in flight finished before t0")
            if i < n:
                comp[s][i] += k
                freed[st][i] += 1

        NI = lambda lo, hi, name: [m.NewIntVar(lo, hi, f"{name}[{i}]") for i in range(n)]
        NB = lambda name: [m.NewBoolVar(f"{name}[{i}]") for i in range(n)]
        v = self.v = {}
        v["J1"], v["L1"] = NI(0, 2, "J1"), NI(0, 6, "L1")
        v["J5"], v["L5"] = NI(0, 2, "J5"), NI(0, 6, "L5")
        v["J2"], v["J4"] = NI(0, 2, "J2"), NI(0, 2, "J4")
        for k in ("z30", "z31", "z60", "z61"):
            v[k] = NB(k)
        v["sigma"] = NB("sigma")
        for s in range(1, 7):
            v[f"b{s}"] = NI(0, lots_total, f"b{s}")
        v["occAB"], v["occCD"], v["occE"] = NI(0, 2, "occAB"), NI(0, 2, "occCD"), NI(0, 1, "occE")
        v["C"] = NI(0, lots_total, "C")
        v["S"] = NI(0, int(D[-1]) if n else 0, "S")
        v["late"] = NI(0, int(D[-1]) if n else 0, "late")

        def at(name, i):                         # variable at tick i, 0 before the window
            return v[name][i] if i >= 0 else 0

        z3 = lambda i: at("z30", i) + at("z31", i)
        z6 = lambda i: at("z60", i) + at("z61", i)
        sig0 = 1 if w.e_config == 3 else 0
        for i in range(n):
            J1, L1, J5, L5 = v["J1"][i], v["L1"][i], v["J5"][i], v["L5"][i]
            m.Add(J1 <= L1)
            m.Add(L1 <= 3 * J1)
            m.Add(J5 <= L5)
            m.Add(L5 <= 3 * J5)
            # stations: busy after this tick's completions and starts
            prevAB = v["occAB"][i - 1] if i else busy0["AB"]
            m.Add(v["occAB"][i] == prevAB - int(freed["AB"][i]) + J1 + J5
                  - at("J1", i - occ[1]) - at("J5", i - occ[5]))
            prevCD = v["occCD"][i - 1] if i else busy0["CD"]
            m.Add(v["occCD"][i] == prevCD - int(freed["CD"][i]) + v["J2"][i] + v["J4"][i]
                  - at("J2", i - occ[2]) - at("J4", i - occ[4]))
            prevE = v["occE"][i - 1] if i else busy0["E"]
            m.Add(v["occE"][i] == prevE - int(freed["E"][i]) + z3(i) + z6(i)
                  - at("z30", i - occ[3]) - at("z31", i - occ[3] - se)
                  - at("z60", i - occ[6]) - at("z61", i - occ[6] - se))
            # E's configuration
            sg = v["sigma"][i]
            m.Add(sg == (v["sigma"][i - 1] + at("z31", i - 1) - at("z61", i - 1)) if i else sg == sig0)
            m.Add(v["z30"][i] <= sg)
            m.Add(v["z61"][i] <= sg)
            m.Add(v["z31"][i] + sg <= 1)
            m.Add(v["z60"][i] + sg <= 1)
            # buffers
            into = {1: int(w.raw[i]),
                    2: at("L1", i - occ[1]),
                    3: at("J2", i - occ[2]),
                    4: at("z30", i - occ[3]) + at("z31", i - occ[3] - se),
                    5: at("J4", i - occ[4]),
                    6: at("L5", i - occ[5])}
            out = {1: L1, 2: v["J2"][i], 3: z3(i), 4: v["J4"][i], 5: L5, 6: z6(i)}
            for s in range(1, 7):
                prev = v[f"b{s}"][i - 1] if i else w.buffers[s]
                m.Add(v[f"b{s}"][i] == prev + into[s] + int(comp[s - 1][i] if s > 1 else 0) - out[s])
            # outs, shipping, lateness
            prevC = v["C"][i - 1] if i else 0
            m.Add(v["C"][i] == prevC + at("z60", i - occ[6]) + at("z61", i - occ[6] - se) + int(comp[6][i]))
            m.Add(v["S"][i] <= int(D[i]))
            m.Add(v["S"][i] <= w.fg + v["C"][i])
            m.Add(v["late"][i] >= int(Dlag[i]) - v["S"][i])

        if fixed is not None:
            for k in START_KEYS:
                for i in range(n):
                    m.Add(v[k][i] == int(fixed[k][i]))

        pc, wc = P["prod"], P["wip"]

        def lin(pairs, const=0):
            return cp_model.LinearExpr.WeightedSum([x for x, _ in pairs], [c for _, c in pairs]) + const

        prod_of = {"L1": pc[1], "J2": pc[2], "z30": pc[3], "z31": pc[3], "J4": pc[4], "L5": pc[5],
                   "z60": pc[6], "z61": pc[6]}
        self.terms_expr = {
            "revenue": lin([(v["S"][n - 1], P["revenue"])]),
            "production": lin([(v[k][i], c) for k, c in prod_of.items() for i in range(n)]),
            "wip": lin([(v[f"b{s}"][i], wc[s]) for s in range(1, 7) if wc[s] for i in range(n)]),
            "fg": lin([(v["C"][i], P["fg"]) for i in range(n)] + [(v["S"][i], -P["fg"]) for i in range(n)],
                      P["fg"] * w.fg * n),
            "backorder": lin([(v["late"][i], P["backorder"]) for i in range(n) if Dlag[i] > 0]),
        }
        for i in range(n):
            if Dlag[i] == 0:
                m.Add(v["late"][i] == 0)
        t = self.terms_expr
        m.Maximize(t["revenue"] - t["production"] - t["wip"] - t["fg"] - t["backorder"])

    def stats(self) -> Dict[str, int]:
        p = self.m.Proto()
        return {"variables": len(p.variables), "constraints": len(p.constraints)}

    def add_hint(self, values: Dict[str, np.ndarray]) -> None:
        for k, arr in self.v.items():
            if k in values:
                for var, x in zip(arr, values[k]):
                    self.m.AddHint(var, int(x))

    def solve(self, time_limit: float, workers: int = 8, hint: Optional[Dict[str, np.ndarray]] = None,
              seed: int = 0, log: Optional[List[str]] = None, params: str = "") -> Result:
        """`log`: a list that receives CP-SAT's search log, line by line. `params`: extra
        SatParameters in text format (e.g. 'linearization_level: 2'), applied last."""
        if hint is not None:
            self.add_hint(hint)
        sv = cp_model.CpSolver()
        sv.parameters.max_time_in_seconds = float(time_limit)
        sv.parameters.num_search_workers = int(workers)
        sv.parameters.random_seed = int(seed)
        if log is not None:
            sv.parameters.log_search_progress = True
            sv.parameters.log_to_stdout = False
            sv.log_callback = log.append
        if params:
            sv.parameters.merge_text_format(params)
        cb = _Curve()
        t0 = time.perf_counter()
        status = sv.Solve(self.m, cb)
        wall = time.perf_counter() - t0
        name = sv.StatusName(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return Result(name, None, None, wall, None, None, cb.points)
        values = {k: np.array([sv.Value(x) for x in arr], dtype=np.int64) for k, arr in self.v.items()}
        terms = {k: sv.Value(e) / SCALE for k, e in self.terms_expr.items()}
        return Result(name, sv.ObjectiveValue() / SCALE, sv.BestObjectiveBound() / SCALE, wall,
                      {k: values[k] for k in START_KEYS}, terms, cb.points, values)


def lp_bound(model: WindowModel, solver: str = "HIGHS_LP", time_limit: float = 1800.0,
             params: str = "", verbose: bool = False, return_values: bool = False) -> Dict[str, Any]:
    """Upper bound from the LP relaxation of the same model (integrality dropped).

    Valid because every schedule the sim can run is a feasible integer point of
    the model with the same profit (gate Q1), hence a feasible LP point. Floating
    point: valid up to the LP solver's tolerances, which is why the result
    reports the solver's own status and objective unrounded."""
    from ortools.linear_solver import pywraplp
    p = model.m.Proto()
    big = 2 ** 62
    lp = pywraplp.Solver.CreateSolver(solver)
    if lp is None:
        raise RuntimeError(f"LP solver {solver} not available")
    inf = lp.infinity()
    xs = []
    for i, var in enumerate(p.variables):
        d = list(var.domain)
        lo, hi = d[0], d[-1]
        xs.append(lp.NumVar(-inf if lo <= -big else lo, inf if hi >= big else hi, f"x{i}"))
    for c in p.constraints:
        if not c.has_linear() or len(c.enforcement_literal):
            raise NotImplementedError("only plain linear constraints are relaxed")
        d = list(c.linear.domain)
        if len(d) != 2:
            raise NotImplementedError("linear constraint with a holed domain")
        lo, hi = d
        ct = lp.Constraint(-inf if lo <= -big else lo, inf if hi >= big else hi)
        for v, a in zip(c.linear.vars, c.linear.coeffs):
            if v < 0:
                raise NotImplementedError("negated literal in a linear constraint")
            ct.SetCoefficient(xs[v], a)
    obj = p.objective
    if not len(obj.vars):
        raise NotImplementedError("no integer objective in the proto")
    o = lp.Objective()
    for v, a in zip(obj.vars, obj.coeffs):
        o.SetCoefficient(xs[v], a)
    o.SetOffset(obj.offset)
    # CP-SAT stores min(coeffs . x + offset); the user's objective is factor * that
    # (factor -1 for a maximisation). So: minimise, then multiply by the factor.
    o.SetMinimization()
    factor = obj.scaling_factor if obj.scaling_factor != 0 else 1.0
    lp.SetTimeLimit(int(time_limit * 1000))
    if params:                               # e.g. "solver=ipm" for HiGHS' interior point
        lp.SetSolverSpecificParametersAsString(params)
    if verbose:
        lp.EnableOutput()
    t0 = time.perf_counter()
    status = lp.Solve()
    wall = time.perf_counter() - t0
    names = {pywraplp.Solver.OPTIMAL: "OPTIMAL", pywraplp.Solver.FEASIBLE: "FEASIBLE",
             pywraplp.Solver.INFEASIBLE: "INFEASIBLE", pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
             pywraplp.Solver.ABNORMAL: "ABNORMAL", pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"}
    val = o.Value()
    out = {"status": names.get(status, str(status)), "bound": factor * val / SCALE, "wall": wall,
           "solver": solver, "params": params, "variables": len(xs), "constraints": len(p.constraints)}
    if return_values:                        # the LP point, indexed by CP-SAT variable index (var.Index())
        out["x"] = np.array([x.solution_value() for x in xs])
    return out


def evaluate(w: Window, st: Dict[str, np.ndarray]) -> Result:
    """The model's own profit for a fixed schedule (and every derived variable)."""
    return WindowModel(w, fixed=st).solve(60, workers=1)


# ----------------------------------------------------------------------
# rolling horizon: commit `commit` ticks, plan `commit + lookahead`, roll
# ----------------------------------------------------------------------
def play(cfg: Dict[str, Any], w_full: Window, starts: Dict[str, np.ndarray], until: int,
         rule=None, rule_from: Optional[int] = None) -> MiniFab:
    """Reference fab: the fixed warm-up, then the full-window schedule `starts` (as an
    option tape), optionally handing over to `rule` at tick `rule_from`; run to `until`."""
    pol = TapePolicy(cfg, to_tape(w_full, starts), w_full.t0)
    if rule is not None:
        pol = Switch(pol, rule, int(rule_from))
    fab = warm_fab(cfg, after=pol)
    fab.run(horizon=int(until))
    return fab


def rolling(cfg: Dict[str, Any], commit: int, lookahead: int, budget: float, hint_rule: str,
            workers: int = 8, params: str = "", seed: int = 0, log=print) -> Dict[str, Any]:
    """Rolling-horizon CP-SAT over the scored window.

    Window k opens at t (the reference sim's exact state after the decisions committed
    so far), plans [t, t + commit + lookahead) and commits its first `commit` ticks.
    No terminal value: the look-ahead is what keeps a window from emptying the fab at
    its end. The total `budget` is split equally over the windows.

    Hint for each window: the better (scored exactly by the pinned model) of
      rule       `hint_rule` from the current state, and
      plan+rule  the previous window's uncommitted plan, then `hint_rule`.
    Both are executed reference runs, so both are feasible."""
    w_full, _ = open_window(cfg)
    t_s, H = w_full.t0, w_full.H
    n_win = -(-(H - t_s) // commit)
    per = float(budget) / n_win
    starts = empty_starts(w_full.n)
    plan, plan_end = None, t_s
    windows = []
    t, t_wall = t_s, time.perf_counter()
    while t < H:
        end, c_end = min(H, t + commit + lookahead), min(H, t + commit)
        w = window_from_fab(cfg, play(cfg, w_full, starts, t), H=end)
        cands = {"rule": starts_from_jobs(play(cfg, w_full, starts, end, make_policy(cfg, hint_rule), t), w)}
        if plan is not None and plan_end > t:
            comb = {k: starts[k].copy() for k in START_KEYS}
            for k in START_KEYS:
                comb[k][t - t_s:plan_end - t_s] = plan[k][t - t_s:plan_end - t_s]
            cands["plan+rule"] = starts_from_jobs(
                play(cfg, w_full, comb, end, make_policy(cfg, hint_rule), plan_end), w)
        evals = {k: evaluate(w, v) for k, v in cands.items()}
        hint = max(evals, key=lambda k: evals[k].profit)
        model = WindowModel(w)
        res = model.solve(per, workers=workers, hint=evals[hint].values, seed=seed, params=params)
        sub = res.starts if res.starts is not None else cands[hint]
        for k in START_KEYS:
            starts[k][t - t_s:c_end - t_s] = sub[k][:c_end - t]
        plan = empty_starts(w_full.n)
        for k in START_KEYS:
            plan[k][t - t_s:end - t_s] = sub[k]
        plan_end = end
        rec = {"t0": t, "end": end, "commit_end": c_end, "variables": model.stats()["variables"],
               "hints": {k: e.profit for k, e in evals.items()}, "hint": hint, "status": res.status,
               "objective": res.profit, "bound": res.bound, "solve_wall": res.wall}
        windows.append(rec)
        log(f"    window {len(windows)}: ticks {t}-{end - 1} (commit to {c_end - 1}), {rec['variables']:,} vars; "
            f"hints " + ", ".join(f"{k} ${v:,.2f}" for k, v in rec["hints"].items())
            + f"; CP-SAT {res.status} ${(res.profit or float('nan')):,.2f} (bound ${(res.bound or float('nan')):,.2f}) "
            f"in {res.wall:.0f}s")
        t = c_end
    wall = time.perf_counter() - t_wall
    p, c, fab = replay(cfg, TapePolicy(cfg, to_tape(w_full, starts), t_s))
    return {"starts": starts, "profit": p, "terms": c, "refused": fab.invalid_total, "windows": windows,
            "wall": wall, "per_window_budget": per, "w_full": w_full}
