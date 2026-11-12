"""
Mini-Fab configuration — the single source of truth for the reference simulator,
and later for the tensor port and the CP-SAT model.

Values are transcribed from Kempf (1994) as reproduced in Tsakalis's ASU slides
(docs/Tsakalis main.pdf, slides 3-5) and from Tsakalis, Flores-Godoy & Rodriguez,
ETFA '97 (docs/Tsakalis 97.pdf). The transcription and its checks are in the
vault note `minifab_spec`.

Times are written in MINUTES exactly as the spec gives them, and converted to
integer ticks once, here. If a tick length does not divide a time, building the
config raises instead of rounding, so no silent discretisation error can enter.

Only Tier 1 is built. Tier 1 is the simplification [T97] simulated, and the one
its published results refer to:
  - one product (P_a); no test wafers
  - setups on E for a STEP change only (10 min); no product setups
  - preventive maintenance of 30 min per 12-hour shift on every machine
    (switchable, and OFF by default for now: pass pm=True to reproduce [T97])
  - no emergency maintenance, operators, maintenance tech, transport, or
    buffer limits
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Dict, List, Optional

SHIFT_MINUTES = 720                      # 1 shift = 12 hours

# ---------------------------------------------------------------------------
# The specification, in minutes, exactly as written
# ---------------------------------------------------------------------------
# step: (station, eligible machines, load, process, unload)
STEP_SPEC = {
    1: ("diffusion", ("A", "B"), 20, 225, 40),
    2: ("implant",   ("C", "D"), 15,  30, 15),
    3: ("litho",     ("E",),     10,  55, 10),
    4: ("implant",   ("C", "D"), 15,  50, 15),
    5: ("diffusion", ("A", "B"), 20, 255, 40),
    6: ("litho",     ("E",),     10,  10, 10),
}
STEPS = tuple(sorted(STEP_SPEC))

# machine: (station, most lots in one run)
MACHINE_SPEC = {
    "A": ("diffusion", 3),
    "B": ("diffusion", 3),
    "C": ("implant", 1),
    "D": ("implant", 1),
    "E": ("litho", 1),
}
# The order machines decide in within a tick. Twins share buffers, so the
# second twin sees what the first one left. Fixed so the tensor port can copy it.
MACHINE_ORDER = ("A", "B", "C", "D", "E")

# E setups: Kempf gives 10 / 5 / 12 min for step / product / step-and-product
# changes. Tier 1 has one product, so only the step change can occur.
E_SETUP_STEP_MINUTES = 10
E_SETUP_PRODUCT_MINUTES = 5          # Tier 2
E_SETUP_BOTH_MINUTES = 12            # Tier 2 (not a multiple of 5)

PM_MINUTES_PER_SHIFT_TIER1 = 30      # [T97]: 30 min every 12-hour shift, all machines
PM_MIN_GAP_MINUTES = 6 * 60          # Kempf: window opens at the later of shift
                                     # start and last PM + 6 h

# Anchors published in [T97], used by the verification script.
MIN_TPT_MINUTES = 845
BOTTLENECK_LOTS_PER_SHIFT = 6.38

STARTS_PER_WEEK = {"P_a": 51, "P_b": 30, "TW": 3}   # Kempf; Tier 2
SHIFTS_PER_WEEK = 14                 # 7 days x two 12-hour shifts

# ---------------------------------------------------------------------------
# SimpleFab's demand problem, translated to the Mini-Fab (demand mode)
# ---------------------------------------------------------------------------
# SimpleFab (simplefab_1p/config.py) uses 15-minute ticks (672 per week). Its
# prices are per tick, so they are converted PER MINUTE here: holding a lot for
# a week costs the same dollars in both models whatever the tick length.
SF_TICK_MINUTES = 15
SF_REVENUE = 80.0                    # $ per unit, earned on shipment
SF_PRODUCTION_TOTAL = 24.0           # $ per unit through the line, charged at each start
SF_FG_HOLDING_PER_TICK = 0.04        # $ per finished unit per tick
SF_BACKORDER_PER_TICK = 0.15         # $ per late demand unit per tick
SF_WIP_MAX_PER_TICK = 0.0075         # $ per waiting unit per tick at the last queue
SF_CAPACITY_PER_WEEK = 168           # bottleneck units per week (4 per 16 ticks)
SF_INITIAL_FG = 8

# Production cost split: SimpleFab charges batch (diffusion) stages twice a
# single-wafer stage, summing to $24. Mini-Fab: S1 and S5 are diffusion (weight
# 2); S2, S4 implant and S3, S6 litho are single-lot (weight 1). 8 weights -> $3.
_PROD_WEIGHT = {1: 2, 2: 1, 3: 1, 4: 1, 5: 2, 6: 1}
# WIP cost: linear from $0 at the raw-material queue to the maximum at the last
# queue, as SimpleFab's wip[m] = m/(M-1) * WIP_MAX.
_N_STEPS = len(STEP_SPEC)

# E's PM-off ceiling with ~2 setups a shift (verified: measured 6.648)
E_CAPACITY_PER_SHIFT_PM_OFF = 700 / 105
E_CAPACITY_PER_SHIFT_PM_ON = BOTTLENECK_LOTS_PER_SHIFT


def simplefab_prices(tick_minutes: int = 5) -> Dict[str, Any]:
    """SimpleFab's economics converted to Mini-Fab ticks (per-minute equivalence)."""
    f = tick_minutes / SF_TICK_MINUTES
    unit = SF_PRODUCTION_TOTAL / sum(_PROD_WEIGHT.values())
    return {
        "revenue_per_lot": SF_REVENUE,
        "production_cost_per_step": {s: unit * w for s, w in _PROD_WEIGHT.items()},
        "wip_cost_per_step": {s: (s - 1) / (_N_STEPS - 1) * SF_WIP_MAX_PER_TICK * f
                              for s in STEP_SPEC},
        "fg_holding_per_lot_tick": SF_FG_HOLDING_PER_TICK * f,
        "backorder_per_lot_tick": SF_BACKORDER_PER_TICK * f,
        "wip_holding_per_lot_tick": 0.0,
    }


# Weekly demand, lots. PM off: E's capacity is 93.3 lots/week, so SimpleFab's
# patterns scale by 93.3/168 = 0.556.
DEMAND_PATTERNS = {
    # Kempf's starts plan for one product: 84 lots/week, 90% of E
    "UNIFORM": [84, 84, 84, 84],
    # SimpleFab ALTERNATING_92 [84, 84, 224, 224] scaled: low weeks at half of
    # capacity, high weeks at 4/3 of it, so the fab must build ahead (91.6%)
    "ALTERNATING_92": [47, 47, 124, 124],
    # the 50%-utilisation counterparts (SimpleFab UNIFORM 50% and ALTERNATING_50)
    "UNIFORM_50": [47, 47, 47, 47],
    "ALTERNATING_50": [31, 31, 62, 62],
    # --- pattern sweep (2026-11-12; design in tensorfab/minifab/campaign.py) ---------
    # Every sweep pattern totals ALTERNATING_92's 342 lots, so the warm-up rate (the
    # mean demand per shift) and hence the opening state are identical; only the
    # weekly split changes. Peak family [L, L, P, P]: P = 100/110/120/145% of E's
    # 93.3 lots/week, L = 171 - P (ALTERNATING_92 itself is the 133% member).
    "PEAK_100": [78, 78, 93, 93],
    "PEAK_110": [68, 68, 103, 103],
    "PEAK_120": [59, 59, 112, 112],
    "PEAK_145": [36, 36, 135, 135],
    # Shape family: the other orders of ALTERNATING_92's weeks {47, 47, 124, 124}
    "SHAPE_LPLP": [47, 124, 47, 124],
    "SHAPE_LPPL": [47, 124, 124, 47],
    "SHAPE_PPLL": [124, 124, 47, 47],
    # Random family: campaign.draw_random_pattern(seed) for seeds 0, 1, 2 (Dirichlet(2)
    # shares of 342, largest-remainder rounding, weeks kept within 28..140); accepted
    # as drawn. `python -m tensorfab.minifab.campaign --check` re-draws and compares.
    "RANDOM_0": [63, 134, 89, 56],
    "RANDOM_1": [87, 86, 126, 43],
    "RANDOM_2": [79, 125, 49, 89],
}
WARMUP_SHIFTS_DEFAULT = 14           # provisional until the warm-up study decides


def make_demand_config(
    pattern: Any = "UNIFORM",
    warmup_shifts: int = WARMUP_SHIFTS_DEFAULT,
    warmup_rate: Optional[float] = None,
    raw_per_week: Optional[int] = None,
    initial_fg: Optional[int] = None,
    pm: bool = False,
    tick_minutes: int = 5,
    setups: bool = True,
    cold_start_setup: bool = True,
    prices: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """SimpleFab's planning problem on the Mini-Fab.

    Timeline: `warmup_shifts` of warm-up, then one week (14 shifts) per entry of
    `pattern`. The scored window starts at tick t_s = warmup_shifts x 144.

    Warm-up (not scored, not decided by the method under test): raw material
    arrives at a constant `warmup_rate` (default: the pattern's mean demand per
    shift) and the fixed warm-up rule runs the fab; lots finishing before t_s
    leave the model. Its only job is to hand the window a loaded fab.

    Window (scored), as SimpleFab:
      * raw material: `raw_per_week` lots at the start of every week (default: E's
        weekly capacity rounded down to whole A/B batches, as SimpleFab delivers
        bottleneck capacity rounded to whole batches);
      * demand: pattern[k] lots at the start of week k, late one week later;
      * `initial_fg` lots in finished goods at t_s (default SimpleFab's 8 scaled
        by capacity, 4);
      * SimpleFab's prices, converted per minute (`simplefab_prices`).
    """
    shift_ticks = 720 // tick_minutes
    week = SHIFTS_PER_WEEK * shift_ticks
    weekly = list(DEMAND_PATTERNS[pattern]) if isinstance(pattern, str) else [int(x) for x in pattern]
    cap = E_CAPACITY_PER_SHIFT_PM_ON if pm else E_CAPACITY_PER_SHIFT_PM_OFF
    if raw_per_week is None:
        raw_per_week = int(cap * SHIFTS_PER_WEEK // 3) * 3
    if initial_fg is None:
        initial_fg = int(SF_INITIAL_FG * cap * SHIFTS_PER_WEEK / SF_CAPACITY_PER_WEEK)
    if warmup_rate is None:
        warmup_rate = sum(weekly) / len(weekly) / SHIFTS_PER_WEEK
    t_s = int(warmup_shifts) * shift_ticks
    H = t_s + len(weekly) * week

    raw = (constant_rate_schedule(warmup_rate, t_s, shift_ticks) if t_s else []) + [0] * (H - t_s)
    dem = [0] * H
    for k, d in enumerate(weekly):
        raw[t_s + k * week] += int(raw_per_week)
        dem[t_s + k * week] = int(d)
    p = dict(simplefab_prices(tick_minutes) if prices is None else prices)
    cfg = make_minifab_config(
        tick_minutes=tick_minutes, horizon_shifts=H // shift_ticks, release_schedule=raw,
        setups=setups, cold_start_setup=cold_start_setup, pm=pm,
        demand_schedule=dem, demand_interval=week, demand_start=t_s, initial_fg=initial_fg, **p)
    cfg["demand"].update({"pattern": pattern if isinstance(pattern, str) else "custom",
                          "weekly": weekly, "week_ticks": week, "warmup_shifts": int(warmup_shifts),
                          "warmup_rate": float(warmup_rate), "raw_per_week": int(raw_per_week)})
    return cfg


def _ticks(minutes: int, tick_minutes: int, what: str) -> int:
    if minutes % tick_minutes:
        raise ValueError(f"{what} = {minutes} min is not a whole number of "
                         f"{tick_minutes}-min ticks; refusing to round")
    return minutes // tick_minutes


def constant_rate_schedule(lots_per_shift: float, horizon: int,
                           shift_ticks: int) -> List[int]:
    """Release `lots_per_shift` lots per shift as evenly as integers allow.

    Cumulative releases by the end of tick t are floor((t+1) * r / shift_ticks),
    computed in exact rational arithmetic so 6.18 lots/shift over 43,200 ticks
    releases exactly 1,854 lots and never drifts. [T97]'s control-theoretic
    policies use constant release rates like this.
    """
    r = Fraction(str(lots_per_shift))
    out, prev = [], 0
    for t in range(horizon):
        cum = math.floor(Fraction(t + 1) * r / shift_ticks)
        out.append(cum - prev)
        prev = cum
    return out


def single_lot_schedule(horizon: int, at_tick: int = 0) -> List[int]:
    sched = [0] * horizon
    sched[at_tick] = 1
    return sched


def make_minifab_config(
    tier: int = 1,
    tick_minutes: int = 5,
    horizon_shifts: int = 300,
    release_rate_per_shift: Optional[float] = None,
    release_schedule: Optional[List[int]] = None,
    setups: bool = True,
    cold_start_setup: bool = True,
    pm: bool = False,
    revenue_per_lot: float = 100.0,
    wip_holding_per_lot_tick: float = 0.0,
    demand_schedule: Optional[List[int]] = None,
    demand_interval: Optional[int] = None,
    demand_start: int = 0,
    initial_fg: int = 0,
    production_cost_per_step: Optional[Dict[int, float]] = None,
    wip_cost_per_step: Optional[Dict[int, float]] = None,
    fg_holding_per_lot_tick: float = 0.0,
    backorder_per_lot_tick: float = 0.0,
) -> Dict[str, Any]:
    """
    Build the Mini-Fab config.

    tick_minutes       5, as in the ASU simulator [T97]. Every Tier 1 time divides.
    horizon_shifts     300 shifts (150 days), [T97]'s run length.
    release_*          lots released into b1: a constant rate, or an explicit
                       per-tick schedule. Neither given means no releases.
    setups             False removes E's setups entirely (used to check the
                       845-minute flow time, which excludes them).
    cold_start_setup   True treats E's very first run as a changeover, matching
                       the existing two-product config's convention for a tool
                       that has never run. It affects at most one run per horizon.
    pm                 False (the default for now) removes preventive maintenance
                       entirely: no PM jobs, windows or deadlines, and every
                       machine is available every tick. Nothing else changes.
                       True adds [T97]'s 30 min per shift on every machine, and is
                       needed to reproduce its 6.38 lots/shift and pull results.
                       Without PM, E's ceiling is 700 / 105 = 6.67 lots/shift.
    revenue_per_lot,
    wip_holding_per_lot_tick
                       Our addition, not part of the Mini-Fab spec: profit =
                       revenue on outs minus holding on every lot in the system.
                       By Little's law, sweeping the holding price traces the
                       output-vs-throughput-time trade-off [T97] plots.

    Demand mode (our addition; SimpleFab's problem on the Mini-Fab). Off unless
    `demand_schedule` is given. Then:
    release_*          are RAW-MATERIAL deliveries into b1. b1 is the raw store and
                       step 1's queue at once, exactly as SimpleFab's queue0, so a
                       step-1 start on A or B is the decision to start a lot.
    demand_schedule    lots of demand arriving per tick (SimpleFab: at week starts).
    demand_interval    a demand lot unshipped this many ticks after it arrived is
                       late and accrues backorder cost (SimpleFab: one week).
    demand_start       lots finishing step 6 before this tick leave the model (they
                       met demand from before the planning window); from this tick
                       on they ship against outstanding demand or go to finished
                       goods. Used to start the window from a warmed-up fab.
    initial_fg         finished-goods lots on hand at the start.
    production_cost_per_step   $ per lot started at each step (SimpleFab: per unit
                       started at each machine).
    wip_cost_per_step  $ per lot per tick WAITING in b_s. Lots inside a machine
                       are not charged, as in SimpleFab.
    fg_holding_per_lot_tick, backorder_per_lot_tick   as in SimpleFab.
    Revenue in demand mode is earned on shipment, not on completion.
    """
    if tier != 1:
        raise NotImplementedError("only Tier 1 is built; see the reference "
                                  "simulator note for the Tier 2 plan")
    if SHIFT_MINUTES % tick_minutes:
        raise ValueError("tick must divide a 12-hour shift")

    tk = tick_minutes
    shift_ticks = SHIFT_MINUTES // tk
    H = int(horizon_shifts) * shift_ticks

    steps: Dict[int, Dict[str, Any]] = {}
    for s, (station, machines, load, proc, unload) in STEP_SPEC.items():
        steps[s] = {
            "station": station,
            "machines": machines,
            "load": _ticks(load, tk, f"S{s} load"),
            "process": _ticks(proc, tk, f"S{s} process"),
            "unload": _ticks(unload, tk, f"S{s} unload"),
        }
        # In Tier 1 nothing else (no operators) can stretch a run, so the
        # machine is busy for exactly load + process + unload.
        steps[s]["occupancy"] = steps[s]["load"] + steps[s]["process"] + steps[s]["unload"]

    machines: Dict[str, Dict[str, Any]] = {}
    for m in MACHINE_ORDER:
        station, max_batch = MACHINE_SPEC[m]
        machines[m] = {
            "station": station,
            "max_batch": max_batch,
            "steps": tuple(s for s in STEPS if m in STEP_SPEC[s][1]),
        }

    # setup_times[machine][previous completed step][next step], in ticks.
    # Same shape as the existing two-product config (`None` = never run).
    e_step = _ticks(E_SETUP_STEP_MINUTES, tk, "E step-change setup") if setups else 0
    setup_times: Dict[str, Dict[Any, Dict[int, int]]] = {}
    for m, spec in machines.items():
        own = spec["steps"]
        table: Dict[Any, Dict[int, int]] = {}
        for prev in (None,) + own:
            row = {}
            for nxt in own:
                if m != "E":
                    row[nxt] = 0
                elif prev is None:
                    row[nxt] = e_step if cold_start_setup else 0
                else:
                    row[nxt] = 0 if prev == nxt else e_step
            table[prev] = row
        setup_times[m] = table

    if release_schedule is not None:
        sched = [int(x) for x in release_schedule]
        if len(sched) != H:
            raise ValueError(f"release_schedule has {len(sched)} ticks, horizon is {H}")
    elif release_rate_per_shift is not None:
        sched = constant_rate_schedule(release_rate_per_shift, H, shift_ticks)
    else:
        sched = [0] * H

    demand = None
    if demand_schedule is not None:
        dsched = [int(x) for x in demand_schedule]
        if len(dsched) != H:
            raise ValueError(f"demand_schedule has {len(dsched)} ticks, horizon is {H}")
        if any(x < 0 for x in dsched) or any(dsched[:int(demand_start)]):
            raise ValueError("demand must be non-negative and start at or after demand_start")
        interval = int(demand_interval) if demand_interval is not None else SHIFTS_PER_WEEK * shift_ticks
        if interval < 1 or not 0 <= int(demand_start) <= H or int(initial_fg) < 0:
            raise ValueError("bad demand_interval, demand_start or initial_fg")
        demand = {"schedule": dsched, "interval": interval, "start": int(demand_start),
                  "initial_fg": int(initial_fg)}
    prod = {s: float((production_cost_per_step or {}).get(s, 0.0)) for s in STEPS}
    wipc = {s: float((wip_cost_per_step or {}).get(s, 0.0)) for s in STEPS}

    return {
        "tier": tier,
        "tick_minutes": tk,
        "shift_ticks": shift_ticks,
        "horizon": H,
        "products": [0],                       # P_a only in Tier 1
        "steps": steps,
        "machines": machines,
        "machine_order": MACHINE_ORDER,
        "setup_times": setup_times,
        "pm": ({"duration": _ticks(PM_MINUTES_PER_SHIFT_TIER1, tk, "PM"),
                "min_gap": _ticks(PM_MIN_GAP_MINUTES, tk, "PM gap")} if pm else None),
        "release_schedule": sched,
        "release_rate_per_shift": release_rate_per_shift,
        "demand": demand,
        "econ": {"revenue_per_lot": float(revenue_per_lot),
                 "wip_holding_per_lot_tick": float(wip_holding_per_lot_tick),
                 "production_cost_per_step": prod,
                 "wip_cost_per_step": wipc,
                 "fg_holding_per_lot_tick": float(fg_holding_per_lot_tick),
                 "backorder_per_lot_tick": float(backorder_per_lot_tick)},
        "anchors": {"min_tpt_minutes": MIN_TPT_MINUTES,
                    "bottleneck_lots_per_shift": BOTTLENECK_LOTS_PER_SHIFT},
    }
