"""
months — the demand months the agent trains and is tested on: load x shape (publication plan §3.5.14).

A month is four weekly orders. Its LOAD is the month's total as a share of capacity, and its SHAPE is how that total is
split over the four weeks. Capacity is the raw material delivered each week, 93 lots (E's PM-off ceiling, 700/105 lots
a shift x 14 shifts, rounded down to whole furnace batches), so 100% = 372 lots a month; the eleven test patterns of
the earlier phases have 342 lots (92%).

    total  T = round(u x 372)                                 u = utilisation, e.g. 0.30 ... 1.20
    weekly = T split by the shape's four shares, largest remainder first, so the weeks add up to T exactly

Shape families (`FAMILIES`, shares in % of the month): uniform, ramps, late and early peaks, alternating, hump and
valley, single spike, each at a mild, strong and extreme setting, and random shapes (Dirichlet). The single-spike
family F10 is HELD OUT of training and validation entirely; random training shapes that come within L1 distance 0.10
of any F10 shape are redrawn. A training month whose weekly orders equal one of the eleven test patterns exactly (the
mild late peak at 92% is PEAK_110) is redrawn too, so those patterns are never trained on. Disruptions come from Steps 0b-0f's generator (`AgentEnv.scenario`), one condition per
month (none, D1, D2, Q1, Q2), with seeds disjoint by set: test 0-999, validation 1,000-1,999, training >= 10,000.

    from tensorfab.minifab.months import training_months, validation_set, test_sets
    env = AgentEnv("PEAK_120")
    batch = training_months(np.random.default_rng(0), 1024)           # a training batch, one month per fab
    es = env.reset(1024, space, timing, scenarios=[m.scenario(env) for m in batch])
    sets = test_sets()                                                 # T1, T1-old, T2, T3, T4 (fixed lists)

Gates: `python -m tensorfab.minifab.verify_months`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from minifab.config import DEMAND_PATTERNS, E_CAPACITY_PER_SHIFT_PM_OFF, SHIFTS_PER_WEEK

CAP_WEEK = int(E_CAPACITY_PER_SHIFT_PM_OFF * SHIFTS_PER_WEEK // 3) * 3      # 93 lots a week (raw material = capacity)
CAP_MONTH = 4 * CAP_WEEK                                                   # 372 lots: 100% load
CONDS = ("none", "D1", "D2", "Q1", "Q2")
LOADS_TRAIN = tuple(range(30, 121, 2))                                     # % : 30, 32, ..., 120 (46 levels)
LOADS_VAL = tuple(range(30, 121, 10))                                      # 30, 40, ..., 120
LOADS_T2 = tuple(range(35, 116, 10))                                       # 35, 45, ..., 115: between training levels
LOADS_T3 = (35, 55, 75, 95, 115)
LOADS_T4 = (25, 125)                                                       # outside the training range
ALPHAS = (5.0, 2.0, 1.0, 0.5)                                              # random shapes: smooth ... spiky
HELD_OUT = "F10"
HOLD_RADIUS = 0.10                                                         # L1 distance between share vectors
TEST_PATTERNS = ("ALTERNATING_92", "PEAK_100", "PEAK_110", "PEAK_120", "PEAK_145", "SHAPE_LPLP", "SHAPE_LPPL",
                 "SHAPE_PPLL", "RANDOM_0", "RANDOM_1", "RANDOM_2")
# T1: the eleven test patterns x 6 conditions with FRESH seeds (G1); T1-old: Steps 0b-0f's seeds (continuity only)
T1_CONDS = (("D1", 2), ("D1", 3), ("D2", 2), ("D2", 3), ("Q1", 1), ("Q2", 1))
T1_OLD_CONDS = (("D1", 0), ("D1", 1), ("D2", 0), ("D2", 1), ("Q1", 0), ("Q2", 0))
SEED_VAL, SEED_TRAIN = 1000, 10_000
TEST_WEEKLY = frozenset(tuple(int(x) for x in DEMAND_PATTERNS[p]) for p in TEST_PATTERNS)   # never trained on exactly


def _spike(k: int, peak: float) -> Tuple[float, ...]:
    rest = (100.0 - peak) / 3
    return tuple(peak if w == k else rest for w in range(4))


# weekly shares in % (weeks 1-4); each family's settings: mild, strong, extreme (uniform has one)
FAMILIES: Dict[str, Dict[str, Tuple[float, ...]]] = {
    "F1": {"only": (25, 25, 25, 25)},
    "F2": {"mild": (20, 23, 27, 30), "strong": (13, 20, 30, 37), "extreme": (5, 15, 30, 50)},
    "F3": {"mild": (30, 27, 23, 20), "strong": (37, 30, 20, 13), "extreme": (50, 30, 15, 5)},
    "F4": {"mild": (20, 20, 30, 30), "strong": (12.5, 12.5, 37.5, 37.5), "extreme": (5, 5, 45, 45)},
    "F5": {"mild": (30, 30, 20, 20), "strong": (37.5, 37.5, 12.5, 12.5), "extreme": (45, 45, 5, 5)},
    "F6": {"mild": (20, 30, 20, 30), "strong": (12.5, 37.5, 12.5, 37.5), "extreme": (5, 45, 5, 45)},
    "F7": {"mild": (30, 20, 30, 20), "strong": (37.5, 12.5, 37.5, 12.5), "extreme": (45, 5, 45, 5)},
    "F8": {"mild": (20, 30, 30, 20), "strong": (12.5, 37.5, 37.5, 12.5), "extreme": (5, 45, 45, 5)},
    "F9": {"mild": (30, 20, 20, 30), "strong": (37.5, 12.5, 12.5, 37.5), "extreme": (45, 5, 5, 45)},
    "F10": {f"{s}-w{k + 1}": _spike(k, p) for k in range(4) for s, p in (("mild", 40), ("strong", 55), ("extreme", 70))},
}
FAMILY_NAMES = {"F1": "uniform", "F2": "ramp up", "F3": "ramp down", "F4": "late peak (LLPP)",
                "F5": "early peak (PPLL)", "F6": "alternating (LPLP)", "F7": "alternating (PLPL)", "F8": "hump (LPPL)",
                "F9": "valley (PLLP)", "F10": "single spike (held out)", "F11": "random (Dirichlet)"}
TRAIN_FAMILIES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F11")


def strong(fam: str) -> str:
    return "only" if fam == "F1" else "strong"


# ---------------------------------------------------------------------------------------------------------------------
def split(total: int, shares: Sequence[float]) -> Tuple[int, ...]:
    """`total` lots over the weeks in proportion to `shares` (any positive scale), largest remainder first (ties: the
    earlier week), so the weeks add up to `total` exactly."""
    s = np.asarray(shares, dtype=np.float64)
    exact = total * s / s.sum()
    base = np.floor(exact).astype(np.int64)
    left = int(total - base.sum())
    order = sorted(range(len(s)), key=lambda i: (-(exact[i] - base[i]), i))
    for i in order[:left]:
        base[i] += 1
    return tuple(int(x) for x in base)


def total_for(u_pct: float) -> int:
    """Lots in a month at utilisation u (in %), rounded half up."""
    return int(math.floor(u_pct / 100.0 * CAP_MONTH + 0.5))


def l1(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a / a.sum() - b / b.sum()).sum())


def near_held_out(shares: Sequence[float]) -> bool:
    return any(l1(shares, s) <= HOLD_RADIUS for s in FAMILIES[HELD_OUT].values())


@dataclass(frozen=True)
class Month:
    """One month: where it belongs, how it was made, its weekly orders and its disruption."""

    set: str                         # train | val | T1 | T1-old | T2 | T3 | T4
    u: float                         # load, % of capacity (for T1 / T1-old: the pattern's own, 342 lots ~ 92%)
    family: str                      # F1..F11, or the pattern name for T1 / T1-old
    setting: str                     # mild | strong | extreme | only | alpha=... | -
    shares: Tuple[float, ...]        # weekly shares (sum 1)
    weekly: Tuple[int, ...]          # orders per week
    cond: str
    seed: int
    pattern: Optional[str] = None    # a DEMAND_PATTERNS name (T1, T1-old): its own label seeds the draws

    @property
    def total(self) -> int:
        return sum(self.weekly)

    def scenario(self, env):
        """This month as an `AgentEnv` scenario (orders, order change, disruptions, warm-up)."""
        return env.scenario(self.pattern if self.pattern else list(self.weekly), self.cond, self.seed)


def make(set_: str, u: float, family: str, setting: str, shares, cond: str, seed: int) -> Month:
    sh = np.asarray(shares, np.float64)
    sh = tuple(float(x) for x in sh / sh.sum())
    return Month(set_, float(u), family, setting, sh, split(total_for(u), sh), cond, int(seed))


def named(set_: str, pattern: str, cond: str, seed: int) -> Month:
    w = tuple(int(x) for x in DEMAND_PATTERNS[pattern])
    return Month(set_, 100.0 * sum(w) / CAP_MONTH, pattern, "-", tuple(x / sum(w) for x in w), w, cond, seed, pattern)


def random_shares(rng: np.random.Generator, alpha: float) -> Tuple[float, ...]:
    """A Dirichlet(alpha) shape, redrawn while it lies within the held-out family's radius."""
    while True:
        s = rng.dirichlet(np.full(4, alpha))
        if not near_held_out(s):
            return tuple(float(x) for x in s)


# ---------------------------------------------------------------------------------------------------------------------
def training_months(rng: np.random.Generator, n: int) -> List[Month]:
    """`n` training months: load from the 46 levels, family from F1-F9 and F11 (never F10), a setting, a condition, a
    fresh seed >= 10,000 — all drawn from `rng`, so a seeded generator gives the same months."""
    out = []
    while len(out) < n:
        u = float(LOADS_TRAIN[rng.integers(len(LOADS_TRAIN))])
        fam = TRAIN_FAMILIES[rng.integers(len(TRAIN_FAMILIES))]
        if fam == "F11":
            a = float(ALPHAS[rng.integers(len(ALPHAS))])
            setting, shares = f"alpha={a:g}", random_shares(rng, a)
        else:
            opts = list(FAMILIES[fam])
            setting = opts[rng.integers(len(opts))]
            shares = FAMILIES[fam][setting]
        cond = CONDS[rng.integers(len(CONDS))]
        seed = SEED_TRAIN + int(rng.integers(0, 2 ** 31 - 1 - SEED_TRAIN))
        m = make("train", u, fam, setting, shares, cond, seed)
        if m.weekly not in TEST_WEEKLY:                      # a test pattern exactly: draw again
            out.append(m)
    return out


def validation_set() -> List[Month]:
    """120 fixed months for choosing checkpoints: 10 loads x (F1-F9 at their strong setting + 3 random shapes);
    conditions cycled; seeds 1,000 + i. Never the held-out family."""
    rng = np.random.default_rng(20261219)
    rand = [random_shares(rng, a) for a in (2.0, 1.0, 0.5)]
    shapes = [(f, strong(f), FAMILIES[f][strong(f)]) for f in TRAIN_FAMILIES if f != "F11"]
    shapes += [("F11", f"alpha={a:g}", s) for a, s in zip((2.0, 1.0, 0.5), rand)]
    out, i = [], 0
    for u in LOADS_VAL:
        for fam, setting, sh in shapes:
            out.append(make("val", u, fam, setting, sh, CONDS[i % len(CONDS)], SEED_VAL + i))
            i += 1
    return out


def test_sets() -> Dict[str, List[Month]]:
    """The fixed test sets (untouched until the final evaluation):
    T1     the 11 test patterns x 6 conditions, fresh seeds (gate G1 is judged on these)
    T1-old the same with Steps 0b-0f's seeds (continuity with earlier results; reported apart)
    T2     loads between the training levels (35, 45, ..., 115%) x F1-F9 strong x 5 conditions
    T3     the held-out single spike: 4 weeks x 3 settings x loads 35, 55, 75, 95, 115% x 5 conditions
    T4     outside the training range: 25% and 125% x F1-F9 strong, no disruption"""
    t1 = [named("T1", P, c, s) for P in TEST_PATTERNS for c, s in T1_CONDS]
    t1o = [named("T1-old", P, c, s) for P in TEST_PATTERNS for c, s in T1_OLD_CONDS]
    nine = [f for f in TRAIN_FAMILIES if f != "F11"]
    t2 = [make("T2", u, f, strong(f), FAMILIES[f][strong(f)], c, 0) for u in LOADS_T2 for f in nine for c in CONDS]
    t3 = [make("T3", u, HELD_OUT, k, sh, c, 0) for u in LOADS_T3 for k, sh in FAMILIES[HELD_OUT].items()
          for c in CONDS]
    t4 = [make("T4", u, f, strong(f), FAMILIES[f][strong(f)], "none", 0) for u in LOADS_T4 for f in nine]
    return {"T1": t1, "T1-old": t1o, "T2": t2, "T3": t3, "T4": t4}


def describe() -> Dict[str, object]:
    """Facts for the documentation: capacity, loads, families, set sizes, an example month per family."""
    ts = test_sets()
    ex = {f: split(total_for(92), FAMILIES[f][strong(f) if f != HELD_OUT else "strong-w2"]) for f in FAMILIES}
    return {"cap_week": CAP_WEEK, "cap_month": CAP_MONTH, "loads_train": LOADS_TRAIN, "loads_val": LOADS_VAL,
            "loads_t2": LOADS_T2, "loads_t3": LOADS_T3, "loads_t4": LOADS_T4, "alphas": ALPHAS,
            "families": {f: {k: list(v) for k, v in s.items()} for f, s in FAMILIES.items()},
            "family_names": FAMILY_NAMES, "held_out": HELD_OUT, "radius": HOLD_RADIUS,
            "sizes": {"val": len(validation_set()), **{k: len(v) for k, v in ts.items()}},
            "example_92": ex, "t1_conds": T1_CONDS, "t1_old_conds": T1_OLD_CONDS,
            "seeds": {"test": "0-999", "val": f"{SEED_VAL}-{SEED_VAL + 999}", "train": f">= {SEED_TRAIN}"}}
