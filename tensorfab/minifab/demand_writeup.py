"""
demand_writeup — regenerate the write-up of the Mini-Fab demand study from the
logged runs.

Every number in the note is read from a run directory listed in RUNS (or computed
from the config); the prose is fixed text around those numbers. Figures are
rendered from the same data and written next to the note. Re-run after new runs
are added to RUNS.

    python -m tensorfab.minifab.demand_writeup
    python -m tensorfab.minifab.demand_writeup --out /some/dir
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from minifab.config import DEMAND_PATTERNS, E_CAPACITY_PER_SHIFT_PM_OFF, SHIFTS_PER_WEEK, make_demand_config
from tensorfab.logbook import RUNS_DIR

# The research vault exists on the Mac only; another machine sets MINIFAB_VAULT or passes --out (HANDOFF.md).
VAULT = Path(os.environ.get("MINIFAB_VAULT", "/Users/mab/PersonalNotes/PersonalNotes/Research/RL project/MiniFab"))
NOTE = "Demand problem write-up.md"

# --------------------------------------------------------------------------------------
# the runs this write-up rests on (edit here when runs are added; nothing else changes)
# --------------------------------------------------------------------------------------
RUNS: Dict[str, Any] = {
    "warmup": "20261111-184853_minifab_demand_probe",
    "probe": "20261111-185021_minifab_demand_probe",
    "robust": {"UNIFORM": "20261111-210441_minifab_demand_robust",
               "ALTERNATING_92": "20261111-211520_minifab_demand_robust",
               "ALTERNATING_50": "20261111-211520_minifab_demand_robust-2",
               "UNIFORM_50": "20261111-211520_minifab_demand_robust-3"},
    "load": "20261111-233945_minifab_demand_load",
    "gates": "20261115-113448_minifab_gates",        # tensorfab.minifab.gates, every suite after the rule refactor (2026-11-15)
    # per opening state (warm-up shifts) on ALTERNATING_92
    "grad": {7: "20261112-000131_minifab_demand_check", 10: "20261112-000604_minifab_demand_check",
             14: "20261111-190128_minifab_demand_check"},
    "cpsat_rule": {7: ["20261112-001037_minifab_demand_cpsat"], 10: ["20261112-005710_minifab_demand_cpsat"],
                   14: ["20261111-212501_minifab_demand_cpsat", "20261111-223341_minifab_demand_cpsat"]},
    "cpsat_grad": {7: "20261112-004651_minifab_demand_cpsat", 10: "20261112-013325_minifab_demand_cpsat",
                   14: "20261111-222322_minifab_demand_cpsat"},
    "lp": {14: "20261111-221809_minifab_demand_cpsat"},   # W = 7, 10: solved inside the from-rule runs
    "lp_simplex_failed": "20261111-214654_minifab_demand_cpsat",
    "cpu": "20261112-015333_minifab_demand_check",  # W = 14 seeds re-run to measure CPU seconds (identical profits)
    "rolling": ["20261112-015807_minifab_demand_rolling", "20261112-022829_minifab_demand_rolling",
                "20261112-025858_minifab_demand_rolling",   # stage 1: look-ahead and commit length
                "20261112-032948_minifab_demand_rolling", "20261112-040008_minifab_demand_rolling",  # stage 2
                "20261112-043026_minifab_demand_rolling", "20261112-043214_minifab_demand_rolling",  # stage 3
                "20261112-044235_minifab_demand_rolling", "20261112-051256_minifab_demand_rolling",
                "20261112-060348_minifab_demand_rolling", "20261112-063416_minifab_demand_rolling",  # follow-up RH5
                "20261112-070444_minifab_demand_rolling"],                                            # follow-up RH6
    # demand_rolling runs, in launch order
    "rolling_anatomy": "20261112-071521_minifab_rolling_anatomy",   # rolling_anatomy run over the rolling schedules (weekly replay)
    "lp_probe": {14: "20261112-054715_minifab_lp_probe", 10: "20261112-055151_minifab_lp_probe",
                 7: "20261112-055754_minifab_lp_probe"},            # lp_probe runs per opening state: the LP optimum split into cost terms
}
# the rolling-horizon pre-registrations (plan §2.7.2), checked mechanically in rh_rows
RH_PRED = {"RH4_max_move": 0.005, "collapse_backorder": 200.0}
# the LP-gap probe pre-registration, checked in lp_rows
L_PRED = {"L1_hold_share": 0.80, "L1_other_max": 15.0, "L2_E_busy": 0.98, "L3_share": 0.60}
# known defects of the logged gate run, stated wherever its counts are quoted
GATE_NOTE = ("(Earlier full runs: `20261113-085627` had the four original suites; `20261112-014452` counted 114 CP-SAT "
             "checks because one Q6 window was listed twice. The latest run adds the setup-gradient, setup-price and "
             "release-quota suites, run after the tensor rules were refactored.)")
# the replication pre-registration (plan §2.7.2), checked mechanically in section_ledger
Q_PRED = {"Q2_lo": 0.003, "Q2_hi": 0.015, "Q3_max_gap": 150.0, "Q4_min_share": 0.955, "Q5_load_slack": 1.5}
PATTERN_ORDER = ["ALTERNATING_92", "UNIFORM", "ALTERNATING_50", "UNIFORM_50"]

# palette (dataviz reference instance, light surface): categorical slots 1-3 + neutrals
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
# colour follows the entity in every figure
COL = {"rule": "#8a8984", "gradient": C3, "cp_grad": C2, "cp_rule": C1}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"


# --------------------------------------------------------------------------------------
def metrics(run: Optional[str]) -> Optional[Dict[str, Any]]:
    if not run:
        return None
    p = RUNS_DIR / run / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def params(run: Optional[str]) -> Dict[str, Any]:
    p = RUNS_DIR / run / "params.json" if run else None
    return json.loads(p.read_text()) if p and p.exists() else {}


def series(run: str, key: str) -> np.ndarray:
    return np.load(RUNS_DIR / run / "series.npz")[key]


def money(x: Optional[float], dp: int = 0) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if round(x, dp) == 0:
        x = 0.0                     # no "−$0.00" from a −1e-12
    s = f"{abs(x):,.{dp}f}"
    return ("−$" if x < 0 else "$") + s


def signed(x: float) -> str:
    return ("+" if x >= 0 else "−") + f"${abs(x):,.0f}"


def pct(x: Optional[float], dp: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{dp}f}%".replace("-", "−")


def table(head: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def at_time(curve: np.ndarray, t: float) -> Optional[float]:
    v = curve[curve[:, 0] <= t, 1] if len(curve) else []
    return float(np.max(v)) if len(v) else None


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def load_all() -> Dict[str, Any]:
    D: Dict[str, Any] = {"warmup": metrics(RUNS["warmup"]), "probe": metrics(RUNS["probe"]),
                         "load": metrics(RUNS["load"]), "gates": metrics(RUNS["gates"])}
    D["robust"] = {p: metrics(r)["cells"] for p, r in RUNS["robust"].items()}
    cp = {}
    for W in sorted(set(RUNS["grad"]) | set(RUNS["cpsat_rule"])):
        g = metrics(RUNS["grad"].get(W))
        e: Dict[str, Any] = {"W": W}
        if g:
            e["grad"] = sorted(s["profit"] for s in g["seeds"])
            e["grad_seeds"] = g["seeds"]
            e["grad_wall"] = float(np.median([s.get("grad_wall_s", s["wall_s"]) for s in g["seeds"]]))
            e["best_rule"], e["best_rule_profit"] = g["best_rule"], g["best_rule_profit"]
        rr = [r for r in RUNS["cpsat_rule"].get(W, [])]
        e["rule_runs"] = []
        for r in rr:
            m = metrics(r)
            if m:
                e["rule_runs"].append({"run": r, "m": m, "p": params(r), "curve": series(r, "incumbent"),
                                       "budget": m["wall"]})
        gr = RUNS["cpsat_grad"].get(W)
        m = metrics(gr)
        if m:
            e["grad_run"] = {"run": gr, "m": m, "p": params(gr), "curve": series(gr, "incumbent")}
        lpm = metrics(RUNS["lp"].get(W))
        if lpm and lpm.get("lp") and lpm["lp"]["status"] == "OPTIMAL":
            e["lp"], e["lp_wall"], e["lp_run"] = lpm["lp"]["bound"], lpm["lp"]["wall"], RUNS["lp"][W]
        for x in e["rule_runs"]:
            lp = x["m"].get("lp")
            if "lp" not in e and lp and lp.get("status") == "OPTIMAL":
                e["lp"], e["lp_wall"], e["lp_run"] = lp["bound"], lp["wall"], x["run"]
        src = e["rule_runs"][0]["m"] if e["rule_runs"] else None
        if src:
            e["ceiling"], e["commander"] = src["ceiling"], src["commander"]
            e.setdefault("best_rule", src["best_rule"])
            e.setdefault("best_rule_profit", src["best_rule_profit"])
        e["ub"] = min(x for x in (e.get("lp"), e.get("ceiling")) if x is not None) if src else None
        cp[W] = e
    D["cpsat"] = cp
    D["rolling"] = [dict(run=r, m=metrics(r)) for r in RUNS["rolling"] if metrics(r)]
    an = metrics(RUNS["rolling_anatomy"])
    D["anatomy"] = an
    for r in D["rolling"]:
        r["weeks"] = an["schedules"][r["run"]]["weeks"] if an and r["run"] in an["schedules"] else None
    D["lp_probe"] = {W: metrics(r) for W, r in RUNS["lp_probe"].items() if metrics(r)}
    D["cpu"] = metrics(RUNS["cpu"])
    D["margins"] = margins(cp)
    return D


def mono_at(D, W: int, t: float) -> Optional[float]:
    """Monolithic CP-SAT from the rule: the longest run's incumbent at wall time t (None beyond its budget)."""
    e = D["cpsat"].get(W)
    if not e or not e.get("rule_runs"):
        return None
    long = max(e["rule_runs"], key=lambda x: x["m"]["wall"])
    return at_time(long["curve"], t) if t <= long["m"]["wall"] + 1 else None


def margins(cp: Dict[int, Any]) -> Dict[int, Dict[str, float]]:
    """Per opening state: the gradient's best seed against CP-SAT from the rule at its full budget, and what
    CP-SAT adds when started from the gradient."""
    out = {}
    for W, e in sorted(cp.items()):
        if not e.get("rule_runs") or "grad" not in e:
            continue
        long = max(e["rule_runs"], key=lambda x: x["m"]["wall"])
        g, end = e["grad"][-1], at_time(long["curve"], long["m"]["wall"])
        d = {"g": g, "g_med": float(np.median(e["grad"])), "cp_rule": end, "cp_rule_wall": long["m"]["wall"],
             "cp_rule_bound": long["m"]["bound"], "grad_minus_cp": g - end, "ub": e["ub"], "lp": e.get("lp"),
             "ceiling": e["ceiling"], "best_rule": e["best_rule_profit"],
             "med_beaten_s": long["m"].get("first_beats_gradient_median_s")}
        if "grad_run" in e:
            h = e["grad_run"]["m"]["incumbent"]
            d.update(cp_grad=h, cp_grad_gain=(h - g) / g, best_known=max(h, g))
        else:
            d["best_known"] = g
        out[W] = d
    return out


def facts(D=None) -> Dict[str, Any]:
    """Numbers quoted in the prose, computed from the config and the runs (never typed in)."""
    cfg = make_demand_config("ALTERNATING_92", warmup_shifts=14)
    ec = cfg["econ"]
    cap = E_CAPACITY_PER_SHIFT_PM_OFF * SHIFTS_PER_WEEK
    wips = [v for v in ec["wip_cost_per_step"].values() if v > 0]
    fg = ec["fg_holding_per_lot_tick"]
    alt = DEMAND_PATTERNS["ALTERNATING_92"]
    f = {"cap": cap, "nominal_setups": 2 * SHIFTS_PER_WEEK, "fg_tick": fg,
         "ratio": (fg / max(wips), fg / min(wips)),
         "alt_profile": " / ".join(f"{x / cap:.0%}" for x in alt), "alt_peak": max(alt) / cap,
         "build_ahead": sum(x for x in alt if x > cap) - cap * sum(1 for x in alt if x > cap),
         "uniform_load": float(np.mean(DEMAND_PATTERNS["UNIFORM"])) / cap}
    if D:
        sh = {p: [c["best_rule_profit"] / c["ceiling"] for c in D["robust"][p]] for p in D["robust"]}
        easy = [x for p in sh if p != "ALTERNATING_92" for x in sh[p]]
        half = [x for p in ("UNIFORM_50", "ALTERNATING_50") for x in sh[p]]
        f.update(easy=(min(easy), max(easy)), half=(min(half), max(half)))
    return f


def rng(lo_hi, dp: int = 1) -> str:
    lo, hi = lo_hi
    a, b = pct(lo, dp), pct(hi, dp)
    return a if a == b else f"{a[:-1]}–{b}"


def spct(x: float, dp: int = 2) -> str:
    return ("+" if x >= 0 else "−") + f"{abs(100 * x):.{dp}f}%"


def span(lo: float, hi: float, fmt) -> str:
    a, b = fmt(lo), fmt(hi)
    if a == b:
        return a
    return f"{a} to {b}" if fmt is signed else f"{a}–{b}"   # "+$64 to +$148", not "+$64–+$148"


def times(lo_hi) -> str:
    return f"{lo_hi[0]:.0f}–{lo_hi[1]:.0f}×"


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_load(D, path: Path) -> None:
    import matplotlib.pyplot as plt
    L = D["load"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True, facecolor=SURF)
    for ax, pat in zip(axes, PATTERN_ORDER):
        k = next(n for n in L[pat] if n.startswith("best rule"))
        wk = L[pat][k]["weeks"]
        x = np.arange(1, len(wk) + 1)
        ax.bar(x, [100 * w["E_busy"] for w in wk], width=0.62, color=COL["rule"], label="E busy (best rule)", zorder=2)
        ax.scatter(x, [100 * w["E_work_needed"] for w in wk], marker="_", s=420, color=INK, lw=2.2, zorder=3,
                   label="E time the demand needs")
        ax.axhline(100, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        _style(ax)
        ax.set_title(pat.replace("_", " "), fontsize=10, color=INK, loc="left")
        ax.set_xticks(x, [f"wk {i}" for i in x])
        ax.set_ylim(0, 140)
    axes[0].set_ylabel("% of the week", color=INK2, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


def fig_robust(D, path: Path) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.4), facecolor=SURF)
    for i, pat in enumerate(PATTERN_ORDER):
        diffs = [(c["W"], s["vs_best_rule"]) for c in D["robust"][pat] for s in c["seeds"]]
        ys = np.array([d for _, d in diffs])
        xs = i + np.linspace(-0.18, 0.18, len(ys))
        ax.scatter(xs, ys, s=46, color=COL["gradient"], edgecolor=SURF, lw=1.5, zorder=3)
        ax.text(i + 0.26, np.median(ys), f"median {signed(np.median(ys))}", va="center", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    _style(ax)
    ax.set_xticks(range(len(PATTERN_ORDER)), [p.replace("_", " ") for p in PATTERN_ORDER])
    ax.set_xlim(-0.5, len(PATTERN_ORDER) - 0.1)
    ax.set_ylabel("gradient − best rule ($)", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


def fig_anytime(D, path: Path) -> None:
    import matplotlib.pyplot as plt
    Ws = [W for W in sorted(D["cpsat"]) if D["cpsat"][W].get("rule_runs")]
    fig, axes = plt.subplots(1, len(Ws), figsize=(4.3 * len(Ws), 3.6), facecolor=SURF, squeeze=False, sharey=True)
    lo = min(D["cpsat"][W]["best_rule_profit"] for W in Ws) - 150
    hi = max(D["cpsat"][W].get("lp") or D["cpsat"][W]["ceiling"] for W in Ws) + 120
    for ax, W in zip(axes[0], Ws):
        e = D["cpsat"][W]
        T = max(x["m"]["wall"] for x in e["rule_runs"])
        for j, x in enumerate(sorted(e["rule_runs"], key=lambda r: -r["m"]["wall"])):
            c, Tj = x["curve"], x["m"]["wall"]
            ax.step(np.r_[c[:, 0], Tj], np.r_[c[:, 1], c[-1, 1]], where="post", color=COL["cp_rule"], lw=2 if j == 0 else 1.2,
                    alpha=1 if j == 0 else 0.55, label="CP-SAT from the best rule" if j == 0 else None)
        if "grad_run" in e:
            c = e["grad_run"]["curve"]
            Tg = e["grad_run"]["m"]["wall"]
            ax.step(np.r_[c[:, 0], Tg], np.r_[c[:, 1], c[-1, 1]], where="post", color=COL["cp_grad"], lw=2,
                    label="CP-SAT from the gradient's schedule")
        if "grad" in e:
            ax.scatter([e["grad_wall"]], [e["grad"][-1]], s=70, color=COL["gradient"], edgecolor=SURF, lw=1.5, zorder=4,
                       label="gradient, best of 3 seeds")
            ax.scatter([e["grad_wall"]] * (len(e["grad"]) - 1), e["grad"][:-1], s=30, color=COL["gradient"], alpha=0.6, zorder=4)
            ax.axhline(e["grad"][-1], color=COL["gradient"], lw=1, ls=(0, (2, 2)))
        ax.axhline(e["best_rule_profit"], color=COL["rule"], lw=1.2, ls=(0, (5, 3)))
        ax.text(1.05, e["best_rule_profit"], "best rule", fontsize=8, color=INK2, va="top")
        if e.get("lp"):
            ax.axhline(e["lp"], color=INK, lw=1.2, ls=(0, (6, 2, 1, 2)))
            ax.text(1.05, e["lp"], "LP upper bound", fontsize=8, color=INK2, va="bottom")
        _style(ax)
        ax.set_xscale("log")
        ax.set_xlim(1, T * 1.1)
        ax.set_ylim(lo, hi)
        ax.set_title(f"opening state W = {W} shifts", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("wall seconds (log)", color=INK2, fontsize=9)
    axes[0][0].set_ylabel("window profit ($)", color=INK2, fontsize=9)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=min(len(h), 1 + len(Ws)), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


def fig_anatomy(D, path: Path) -> None:
    import matplotlib.pyplot as plt
    L = D["load"]["ALTERNATING_92"]
    names = list(L)[1:]                                   # best rule, gradient, CP-SAT (Commander dropped)
    cols = [COL["rule"], COL["gradient"], COL["cp_grad"]]
    nice = {names[0]: "best rule", names[1]: "gradient (seed 0)", names[2]: "CP-SAT from the gradient"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), facecolor=SURF)
    panels = [("releases", "lots started per week"), ("outs", "lots finished per week"), ("fg_end", "finished goods at week end")]
    for ax, (key, title) in zip(axes, panels):
        for j, (n, c) in enumerate(zip(names, cols)):
            wk = L[n]["weeks"]
            x = np.arange(1, len(wk) + 1) + (j - 1) * 0.26
            ax.bar(x, [w[key] for w in wk], width=0.24, color=c, label=nice[n], zorder=2)
        if key == "outs":
            ax.plot(np.arange(1, 5), [w["demand"] for w in L[names[0]]["weeks"]], color=INK, lw=0, marker="_",
                    ms=22, mew=2.2, label="demand", zorder=3)
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xticks(np.arange(1, 5), [f"wk {i}" for i in range(1, 5)])
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


ROLL_SERIES = [  # (label, (commit, look-ahead, budget), colour) — dataviz slots 7, 5, 4, validated all-pairs
    ("rolling 14 + 14, 1,800 s", (14, 14, 1800), "#6250d6"),
    ("rolling 14 + 14, 600 s", (14, 14, 600), "#e87ba4"),
    ("rolling 14 + 28, 1,800 s", (14, 28, 1800), "#eda100")]


def fig_rolling(D, path: Path) -> None:
    import matplotlib.pyplot as plt
    an = D["anatomy"]
    Ws = sorted(int(k) for k in an["references"])
    fig, axes = plt.subplots(1, len(Ws), figsize=(4.3 * len(Ws), 3.5), sharey=True, facecolor=SURF, squeeze=False)
    n = 1 + len(ROLL_SERIES)
    wd = 0.8 / n
    for ax, W in zip(axes[0], Ws):
        ref = an["references"][str(W)]
        rule = next(v for k, v in ref.items() if k.startswith("best rule"))
        series = [("best rule", rule["weeks"], COL["rule"])]
        for label, (C, L, B), c in ROLL_SERIES:
            x = [r for r in D["rolling"] if r["m"]["warmup"] == W and r["weeks"] and is_default(r["m"])
                 and (r["m"]["commit_shifts"], r["m"]["lookahead_shifts"], r["m"]["budget"]) == (C, L, B)]
            series.append((label, x[0]["weeks"] if x else None, c))
        for j, (label, wk, c) in enumerate(series):
            if wk is None:
                continue
            xs = np.arange(1, len(wk) + 1) + (j - (n - 1) / 2) * wd
            ax.bar(xs, [w["outs"] for w in wk], width=wd * 0.92, color=c, label=label, zorder=2)
        ax.plot(np.arange(1, 5), [w["demand"] for w in rule["weeks"]], color=INK, lw=0, marker="_", ms=26, mew=2.2,
                label="demand", zorder=3)
        _style(ax)
        ax.set_title(f"opening state W = {W} shifts", fontsize=10, color=INK, loc="left")
        ax.set_xticks(np.arange(1, 5), [f"wk {i}" for i in range(1, 5)])
    axes[0][0].set_ylabel("lots finished per week", color=INK2, fontsize=9)
    seen = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(list(seen.values()), list(seen), loc="upper right", ncol=len(seen), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# the note
# --------------------------------------------------------------------------------------
def section_problem() -> str:
    cfg = make_demand_config("ALTERNATING_92", warmup_shifts=14)
    tick, st = cfg["tick_minutes"], cfg["shift_ticks"]
    wk = cfg["demand"]["week_ticks"]
    steps = cfg["steps"]
    rows = [[f"S{s}", steps[s]["station"], "/".join(steps[s]["machines"]), steps[s]["occupancy"] * tick,
             steps[s]["occupancy"], "up to 3 lots" if "A" in steps[s]["machines"] else "1 lot"] for s in sorted(steps)]
    t_steps = table(["Step", "Station", "Machines", "Busy (min)", "Busy (ticks)", "Run size"], rows)
    ec = cfg["econ"]
    t_prices = table(["Item", "Mini-Fab (per 5-min tick)", "Per lot-week", "SimpleFab origin"], [
        ["Revenue", money(ec["revenue_per_lot"]) + " per lot shipped", "", "$80 per unit shipped"],
        ["Production", " + ".join(money(ec["production_cost_per_step"][s]) for s in sorted(steps)) + " = "
         + money(sum(ec["production_cost_per_step"].values())) + " per lot, charged at each start", "",
         "$24 per unit, 8+4+8+4"],
        ["WIP (waiting lots only)", ", ".join(f"b{s} {ec['wip_cost_per_step'][s]:.4f}" for s in sorted(steps)),
         f"up to {money(ec['wip_cost_per_step'][6] * wk, 2)}", "linear 0 → $0.0075 per 15-min tick"],
        ["Finished goods", f"{ec['fg_holding_per_lot_tick']:.6f}", money(ec["fg_holding_per_lot_tick"] * wk, 2),
         "$0.04 per 15-min tick"],
        ["Backorder (after a week)", f"{ec['backorder_per_lot_tick']:.4f}", money(ec["backorder_per_lot_tick"] * wk, 2),
         "$0.15 per 15-min tick"]])
    cap = E_CAPACITY_PER_SHIFT_PM_OFF * SHIFTS_PER_WEEK
    prow = []
    for p in PATTERN_ORDER:
        w = DEMAND_PATTERNS[p]
        prow.append([p, str(w), sum(w), " / ".join(f"{x / cap:.0%}" for x in w), f"{np.mean(w) / cap:.1%}"])
    t_pat = table(["Pattern", "Lots per week", "Total", "Load per week", "Mean load"], prow)
    d = cfg["demand"]
    return f"""## 2. The problem

SimpleFab's planning problem, moved onto the Intel Five-Machine Six-Step Mini-Fab (Kempf 1994, Tier 1: one
product, PM off). Demand arrives weekly; the fab decides, every {tick}-minute tick and for every machine, whether to
start a run and of what; revenue is earned on shipment; production, waiting, finished-goods and backorder costs
are paid. Everything is deterministic.

**The fab.** Lots visit the stations twice (re-entrant flow): diffusion → implant → litho → implant → diffusion →
litho. A and B are twins (batches of up to 3 lots), so are C and D; E is the single litho tool and the
bottleneck. E needs a {cfg['setup_times']['E'][3][6] * tick}-minute setup whenever it changes step.

{t_steps}

**Decisions.** Per tick and machine: idle, or a step and a run size (A/B: 7 options, C/D and E: 3). A step-1 start
on A or B takes raw lots out of b1, which is both the raw-material store and step 1's queue; so a step-1 start is
the *release* decision. Requests the fab cannot honour (machine busy, too few lots) are refused at no cost.

**Economics** (SimpleFab's prices converted per minute, so a lot-week costs the same in both models):

{t_prices}

**Demand and supply.** Demand lands at the start of each week and is late (backordered) one week after it lands.
Shipping is SimpleFab's rule: a finished lot ships at once if demand is waiting, else it goes to finished goods,
and finished goods meet new demand the moment it arrives. Raw material: {d['raw_per_week']} lots at each week start
(E's nominal capacity, {cap:.1f} lots/week, in whole batches). Initial finished goods: {d['initial_fg']}.
Loads below are against E's nominal capacity:

{t_pat}

ALTERNATING_92 is SimpleFab's ALTERNATING_92 scaled: the same {facts()['alt_profile']} weekly profile. UNIFORM_50 is
SimpleFab's UNIFORM (50%). UNIFORM at {facts()['uniform_load']:.0%} is Kempf's starts plan and has no SimpleFab counterpart.

**Warm-up and scored window.** A fixed warm-up of {d['warmup_shifts']} shifts (one week) runs Commander (LBFS, full
batches) with raw material at the pattern's mean demand rate and no demand; lots finishing in it leave the model.
Every method then decides ticks {d['start']}–{cfg['horizon'] - 1} (4 weeks, {(cfg['horizon'] - d['start']) // st} shifts) from
the same warmed fab and is scored on that window only. No terminal value. Different warm-up lengths give
different "opening states" (what is in the fab when the window opens).
"""


def section_methods(D) -> str:
    g = D["gates"]
    if g:
        gates = ", ".join(f"{k} **{v['passed']}/{v['total']}**" for k, v in g["suites"].items())
        gl = f"Gate counts from run `{RUNS['gates']}`: {gates}." + (f" {GATE_NOTE}" if GATE_NOTE else "")
    else:
        gl = "Gate counts: run `python -m tensorfab.minifab.gates` (not yet logged for this write-up)."
    from tensorfab.minifab.demand_probe import CAPS, DISPATCH_FULL, LOOK_SHIFTS
    pr = D["probe"]
    ar = metrics(RUNS["grad"][14]) or {}
    cpu_m = ""
    if D["cpu"]:
        cs = [x["grad_cpu_s"] for x in D["cpu"]["seeds"] if "grad_cpu_s" in x]
        ws = [x["grad_wall_s"] for x in D["cpu"]["seeds"] if "grad_cpu_s" in x]
        if cs:
            cpu_m = f"; it keeps ~{float(np.median(cs)) / float(np.median(ws)):.1f} cores busy, run `{RUNS['cpu']}`"
    return f"""## 3. Methods

**Four implementations of the same tick, checked against each other.**
- *Reference simulator* (`minifab/sim.py`): plain Python, explicit lots and a FIFO demand queue with arrival
  timestamps. The yardstick.
- *Tensor exact simulator* (`tensorfab/minifab/tensor_sim.py`): JAX, batched; closed-form lateness
  (late = max(0, D(t − interval) − shipped)), an independent method from the reference's queue.
- *Differentiable simulator* (`tensorfab/minifab/diffsim.py`): the tensor sim with straight-through relaxations
  of the option choice, the lot-count gate and the free-machine gate; forward pass identical to the exact sim.
- *CP-SAT window model* (`minifab/cpsat.py`): the window as a time-indexed integer model (below).

{gl} Each suite includes deliberate bugs ("mutations") that must be caught.

**Baselines.**
- *Commander*: LBFS dispatching, full batches, release everything (push). SimpleFab's baseline.
- *The rule grid*: {len(DISPATCH_FULL)} dispatch variants (LBFS or FBFS priority × minimum batch 1/2/3 × E
  campaigning off/6) × {len(LOOK_SHIFTS) * len(CAPS)} release gates = {len(DISPATCH_FULL) * len(LOOK_SHIFTS) * len(CAPS)} rules. A gate
  allows a release only while `ahead − IP > 0` (ahead = demand due within L shifts, IP = finished goods + started
  lots − backlog) and the started WIP is under a cap N: L ∈ {{{', '.join('push' if x is None else str(x) for x in LOOK_SHIFTS)}}} shifts,
  N ∈ {{{', '.join('none' if x is None else str(x) for x in CAPS)}}}. Names read `fbfs-mb2-camp6-L14`. The best rule is
  re-picked for every opening state (the most favourable baseline we can give the rules).
- *Ceiling*: ship all demand and pay only the production a shipped lot cannot avoid; ignores capacity, WIP,
  finished goods and backorders. A true upper bound, usually loose.

**The gradient method.** Per-tick option scores θ[batch, tick, machine, option] for the whole window, decoded by
argmax; the straight-through differentiable sim gives ∂profit/∂θ; Adam (lr {ar.get('params', {}).get('lr', 0.1) if ar else 0.1}), 300 steps,
batch 8 (8 random restarts in parallel), gradient clipped; every 10 steps the batch's schedules are scored by the
exact sim and the best is kept. The idle score starts at a bias matching the load. Open-loop: the schedule is
a fixed tape of requests. One run is one process on the CPU (~90 s including compilation{cpu_m}).

**CP-SAT model.** Lots are identical, so the model counts lots and runs per tick rather than tracking lots:
A/B pooled as one station of capacity 2 (per tick and step: runs J and lots L, J ≤ L ≤ 3J); C/D pooled the
same way; E with a boolean per (step, setup) and a configuration boolean; buffers, station occupancy, cumulative
outs as linear recurrences; shipped ≤ min(demand so far, FG0 + outs); late ≥ demand due − shipped. Prices are
scaled by 30,000 so all are integers. 185K variables for the 4-week window. Twin machines are assigned after the
solve. It is exact: pinned to any executed schedule it reproduces the reference sim's profit and every cost term
to 1e-6 $, and its solutions replay with nothing refused.

**LP bound.** The same model with integrality dropped. Every schedule the sim can run is a feasible point, so the
LP optimum is an upper bound on the best achievable window profit. Solved with HiGHS interior point + crossover.

**Rolling horizon** (`cpsat.rolling`, §4.7). Each window opens on the reference sim's exact state, is solved with
the same model over commit + look-ahead ticks, and only its commit part is executed (in the reference sim) before
the next window opens. There is no terminal value: a window counts only what it earns inside itself. The total
budget is split equally over the windows. Each window is hinted with the better, scored exactly, of the best rule
from its opening state and the previous window's plan finished by the rule. Gates Q6 (windows opening mid-run with
outstanding and late demand reproduce the reference) and Q7 (a rolled schedule equals the pinned full-window
model) cover it.
"""


def section_results(D, figs: Dict[str, str]) -> str:
    out = ["## 4. Results"]
    # 4.1 warm-up
    wu = D["warmup"]["part1"]
    c1 = p1_check(D)
    rows = []
    for pat in ("UNIFORM", "ALTERNATING_92"):
        for r in wu[pat]:
            if r["W"] in (0, 3, 7, 10, 14, 21, 28):
                rows.append([pat, r["W"], r["open"]["started"], money(r["ceiling"]["ceiling"]), f"`{r['best']}`",
                             money(r["best_profit"]), f"{r['rank_corr']:+.2f}"])
    out.append(f"""### 4.1 How long a warm-up (run `{RUNS['warmup']}`)

256 rules scored from each warm-up length W; rank correlation is against W = 28.

{table(['Pattern', 'W (shifts)', 'Lots in the fab', 'Ceiling', 'Best rule', 'Best $', 'Rank corr.'], rows)}

- From W = {c1['UNIFORM']['settled']} on, UNIFORM gives identical results for every one of the 256 rules (its warm-up has become
  periodic). ALTERNATING_92's keeps wandering a little.
- The best rule at W = {c1['_W'][2]} is also best from {c1['UNIFORM']['same_best']} of {c1['UNIFORM']['n']} opening states on UNIFORM and
  {c1['ALTERNATING_92']['same_best']} of {c1['ALTERNATING_92']['n']} on ALTERNATING_92. For W = {c1['_W'][0]}–{c1['_W'][1]} the median rule moves at most
  {pct(c1['UNIFORM']['median_max'], 2)} (UNIFORM) and {pct(c1['ALTERNATING_92']['median_max'], 2)} (ALTERNATING_92), but single rules move by up to
  {money(c1['UNIFORM']['swing_max'])} and {money(c1['ALTERNATING_92']['swing_max'])}, and the full ranking's correlation with W = {c1['_W'][2]} falls to
  {c1['UNIFORM']['rho_lo']:.2f} and {c1['ALTERNATING_92']['rho_lo']:.2f}. Among the {TOP_K} best rules at W = {c1['_W'][2]} (a post-hoc cut) it ranges
  {c1['UNIFORM']['top_rho'][0]:.2f}–{c1['UNIFORM']['top_rho'][1]:.2f} and {c1['ALTERNATING_92']['top_rho'][0]:.2f}–{c1['ALTERNATING_92']['top_rho'][1]:.2f}. **W = 14 chosen**; differences of a few hundred dollars from one
  opening state are not evidence, which is why every later comparison is repeated over opening states.""")
    # 4.2 rules vs ceiling and the load
    L = D["load"]
    rows = []
    for pat in PATTERN_ORDER:
        c14 = next(c for c in D["robust"][pat] if c["W"] == 14)
        k = next(n for n in L[pat] if n.startswith("best rule"))
        busy = " / ".join(f"{w['E_busy']:.0%}" for w in L[pat][k]["weeks"])
        ab = " / ".join(f"{w['AB_busy']:.0%}" for w in L[pat][k]["weeks"])
        rows.append([pat, money(c14["ceiling"]), f"{money(c14['commander'])} ({pct(c14['commander'] / c14['ceiling'])})",
                     f"`{c14['best_rule']}` {money(c14['best_rule_profit'])} ({pct(c14['best_rule_profit'] / c14['ceiling'])})",
                     busy, ab])
    cm = L["UNIFORM"]["Commander"]["weeks"]
    F = facts(D)
    share = {pat: (lambda c: c["best_rule_profit"] / c["ceiling"])(next(c for c in D["robust"][pat] if c["W"] == 14))
             for pat in PATTERN_ORDER}
    out.append(f"""### 4.2 The rules, and how loaded the fab really is (runs `{RUNS['robust']['ALTERNATING_92']}` and siblings, `{RUNS['load']}`)

W = 14. Busy shares are for the best rule, weeks 1–4, measured in the reference sim.

{table(['Pattern', 'Ceiling', 'Commander', 'Best rule (% of ceiling)', 'E busy', 'A/B busy'], rows)}

{figs['load']}

*E busy per week under the best rule (bars) against the E time the week's demand needs (black ticks); dashed line
at 100%.*

- **Demonstrated capacity.** Commander, which releases everything, keeps E 100% busy and finishes
  {min(w['outs'] for w in cm)}–{max(w['outs'] for w in cm)} lots a week, slightly under the nominal {F['cap']:.1f}: it changes E's step
  {min(w['E_setups'] for w in cm)}–{max(w['E_setups'] for w in cm)} times a week (the nominal figure assumes ~{F['nominal_setups']}, two a shift).
- **UNIFORM ({pct(F['uniform_load'], 0)}) is near capacity and still easy.** The best rule keeps E and A/B close to saturated, yet reaches
  {pct(share['UNIFORM'])} of the
  ceiling. Every week's demand fits in that week's capacity, demand is late only a week after it lands, and a lot
  takes well under a day: produce what the week needs, ship each lot as it finishes, hold nothing. With
  deterministic times, high utilisation causes no queueing if releases are smooth.
- **The 50% patterns** are far from capacity; the gated rules sit at {rng(F['half'])} of the ceiling.
- **Commander loses money at 50% load**: it releases all raw material and pays to hold the surplus as finished
  goods, exactly as SimpleFab's Commander did.
- **ALTERNATING_92 is the only hard pattern.** Weeks 3–4 need more E time than exists, so ~{F['build_ahead']:.0f} lots must be built in
  weeks 1–2 and held. Every rule in the grid does this badly (best: {pct(share['ALTERNATING_92'])} of the ceiling).""")
    # 4.3 what the gradient sees
    p3 = D["probe"]["part3"]
    rows = []
    for pat in ("UNIFORM", "ALTERNATING_92"):
        for base, d in p3[pat].items():
            pa = d["profit_all"]
            rows.append([pat, base, pa["moved"], pct(pa["agree"], 0), pct(pa["bar"], 0), f"{pa['rho']:+.2f}"])
    out.append(f"""### 4.3 What the gradient sees (run `{RUNS['probe']}`)

4,096 single-decision flips per base schedule, each replayed exactly; the gradient's predicted sign is compared
with the true one. "Bar" is the share a constant guess of the majority sign would get.

{table(['Pattern', 'Around', 'Flips that change profit', 'Sign agreement', 'Majority bar', 'Rank corr.'], rows)}

- The gradient predicts single flips poorly everywhere: a few points over the bar around random scores, and noise
  or reversed around good schedules. The mechanism: an extra start occupies A or B, so the open-loop tape's later
  requests there are refused and lots are lost downstream, which the local gradient cannot see.
- Yet it optimises well (next sections). Local prediction quality is not optimisability, again (the
  fixed-release study found the reverse).""")
    # 4.4 robustness
    rows = []
    for pat in PATTERN_ORDER:
        cells = D["robust"][pat]
        g = [s["vs_best_rule"] for c in cells for s in c["seeds"]]
        oc = [s["of_ceiling"] for c in cells for s in c["seeds"]]
        br = [c["best_rule_profit"] / c["ceiling"] for c in cells]
        rows.append([pat, f"{sum(x > 0 for x in g)}/{len(g)}", signed(float(np.median(g))),
                     f"{signed(min(g))} to {signed(max(g))}", rng((min(br), max(br))), rng((min(oc), max(oc)))])
    all_oc = [s["of_ceiling"] for pat in PATTERN_ORDER for c in D["robust"][pat] for s in c["seeds"]]
    out.append(f"""### 4.4 Gradient vs the best rule, over opening states and seeds (runs `{RUNS['robust']['ALTERNATING_92']}` and siblings)

3 opening states (W = 7, 10, 14) × 2 seeds per pattern; the best rule re-picked for each state.

{table(['Pattern', 'Gradient wins', 'Median margin', 'Range', 'Best rule, % of ceiling', 'Gradient, % of ceiling'], rows)}

{figs['robust']}

- The gradient wins only on ALTERNATING_92, and there in every cell. On the other three patterns the rules are
  already within a fraction of a percent of the ceiling and the gradient cannot match them.
- The gradient lands at {rng((min(all_oc), max(all_oc)))} of the ceiling across all patterns and cells. Its win
  measures the rules' blind spot (cheap build-ahead) as much as its own strength.""")
    # 4.5 CP-SAT
    rows = []
    for W, e in sorted(D["cpsat"].items()):
        if not e.get("rule_runs"):
            continue
        ub = e["ub"]
        long = max(e["rule_runs"], key=lambda x: x["m"]["wall"])
        c = long["curve"]
        gw = e.get("grad_wall", 88.5)
        rows.append([W, money(e["best_rule_profit"]),
                     f"{money(e['grad'][-1])} / {money(float(np.median(e['grad'])))}" if "grad" in e else "pending",
                     money(at_time(c, gw)), money(at_time(c, 600)), money(at_time(c, long["m"]["wall"])),
                     money(e["grad_run"]["m"]["incumbent"]) if "grad_run" in e else "pending",
                     money(e.get("lp")), money(e["ceiling"])])
    out.append(f"""### 4.5 CP-SAT against the gradient (ALTERNATING_92)

Every solve ran alone on 8 workers and used its full budget; every schedule below agrees to the cent across the
reference sim, the tensor sim and the pinned model. "At the gradient's time" is CP-SAT's incumbent at the
gradient's median wall time for that opening state.

{table(['W', 'Best rule (CP-SAT hint)', 'Gradient best / median', 'CP-SAT from rule, at gradient time', '… at 600 s', '… at 1,800 s', 'CP-SAT from gradient, 600 s', 'LP bound', 'Ceiling'], rows)}

{figs['anytime']}

*CP-SAT's best schedule over time (blue: started from the best rule; orange: started from the gradient's best
schedule, on its own clock), the gradient's 3 seeds at their wall time (green), the best rule (grey) and the
LP upper bound (black). Where two from-rule runs exist, the fainter line is the second run: CP-SAT with 8 workers
is not deterministic.*""")
    bullets = []
    M = D["margins"]
    for W, d in M.items():
        g, end = d["g"], d["cp_rule"]
        s = (f"W = {W}: CP-SAT from the best rule ends at {money(end)} after {d['cp_rule_wall']:,.0f} s, "
             f"{signed(end - g)} ({spct((end - g) / g)}) against the gradient's best seed")
        mb = d.get("med_beaten_s")
        s += (f"; it passes the gradient's *median* seed only at {mb:,.0f} s. " if mb is not None
              else " and below its median throughout. ")
        if "cp_grad" in d:
            s += f"Started from the gradient it reaches {money(d['cp_grad'])} ({signed(d['cp_grad'] - g)}, {spct(d['cp_grad_gain'])}). "
        s += (f"Optimum in [{money(d['best_known'])}, {money(d['ub'])}]: the gradient alone is at least "
              f"{pct(g / d['ub'], 2)} of optimal.")
        bullets.append("- " + s)
    out.append("\n".join(bullets))
    db = "; ".join(f"W = {W}: {money(d['cp_rule_bound'])} against a ceiling of {money(d['ceiling'])}" for W, d in M.items())
    gaps = ", ".join(f"{money(d['ceiling'] - d['lp'], 2)} (W = {W})" for W, d in M.items() if d.get("lp"))
    lpw = [e["lp_wall"] for e in D["cpsat"].values() if e.get("lp_wall")]
    out.append(f"""- **CP-SAT's own dual bound never fell below the ceiling** (at the end of the longest from-rule run: {db}),
  so it certifies nothing; the LP relaxation is the certified upper bound. It sits almost the same distance below
  the ceiling at every opening state: {gaps}. What it adds to the ceiling does not depend on what is in the fab
  (see §6 for a reading of why).
- Solving the LP took HiGHS's interior-point method ({min(lpw):.0f}–{max(lpw):.0f} s): its default simplex returned no
  answer in 1,800 s (run `{RUNS['lp_simplex_failed']}`) and GLOP stalled even on a pinned LP.""")
    # 4.6 anatomy
    La = D["load"]["ALTERNATING_92"]
    F = facts(D)
    rows = []
    for n, v in La.items():
        wk = v["weeks"]
        rows.append([n, money(v["profit"]), " / ".join(str(w["releases"]) for w in wk), " / ".join(str(w["outs"]) for w in wk),
                     " / ".join(str(w["fg_end"]) for w in wk), " / ".join(f"{w['E_busy']:.0%}" for w in wk),
                     " / ".join(f"{w['AB_busy']:.0%}" for w in wk)])
    out.append(f"""### 4.6 What the better schedules do differently (ALTERNATING_92, W = 14, run `{RUNS['load']}`)

Weeks 1–4.

{table(['Schedule', 'Profit', 'Lots started', 'Lots finished', 'FG at week end', 'E busy', 'A/B busy'], rows)}

{figs['anatomy']}

- The best rule builds ahead as **finished goods** (the most expensive place to hold a lot: ${F['fg_tick']:.4f} per tick,
  {times(F['ratio'])} a waiting lot) and then runs out of work: E idles in week 4.
- The gradient and CP-SAT keep A/B saturated all four weeks and park the build-ahead as **part-finished WIP**,
  finishing it just in time for weeks 3–4. Finished goods stay near zero.""")
    if D["rolling"]:
        out.append(section_rolling(D, figs))
    if D["lp_probe"]:
        out.append(section_lp_probe(D))
    return "\n\n".join(out)


def rtag(m: Dict[str, Any]) -> str:
    """Short name of a rolling configuration."""
    bits = [f"{m['commit_shifts']} + {m['lookahead_shifts']}", f"{m['budget']:,.0f} s"]
    if m["workers"] != 8:
        bits.append(f"{m['workers']} workers")
    if m["cp_params"]:
        bits.append(f"`{m['cp_params']}`")
    return ", ".join(bits)


def is_default(m: Dict[str, Any]) -> bool:
    return m["workers"] == 8 and not m["cp_params"]


def collapsed(m: Dict[str, Any]) -> bool:
    """The pre-registered collapse test (RH5, RH6): backorder at or over the threshold, or below the best rule."""
    return m["terms"]["backorder"] >= RH_PRED["collapse_backorder"] or m["profit"] <= m["best_rule_profit"]


def rolling_base(D, W: int = 14, C: int = 14, L: int = 14, B: float = 1800) -> Optional[Dict[str, Any]]:
    x = [r for r in D["rolling"] if r["m"]["warmup"] == W and r["m"]["commit_shifts"] == C
         and r["m"]["lookahead_shifts"] == L and r["m"]["budget"] == B and is_default(r["m"])]
    return x[0] if x else None


def near_rule(D) -> str:
    """How far each rolling schedule departs from the best rule's weekly starts, grouped by the 1,800 s 14 + 14
    configuration (which departs) and the rest."""
    an = D.get("anatomy")
    if not an:
        return ""
    R = [r for r in D["rolling"] if r["weeks"]]
    rule = {int(W): next(v for k, v in ref.items() if k.startswith("best rule")) for W, ref in an["references"].items()}
    grad = {int(W): next(v for k, v in ref.items() if not k.startswith("best rule")) for W, ref in an["references"].items()}
    dev = lambda r: departure(r["weeks"], rule[r["m"]["warmup"]]["weeks"])
    big = [r for r in R if r["m"]["commit_shifts"] == 14 and r["m"]["lookahead_shifts"] == 14 and r["m"]["budget"] >= 1800]
    rest = [r for r in R if r not in big]
    if not big or not rest:
        return ""
    gain = lambda rs: span(min(r["m"]["profit"] - r["m"]["best_rule_profit"] for r in rs),
                           max(r["m"]["profit"] - r["m"]["best_rule_profit"] for r in rs), signed)
    e4 = lambda wks: wks[3]["E_busy"]
    b14 = [r for r in big if r["m"]["warmup"] == 14]
    bx = [r for r in big if r["m"]["warmup"] != 14]
    gd = [departure(g["weeks"], rule[W]["weeks"]) for W, g in grad.items()]
    return (f"- **Every rolling schedule except the 1,800 s 14 + 14 runs stays on the best rule's weekly plan:** it starts "
            f"within {max(dev(r) for r in rest)} lots per week of the rule's starts and, like the rule "
            f"({span(min(e4(v['weeks']) for v in rule.values()), max(e4(v['weeks']) for v in rule.values()), lambda x: pct(x, 0))}), "
            f"leaves E {span(min(e4(r['weeks']) for r in rest), max(e4(r['weeks']) for r in rest), lambda x: pct(x, 0))} busy "
            f"in week 4; these {len(rest)} runs gain {gain(rest)} over the rule. The 1,800 s 14 + 14 runs depart by "
            f"{span(min(dev(r) for r in big), max(dev(r) for r in big), str)} lots"
            + (f": worth {gain(b14)} at W = 14" if b14 else "")
            + (f" and {gain(bx)} at W = {', '.join(map(str, sorted({r['m']['warmup'] for r in bx})))}" if bx else "")
            + f". The gradient's best seed departs by {span(min(gd), max(gd), str)} lots and keeps E "
            f"{span(min(e4(g['weeks']) for g in grad.values()), max(e4(g['weeks']) for g in grad.values()), lambda x: pct(x, 0))} "
            f"busy in week 4 (§4.6).")


def rolling_caption(D) -> str:
    an = D["anatomy"]
    Ws = sorted(int(k) for k in an["references"])
    have = lambda W, key: [r for r in D["rolling"] if r["m"]["warmup"] == W and r["weeks"] and is_default(r["m"])
                           and (r["m"]["commit_shifts"], r["m"]["lookahead_shifts"], r["m"]["budget"]) == key]
    missing = [f"{lab} at W = {W}" for W in Ws for lab, key, _ in ROLL_SERIES if not have(W, key)]
    col = [(W, have(W, (14, 14, 1800))[0]["weeks"][2]["outs"]) for W in Ws if W != 14 and have(W, (14, 14, 1800))]
    dem = next(iter(next(iter(an["references"].values())).values()))["weeks"][2]["demand"]
    return ("*Lots finished per week against demand (black bars). "
            + (f"At W = {' and '.join(str(W) for W, _ in col)} the 1,800 s 14 + 14 schedule finishes "
               f"{' and '.join(str(x) for _, x in col)} lots in week 3 against {dem} demanded; the 600 s and 2-week "
               f"look-ahead schedules follow the rule's pattern. " if col else "")
            + (f"Not run: {', '.join(missing)}." if missing else "") + "*")


def section_rolling(D, figs: Dict[str, str]) -> str:
    rows = []
    for r in D["rolling"]:
        m = r["m"]
        W = m["warmup"]
        mono = mono_at(D, W, m["budget"])
        cpu = m["load"].get("cpu_s")
        rows.append([f"{m['commit_shifts']} + {m['lookahead_shifts']}", W, f"{m['budget']:,.0f}", m["workers"],
                     f"`{m['cp_params']}`" if m["cp_params"] else "default", money(m["profit"]),
                     pct(m["profit"] / m["upper_bound"], 2), signed(m["profit"] - m["best_rule_profit"]),
                     signed(m["profit"] - mono) if mono is not None else "n/a",
                     signed(m["profit"] - m["gradient"][-1]) if m["gradient"] else "n/a",
                     money(m["terms"]["backorder"]), f"{m['wall']:,.0f}", f"{cpu / m['wall']:.1f}" if cpu else "n/a",
                     "yes" if m["agree"] else "**NO**", f"`{r['run'][:15]}`"])
    R = D["rolling"]
    bl = [f"- Every rolling schedule replays in the reference sim with nothing refused and equals the tensor sim and "
          f"the pinned full-window model{'' if all(r['m']['agree'] for r in R) else ' — EXCEPT where marked'}."]
    base = rolling_base(D)
    mono14 = mono_at(D, 14, 1800)
    # stage 1: look-ahead length at W = 14
    longer = [r["m"] for r in R if r["m"]["warmup"] == 14 and r["m"]["budget"] == 1800 and is_default(r["m"])
              and r["m"]["lookahead_shifts"] == 28]
    if base and longer:
        b = base["m"]
        wins = [(w["bound"] - w["objective"], w, m) for m in longer for w in m["windows"]]
        gap, w, m = max(wins, key=lambda x: x[0])
        worse = all(m["profit"] < b["profit"] for m in longer)
        bl.append(f"- **A longer look-ahead was {'worse' if worse else 'not uniformly better'} at equal budget** (W = 14, 1,800 s): "
                  + ", ".join(f"{m['commit_shifts']} + {m['lookahead_shifts']} shifts {money(m['profit'])}" for m in longer)
                  + f" against {money(b['profit'])} for 14 + 14. The budget is split over the windows, so a longer "
                  f"look-ahead gives each window more variables in the same seconds; windows that hold the 124-lot weeks "
                  f"end far from their own bounds (worst: {m['commit_shifts']} + {m['lookahead_shifts']}, window "
                  f"{m['windows'].index(w) + 1}, {money(w['objective'])} against a bound of {money(w['bound'])}).")
    var = [r["m"] for r in R if r["m"]["warmup"] == 14 and r["m"]["budget"] == 1800 and not is_default(r["m"])]
    if base and var:
        b = base["m"]
        bl.append("- **Parameters** (14 + 14, W = 14, 1,800 s): " + "; ".join(
            f"{'16 workers' if m['workers'] != 8 else '`' + m['cp_params'] + '`'} {money(m['profit'])} "
            f"({spct((m['profit'] - b['profit']) / b['profit'])}, {m['load']['cpu_s'] / m['wall']:.1f} cores)" for m in var)
            + f", against {money(b['profit'])} ({b['load']['cpu_s'] / b['wall']:.1f} cores). More workers doubled the "
              "CPU and did not raise the profit.")
    tc = sorted([r["m"] for r in R if r["m"]["warmup"] == 14 and r["m"]["commit_shifts"] == 14
                 and r["m"]["lookahead_shifts"] == 14 and is_default(r["m"])], key=lambda m: m["budget"])
    if len(tc) > 1:
        bl.append("- **Time curve** (14 + 14, W = 14): " + ", ".join(
            f"{m['budget']:,.0f} s {signed(m['profit'] - m['best_rule_profit'])} vs the best rule "
            f"({signed(m['profit'] - mono_at(D, 14, m['budget']))} vs monolithic)" for m in tc)
            + (". Rolling never passed monolithic CP-SAT from the rule at the same wall time." if all(
                m["profit"] <= mono_at(D, 14, m["budget"]) for m in tc) else "."))
    col = [r["m"] for r in R if r["m"]["warmup"] != 14 and r["m"]["commit_shifts"] == 14
           and r["m"]["lookahead_shifts"] == 14 and r["m"]["budget"] == 1800 and is_default(r["m"])]
    if col and base:
        bl.append(f"- **The 14 + 14 configuration, best at W = 14, collapses at W = "
                  + " and ".join(str(m["warmup"]) for m in col) + "**: " + "; ".join(
                      f"W = {m['warmup']} {money(m['profit'])}, {signed(m['profit'] - m['best_rule_profit'])} vs the best "
                      f"rule, backorder {money(m['terms']['backorder'])}" for m in col)
                  + f" (W = 14: backorder {money(base['m']['terms']['backorder'])}).")
    # week-by-week anatomy from the replay run
    an = D.get("anatomy")
    wk_rows = []
    if an:
        for W in sorted({int(k) for k in an["references"]}):
            ref = an["references"][str(W)]
            rule_wk = next(v for k, v in ref.items() if k.startswith("best rule"))["weeks"]
            for name, ms in ref.items():
                wk_rows.append(_wk_row("best rule" if name.startswith("best rule") else "gradient, best seed", W, ms,
                                       dev=None if name.startswith("best rule") else departure(ms["weeks"], rule_wk)))
            for r in R:
                m = r["m"]
                if m["warmup"] == W and r["weeks"]:
                    wk_rows.append(_wk_row(f"rolling {rtag(m)}", W, {"weeks": r["weeks"], "profit": m["profit"]}, r["run"],
                                           dev=departure(r["weeks"], rule_wk)))
        demand = next(iter(next(iter(an["references"].values())).values()))["weeks"]
        bl_w = []
        w1 = [(r["m"], r["m"]["windows"][0]) for r in R if r["m"]["commit_shifts"] == 14 and r["m"]["lookahead_shifts"] == 14]
        long1 = [w["objective"] / w["hints"]["rule"] for m, w in w1 if m["budget"] >= 1800]
        short1 = [w["objective"] / w["hints"]["rule"] for m, w in w1 if m["budget"] < 1800]
        short_b = " and ".join(sorted({f"{m['budget']:,.0f} s" for m, _ in w1 if m["budget"] < 1800}))
        f1 = lambda x: f"{x:.1f}"
        wk_of = lambda grp, k, key: [r["weeks"][k][key] for r in R if r["weeks"] and r["m"]["commit_shifts"] == 14
                                     and r["m"]["lookahead_shifts"] == 14 and grp(r["m"]["budget"])]
        L_, S_ = (lambda b: b >= 1800), (lambda b: b < 1800)
        rn = lambda xs: span(min(xs), max(xs), str)
        if long1 and short1:
            bl_w.append(
                f"- **A pattern across the 14 + 14 runs, seen after the fact (not predicted):** at 1,800 s, window 1's "
                f"CP-SAT plan earns {span(min(long1), max(long1), f1)}× the rule's in-window profit at every opening "
                f"state; at {short_b} it earns {span(min(short1), max(short1), f1)}×. The 1,800 s runs then start "
                f"{rn(wk_of(L_, 1, 'releases'))} lots in week 2 (shorter budgets: {rn(wk_of(S_, 1, 'releases'))}) and "
                f"{rn(wk_of(L_, 2, 'releases'))} in week 3 ({rn(wk_of(S_, 2, 'releases'))}), and finish "
                f"{rn(wk_of(L_, 2, 'outs'))} in week 3 ({rn(wk_of(S_, 2, 'outs'))}). *Hypothesis:* with no terminal value, "
                f"more search inside a window exploits the window's end (a lot started late costs money and earns nothing "
                f"inside the window), and the committed week inherits the under-building. Why W = 7/10 are hit much harder "
                f"than W = 14 is not established.")
        fu = [r["m"] for r in R if r["m"]["warmup"] != 14 and not (r["m"]["lookahead_shifts"] == 14 and r["m"]["budget"] == 1800)]
        if fu:
            bl_w.append("- **Follow-up on the collapse** (pre-registered as RH5, RH6; §5): " + "; ".join(
                f"W = {m['warmup']} {rtag(m)}: {money(m['profit'])}, {signed(m['profit'] - m['best_rule_profit'])} vs the "
                f"best rule, backorder {money(m['terms']['backorder'])} ({'collapsed' if collapsed(m) else 'no collapse'})"
                for m in fu) + ".")
        near = near_rule(D)
        if near:
            bl_w.append(near)
        wk_table = (f"\nWeek by week, replayed in the reference sim (run `{RUNS['rolling_anatomy']}`; every replay equals "
                    f"its logged profit{'' if not an['replay_mismatches'] else ' — EXCEPT ' + str(an['replay_mismatches'])}). "
                    f"Weekly demand is {' / '.join(str(w['demand']) for w in demand)} lots.\n\n"
                    + "\"Departs by\" is the largest weekly difference in lots started from the best rule at the same "
                      "opening state.\n\n"
                    + table(["Schedule", "W", "Profit", "Lots started / week", "Departs by", "Lots finished / week",
                             "Lots shipped / week", "E busy / week", "Run"], wk_rows) + "\n\n" + figs.get("rolling", "") + "\n"
                    + rolling_caption(D) + "\n\n"
                    + "\n".join(bl_w))
    else:
        wk_table = ""
    bad = [(w["hints"]["plan+rule"], w["hints"]["rule"]) for r in R for w in r["m"]["windows"]
           if "plan+rule" in w["hints"] and w["hints"]["plan+rule"] < w["hints"]["rule"]]
    n_both = sum(1 for r in R for w in r["m"]["windows"] if "plan+rule" in w["hints"])
    worst = min(bad, key=lambda x: x[0] - x[1]) if bad else None
    hint_line = ""
    if worst:
        hint_line = (f"- Each window starts from the better of two executed schedules: the best rule from the window's "
                     f"opening state, or the previous window's plan finished by the rule. The previous plan was the worse "
                     f"start in {len(bad)} of {n_both} windows (worst {money(worst[0])} vs {money(worst[1])}): with no "
                     f"terminal value, a window's plan stops starting lots near its own end, so its look-ahead part is "
                     f"myopic.")
    return f"""### 4.7 Rolling-horizon CP-SAT and parameter settings (ALTERNATING_92)

Each window opens on the reference sim's exact state, plans commit + look-ahead (in shifts; 14 shifts = 1 week),
commits the first part and rolls; there is no terminal value, and the total budget is split equally over the
windows. "vs monolithic" compares with the 8-worker from-rule monolithic run's incumbent at the same wall time and
opening state. Cores = CPU-seconds / wall seconds (the gradient: ~1.4).

{table(['Commit + look-ahead (shifts)', 'W', 'Budget (s)', 'Workers', 'Parameters', 'Profit', '% of bound', 'vs best rule', 'vs monolithic', 'vs gradient best', 'Backorder', 'Wall (s)', 'Cores', 'Sims agree', 'Run'], rows)}

""" + "\n".join(bl) + "\n" + wk_table + ("\n" + hint_line if hint_line else "")


def lp_split(m: Dict[str, Any]) -> Dict[str, float]:
    """The LP probe's ceiling − LP gap by source, holding split into WIP and FG; plus where the holding falls."""
    t, s = m["terms"], m["gap_split"]
    wip = sum(v for k, v in t.items() if k.startswith("wip"))
    hold_wk = [sum(w["wip_cost"].values()) + w["fg_cost"] for w in m["weeks"]]
    return {"gap": m["gap"], "revenue_short": s["revenue_short"], "production_over_floor": s["production_over_floor"],
            "wip": wip, "fg": t["fg"], "hold": s["holding_wip_plus_fg"], "backorder": s["backorder"],
            "hold_share": s["holding_wip_plus_fg"] / m["gap"], "hold_wk": hold_wk,
            "hold_wk23": (hold_wk[1] + hold_wk[2]) / sum(hold_wk), "E34": [m["weeks"][2]["E_busy"], m["weeks"][3]["E_busy"]]}


def lp_rows(D) -> List[List[str]]:
    """L1-L3 of the LP-gap probe pre-registration, checked against the logged probe runs."""
    P = D["lp_probe"]
    if not P:
        return []
    S = {W: lp_split(m) for W, m in sorted(P.items())}
    l1 = {W: s["hold_share"] >= L_PRED["L1_hold_share"] and s["revenue_short"] < L_PRED["L1_other_max"]
          and s["production_over_floor"] < L_PRED["L1_other_max"] for W, s in S.items()}
    l2 = {W: min(s["E34"]) >= L_PRED["L2_E_busy"] for W, s in S.items()}
    l3 = {W: s["hold_wk23"] >= L_PRED["L3_share"] for W, s in S.items()}
    v = lambda ok: "Held" if all(ok.values()) else "**WRONG** at " + ", ".join(f"W = {W}" for W, x in ok.items() if not x)
    return [["L1", f"≥ {pct(L_PRED['L1_hold_share'], 0)} of ceiling − LP is holding cost; revenue shortfall and "
                   f"production above the floor each < {money(L_PRED['L1_other_max'])}",
             v(l1) + ": " + "; ".join(f"W = {W} holding {pct(s['hold_share'])} of {money(s['gap'], 2)}, revenue short "
                                       f"{money(s['revenue_short'], 2)}, production over floor "
                                       f"{money(s['production_over_floor'], 2)}" for W, s in S.items())],
            ["L2", f"E ≥ {pct(L_PRED['L2_E_busy'], 0)} busy in weeks 3–4 of the LP solution",
             v(l2) + ": " + "; ".join(f"W = {W} " + " / ".join(pct(x) for x in s["E34"]) for W, s in S.items())],
            ["L3", f"≥ {pct(L_PRED['L3_share'], 0)} of the holding cost in weeks 2–3",
             v(l3) + ": " + "; ".join(f"W = {W} {pct(s['hold_wk23'])}" for W, s in S.items())]]


def section_lp_probe(D) -> str:
    P = D["lp_probe"]
    rows = []
    for W, m in sorted(P.items()):
        s = lp_split(m)
        rows.append([W, money(m["ceiling"]["ceiling"], 2), money(m["lp"]["bound"], 2), money(s["gap"], 2),
                     money(s["revenue_short"], 2), money(s["production_over_floor"], 2), money(s["wip"], 2),
                     money(s["fg"], 2), money(s["backorder"], 2), pct(m["fractional_share"]), f"`{RUNS['lp_probe'][W][:15]}`"])
    W0 = max(P)
    m0 = P[W0]
    wrows = [[w["week"], pct(w["E_busy"]), pct(w["AB_busy"]), f"{w['released']:.1f}", f"{w['outs']:.1f}",
              f"{w['shipped']:.1f}", money(sum(w["wip_cost"].values()), 2), money(w["fg_cost"], 2)] for w in m0["weeks"]]
    S = {W: lp_split(m) for W, m in P.items()}
    return f"""### 4.8 Where the LP bound sits below the ceiling (ALTERNATING_92)

The LP relaxation's optimum (HiGHS interior point; every start, batch and setup variable continuous), split into
the model's cost terms (`lp_probe.py`, one run per opening state). The ceiling ships all demand at the production
cost floor and holds nothing, so ceiling − LP = revenue short + production above the floor + holding + backorder.

{table(['W', 'Ceiling', 'LP bound', 'Ceiling − LP', 'Revenue short', 'Production over floor', 'WIP holding', 'FG holding', 'Backorder', 'Fractional starts', 'Run'], rows)}

The LP solution at W = {W0}, by week:

{table(['Week', 'E busy', 'A/B busy', 'Lots started', 'Lots finished', 'Shipped', 'WIP cost', 'FG cost'], wrows)}

- Holding is {span(min(s['hold_share'] for s in S.values()), max(s['hold_share'] for s in S.values()), pct)} of the gap at W = {', '.join(map(str, sorted(S)))}; {span(min(s['hold_wk23'] for s in S.values()), max(s['hold_wk23'] for s in S.values()), pct)} of the holding cost falls in weeks 2–3.
- "Fractional starts" is the share of start variables that are positive and not whole in the LP point."""


def departure(wk, rule_wk) -> int:
    """Largest weekly difference in lots started from the best rule's schedule."""
    return max(abs(a["releases"] - b["releases"]) for a, b in zip(wk, rule_wk))


def _wk_row(name: str, W: int, ms: Dict[str, Any], run: str = "", dev: Optional[int] = None) -> List[str]:
    wk = ms["weeks"]
    j = lambda key: " / ".join(str(w[key]) for w in wk)
    return [name, W, money(ms["profit"]), j("releases"), "" if dev is None else dev, j("outs"), j("shipped"),
            " / ".join(f"{w['E_busy']:.0%}" for w in wk), f"`{run[:15]}`" if run else ""]


P1_PRED = {"after_W": 3, "every_max": 0.01, "rho_min": 0.95}    # the warm-up pre-registration (plan §2.7.2, P1): "every
                                                                 # rule's window profit moves by < 1% and the ranking holds"
TOP_K = 20                                                         # post-hoc cut for the near-best ranking (not pre-registered)


def p1_check(D) -> Dict[str, Any]:
    """P1 of the warm-up pre-registration, computed from the warm-up run (its metrics and saved per-rule profits)."""
    wu = D["warmup"]["part1"]
    Ws = [r["W"] for r in next(iter(wu.values()))]
    prof = np.load(RUNS_DIR / RUNS["warmup"] / "series.npz")
    out = {}
    for pat, rows in wu.items():
        after = [r for r in rows if P1_PRED["after_W"] <= r["W"] < Ws[-1]]
        a = prof[f"p1_{pat}_profits"]
        ref = a[-1]
        top = np.argsort(-ref)[:TOP_K]
        idx = [i for i, w in enumerate(Ws) if P1_PRED["after_W"] <= w < Ws[-1]]
        from tensorfab.minifab.long_horizon_probe import rank_corr
        out[pat] = {"median_max": max(r["median_rel_diff"] for r in after),
                    "every_max": max(r["max_rel_diff"] for r in after),
                    "rho_lo": min(r["rank_corr"] for r in after),
                    "swing_max": float(max(np.abs(a[i] - ref).max() for i in idx)),
                    "top_rho": (min(rank_corr(a[i][top], ref[top]) for i in idx),
                                max(rank_corr(a[i][top], ref[top]) for i in idx)),
                    "same_best": sum(r["best"] == rows[-1]["best"] for r in rows), "n": len(rows),
                    "settled": next((r["W"] for r in rows if all(x["max_rel_diff"] < 1e-9 for x in rows if x["W"] >= r["W"])), None)}
    out["_W"] = (P1_PRED["after_W"], Ws[-2], Ws[-1])
    return out


def p1_row(D) -> List[str]:
    c = p1_check(D)
    pats = [k for k in c if not k.startswith("_")]
    every_ok = {p: c[p]["every_max"] < P1_PRED["every_max"] for p in pats}
    rho_ok = {p: c[p]["rho_lo"] >= P1_PRED["rho_min"] for p in pats}
    lo, hi, ref = c["_W"]
    oks = list(every_ok.values()) + list(rho_ok.values())
    v = "Held" if all(oks) else "**WRONG**" if not any(oks) else "**WRONG** in part"
    return ["P1", f"Warm-up: for W ≥ {lo} every rule's profit moves < {pct(P1_PRED['every_max'], 0)} and the ranking holds "
                  f"(ρ ≥ {P1_PRED['rho_min']:.2f}) against W = {ref}",
            f"{v}: for W = {lo}–{hi} the largest single-rule move was "
            + ", ".join(f"{pct(c[p]['every_max'], 0)} of that rule's profit, up to {money(c[p]['swing_max'])} ({p})" for p in pats)
            + "; the ranking's ρ fell to " + ", ".join(f"{c[p]['rho_lo']:.2f} ({p})" for p in pats)
            + ". Only the median rule stayed within 1% (" + ", ".join(f"{pct(c[p]['median_max'], 2)}" for p in pats) + ")"]


def ledger_rows(D) -> List[List[str]]:
    """Every pre-registered prediction of the demand study with its verdict (P, R, C written by hand at the time;
    Q, RH, L checked mechanically against the runs). Shared with experiment_register."""
    rows = [p1_row(D),
        ["P2", "Gated rules beat push by ≥ 5% on both patterns", "Held"],
        ["P3", "Gradient anatomy: revenue dominates; revenue gradient at the end", "Half wrong: no end-of-window cliff"],
        ["P4", "Single-flip prediction above the bar around random scores", "Wrong, pessimistically: barely above the bar"],
        ["P5", "Cold gradient > 5% below the best rule", "Wrong, optimistically: it beat the best rule on ALTERNATING_92"],
        ["R1", "ALTERNATING_92: gradient beats the best rule in ≥ 5/6 cells", "Held (6/6)"],
        ["R2–R4", "Other patterns: gradient below the best rule", "Held (0/18 wins)"],
        ["R5–R6", "Reference agreement; determinism", "Held"],
        ["C1", "CP-SAT 600 s beats the gradient's best seed", "Wrong: it never reached it, even at 1,800 s"],
        ["C2", "CP-SAT's 600 s bound weaker than the ceiling", "Held (the LP bound was needed)"],
        ["C3", "At the gradient's wall time CP-SAT is below the gradient's median", "Held"],
    ]
    rep = replication(D)
    if rep:
        def verdict(key, detail):
            bad = [f"W = {W}" for W, r in rep.items() if not r[key]]
            return ("Held" if not bad else "**WRONG** at " + ", ".join(bad)) + ": " + detail

        rows += [["Q1", "W = 7, 10: CP-SAT from the rule stays below the gradient's best seed after 1,800 s",
                  verdict("q1", ", ".join(f"W = {W} CP-SAT {signed(r['cp_minus_g'])}" for W, r in rep.items()))],
                 ["Q2", f"Hinted with the gradient, CP-SAT adds {pct(Q_PRED['Q2_lo'])} to {pct(Q_PRED['Q2_hi'])} in 600 s",
                  verdict("q2", ", ".join(f"W = {W} {pct(r['gain'], 2)}" for W, r in rep.items()))],
                 ["Q3", f"LP bound within {money(Q_PRED['Q3_max_gap'])} of the ceiling",
                  verdict("q3", ", ".join(f"W = {W} {money(r['lp_gap'], 2)} below" for W, r in rep.items()))],
                 ["Q4", f"Gradient's best seed ≥ {pct(Q_PRED['Q4_min_share'])} of the LP bound",
                  verdict("q4", ", ".join(f"W = {W} {pct(r['share'], 2)}" for W, r in rep.items()))],
                 ["Q5", "Seeds 0–1 reproduce the robustness run to the cent; all schedules agree across the three "
                        f"scorers; mean load during each solve ≤ workers + {Q_PRED['Q5_load_slack']}",
                  verdict("q5", "; ".join(f"W = {W} seeds reproduce {'yes' if r['rep'] else 'NO'} (max diff "
                                          f"{money(r['rep_diff'], 2)}), agree {'yes' if r['agree'] else 'NO'}, load "
                                          f"{'/'.join(str(x) for x in r['loads'])} on {r['workers']} workers"
                                          for W, r in rep.items()))]]
    rows += rh_rows(D)
    rows += lp_rows(D)
    return rows


def ledger_decisions(D) -> str:
    """The replication and rolling decision rules, applied."""
    rep = replication(D)
    dec = ""
    if rep:
        lost = [W for W, r in rep.items() if not r["q1"]]
        dec = ("\n*Replication decision rule:* " + (
            f"CP-SAT from the rule beat the gradient at W = {', '.join(map(str, lost))}, so \"the gradient beats "
            "CP-SAT\" is withdrawn as specific to W = 14." if lost else
            "CP-SAT from the rule beat the gradient's best seed at neither W = 7 nor W = 10, so \"the gradient beats "
            "monolithic CP-SAT from the rule\" stands at all three opening states tested; the margins are in §4.5.") + "\n")
    dec += rolling_decision(D)
    return dec


def section_ledger(D) -> str:
    return f"""## 5. Prediction ledger

Every prediction was written into the plan (§2.7.2) before its run. Verdicts:

{table(['', 'Prediction', 'Verdict'], ledger_rows(D))}
{ledger_decisions(D)}"""


def rh_rows(D) -> List[List[str]]:
    """RH1-RH4 of the rolling-horizon pre-registration, checked against the logged rolling runs."""
    base = [r["m"] for r in D["rolling"] if r["m"]["warmup"] == 14 and r["m"]["budget"] == 1800
            and r["m"]["workers"] == 8 and not r["m"]["cp_params"]]
    if not base:
        return []
    M = D["margins"].get(14, {})
    mono = mono_at(D, 14, 1800)
    g = M.get("g")
    tag = lambda m: f"{m['commit_shifts']}+{m['lookahead_shifts']}"
    out = []
    one = [m for m in base if m["commit_shifts"] == 14 and m["lookahead_shifts"] == 14]
    if one:
        m = one[0]
        out.append(["RH1", "Commit 1 + look-ahead 1 week ends below the best rule",
                    ("Held" if m["profit"] < m["best_rule_profit"] else "**WRONG**")
                    + f": {money(m['profit'])}, {signed(m['profit'] - m['best_rule_profit'])} vs the best rule"])
    two = [m for m in base if m["lookahead_shifts"] == 28]
    if two:
        w2 = [m["profit"] > mono for m in two]
        out.append(["RH2", f"2-week look-ahead beats monolithic CP-SAT from the rule at equal budget ({money(mono)})",
                    ("Held" if all(w2) else "**WRONG**" if not any(w2) else "Mixed") + ": "
                    + ", ".join(f"{tag(m)} {signed(m['profit'] - mono)}" for m in two)])
        w3 = [m["profit"] > g for m in two]
        out.append(["RH3", f"2-week look-ahead beats the gradient's best seed ({money(g)})",
                    ("Held" if all(w3) else "**WRONG**" if not any(w3) else "Mixed") + ": "
                    + ", ".join(f"{tag(m)} {signed(m['profit'] - g)}" for m in two)])
    var = [r["m"] for r in D["rolling"] if r["m"]["warmup"] == 14 and r["m"]["budget"] == 1800
           and (r["m"]["workers"] != 8 or r["m"]["cp_params"])]
    if var:
        cells = []
        for m in var:
            ref = [b for b in base if tag(b) == tag(m)]
            if ref:
                d = (m["profit"] - ref[0]["profit"]) / ref[0]["profit"]
                cells.append((abs(d) <= RH_PRED["RH4_max_move"],
                              f"{tag(m)} {'16 workers' if m['workers'] != 8 else m['cp_params']} {spct(d)}"))
        if cells:
            out.append(["RH4", f"Neither parameter setting moves the rolling result by more than {pct(RH_PRED['RH4_max_move'])}",
                        ("Held" if all(c[0] for c in cells) else "**WRONG**") + ": " + ", ".join(c[1] for c in cells)])
    thr = money(RH_PRED["collapse_backorder"])
    desc = lambda m: (f"W = {m['warmup']} {money(m['profit'])} ({signed(m['profit'] - m['best_rule_profit'])} vs the best "
                      f"rule, backorder {money(m['terms']['backorder'])})")
    for key, text, pick, need in (
            ("RH5", f"W = 7 and 10, commit 1 + look-ahead 2 weeks: no collapse (backorder < {thr}, above the best rule)",
             lambda m: m["warmup"] in (7, 10) and m["commit_shifts"] == 14 and m["lookahead_shifts"] == 28
             and m["budget"] == 1800, 2),
            ("RH6", f"W = 7, commit 1 + look-ahead 1 week at 600 s: no collapse (backorder < {thr}, above the best rule)",
             lambda m: m["warmup"] == 7 and m["commit_shifts"] == 14 and m["lookahead_shifts"] == 14
             and m["budget"] == 600, 1)):
        ms = [r["m"] for r in D["rolling"] if is_default(r["m"]) and pick(r["m"])]
        if ms:
            ok = [not collapsed(m) for m in ms]
            v = "Held" if all(ok) else "**WRONG**" if not any(ok) else "**WRONG** in part"
            out.append([key, text, v + ("" if len(ms) >= need else " (incomplete)") + ": " + "; ".join(desc(m) for m in ms)])
    return out


def rolling_decision(D) -> str:
    """The rolling pre-registration's decision rule: does any CP-SAT variant started from the rule, within 1,800 s,
    beat the gradient's best seed at W = 14 and again at W = 7 and 10?"""
    if not D["rolling"]:
        return ""
    best = {}
    for W, M in D["margins"].items():
        cands = [("monolithic", mono_at(D, W, 1800))] + [(f"rolling {rtag(r['m'])}", r["m"]["profit"]) for r in D["rolling"]
                                                         if r["m"]["warmup"] == W and r["m"]["budget"] <= 1800]
        cands = [c for c in cands if c[1] is not None]
        best[W] = (max(cands, key=lambda c: c[1]), M["g"])
    beat = {W: b[0][1] > b[1] for W, b in best.items()}
    detail = ("Best CP-SAT from the rule within 1,800 s against the gradient's best seed: "
              + "; ".join(f"W = {W} {money(b[0][1])}, {b[0][0]}, against {money(b[1])}" for W, b in sorted(best.items())) + ".")
    if all(beat.values()):
        return (f"\n*Rolling decision rule:* a CP-SAT variant from the rule beat the gradient's best seed within 1,800 s "
                f"at every opening state, so the claim becomes \"a well-configured CP-SAT beats the gradient\". {detail}\n")
    return (f"\n*Rolling decision rule:* no CP-SAT variant started from the rule beat the gradient's best seed within "
            f"1,800 s at {'W = 14' if not beat.get(14, False) else ', '.join(f'W = {W}' for W, x in beat.items() if not x)}, "
            f"so \"the gradient beats CP-SAT\" stands against the stronger baseline, for this one pattern. {detail}\n")


def replication(D) -> Dict[int, Dict[str, Any]]:
    """Q1-Q5 of the replication pre-registration, checked against the logged runs."""
    rob = {c["W"]: c for c in D["robust"]["ALTERNATING_92"]}
    out = {}
    for W, d in D["margins"].items():
        if W == 14:
            continue
        e = D["cpsat"][W]
        new = {s["seed"]: s["profit"] for s in e["grad_seeds"]}
        diffs = [abs(new[s["seed"]] - s["profit"]) for s in rob[W]["seeds"] if s["seed"] in new]
        runs = e["rule_runs"] + ([e["grad_run"]] if "grad_run" in e else [])
        loads = [x["m"]["load"]["load_mean"] for x in runs]
        workers = sorted({x["p"].get("workers") for x in runs})
        r = {"cp_minus_g": d["cp_rule"] - d["g"], "q1": d["cp_rule"] < d["g"],
             "gain": d.get("cp_grad_gain"), "lp_gap": d["ceiling"] - d["lp"], "share": d["g"] / d["lp"],
             "rep_diff": max(diffs) if diffs else float("nan"), "rep": bool(diffs) and max(diffs) < 0.005,
             "agree": all(x["m"].get("all_three_sims_agree") for x in runs), "loads": loads,
             "workers": "/".join(map(str, workers))}
        r["q2"] = r["gain"] is not None and Q_PRED["Q2_lo"] <= r["gain"] <= Q_PRED["Q2_hi"]
        r["q3"] = r["lp_gap"] <= Q_PRED["Q3_max_gap"]
        r["q4"] = r["share"] >= Q_PRED["Q4_min_share"]
        r["q5"] = r["rep"] and r["agree"] and all(x["m"]["load"]["load_mean"] <= x["p"]["workers"] + Q_PRED["Q5_load_slack"]
                                                  for x in runs)
        out[W] = r
    return out


def obs6(D, rel, lp_gaps) -> str:
    head = (f"6. **The certified gap is still a few percent.** The best known schedules are {pct(min(rel))}–{pct(max(rel))} "
            f"below the LP bound, which is only {span(min(lp_gaps), max(lp_gaps), lambda x: money(x, 2))} under the hand "
            f"ceiling at every opening state.")
    P = D["lp_probe"]
    if not P:
        return (head + " *Hypothesis, not checked:* that near-constant amount is the holding cost of the build-ahead that "
                "E's capacity forces even when lots and E time can be split, which depends on the demand, not on the "
                "opening state. Decomposing the LP solution into cost terms would settle it.")
    S = {W: lp_split(m) for W, m in sorted(P.items())}
    l1 = lp_rows(D)[0][2].startswith("Held")
    W0 = max(P)
    s0, t0 = S[W0], P[W0]["terms"]
    E = [w["E_busy"] for w in P[W0]["weeks"]]
    fr = [P[W]["fractional_share"] for W in S]
    where = sorted(((k, v) for k, v in t0.items() if k.startswith("wip") or k == "fg"), key=lambda kv: -kv[1])[:3]
    if l1:
        return (head + f" **That distance is explained (§4.8): it is holding cost** — "
                f"{span(min(s['hold_share'] for s in S.values()), max(s['hold_share'] for s in S.values()), pct)} of it at "
                f"W = {', '.join(map(str, S))}. The LP ships every lot on time at the production-cost floor and pays only "
                f"to hold the build-ahead that E's capacity forces: at W = {W0}, E is "
                f"{' / '.join(pct(x, 0) for x in E)} busy in weeks 1–4 of its solution, and the holding sits at "
                + ", ".join(f"{'finished goods' if k == 'fg' else k.replace('wip ', '')} {money(v, 2)}" for k, v in where)
                + f". So the LP carries E's capacity as divisible time, as hypothesised; what it relaxes is integrality "
                f"({span(min(fr), max(fr), pct)} of its start variables are fractional: split lots, part batches, part "
                f"setups). The few percent between the LP and the best schedules is integrality plus whatever the solvers "
                f"miss; how it splits is not shown.")
    big = max(((k, S[W0][k]) for k in ("revenue_short", "production_over_floor", "hold", "backorder")), key=lambda kv: kv[1])
    return (head + f" The decomposition (§4.8) does not support the holding hypothesis: at W = {W0} the largest part of "
            f"the distance is {big[0].replace('_', ' ')} ({money(big[1], 2)} of {money(s0['gap'], 2)}).")


def obs8(D) -> str:
    R = D["rolling"]
    if not R or 14 not in D["margins"]:
        return ""
    mono, g = mono_at(D, 14, 1800), D["margins"][14]["g"]
    r14 = [r["m"] for r in R if r["m"]["warmup"] == 14 and r["m"]["budget"] == 1800]
    hi = max(m["profit"] for m in r14)
    lo = min(m["profit"] for m in r14)
    txt = (f"8. **A stronger CP-SAT did not change the comparison, and rolling without a terminal value is fragile.** "
           f"At W = 14 the {len(r14)} rolling runs at 1,800 s ended at {span(lo, hi, money)}, "
           f"{'all below' if hi <= mono else 'against'} monolithic CP-SAT from the rule ({money(mono)}); the best is "
           f"{signed(hi - g)} against the gradient's best seed. At 30 minutes "
           f"CP-SAT on this model is limited by search more than by how far it can see: at W = 14 a longer look-ahead "
           f"made it {'worse' if all(m['profit'] < hi for m in r14 if m['lookahead_shifts'] == 28) else 'no better'}, and "
           f"windows that hold the 124-lot weeks end far from their own bounds.")
    col = [r["m"] for r in R if r["m"]["warmup"] != 14 and r["m"]["commit_shifts"] == 14
           and r["m"]["lookahead_shifts"] == 14 and r["m"]["budget"] == 1800 and is_default(r["m"])]
    if col:
        txt += (" The 14 + 14 configuration, best at W = 14, ends "
                + " and ".join(f"{signed(m['profit'] - m['best_rule_profit'])} vs the best rule at W = {m['warmup']} "
                               f"({money(m['terms']['backorder'])} of backorder)" for m in col) + ".")
    f5 = [r["m"] for r in R if is_default(r["m"]) and r["m"]["warmup"] in (7, 10) and r["m"]["lookahead_shifts"] == 28]
    f6 = [r["m"] for r in R if is_default(r["m"]) and r["m"]["warmup"] == 7 and r["m"]["lookahead_shifts"] == 14
          and r["m"]["budget"] == 600]
    ok5 = [m for m in f5 if not collapsed(m)]
    ok6 = [m for m in f6 if not collapsed(m)]
    d = lambda ms: ", ".join(f"W = {m['warmup']} {signed(m['profit'] - m['best_rule_profit'])} vs the best rule" for m in ms)
    if f5:
        if len(ok5) == len(f5):
            two = sorted([r["m"] for r in R if is_default(r["m"]) and r["m"]["commit_shifts"] == 14
                          and r["m"]["lookahead_shifts"] == 28 and r["m"]["budget"] == 1800], key=lambda m: m["warmup"])
            vm = ", ".join(f"{signed(m['profit'] - mono_at(D, m['warmup'], 1800))} at W = {m['warmup']}" for m in two
                           if mono_at(D, m["warmup"], 1800) is not None)
            txt += (f" With a 2-week look-ahead neither W = 7 nor W = 10 collapses ({d(f5)}), so the 1-week look-ahead "
                    f"is fragile: its W = 14 result does not carry over. The 2-week look-ahead is the robust rolling "
                    f"setting, but it stays on the rule's weekly plan (§4.7) and ends below monolithic CP-SAT from the "
                    f"rule at every opening state ({vm}).")
        elif not ok5:
            txt += f" A 2-week look-ahead does not prevent it ({d(f5)})."
        else:
            txt += f" A 2-week look-ahead prevents it only in part ({d(f5)})."
    if f6:
        if ok6:
            txt += (f" With 600 s instead of 1,800 s the 14 + 14 configuration does not collapse at W = 7 ({d(f6)}): less "
                    f"search, less damage. One test supports the hypothesis that search exploits the window's end; a "
                    f"terminal value is the untested fix.")
        else:
            txt += f" Less search (600 s) does not prevent it either ({d(f6)})."
    if f5 and f6 and not ok5 and not ok6:
        txt += " Rolling CP-SAT without a terminal value is unreliable at W = 7/10, cause unknown."
    return txt


def section_observations(D) -> str:
    M = D["margins"]
    Ws = sorted(M)
    gw = float(np.median([D["cpsat"][W]["grad_wall"] for W in Ws]))
    fb = [D["cpsat"][W]["grad_run"]["m"].get("first_beats_gradient_best_s") for W in Ws if "grad_run" in D["cpsat"][W]]
    fb = [x for x in fb if x is not None]
    gains = [M[W]["cp_grad_gain"] for W in Ws if "cp_grad_gain" in M[W]]
    at_g = {W: at_time(max(D["cpsat"][W]["rule_runs"], key=lambda x: x["m"]["wall"])["curve"], D["cpsat"][W]["grad_wall"])
            for W in Ws}
    order = {W: tuple(k for k, _ in sorted({"Commander": D["cpsat"][W]["commander"], "best rule": M[W]["best_rule"],
                                            "CP-SAT from the rule (1,800 s)": M[W]["cp_rule"],
                                            "gradient (best seed)": M[W]["g"],
                                            "gradient → CP-SAT": M[W].get("cp_grad", float("-inf"))}.items(),
                                           key=lambda kv: kv[1])) for W in Ws}
    same = len(set(order.values())) == 1
    lp_gaps = [M[W]["ceiling"] - M[W]["lp"] for W in Ws if M[W].get("lp")]
    rel = [1 - M[W]["best_known"] / M[W]["ub"] for W in Ws]
    thin = min(Ws, key=lambda W: M[W]["grad_minus_cp"])
    F = facts(D)
    behind = ", ".join(f"{money(M[W]['grad_minus_cp'])} (W = {W})" for W in Ws)
    moved = ", ".join(f"{signed(at_g[W] - M[W]['best_rule'])} (W = {W})" for W in Ws)
    rr14 = sorted(D["cpsat"][14]["rule_runs"], key=lambda x: x["m"]["wall"])
    spread = ""
    if len(rr14) >= 2:
        v = [at_time(x["curve"], 600) for x in rr14]
        spread = (f" Two independent from-rule runs at W = 14 stood at {' and '.join(money(x, 2) for x in v)} after "
                  f"600 s, a spread of {money(max(v) - min(v), 2)}. That is small, but it was measured once, at 600 s; "
                  f"whether a {money(M[thin]['grad_minus_cp'])} margin survives more CP-SAT runs is untested.")
    if same:
        ordering = ("7. **The ordering of the methods is the same at every opening state:** "
                    + " < ".join(order[Ws[0]]) + ". The opening state moves the numbers by a few hundred dollars "
                    "(and changes which rule is best), not the ranking.")
    else:
        ordering = "7. **The ordering of the methods changes with the opening state:** " + "; ".join(
            f"W = {W}: " + " < ".join(v) for W, v in order.items()) + "."
    try:
        import subprocess
        q = lambda k: subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        mac = f"one Mac ({q('machdep.cpu.brand_string')}, {q('hw.perflevel0.physicalcpu')} performance + {q('hw.perflevel1.physicalcpu')} efficiency cores)"
    except Exception:  # noqa: BLE001
        mac = "one Mac"
    cpu_line = ("the gradient ran in one process (CPU time per seed in §1)" if D["cpu"] else
                "the gradient ran in one process whose CPU time was not measured (JAX may use several threads)")
    cp_tested = ("Tested: monolithic (default parameters) and rolling-horizon CP-SAT (three commit/look-ahead settings, "
                 "16 workers, `linearization_level: 2`, budgets 90–1,800 s; §4.7)." if D["rolling"] else
                 "Tested: monolithic, default parameters.")
    lp_line = ("How the few percent between the LP bound and the best schedule splits into bound slack (integrality: "
               "whole lots, batches, setups) and profit the solvers miss is not shown." if D["lp_probe"] else
               "Why the LP bound sits a near-constant distance under the ceiling has not been diagnosed (its solution "
               "was not decomposed into cost terms); §6 gives an unchecked hypothesis.")
    return f"""## 6. Observations and what they mean

1. **Mini-Fab is not an easier problem than SimpleFab; the baseline is stronger.** Same structure (weekly lumps, due
   a week later, flow time a small fraction of a week, deterministic) and the same weekly load profile on
   ALTERNATING_92. SimpleFab was only ever compared against push (Commander) and PPO. A demand-gated release rule,
   which SimpleFab never had, closes almost the whole gap wherever weekly demand fits weekly capacity.
   *Untested implication:* SimpleFab's PPO margins on UNIFORM and ALTERNATING_50 may be over a straw man.
2. **The only pattern with something to optimise is the one that forces build-ahead.** When some weeks need more
   than capacity, the question becomes when to build and where to hold the stock, and SimpleFab's prices make
   half-finished WIP {times(F['ratio'])} cheaper to hold than finished goods. Rules don't exploit that; the gradient and CP-SAT do.
3. **On that pattern the gradient beats both the rules and monolithic CP-SAT at every opening state tested, by
   margins that vary a lot.** Started from the best rule, 30 minutes of CP-SAT on 8 workers end {behind} behind the
   gradient's best of 3 seeds (~{gw:.0f} s each, ~{3 * gw:.0f} s in all). The seeds themselves spread by
   {', '.join(f"{money(max(D['cpsat'][W]['grad']) - min(D['cpsat'][W]['grad']))} (W = {W})" for W in Ws)}, so a single
   gradient run is a weaker claim: its median {'beats' if all(M[W]['g_med'] > M[W]['cp_rule'] for W in Ws) else 'does not beat'}
   CP-SAT at every state. At W = {thin} the best-seed margin is {pct(M[thin]['grad_minus_cp'] / M[thin]['g'], 2)}.{spread} The robust part of the claim is about time: at the
   gradient's wall time, CP-SAT from the rule has moved only {moved} off its hint.
4. **The gradient's schedule is near-optimal, not optimal.** Started from it, CP-SAT improves it within
   {span(min(fb), max(fb), lambda x: f"{x:.0f}")} s and by {span(min(gains), max(gains), lambda x: pct(x, 2))} in 10 minutes. Gradient → CP-SAT is
   the best pipeline found at every opening state.
5. **Local gradient quality does not predict optimisation quality.** The flip test says the gradient is barely
   informative; Adam with restarts still finds the best schedules we have.
{obs6(D, rel, lp_gaps)}
{ordering}
{obs8(D)}

## 7. What is not shown

- One pattern carries the main result, from {len(Ws)} opening states, with one CP-SAT run per configuration and state
  (W = 14 has two from-rule runs of different length).
- The CP-SAT baseline is one time-indexed formulation. {cp_tested} Not tested: a terminal value or any other
  coupling between rolling windows, an interval model, other parameters, and repeat runs of any configuration
  (CP-SAT with several workers is not deterministic, so each number is one draw).
- The gradient's schedule is open-loop and tailored to one known future; the rules react. Same deterministic
  planning setting as CP-SAT, but not robustness to disturbances.
- Wall-time comparisons are on {mac}; {cpu_line}; CP-SAT used 8 worker threads for its whole budget (16 in one run).
- {lp_line}
"""


def command(run: str) -> str:
    """The exact command that produced a run, rebuilt from its recorded arguments."""
    import shlex
    name = run.split("_", 1)[1].split("-")[0]               # e.g. minifab_demand_cpsat
    parts = ["python", "-m", "tensorfab.minifab." + name[len("minifab_"):]]
    for k, v in params(run).items():
        flag = "--" + k.replace("_", "-")
        if v is None or v == "" or v is False:
            continue
        if v is True:
            parts.append(flag)
        elif isinstance(v, list):
            parts += [flag] + [shlex.quote(str(x)) for x in v]
        else:
            parts += [flag, shlex.quote(str(v))]
    return "`" + " ".join(parts) + "`"


def section_repro(D) -> str:
    R = [("Warm-up study", RUNS["warmup"]), ("Rule grid, flip test, first gradient", RUNS["probe"])]
    R += [(f"Robustness, {pat}", r) for pat, r in RUNS["robust"].items()]
    R += [("Load measurement", RUNS["load"])]
    for W in sorted(RUNS["grad"]):
        R.append((f"Gradient seeds, W = {W}", RUNS["grad"][W]))
    if RUNS["cpu"]:
        R.append(("Gradient CPU time (W = 14 seeds re-run)", RUNS["cpu"]))
    for W in sorted(RUNS["cpsat_rule"]):
        for r in RUNS["cpsat_rule"][W]:
            m = metrics(r) or {}
            R.append((f"CP-SAT from the rule, W = {W}" + (" (+ LP bound)" if m.get("lp") else ""), r))
    for W in sorted(RUNS["cpsat_grad"]):
        R.append((f"CP-SAT from the gradient, W = {W}", RUNS["cpsat_grad"][W]))
    for W in sorted(RUNS["lp"]):
        R.append((f"LP bound, W = {W}", RUNS["lp"][W]))
    R.append(("LP by HiGHS simplex (no answer)", RUNS["lp_simplex_failed"]))
    for r in RUNS["rolling"]:
        m = metrics(r)
        R.append((f"Rolling-horizon CP-SAT, W = {m['warmup']}, {rtag(m)}" if m else "Rolling-horizon CP-SAT", r))
    if RUNS["rolling_anatomy"]:
        R.append(("Rolling schedules replayed week by week", RUNS["rolling_anatomy"]))
    for W in sorted(RUNS["lp_probe"]):
        R.append((f"LP optimum split into cost terms, W = {W}", RUNS["lp_probe"][W]))
    if RUNS["gates"]:
        R.append(("All verification suites", RUNS["gates"]))
    rows = [[what, f"`{r}`", command(r)] for what, r in R]
    return f"""## 8. Reproduction

Run directories are under `tensorfab/runs/` (each has the code's git state, parameters, full log and metrics).
Commands are rebuilt from each run's recorded arguments. This note is regenerated by
`python -m tensorfab.minifab.demand_writeup`. Run `20261111-210441` holds UNIFORM only: three other patterns
launched in the same second overwrote each other there and were re-run as `20261111-211520` (and `-2`, `-3`)
with identical numbers.

{table(['What', 'Run', 'Command'], rows)}
"""


def build(out_dir: Path) -> Path:
    D = load_all()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs = {}
    plots = [("load", fig_load), ("robust", fig_robust), ("anytime", fig_anytime), ("anatomy", fig_anatomy)]
    if D["anatomy"]:
        plots.append(("rolling", fig_rolling))
    for name, fn in plots:
        f = fig_dir / f"demand_{name}.png"
        fn(D, f)
        figs[name] = f"![[demand_{name}.png]]"
    M, rep = D["margins"], replication(D)
    F = facts(D)
    Ws = sorted(M)
    thin = min(Ws, key=lambda W: M[W]["grad_minus_cp"])
    misses = [f"{k} ({v.split(':')[0].replace('**', '')}; {t[0].lower() + t[1:]})" for k, t, v in ledger_rows(D)
              if k.startswith("P") and not v.startswith("Held")]
    misses.append("C1 (CP-SAT from the best rule would pass the gradient within 600 s; at W = 14 it had not after "
                  f"{M[14]['cp_rule_wall']:,.0f} s)")
    names = {"q1": "Q1", "q2": "Q2", "q3": "Q3", "q4": "Q4", "q5": "Q5"}
    for k, label in names.items():
        bad = [W for W, r in rep.items() if not r[k]]
        if bad:
            extra = (f": the gradient reached {', '.join(pct(rep[W]['share'], 2) for W in bad)} of the LP bound "
                     f"against ≥ {pct(Q_PRED['Q4_min_share'])} predicted" if k == "q4" else "")
            misses.append(f"{label} at W = {', '.join(map(str, bad))}{extra}")
    for key, text, verdict in rh_rows(D) + lp_rows(D):
        if "WRONG" in verdict:
            misses.append(f"{key} — {text[0].lower() + text[1:]}: {verdict.split(': ', 1)[1]}")
    roll = ""
    if D["rolling"]:
        r14 = [r["m"] for r in D["rolling"] if r["m"]["warmup"] == 14 and r["m"]["budget"] <= 1800]
        b = max(r14, key=lambda m: m["profit"])
        above = [r["m"] for r in D["rolling"] if mono_at(D, r["m"]["warmup"], r["m"]["budget"]) is not None
                 and r["m"]["profit"] > mono_at(D, r["m"]["warmup"], r["m"]["budget"])]
        vs_mono = ("never beat monolithic CP-SAT from the rule at the same wall time" if not above else
                   f"beat monolithic CP-SAT from the rule at the same wall time in {len(above)} of {len(D['rolling'])} runs ("
                   + ", ".join(f"W = {m['warmup']} {rtag(m)}" for m in above) + ")")
        roll = (f"\n- **A stronger CP-SAT did not change this.** Rolling-horizon CP-SAT ({len(D['rolling'])} runs: commit and "
                f"look-ahead length, 16 workers, `linearization_level: 2`, budgets 90–1,800 s) {vs_mono}; "
                f"its best at W = 14 is {money(b['profit'])} (monolithic {money(mono_at(D, 14, 1800))}), "
                f"{signed(b['profit'] - M[14]['g'])} against the "
                f"gradient's best seed. Without a terminal value it is fragile: the configuration best at W = 14 ends "
                + ", ".join(f"{signed(r['m']['profit'] - r['m']['best_rule_profit'])} vs the best rule at W = {r['m']['warmup']}"
                            for r in D["rolling"] if r["m"]["warmup"] != 14 and r["m"]["lookahead_shifts"] == 14
                            and r["m"]["budget"] == 1800 and is_default(r["m"])) + ".")
        ok = [r["m"] for r in D["rolling"] if r["m"]["warmup"] != 14 and not collapsed(r["m"])]
        if ok:
            roll += (" A 2-week look-ahead or a 600 s budget avoided the collapse at W = "
                     + ", ".join(map(str, sorted({m['warmup'] for m in ok}))) + ", but those schedules stay on the rule's "
                     f"weekly plan and gain {span(min(m['profit'] - m['best_rule_profit'] for m in ok), max(m['profit'] - m['best_rule_profit'] for m in ok), signed)} "
                     "over it (§4.7).")
    lpb = ""
    if D["lp_probe"] and lp_rows(D)[0][2].startswith("Held"):
        S = {W: lp_split(m) for W, m in D["lp_probe"].items()}
        lpb = (f" The LP's distance to the ceiling is holding cost ({span(min(s['hold_share'] for s in S.values()), max(s['hold_share'] for s in S.values()), pct)} of it, §4.8): "
               f"the bound carries E's capacity but relaxes whole lots, batches and setups.")
    mb = M[thin].get("med_beaten_s")
    med_note = f", and there CP-SAT passed the gradient's median seed after {mb:,.0f} s" if mb is not None else ""
    cpu = ""
    if D["cpu"]:
        cs = [s["grad_cpu_s"] for s in D["cpu"]["seeds"] if "grad_cpu_s" in s]
        ws = [s["grad_wall_s"] for s in D["cpu"]["seeds"] if "grad_cpu_s" in s]
        if cs:
            cpu = (f"; one process, {float(np.median(cs)):.0f} CPU-seconds per seed over "
                   f"{float(np.median(ws)):.0f} s wall ≈ {float(np.median(cs)) / float(np.median(ws)):.1f} cores")
    head = f"""# Mini-Fab demand problem: write-up

*Generated from the logged runs by `tensorfab/minifab/demand_writeup.py`; do not edit numbers by hand. Plan and
pre-registrations: [[publication_plan]] §2.7.2. Every experiment, done and planned, with its settings:
[[Mini-Fab experiment register]].*

> **Scope.** This write-up covers the demand problem through the firm-up and the pattern sweep. The follow-ups that
> came after (the LP re-runs, why the gradient misses early demand, a set-up-aware gradient, a training-only setup
> price, the release-plan rule and its optimisation) are reported in [[Mini-Fab experiment register]] §5.9–5.17. Here every order is
> known in advance and nothing breaks down; the work since December, with breakdowns and changing orders, is in the register from
> §5.18 on, and where the project stands is in [[publication_plan]] §0.0. An illustrated
> overview of the whole study, generated by `explainer.py`, is published at
> https://claude.ai/artifact/3iXmCSnX59od4KhdanDX3T (public: anyone with the link).

## 1. Summary

- **Predictions that failed** (full ledger in §5): {'; '.join(misses)}.
- **Problem.** SimpleFab's 4-week demand problem (weekly demand, revenue on shipment, production, WIP,
  finished-goods and backorder costs) on the Intel Mini-Fab: 5 machines, 6 re-entrant steps, a batch station and a
  litho bottleneck with setups. Four implementations of the tick (reference, tensor, differentiable, CP-SAT) agree
  exactly.
- **Rules are near-optimal unless demand forces build-ahead.** Demand-gated rules reach {rng(F['easy'])} of a
  ship-everything ceiling on UNIFORM ({pct(F['uniform_load'], 0)} load), UNIFORM_50 and ALTERNATING_50. Only ALTERNATING_92 (weeks at
  {pct(F['alt_peak'], 0)} of capacity) leaves room: its best rule reaches {', '.join(f"{pct(M[W]['best_rule'] / M[W]['ub'])}" for W in Ws)} of the
  certified bound at W = {', '.join(map(str, Ws))}.
- **On ALTERNATING_92 the gradient beats the best rule from every opening state and seed tested, and beats
  monolithic CP-SAT started from the best rule at all {len(Ws)} opening states**: the best of 3 gradient seeds
  (~{float(np.median([D['cpsat'][W]['grad_wall'] for W in Ws])):.0f} s each{cpu}) against 1,800 s of CP-SAT on 8 workers:
  {', '.join(f"{signed(M[W]['grad_minus_cp'])} at W = {W}" for W in Ws)}. The W = {thin} margin is thin
  ({pct(M[thin]['grad_minus_cp'] / M[thin]['g'], 2)}){med_note}.
- **Best schedule found at every opening state: gradient, then CP-SAT** ({', '.join(f"{money(M[W]['best_known'])} at W = {W}" for W in Ws)}).
  The LP relaxation certifies that the gradient alone is within
  {span(min(1 - M[W]['g'] / M[W]['ub'] for W in Ws), max(1 - M[W]['g'] / M[W]['ub'] for W in Ws), pct)} of optimal, and the best known
  schedules within {span(min(1 - M[W]['best_known'] / M[W]['ub'] for W in Ws), max(1 - M[W]['best_known'] / M[W]['ub'] for W in Ws), pct)}.{lpb}{roll}
- **Caveats:** one pattern carries the result; CP-SAT is one time-indexed formulation, each configuration run
  once; no terminal value or interval model was tried; how the certified gap splits into bound slack and missed
  profit is not shown.
"""
    text = "\n\n".join([head, section_problem(), section_methods(D), section_results(D, figs), section_ledger(D),
                        section_observations(D), section_repro(D)]) + "\n"
    note = out_dir / NOTE
    note.write_text(text)
    return note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(VAULT))
    args = ap.parse_args()
    note = build(Path(args.out))
    print(f"wrote {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
