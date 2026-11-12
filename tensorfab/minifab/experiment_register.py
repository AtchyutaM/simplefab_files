"""
experiment_register — one note listing every Mini-Fab experiment, done and planned.

For each experiment: the question, what it changed, what it held fixed, what it measured, what was
predicted before it ran (with the verdict), what came out, how to read it, what it does not show, and
the runs it rests on. Section 1 is the standing setup every experiment shares unless its card says
otherwise; section 5 is the firm-up and pattern-sweep campaign, read from `campaign.py`.

Every number is read from a run directory under tensorfab/runs/, from the campaign ledger, or computed
from the code; the prose is fixed text around those numbers. The note is rewritten on every run:

    python -m tensorfab.minifab.experiment_register            # writes into the vault folder
    python -m tensorfab.minifab.experiment_register --out DIR
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from minifab.config import (DEMAND_PATTERNS, E_CAPACITY_PER_SHIFT_PM_OFF, E_SETUP_STEP_MINUTES, MACHINE_SPEC,
                            SHIFT_MINUTES, SHIFTS_PER_WEEK, STEP_SPEC, make_demand_config)
from tensorfab.logbook import RUNS_DIR
from tensorfab.minifab import campaign as C
from tensorfab.minifab import demand_writeup as WU
from tensorfab.minifab.demand_probe import CAPS, DISPATCH_FULL, DISPATCH_WARM, LOOK_SHIFTS, WARMUPS
from tensorfab.minifab.demand_writeup import (VAULT, at_time, command, metrics, money, params, pct, series, signed,
                                              table)

NOTE = "Mini-Fab experiment register.md"
LINKS = ("[[publication_plan]] (decisions, pre-registrations, progress) · [[Demand problem write-up]] (the demand "
         "study as a narrative, with figures) · [[Mini-Fab reference simulator]] (the Python yardstick) · "
         "[[Mini-Fab tensor simulator]] (the JAX port and its gradient) · [[minifab_spec]] (the benchmark, "
         "transcribed) · [[Background]]")

# runs of the fixed-release era (not in demand_writeup.RUNS)
XRUNS = {
    "speed": ["20261107-121644_minifab_speed_study", "20261107-123155_minifab_speed_study"],
    "scaling": ["20261107-182119_minifab_scaling_probe"],
    "stage_a": ["20261108-092340_minifab_gradst"],
    "stage_a_posthoc": ["20261108-094906_minifab_gradst", "20261108-095317_minifab_gradst"],
    "objective": ["20261108-104936_minifab_objective_probe"],
    "horizon": ["20261108-180035_minifab_horizon_probe"],
    "long_horizon": ["20261111-090736_minifab_long_horizon_probe", "20261111-091353_minifab_long_horizon_probe"],
    "cost": ["20261111-150124_minifab_cost_probe"],
    "cost_check": ["20261111-151124_minifab_gradst", "20261111-151130_minifab_gradst"],
}
CHECK_RUN = "20261112-110433_minifab_campaign_check"
# runs that are not results, with the reason (listed in section 8; every other minifab run must be catalogued)
NOT_RESULTS = {
    "20261108-092306_minifab_gradst": "20-step trial of stage A at 6.36 only, before the full run",
    "20261108-175453_minifab_horizon_probe": "crashed: its single-lot check used full batches",
    "20261108-175502_minifab_horizon_probe": "same numbers as `20261108-180035`, which logs more window rows",
    "20261111-091121_minifab_long_horizon_probe": "flip test with 2,048 flips; superseded by `20261111-091353` "
                                                  "(8,192)",
    "20261111-150050_minifab_cost_probe": "smoke test of the cost probe",
    "20261111-210427_minifab_demand_robust": "smoke test (2 Adam steps)",
    "20261112-000030_minifab_demand_check": "smoke test (2 Adam steps)",
    "20261112-000038_minifab_demand_cpsat": "smoke test (5 s: no schedule yet)",
    "20261112-033200_minifab_lp_probe": "smoke test with the window truncated to 300 ticks",
    "20261112-105527_minifab_demand_check": "campaign smoke test, PEAK_145 (2 Adam steps)",
    "20261112-105558_minifab_demand_check": "campaign smoke test, SHAPE_PPLL (2 Adam steps)",
    "20261112-105537_minifab_demand_cpsat": "campaign smoke test, PEAK_145 (5 s: no schedule yet)",
    "20261112-105608_minifab_demand_cpsat": "campaign smoke test, SHAPE_PPLL (5 s: no schedule yet)",
    "20261112-105651_minifab_demand_cpsat": "campaign smoke test, PEAK_145 (60 s: schedule found, scorers agree)",
    "20261112-105808_minifab_demand_cpsat": "campaign smoke test, SHAPE_PPLL (60 s: schedule found, scorers agree)",
}


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def headline(run: str) -> str:
    p = RUNS_DIR / run / "log.txt"
    hs = [ln[4:] for ln in p.read_text().splitlines() if ln.startswith(">>> ")] if p.exists() else []
    return hs[-1] if hs else "(no headline)"


def meta(run: str) -> Dict[str, Any]:
    p = RUNS_DIR / run / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def day(run: str) -> str:
    return f"{run[:4]}-{run[4:6]}-{run[6:8]}"


def r_(run: str) -> str:
    return f"`{run}`"


def bullets(items: List[str]) -> str:
    return "\n".join(f"- {x}" for x in items if x)


def fmt_val(v: Any) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(fmt_val(x) for x in v) + "]"
    if isinstance(v, float) and v.is_integer():
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}"
    return str(v)


def settings(run: str, skip=()) -> str:
    """Every parameter the run recorded, verbatim."""
    p = params(run)
    return "; ".join(f"`{k}` = {fmt_val(v)}" for k, v in p.items() if k not in skip) or "(none recorded)"


def quote_headline(run: str) -> str:
    return f"> {r_(run)}: {headline(run)}"


def spearman(x: List[float], y: List[float]) -> float:
    def rank(v):
        v = np.asarray(v, float)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def _id_key(cid: str):
    return ("GXDFS".index(cid[0]) if cid[0] in "GXDFS" else 9, int(cid[1:]) if cid[1:].isdigit() else 0)


def wu_refs(text: str) -> str:
    """Section references inside text borrowed from the write-up point at the write-up."""
    import re
    return re.sub(r"§(4\.\d)", r"[[Demand problem write-up]] §\1", text)


def verdict(ok: Optional[bool]) -> str:
    return "pending" if ok is None else ("Held" if ok else "**WRONG**")


def card(cid: str, title: str, status: str, question: str, changed: List[str], fixed: List[str],
         measured: List[str], preds: str, result: str, reading: List[str], not_shown: List[str],
         runs: List[str]) -> str:
    parts = [f"### {cid} · {title}", f"**Status:** {status}", f"**Question.** {question}",
             "**Changed**\n" + bullets(changed), "**Held fixed** (beyond §1)\n" + bullets(fixed),
             "**Measured**\n" + bullets(measured)]
    if preds:
        parts.append("**Predictions** (written into [[publication_plan]] before the run)\n\n" + preds)
    parts.append("**Result**\n\n" + result)
    if reading:
        parts.append("**Reading**\n" + bullets(reading))
    if not_shown:
        parts.append("**Not shown**\n" + bullets(not_shown))
    parts.append("**Runs:** " + "; ".join(runs))
    return "\n\n".join(parts)


def ledger_filter(D, prefixes) -> str:
    rows = [r for r in WU.ledger_rows(D) if any(r[0].startswith(p) for p in prefixes)]
    return table(["", "Prediction", "Verdict"], rows) if rows else ""


# --------------------------------------------------------------------------------------
# 1. the standing setup
# --------------------------------------------------------------------------------------
def git_summary() -> str:
    from collections import Counter
    c = Counter()
    first = {}
    for d in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir() and "_minifab_" in p.name and (p / "meta.json").exists()):
        g = json.loads((d / "meta.json").read_text()).get("git", {})
        key = f"`{g.get('commit', '?')}`" + (" with uncommitted changes" if g.get("dirty") else " (clean)")
        c[key] += 1
        first.setdefault(key, d.name[:8])
    return "; ".join(f"{n} runs on {k} (from {first[k][:4]}-{first[k][4:6]}-{first[k][6:8]})" for k, n in c.items())


def machine_desc() -> str:
    def sysctl(k):
        try:
            return subprocess.check_output(["sysctl", "-n", k], text=True).strip()
        except Exception:
            return "?"
    return (f"{sysctl('machdep.cpu.brand_string')}, {sysctl('hw.perflevel0.physicalcpu')} performance + "
            f"{sysctl('hw.perflevel1.physicalcpu')} efficiency cores, {sysctl('hw.ncpu')} logical CPUs")


def sec_setup(D) -> str:
    cfg = make_demand_config("ALTERNATING_92", warmup_shifts=C.SWEEP_W)
    tk, S, d, ec = cfg["tick_minutes"], cfg["shift_ticks"], cfg["demand"], cfg["econ"]
    week = d["week_ticks"]
    occ_min = {s: sum(v[2:]) for s, v in STEP_SPEC.items()}
    e_lot = occ_min[3] + occ_min[6]
    e_shift = SHIFT_MINUTES - 2 * E_SETUP_STEP_MINUTES
    assert abs(e_shift / e_lot - E_CAPACITY_PER_SHIFT_PM_OFF) < 1e-9
    steps = [[f"S{s}", st, " or ".join(ms), f"{ld} / {pr} / {ul}", occ_min[s], cfg["steps"][s]["occupancy"]]
             for s, (st, ms, ld, pr, ul) in STEP_SPEC.items()]
    mach = [[m, st, mb, ", ".join(f"S{s}" for s in cfg["machines"][m]["steps"])] for m, (st, mb) in MACHINE_SPEC.items()]
    prod = ec["production_cost_per_step"]
    wipc = ec["wip_cost_per_step"]
    fg, bo = ec["fg_holding_per_lot_tick"], ec["backorder_per_lot_tick"]
    wips = [v for v in wipc.values() if v > 0]
    H = cfg["horizon"]
    timeline = [
        ["Tick", f"{tk} min", "every decision and every time is in whole ticks"],
        ["Shift / week", f"{S} / {week:,} ticks ({SHIFTS_PER_WEEK} shifts)", ""],
        ["Warm-up", f"W shifts (default {d['warmup_shifts']}); raw material at the pattern's mean demand per shift "
                    f"({d['warmup_rate']:.3f} for {d['pattern']}); Commander runs the fab; lots finishing before "
                    "the window leave the model", "not scored, not decided by the method under test: it hands every "
                                                   "method the same loaded fab"],
        ["Scored window", f"{len(d['weekly'])} weeks = {H - d['start']:,} ticks after the warm-up", ""],
        ["Raw material", f"{d['raw_per_week']} lots at the start of every week into b1",
         "E's weekly capacity rounded down to whole A/B batches"],
        ["Demand", "the pattern's lots arrive at the start of each week", "§1.3 lists the patterns"],
        ["Late", f"a demand lot unshipped {cfg['demand']['interval']:,} ticks (one week) after it arrived",
         "then accrues backorder cost every tick"],
        ["Finished goods at the start", f"{d['initial_fg']} lots", "SimpleFab's 8, scaled by capacity"],
        ["Preventive maintenance", "off (`pm=False`)", "`pm=True` reproduces [T97]; open question 8 in the plan"],
        ["Terminal value", "none: lots unfinished or unshipped at the end earn nothing", "as SimpleFab"],
    ]
    prices = [
        ["Revenue", f"{money(ec['revenue_per_lot'])} per lot shipped", "earned on shipment, not on completion"],
        ["Production cost", " + ".join(f"S{s} {money(v)}" for s, v in prod.items()) + f" = {money(sum(prod.values()))}"
                            " per lot", "charged at each start; the two diffusion steps cost twice a single-lot step"],
        ["WIP cost (waiting lots only)", ", ".join(f"b{s} " + (money(v, 5) if v else "$0") for s, v in wipc.items()) + " per lot-tick",
         f"= {money(max(wips) * week, 2)} per lot-week at b6; lots inside a machine are free"],
        ["Finished-goods holding", f"{money(fg, 5)} per lot-tick", f"= {money(fg * week, 2)} per lot-week, "
                                                                   f"{fg / max(wips):.0f}–{fg / min(wips):.0f}× a waiting lot's cost"],
        ["Backorder", f"{money(bo, 4)} per late lot-tick", f"= {money(bo * week, 2)} per lot-week"],
    ]
    used = {}
    for p in metrics(WU.RUNS["warmup"])["part1"]:
        used.setdefault(p, []).append("D1")
    for p in metrics(WU.RUNS["probe"])["part2"]:
        used.setdefault(p, []).append("D2")
    for p in WU.RUNS["robust"]:
        used.setdefault(p, []).append("D4")
    for p in metrics(WU.RUNS["load"]):
        used.setdefault(p, []).append("D6")
    used.setdefault("ALTERNATING_92", []).extend(["D3", "D5", "D7", "D8", "D9", "F"])
    for p in C.ALL_SWEEP:
        used.setdefault(p, []).append("S")
    prow = []
    for p, wk in DEMAND_PATTERNS.items():
        st = C.pattern_stats(wk)
        prow.append([f"`{p}`", " / ".join(map(str, wk)), sum(wk), pct(st["mean_load"], 1), pct(st["peak_load"], 0),
                     f"{st['build_ahead']:.1f}", f"{st['front_load']:.1f}", ", ".join(sorted(set(used.get(p, [])), key=_id_key))])
    nrules = len(DISPATCH_FULL) * len(LOOK_SHIFTS) * len(CAPS)
    looks = ", ".join("push" if L is None else str(L) for L in LOOK_SHIFTS)
    caps = ", ".join("none" if N is None else str(N) for N in CAPS)
    g = C.GRAD
    cp_model = metrics(WU.RUNS["cpsat_rule"][14][-1])["model"]
    last = meta(sorted(p.name for p in RUNS_DIR.iterdir() if (p / "meta.json").exists() and "_minifab_" in p.name)[-1])
    return f"""## 1. The standing setup

Everything here holds for every experiment unless its card says otherwise.

### 1.1 The fab: Intel Mini-Fab, Tier 1

Five machines, six re-entrant steps, one product (Kempf 1994, as simulated by [T97]; spec in [[minifab_spec]]).

{table(['Step', 'Station', 'Machines', 'Load / process / unload (min)', 'Machine busy (min)', 'Machine busy (ticks)'], steps)}

{table(['Machine', 'Station', 'Most lots per run', 'Steps'], mach)}

- E needs a {E_SETUP_STEP_MINUTES}-minute setup when it changes step (S3 ↔ S6). With two setups a shift E has
  {e_shift} of {SHIFT_MINUTES} minutes for {e_lot} minutes of work per lot (S3 + S6): **{E_CAPACITY_PER_SHIFT_PM_OFF:.2f} lots per shift,
  {C.CAP_WEEK:.1f} per week**. That nominal capacity is the yardstick for every load figure below.
- Three implementations of the tick agree exactly (G1): the Python reference sim `minifab/sim.py`, the JAX
  exact sim `tensorfab/minifab/tensor_sim.py` and its differentiable copy `diffsim.py`. A fourth, the CP-SAT
  model `minifab/cpsat.py`, reproduces any schedule's profit to 1e-6 $.

### 1.2 Two framings of the problem

- **(a) Fixed releases** ([T97]'s framing, 2026-11-07 to 2026-11-11; the X experiments). Lots enter at a constant
  rate, the method dispatches the machines, and profit is revenue per lot finished minus holding per lot-tick.
  Each X card lists its own settings.
- **(b) The demand problem** (SimpleFab's, from 2026-11-11, user decision; every D, F and S experiment). The method
  decides when to start lots and how to dispatch; it earns on shipment against weekly demand and pays production,
  waiting, finished-goods and backorder costs. The values below are those of `make_demand_config` (SimpleFab's
  prices converted per minute, so a lot-week costs the same dollars in both models).

{table(['Demand problem', 'Value', 'Note'], timeline)}

{table(['Price', 'Value', 'Note'], prices)}

### 1.3 Demand patterns

Weekly demand in lots. Load is against E's nominal {C.CAP_WEEK:.1f} lots/week. *Build-ahead* = the fewest
lot-weeks of stock the window must build to ship every week on time, and *front-load* = lots that would already
have to be finished at the window's start; both from the pattern alone at nominal capacity (fluid;
`campaign.pattern_stats`).

{table(['Pattern', 'Weekly demand', 'Total', 'Mean load', 'Peak week', 'Build-ahead (lot-weeks)', 'Front-load (lots)', 'Used in'], prow)}

### 1.4 Methods and their fixed settings

- **Commander:** LBFS priority, full A/B batches, no release gate (push): `lbfs-mb3` in the rule grid. The warm-up
  runs the same rule under its other name, `lbfs-full` ("full" = a smallest A/B batch of 3).
- **Demand-gated rules:** {len(DISPATCH_FULL)} dispatch rules (LBFS or FBFS priority × smallest A/B batch 1, 2 or 3 × E
  campaigns none or 6) × {len(LOOK_SHIFTS) * len(CAPS)} release gates = **{nrules} rules**. A gate allows a step-1 start
  while `min(demand arriving in the next L shifts − (FG + lots in process − backlog), N − lots in process) > 0`,
  with look-ahead L ∈ {{{looks}}} shifts and WIP cap N ∈ {{{caps}}} lots. The best rule is re-picked for every pattern
  and opening state (generous to the rules). Names read `fbfs-mb2-camp6-L14` = FBFS, batches ≥ 2, 6-run E
  campaigns, look-ahead 14 shifts, no cap.
- **Gradient:** one score per machine, option and tick of the window (θ[batch, ticks, 5 machines, 7 options]).
  Forward: each machine takes its best-scoring option, so the run is the exact simulation. Backward: a
  straight-through surrogate (`diffsim.py`). Scores start as N(0, 1) plus an idle bias set from the utilisation
  of the mean demand rate; key `PRNGKey(seed + 5)`. Adam, lr {g['lr']}, {g['steps']} steps, batch {g['batch']}, gradient
  clipped at norm {g['clip']:,.0f}; every 10 steps the batch is decoded and scored exactly and the best schedule so far
  is kept. The kept schedule is scored in the exact sim and replayed in the reference sim.
- **CP-SAT:** time-indexed aggregate model of the window (`minifab/cpsat.py`): A/B and C/D pooled as capacity-2
  stations (exact, since twins have no setups), E with a setup-state boolean; {cp_model['variables']:,} variables,
  {cp_model['constraints']:,} constraints for 4 weeks. Default parameters, {C.CPSAT['workers']} workers, unless a
  card says otherwise. Hinted with a schedule (the best rule's, or the gradient's best); the hint is a starting
  point, not a constraint.
- **LP bound:** the same model with every variable continuous, solved by HiGHS interior point (`solver=ipm`). Every
  schedule the sim can run is a feasible point with the same profit, so its optimum bounds every method from above.
- **Ceiling:** ship all demand on time and pay only the production a shipped lot cannot avoid; ignores capacity and
  holding. A looser bound than the LP.

### 1.5 Scoring and run hygiene

- Every schedule is scored three ways (reference sim, tensor sim, CP-SAT model pinned to it) and the three must
  agree; CP-SAT's own schedules must replay with nothing refused.
- Solvers run **alone** (CP-SAT's incumbents degrade silently under load). The 1-minute load is sampled every 5 s
  during each solve; a solve that stops short of its budget without proof is flagged as disturbed. CPU-seconds are
  recorded alongside wall time.
- Every run writes `tensorfab/runs/<id>/` (parameters, full log, metrics, series, environment, git state) and a
  row in `tensorfab/EXPERIMENTS.md`. Git state of the Mini-Fab runs, from their `meta.json`: {git_summary()}. From
  2026-11-12 each run's `meta.json` also holds its headline and a sha256 of every source file, taken when it starts.
- Machine: {machine_desc()}; Python {last.get('env', {}).get('python', '?')}, JAX
  {last.get('env', {}).get('jax', '?')} on the {last.get('env', {}).get('backend', '?')} backend."""


# --------------------------------------------------------------------------------------
# 3. verification
# --------------------------------------------------------------------------------------
SUITE_WHAT = {
    "reference sim": "[T97]'s anchors with PM on (845-minute single lot, 6.38 lots/shift at saturation, pull "
                     "instability) and the PM-off capacity arithmetic; hand-derived demand-mode cases; the demand "
                     "ledger rebuilt from fill records; fuzzing; planted bugs caught in every mode",
    "tensor exact sim": "random tapes with random releases and demand against the reference, tick for tick; every "
                        "reference policy replayed; tensor rules closed-loop with identical decisions, warm-up "
                        "handover included; [T97]'s anchors on the tensor sim; planted spec and demand mutations "
                        "caught",
    "differentiable sim": "hard forward equals the exact sim tick for tick; straight-through forward equals hard "
                          "bit for bit; hard gradient exactly zero, straight-through finite and non-zero; every "
                          "option and every cost term receives gradient; planted errors caught",
    "CP-SAT window model": "pinned to any schedule the reference executed, the model reproduces its profit and every "
                           "cost term to 1e-6 $; round trips refuse nothing; input mutations caught; the LP converter; "
                           "windows opening mid-run with outstanding demand; a rolling run equals the pinned full model",
}


def card_G1() -> str:
    r = WU.RUNS["gates"]
    m = metrics(r)
    rows = [[k, f"`{v['module']}`", f"{v['passed']}/{v['total']}", f"{v['wall_s']:.0f}", SUITE_WHAT.get(k, "")]
            for k, v in m["suites"].items()]
    return card(
        "G1", "Verification gates", f"done; latest full run {day(r)}",
        "Do the four implementations of the Mini-Fab tick agree with each other and with the benchmark's published "
        "numbers?",
        ["nothing: each suite runs fixed cases (random tapes, replayed policies, hand-derived cases, planted bugs)"],
        ["both framings; PM off and on where the suite says so"],
        ["checks passed per suite"],
        "",
        table(["Suite", "Module", "Passed", "Wall (s)", "What it checks"], rows) + f"\n\n{WU.GATE_NOTE}",
        ["Every number in this register comes from schedules that these suites cover."],
        ["The suites have not been re-run since the sweep patterns were added to `minifab/config.py` (2026-11-12, "
         "data entries only, no change to any code path); re-run after the campaign."],
        [f"{r_(r)} (`python -m tensorfab.minifab.gates`)"])


# --------------------------------------------------------------------------------------
# 4. fixed-release era
# --------------------------------------------------------------------------------------
def x_cards() -> List[str]:
    out = []
    sp = XRUNS["speed"]
    out.append(card(
        "X1", "Speed of the exact tensor tick", f"done {day(sp[0])}; the definitive interleaved re-run is pending",
        "How fast is the exact tensor tick against the Python reference, and why is it slower per row than the "
        "four-machine line's?",
        ["batch size; implementation (baseline, gradient-safe two-stage vectorised starts, exact-only countdown)"],
        [f"settings: {settings(sp[0])}"],
        ["row-ticks per second; speed-up over the reference; kernels per tick; register size"],
        "",
        "\n\n".join(quote_headline(r) for r in sp),
        ["The tensor tick is memory-bound: it runs several times more fused kernels per tick than the four-machine line "
         "and carries a much larger register per row ([[Mini-Fab tensor simulator]] §14 has the measurements).",
         "Recommendation at the time: build the relaxation on the gradient-safe variant."],
        [f"{r_(sp[1])}: battery throttling spoiled its late measurements; re-run `speed_study` on a charged machine.",
         "No GPU numbers (this Mac has no CUDA backend)."],
        [f"{r_(r)}" for r in sp]))
    sc = XRUNS["scaling"][0]
    out.append(card(
        "X2", "Does the tensor tick's speed-up survive a bigger register?", f"done {day(sc)}",
        "As the delay register grows toward a realistic fab, does the tensor sim keep its advantage over the reference?",
        ["register length (slots), results checked identical"],
        [f"settings: {settings(sc)}"],
        ["row-ticks per second at each length; the reference's speed"],
        "",
        quote_headline(sc),
        ["The dense register's cost grows with its length; the reference's does not, so the speed-up shrinks as the "
         "register grows (headline). Extrapolated to a realistic fab, the dense register would lose to the Python "
         "reference on CPU ([[Mini-Fab tensor simulator]] §14.6): raw simulation speed is not a claim to make; the "
         "tensor line's value is gradients and many scenarios in lockstep."],
        ["A compiled event-driven simulator was not measured."],
        [r_(sc)]))
    sa = XRUNS["stage_a"][0]
    ph = XRUNS["stage_a_posthoc"]
    out.append(card(
        "X3", "Stage A: the differentiable Mini-Fab's first test", f"done {day(sa)}; superseded (framing a)",
        "From random per-tick scores, does the straight-through gradient reach the best dispatching rule? Started from "
        "the rule, does it improve on it more than hill-climbing does?",
        ["release rate; method: gradient or hill-climb (equal simulator calls), each from random scores or from the "
         "best rule"],
        [f"framing (a), 10 shifts from empty; settings: {settings(sa)}"],
        ["exact-sim profit against the best dispatching rule (LBFS/FBFS × batch × E campaigns)"],
        table(["", "Prediction", "Verdict"], [
            ["K1", "The cold gradient reaches the best rule at 6.36 and at 3.0 or 5.0 (else stop and diagnose)",
             "**FAIL**: it reached the rules only at the lowest rate"],
            ["K2", "Warm-started, the gradient beats the rule at some rate and beats warm hill-climb",
             "Passed only by the letter (see the headline); a post-hoc diagnostic traced the warm runs' collapse to "
             "Adam flipping thousands of decisions at once"]]),
        quote_headline(sa) + "\n\nPost-hoc diagnostics (labelled so in the logbook):\n\n"
        + "\n\n".join(quote_headline(r) for r in ph),
        ["Read through X4: with fixed releases these dollar gaps are mostly whole lots finished before a 10-shift "
         "horizon, not better scheduling."],
        ["One seed, one short horizon."],
        [r_(sa)] + [f"{r_(r)} (post-hoc)" for r in ph]))
    ob = XRUNS["objective"][0]
    out.append(card(
        "X4", "What the fixed-release objective rewards", f"done {day(ob)}; correction to X3",
        "With releases fixed, what does profit = revenue − holding actually measure?",
        ["holding price h; a terminal value for unfinished work, on or off"],
        [f"stage A's schedules and settings; probe settings: {settings(ob, skip=('stage_a',))}"],
        ["the objective's algebraic identity, checked exactly; the gradient's gap to the best rule at each h; the "
         "share of gradient in the final stretch"],
        "*Prediction:* a terminal value moves the gradient toward late decisions. **Wrong** (see the headline).",
        quote_headline(ob),
        ["Profit = Σ finished lots × (revenue + h × ticks to spare) − a constant: throughput plus earliness. Stage A's "
         "low-load win and the polishers' gains were each one extra lot finished before the horizon.",
         "The robust stage A result is a cycle-time deficit: from random scores, lots finish later than under the best "
         "rule at every rate.",
         "Decision: judge on throughput and mean throughput time over long windows, never on a short horizon."],
        [],
        [r_(ob)]))
    hz = XRUNS["horizon"][0]
    out.append(card(
        "X5", "How long a run must be to judge a schedule", f"done {day(hz)}; decision taken 2026-11-11",
        "How long do lots take in steady state, how long does the fab take to settle from empty, and how much does a "
        "short horizon bias the judgement?",
        ["release rate; horizon"],
        [f"settings: {settings(hz)}"],
        ["steady throughput time under the best rule; settling time from empty; cycles detected exactly from state "
         "fingerprints"],
        "",
        quote_headline(hz),
        ["Decision (user, 2026-11-11): judge on 300 shifts, scoring shifts 20–295 (`judge.py`). Superseded for the "
         "main track the same day by the switch to the demand problem."],
        [],
        [r_(hz)]))
    lh = XRUNS["long_horizon"]
    out.append(card(
        "X6", "Does the gradient need a planning window?", f"done {day(lh[0])}; correction",
        "Can one gradient cover the whole judged run, and is it as informative at 300 shifts as at 10?",
        ["horizon (10 or 300 shifts); batch (8 or 64)"],
        [f"settings: {settings(lh[1])}"],
        ["time and memory of one 300-shift gradient; flip-sign agreement (does the gradient predict the sign of a "
         "single-decision change?) against the majority-sign bar"],
        "",
        "\n\n".join(quote_headline(r) for r in lh),
        ["Correction (the user's challenge): the gradient needs no planning window; only CP-SAT does.",
         "Sign agreement is now always reported against the majority-sign bar, not 50%.",
         "Around a good rule's tape the gradient's ranking of single changes was close to noise at both horizons "
         "([[publication_plan]] §2.7.1)."],
        [],
        [r_(r) for r in lh]))
    co, ck = XRUNS["cost"][0], XRUNS["cost_check"]
    out.append(card(
        "X7", "Which cost terms to train and judge on (fixed releases)", f"done {day(co)}; superseded (framing a)",
        "Which cost terms differ between schedules that keep up, which change the winning rule, and what does each "
        "do to the gradient?",
        ["release rate; price mix; for the check: revenue + holding vs holding only"],
        [f"probe settings: {settings(co)}", "check: " + "; ".join(f"{r_(r)}: {settings(r)}" for r in ck)],
        ["spread of each term among schedules that keep up; whether it changes the winner; flip-test effect; for the "
         "check, judged throughput time (`judge.py`)"],
        "*Prediction (written in the plan before the check):* the two training objectives end within 2% judged "
        "throughput time of each other, both well short of Commander's. **Held, both halves**; neither schedule kept "
        "up with the releases. The judged numbers come from `judge.py`, which was not logged as a run; they are in "
        "[[publication_plan]] §2.7.1.",
        quote_headline(co) + "\n\n" + "\n\n".join(quote_headline(r) for r in ck)
        + "\n\n(The check runs' headlines call them \"post-hoc diagnostic, not pre-registered\": that is `gradst.py`'s "
          "automatic headline whenever only some of its methods run. The prediction itself was written before they ran.)",
        ["Per-tick scores from a random start could not optimise a congested 300-shift run: local gradient quality "
         "(the flip test) is not optimisability. This pointed to a closed-loop policy parameterisation, until the "
         "switch to the demand problem changed the question."],
        [],
        [r_(co)] + [r_(r) for r in ck]))
    return out


# --------------------------------------------------------------------------------------
# 5. the demand problem
# --------------------------------------------------------------------------------------
def card_D1(D) -> str:
    c1 = WU.p1_check(D)
    r = WU.RUNS["warmup"]
    m = metrics(r)["part1"]
    rows = []
    for pat, lst in m.items():
        ref = lst[-1]
        for x in lst:
            rows.append([pat, x["W"], x["open"]["started"], f"`{x['best']}`", money(x["best_profit"]),
                         pct(x["median_rel_diff"], 2), pct(x["max_rel_diff"], 1), f"{x['rank_corr']:.2f}",
                         "yes" if x["open"] == ref["open"] else "no"])
    return card(
        "D1", "How long a warm-up", f"done {day(r)}",
        "How many warm-up shifts before the 4 scored weeks, and how much does the choice move the results?",
        [f"warm-up W ∈ {{{', '.join(map(str, WARMUPS))}}} shifts; patterns {', '.join(m)}; "
         f"{len(DISPATCH_WARM)} dispatch rules × {len(LOOK_SHIFTS) * len(CAPS)} gates = "
         f"{len(DISPATCH_WARM) * len(LOOK_SHIFTS) * len(CAPS)} rules"],
        [f"settings: {settings(r)}"],
        [f"per W: the opening state, every rule's window profit, the best rule; each rule's profit change against "
         f"W = {WARMUPS[-1]} (median and max over rules); Spearman ρ of the rule ranking against W = {WARMUPS[-1]}"],
        ledger_filter(D, ["P1"]),
        table(["Pattern", "W", "Lots in the fab at the start", "Best rule", "Its profit", "Median change vs W = 28",
               "Max change", "Rank ρ vs W = 28", "Opening counts equal W = 28's"], rows),
        ["Decision: W = 14 shifts is the default opening state; replications use W = 7 and 10 as well.",
         f"Single rules move by up to {money(c1['UNIFORM']['swing_max'])} (UNIFORM) and "
         f"{money(c1['ALTERNATING_92']['swing_max'])} (ALTERNATING_92) with the opening state (W = {c1['_W'][0]}–{c1['_W'][1]}), so "
         "differences of a few hundred dollars from one opening state are not evidence.",
         f"Among the {WU.TOP_K} best rules at W = {c1['_W'][2]} the ranking's ρ ranges "
         f"{c1['UNIFORM']['top_rho'][0]:.2f}–{c1['UNIFORM']['top_rho'][1]:.2f} (UNIFORM) and "
         f"{c1['ALTERNATING_92']['top_rho'][0]:.2f}–{c1['ALTERNATING_92']['top_rho'][1]:.2f} (ALTERNATING_92): a post-hoc cut, "
         "computed from the run's saved profits."],
        ["\"Opening counts equal\" compares lot counts per buffer and machine, not the full state."],
        [r_(r)])


def card_D2(D) -> str:
    r = WU.RUNS["probe"]
    m = metrics(r)
    pats = list(m["part2"])
    ceil = {p: m["part2"][p]["ceiling"]["ceiling"] for p in pats}

    def row(label, f):
        return [label] + [f"{money(f(p))} ({pct(f(p) / ceil[p])})" for p in pats]
    rows = [["Ceiling"] + [money(ceil[p]) for p in pats],
            row("Random scores (no optimisation)", lambda p: m["part3"][p]["random scores"]["base"]["profit"]),
            row("Commander (push)", lambda p: m["part2"][p]["commander"]["profit"]),
            ["Best rule"] + [f"`{m['part4'][p]['best_rule']}` {money(m['part4'][p]['best_profit'])} "
                             f"({pct(m['part4'][p]['best_profit'] / ceil[p])})" for p in pats],
            row("Gradient from random scores", lambda p: m["part4"][p]["grad-cold"]["profit"]),
            row("Hill-climb from the same start, equal simulator calls", lambda p: m["part4"][p]["hc-cold"]["profit"]),
            row("Gradient from the best rule", lambda p: m["part4"][p]["grad-warm"]["profit"]),
            row("Hill-climb from the best rule", lambda p: m["part4"][p]["hc-warm"]["profit"])]
    frows = []
    for p in pats:
        for around, v in m["part3"][p].items():
            a = v["profit_all"]
            frows.append([p, around, a["moved"], pct(a["agree"]), pct(a["bar"]), f"{a['rho']:.2f}"])
    return card(
        "D2", "Baselines, what the gradient sees, and a first optimisation", f"done {day(r)}",
        "How good are push and demand-gated rules on the demand problem; which cost terms drive the gradient and how "
        "well does it predict single changes; can it optimise from random scores?",
        [f"pattern ({', '.join(pats)}); method"],
        [f"W = {params(r)['warmup']}; settings: {settings(r, skip=('parts', 'patterns'))}"],
        ["window profit of each method (exact sim); the ceiling; for single-decision flips around random scores, "
         "Commander's tape and the best rule's tape: how many change profit, sign agreement against the "
         "majority-sign bar, rank correlation ρ"],
        ledger_filter(D, ["P2", "P3", "P4", "P5"]),
        table(["Method"] + pats, rows) + "\n\nSingle-decision flips, replayed exactly:\n\n"
        + table(["Pattern", "Around", "Flips that change profit", "Sign agreement", "Majority bar", "ρ"], frows),
        ["Decision rule triggered: per-tick scores stay in play (the rule: the cold gradient within 2% of the best rule "
         "on either pattern; on ALTERNATING_92 it beat the best rule).",
         "Single-flip prediction says little about whether the gradient optimises: here it optimises well despite "
         "predicting flips barely better than the bar."],
        ["One opening state (D4 adds more)."],
        [r_(r)])


def card_D3(D) -> str:
    r = WU.RUNS["grad"][14]
    m = metrics(r)
    rows = [[s["seed"], money(s["profit"], 2), money(s["reference_profit"], 2), signed(s["vs_best_rule"]),
             f"{s['invalid_requests']:,}"] for s in m["seeds"]]
    return card(
        "D3", "Is the gradient's win real?", f"done {day(r)}",
        "Does the cold gradient's gain on ALTERNATING_92 survive other seeds and an independent simulator?",
        ["seed"],
        [f"ALTERNATING_92, W = 14; settings: {settings(r)}"],
        ["profit in the tensor sim, and of the same schedule replayed in the Python reference sim; gain over the best "
         f"rule (`{m['best_rule']}`, {money(m['best_rule_profit'])}); refused machine requests (no-ops)"],
        "",
        table(["Seed", "Tensor sim", "Reference sim", "vs best rule", "Refused requests"], rows),
        ["The gain holds on every seed and the reference sim reproduces every schedule's profit.",
         "Refused requests are no-ops in both simulators (an open-loop tape asks for starts the state cannot serve)."],
        [],
        [r_(r), f"{r_(WU.RUNS['cpu'])} (the same seeds re-run to record CPU seconds)"])


def card_D4(D) -> str:
    rows = []
    for p in WU.PATTERN_ORDER:
        for c in D["robust"][p]:
            rows.append([p, c["W"], money(c["ceiling"]), money(c["commander"]),
                         f"{money(c['best_rule_profit'])} ({pct(c['best_rule_profit'] / c['ceiling'])})",
                         " / ".join(signed(s["vs_best_rule"]) for s in c["seeds"]),
                         " / ".join(pct(s["of_ceiling"]) for s in c["seeds"])])
    any_r = WU.RUNS["robust"]["ALTERNATING_92"]
    sh = [s["of_ceiling"] for p in WU.PATTERN_ORDER for c in D["robust"][p] for s in c["seeds"]]
    rs = [c["best_rule_profit"] / c["ceiling"] for p in WU.PATTERN_ORDER if p != "ALTERNATING_92" for c in D["robust"][p]]
    ra = [c["best_rule_profit"] / c["ceiling"] for c in D["robust"]["ALTERNATING_92"]]
    return card(
        "D4", "Robustness over opening states, seeds and loads", f"done {day(any_r)}",
        "Is the gradient's win over the best rule robust to the opening state, the seed and the demand pattern?",
        [f"pattern ({', '.join(WU.PATTERN_ORDER)}) × W ({', '.join(str(c['W']) for c in D['robust']['ALTERNATING_92'])}) "
         f"× seed ({', '.join(str(s['seed']) for s in D['robust']['ALTERNATING_92'][0]['seeds'])})"],
        [f"settings: {settings(any_r, skip=('patterns',))}; the best of {len(DISPATCH_FULL) * len(LOOK_SHIFTS) * len(CAPS)} "
         "rules re-picked for every cell"],
        ["gradient minus the best rule; each schedule replayed in the reference sim"],
        ledger_filter(D, ["R1", "R2", "R5"]),
        table(["Pattern", "W", "Ceiling", "Commander", "Best rule (of ceiling)", "Gradient seeds vs best rule",
               "Gradient seeds, of ceiling"], rows),
        [f"The gradient lands at {WU.rng((min(sh), max(sh)), 0)} of the ceiling on every pattern; the best rules sit "
         f"at {WU.rng((min(rs), max(rs)))} on the three other patterns (little left to win) and at "
         f"{WU.rng((min(ra), max(ra)))} on ALTERNATING_92. The win measures the rules' build-ahead blind spot as much as "
         "the gradient's strength."],
        ["Run `20261111-210441` holds UNIFORM only: four parallel launches collided in one directory; the other three "
         "were re-run under unique ids (the logbook now prevents this)."],
        [f"{r_(r)} ({p})" for p, r in WU.RUNS["robust"].items()])


def card_D5(D) -> str:
    e = D["cpsat"][14]
    r600, r1800 = WU.RUNS["cpsat_rule"][14]
    rg, rlp, rsx = WU.RUNS["cpsat_grad"][14], WU.RUNS["lp"][14], WU.RUNS["lp_simplex_failed"]
    m600, m1800, mg, mlp = metrics(r600), metrics(r1800), metrics(rg), metrics(rlp)

    def at(m, k):
        return money(m["incumbent_at"].get(k)) if m["incumbent_at"].get(k) is not None else "—"
    rows = [["CP-SAT from the best rule, 600 s", at(m600, "30s"), at(m600, "88s"), at(m600, "300s"),
             money(m600["incumbent"]), money(m600["bound"])],
            ["CP-SAT from the best rule, 1,800 s", at(m1800, "30s"), at(m1800, "88s"), at(m1800, "300s"),
             money(m1800["incumbent"]), money(m1800["bound"])],
            ["CP-SAT from the gradient's best seed, 600 s", at(mg, "30s"), at(mg, "88s"), at(mg, "300s"),
             money(mg["incumbent"]), money(mg["bound"])]]
    ref = [["Ceiling", money(e["ceiling"])], ["LP bound (HiGHS interior point)", f"{money(mlp['lp']['bound'])} "
                                              f"({mlp['lp']['wall']:.0f} s)"],
           ["Commander", money(e["commander"])], [f"Best rule `{e['best_rule']}` (CP-SAT's hint)",
                                                  money(e["best_rule_profit"])],
           ["Gradient, 3 seeds: median / best", f"{money(float(np.median(e['grad'])))} / {money(e['grad'][-1])}"],
           ["HiGHS simplex on the same LP", f"no answer ({metrics(rsx)['lp']['status']}) after "
                                            f"{metrics(rsx)['lp']['wall']:,.0f} s"]]
    return card(
        "D5", "CP-SAT against the gradient (ALTERNATING_92, W = 14)", f"done {day(r600)}",
        "How far are the rules and the gradient from optimal, and does an exact solver beat the gradient at equal or "
        "larger wall time?",
        ["solver budget (600 s, 1,800 s); CP-SAT's hint (best rule or gradient)"],
        ["ALTERNATING_92, W = 14; CP-SAT default parameters, 8 workers, seed 0, alone"],
        ["CP-SAT's incumbent over time and its dual bound; the LP bound; every schedule scored three ways"],
        ledger_filter(D, ["C"]),
        table(["", "Profit"], ref) + "\n\n"
        + table(["CP-SAT run", "at 30 s", "at 88 s", "at 300 s", "at the end", "Dual bound at the end"], rows),
        ["Decision rule (b) fired: CP-SAT never reached the gradient in 600 s, so one longer solve and one solve "
         "hinted with the gradient were run (both in the table).",
         "CP-SAT's own dual bound stays above the ceiling, so it certifies nothing; the LP relaxation is the certified "
         "upper bound.",
         "Gradient → CP-SAT is the best pipeline found: CP-SAT improves the gradient's schedule within seconds."],
        ["One opening state (D7 replicates), one CP-SAT run per configuration (F repeats them), one formulation."],
        [f"{r_(r600)} (600 s)", f"{r_(r1800)} (1,800 s)", f"{r_(rg)} (from the gradient)", f"{r_(rlp)} (LP bound)",
         f"{r_(rsx)} (simplex: no answer)"])


def card_D6(D) -> str:
    r = WU.RUNS["load"]
    m = metrics(r)
    rows = []
    for p, scheds in m.items():
        for name, v in scheds.items():
            wk = v["weeks"]
            rows.append([p, name, money(v["profit"]), " / ".join(pct(w["E_busy"], 0) for w in wk),
                         " / ".join(pct(w["AB_busy"], 0) for w in wk), " / ".join(str(w["releases"]) for w in wk),
                         " / ".join(str(w["fg_end"]) for w in wk)])
    need = [[p, " / ".join(pct(w["E_work_needed"], 0) for w in next(iter(s.values()))["weeks"])] for p, s in m.items()]
    return card(
        "D6", "How loaded the fab really is", f"done {day(r)}",
        "Are the patterns near capacity, and what do the better schedules do differently week by week?",
        ["pattern; schedule (Commander, best rule; on ALTERNATING_92 also the gradient and CP-SAT)"],
        [f"settings: {settings(r)}"],
        ["per week, in the reference sim: E and A/B busy share, lots started, finished goods at week end; E's processing "
         "time the week's demand needs"],
        "",
        table(["Pattern", "E time the demand needs, weeks 1–4"], need) + "\n\n"
        + table(["Pattern", "Schedule", "Profit", "E busy, weeks 1–4", "A/B busy", "Lots started", "FG at week end"],
                rows),
        ["Only ALTERNATING_92 needs more than E's capacity in some weeks, so the fab must build ahead and choose where "
         "to hold the stock. The best rule holds it as finished goods and leaves E idle late; the gradient and CP-SAT "
         "keep A/B busy and park the surplus as part-finished WIP, which SimpleFab's prices make far cheaper.",
         "UNIFORM is near capacity yet easy: each week's demand fits in that week's capacity, and with deterministic "
         "times high utilisation causes no queueing if releases are smooth."],
        [],
        [r_(r)])


def card_D7(D) -> str:
    M = D["margins"]
    rows = [[W, money(d["best_rule"]), f"{money(d['g'])} / {money(d['g_med'])}", money(d["cp_rule"]),
             money(d.get("cp_grad")) + (f" ({WU.spct(d['cp_grad_gain'])})" if d.get("cp_grad_gain") is not None else ""),
             money(d["lp"]), money(d["ceiling"]), pct(d["g"] / d["lp"], 2)] for W, d in sorted(M.items())]
    runs = [r for W in (7, 10) for r in [WU.RUNS["grad"][W]] + WU.RUNS["cpsat_rule"][W] + [WU.RUNS["cpsat_grad"][W]]]
    return card(
        "D7", "Replication at the 7- and 10-shift opening states", f"done {day(runs[0])}",
        "Does the W = 14 comparison (gradient vs CP-SAT from the rule) hold from other opening states?",
        ["opening state W (7 and 10; 14 from D5)"],
        ["ALTERNATING_92; gradient seeds 0–2; CP-SAT 1,800 s from the best rule and 600 s from the gradient, seed 0, "
         "8 workers, alone; LP bound inside the 1,800 s runs"],
        ["the same quantities as D5 at each opening state"],
        ledger_filter(D, ["Q"]),
        table(["W", "Best rule", "Gradient best / median", "CP-SAT from rule, 1,800 s", "CP-SAT from gradient, 600 s",
               "LP bound", "Ceiling", "Gradient best, of LP"], rows) + "\n\n" + wu_refs(WU.ledger_decisions(D).split("*Rolling")[0].strip()),
        ["The method ordering is the same at every opening state: Commander < best rule < CP-SAT from the rule < "
         "gradient (best seed) < gradient → CP-SAT.",
         "The W = 10 margin rests on the best of 3 seeds and one CP-SAT run: F measures both spreads."],
        [],
        [r_(r) for r in runs])


def card_D8(D) -> str:
    rows = []
    for x in D["rolling"]:
        m = x["m"]
        mono = WU.mono_at(D, m["warmup"], m["budget"])
        rows.append([m["warmup"], WU.rtag(m), money(m["profit"]), signed(m["profit"] - m["best_rule_profit"]),
                     signed(m["profit"] - mono) if mono is not None else "—", money(m["terms"]["backorder"]),
                     "yes" if WU.collapsed(m) else "no", f"`{x['run'][:15]}`"])
    return card(
        "D8", "Rolling-horizon CP-SAT and parameter settings", f"done {day(D['rolling'][0]['run'])}",
        "Does a stronger CP-SAT (rolling windows, more workers, another linearisation) beat the gradient?",
        ["commit and look-ahead length; workers (8, 16); `linearization_level` (default, 2); total budget (90, 600, "
         "1,800 s); opening state W (7, 10, 14)"],
        ["ALTERNATING_92; each window opens on the reference sim's exact state; no terminal value; the budget split "
         "equally over windows; each window hinted with the better of the best rule and the previous plan + rule"],
        ["profit, backorder, gap to monolithic CP-SAT at the same wall time; every schedule replayed week by week "
         f"({r_(WU.RUNS['rolling_anatomy'])})"],
        ledger_filter(D, ["RH"]),
        table(["W", "Commit + look-ahead (shifts), budget", "Profit", "vs best rule", "vs monolithic, same wall time",
               "Backorder", f"Below the rule, or backorder ≥ {money(WU.RH_PRED['collapse_backorder'])}", "Run"],
              rows) + "\n\n" + wu_refs(WU.rolling_decision(D).strip()) + "\n\n" + wu_refs(WU.near_rule(D).strip()),
        ["At 30 minutes CP-SAT on this model is limited by search, not by how far it sees: a longer look-ahead made it "
         "worse at equal budget.",
         "Without a terminal value rolling is fragile: more search inside a window exploits the window's end "
         "(hypothesis, one supporting test)."],
        ["A terminal value or any other coupling between windows; an interval model; repeat runs."],
        [r_(x["run"]) for x in D["rolling"]] + [f"{r_(WU.RUNS['rolling_anatomy'])} (weekly replay)"])


def card_D9(D) -> str:
    rows = []
    for W, m in sorted(D["lp_probe"].items()):
        s = WU.lp_split(m)
        rows.append([W, money(m["ceiling"]["ceiling"], 2), money(m["lp"]["bound"], 2), money(s["gap"], 2),
                     money(s["revenue_short"], 2), money(s["production_over_floor"], 2), money(s["wip"], 2),
                     money(s["fg"], 2), money(s["backorder"], 2), pct(m["fractional_share"])])
    return card(
        "D9", "Where the LP bound sits below the ceiling", f"done {day(WU.RUNS['lp_probe'][14])}",
        "The LP bound sits a near-constant amount below the ceiling at every opening state: what is that amount?",
        ["opening state W"],
        ["ALTERNATING_92; the LP solved alone, HiGHS interior point"],
        ["the LP optimum split into the model's cost terms, overall and by week; E's and A/B's busy share in the LP "
         "solution; the share of start variables that are fractional"],
        ledger_filter(D, ["L"]),
        table(["W", "Ceiling", "LP bound", "Ceiling − LP", "Revenue short", "Production over floor", "WIP holding",
               "FG holding", "Backorder", "Fractional starts"], rows),
        ["The gap is holding cost: the LP ships everything on time at the production floor and pays only to hold the "
         "build-ahead that E's capacity forces. It carries E's capacity as divisible time; what it relaxes is "
         "integrality (split lots, part batches, part setups).",
         "How the few percent between the LP bound and the best schedules splits into that slack and profit the solvers "
         "miss is not shown."],
        [],
        [r_(r) for W, r in sorted(WU.RUNS["lp_probe"].items())])


# --------------------------------------------------------------------------------------
# 6. the campaign (F, S)
# --------------------------------------------------------------------------------------
def ledger_runs() -> Dict[str, Optional[str]]:
    L = C.load_ledger()
    return {k: (v.get("run") if v.get("exit") == 0 else None) for k, v in L["steps"].items()}


def step_status(L, sid) -> str:
    rec = L["steps"].get(sid)
    if not rec:
        return "pending"
    if rec.get("exit") == 0 and rec.get("run"):
        return f"done `{rec['run'][:15]}`" + (" **disturbed**" if rec.get("disturbed") else "")
    return "skipped" if rec.get("skipped") else f"**failed** (exit {rec.get('exit')})"


def firmup_data() -> Dict[int, Dict[str, Any]]:
    R = ledger_runs()
    out = {}
    for W in C.FIRMUP_WARMUPS:
        e: Dict[str, Any] = {"W": W}
        g = metrics(R.get(f"F-g{W}"))
        old = metrics(C.EXISTING["grad3"][W])
        if g:
            prof = {s["seed"]: s["profit"] for s in g["seeds"]}
            e["seeds"] = prof
            e["g3"] = max(prof[s] for s in (0, 1, 2))
            e["g10"] = max(prof.values())
            e["gmed"] = float(np.median(list(prof.values())))
            e["rep_diff"] = max(abs(prof[s["seed"]] - s["profit"]) for s in old["seeds"])
            e["ref_agree"] = bool(g.get("reference_agrees"))
            e["wall"] = [s.get("grad_wall_s") for s in g["seeds"]]
            e["cpu"] = [s.get("grad_cpu_s") for s in g["seeds"]]
            e["best_rule"], e["best_rule_profit"] = g["best_rule"], g["best_rule_profit"]
        draws = {0: C.EXISTING["rule_s0"][W]}
        for s in C.FIRMUP_NEW_SEEDS:
            draws[s] = R.get(f"F-r{W}-s{s}")
        e["draw_runs"] = draws
        e["draws"] = {s: metrics(r)["incumbent"] for s, r in draws.items() if metrics(r)}
        e["new_cp"] = [r for r in [R.get(f"F-r{W}-s{s}") for s in C.FIRMUP_NEW_SEEDS] + [R.get(f"F-h{W}")]
                       + ([R.get(f"F-long{W}")] if W == C.LONG_W else []) if r]
        hh = R.get(f"F-h{W}")
        e["hint_new"] = metrics(hh)["incumbent"] if metrics(hh) else None
        e["hint_old"] = metrics(C.EXISTING["grad_s0"][W])["incumbent"]
        if W == C.LONG_W and metrics(R.get(f"F-long{W}")):
            lr = R[f"F-long{W}"]
            e["long"] = {"run": lr, "m": metrics(lr), "curve": series(lr, "incumbent")}
        out[W] = e
    return out


def first_above(curve: np.ndarray, x: float) -> Optional[float]:
    for row in curve:
        if row[1] > x + 1e-6:
            return float(row[0])
    return None


def firmup_verdicts(F) -> List[List[str]]:
    P = C.PRED
    have = all("g3" in e and len(e["draws"]) == 3 for e in F.values())
    rows = []
    texts = {k: (t, p) for k, t, p in C.PRED_TEXT}

    def add(k, ok, detail=""):
        t, p = texts[k]
        rows.append([k, t, f"{p:.2f}", verdict(ok) + (f": {detail}" if detail else "")])
    # F0 plumbing
    if have:
        rep = all(e["rep_diff"] <= P["F0"]["rep_tol"] for e in F.values())
        agree = all(e["ref_agree"] for e in F.values()) and all(
            metrics(r).get("all_three_sims_agree") for e in F.values() for r in e["new_cp"])
        alone = all(metrics(r)["wall"] >= P["F0"]["min_budget_share"] * params(r)["budget"]
                    and metrics(r)["load"]["load_mean"] <= params(r)["workers"] + P["F0"]["load_slack"]
                    for e in F.values() for r in e["new_cp"])
        add("F0", rep and agree and alone,
            f"seeds 0–2 max difference {money(max(e['rep_diff'] for e in F.values()), 4)}; scorers agree "
            f"{'yes' if agree else 'NO'}; full budget and load within bounds {'yes' if alone else 'NO'}")
    else:
        add("F0", None)
    if have:
        sp = {W: max(e["draws"].values()) - min(e["draws"].values()) for W, e in F.items()}
        add("F1", all(v <= P["F1"]["max_spread"] for v in sp.values()),
            ", ".join(f"W = {W} {money(v)}" for W, v in sorted(sp.items())))
        b = {W: e["g3"] > max(e["draws"].values()) for W, e in F.items()}
        add("F2", b[7] and b[14], ", ".join(f"W = {W} g3 {signed(F[W]['g3'] - max(F[W]['draws'].values()))} vs the "
                                            "best draw" for W in (7, 14)))
        add("F3", b[10], f"g3 {signed(F[10]['g3'] - max(F[10]['draws'].values()))} vs the best draw")
        pi = {W: float(np.mean([g > d for g in e["seeds"].values() for d in e["draws"].values()])) for W, e in F.items()}
        add("F4", pi[7] >= 0.5 and pi[14] >= 0.5 and pi[10] < 0.5, ", ".join(f"W = {W} π = {pi[W]:.2f}" for W in sorted(pi)))
        gain = {W: e["g10"] - e["g3"] for W, e in F.items()}
        add("F5", sum(v >= P["F5"]["min_gain"] for v in gain.values()) >= P["F5"]["min_states"],
            ", ".join(f"W = {W} {signed(v)}" for W, v in sorted(gain.items())))
    else:
        for k in ("F1", "F2", "F3", "F4", "F5"):
            add(k, None)
    e = F.get(C.LONG_W, {})
    if "long" in e and "g3" in e:
        c = e["long"]["curve"]
        t3, t10 = first_above(c, e["g3"]), first_above(c, e["g10"])
        add("F6", t3 is not None, f"passed g3 at {t3:,.0f} s" if t3 is not None else
            f"never (end {money(e['long']['m']['incumbent'])} vs g3 {money(e['g3'])})")
        add("F7", t10 is not None, f"passed g10 at {t10:,.0f} s" if t10 is not None else
            f"never (end {money(e['long']['m']['incumbent'])} vs g10 {money(e['g10'])})")
    else:
        add("F6", None)
        add("F7", None)
    if have and all(e["hint_new"] is not None for e in F.values()) and "long" in F.get(C.LONG_W, {}):
        ok, det = True, []
        for W, e in sorted(F.items()):
            others = list(e["seeds"].values()) + list(e["draws"].values())
            if W == C.LONG_W:
                others.append(e["long"]["m"]["incumbent"])
            if W == 14:
                others.append(metrics(C.EXISTING["rule_s0_600"][14])["incumbent"])
            pipe = max(e["hint_new"], e["hint_old"])
            ok &= pipe >= max(others)
            det.append(f"W = {W} gradient → CP-SAT {money(pipe)} vs best other {money(max(others))}")
        add("F8", ok, "; ".join(det))
    else:
        add("F8", None)
    return rows


def firmup_tables(F) -> str:
    if not any("g3" in e for e in F.values()):
        return "*No phase F results yet.*"
    out = []
    rows = []
    for W, e in sorted(F.items()):
        if "seeds" not in e:
            continue
        s = e["seeds"]
        rows.append([W, " / ".join(money(s[k]) for k in sorted(s)), money(e["g3"]), money(e["g10"]), money(e["gmed"]),
                     money(e["rep_diff"], 4), f"{np.median([x for x in e['wall'] if x]):.0f} s / "
                                               f"{np.median([x for x in e['cpu'] if x]):.0f} CPU-s"])
    out.append("Gradient seeds 0–9 (profit by seed):\n\n" + table(
        ["W", "Seeds 0–9", "g3", "g10", "Median", "Seeds 0–2 vs earlier run (max diff)", "Median wall / CPU per seed"],
        rows))
    rows = []
    for W, e in sorted(F.items()):
        d = e["draws"]
        if not d:
            continue
        cells = [money(d[s]) if s in d else "pending" for s in sorted(e["draw_runs"])]
        g = e.get("g3")
        pi = (float(np.mean([x > y for x in e["seeds"].values() for y in d.values()])) if "seeds" in e and len(d) == 3
              else None)
        full = len(d) == len(e["draw_runs"])
        med = float(np.median(list(d.values()))) if full else None
        rows.append([W] + cells + [money(max(d.values()) - min(d.values())) if full else "pending",
                                   money(med) if full else "pending",
                                   signed(g - med) if (g and full) else "pending",
                                   f"{pi:.2f}" if pi is not None else "pending"])
    out.append("CP-SAT from the best rule, 1,800 s, 8 workers (one draw per seed):\n\n" + table(
        ["W"] + [f"Seed {s}" for s in [0] + list(C.FIRMUP_NEW_SEEDS)]
        + ["Spread", "Median draw", "g3 − median draw", "π"], rows))
    rows = [[W, money(e["hint_old"]), money(e["hint_new"]) if e["hint_new"] is not None else "pending"]
            for W, e in sorted(F.items())]
    out.append("CP-SAT from the gradient, 600 s:\n\n" + table(
        ["W", "From the best of seeds 0–2 (seed 0, D5/D7)", "From the best of seeds 0–9 (seed 1, F)"], rows))
    e = F.get(C.LONG_W, {})
    if "long" in e:
        c, m = e["long"]["curve"], e["long"]["m"]
        pts = [t for t in (88.5, 600, 1800, 3600, 7200, 10800, C.CPSAT["long_budget"]) if t <= m["wall"] + 1]
        out.append(f"The {C.CPSAT['long_budget'] / 3600:.0f}-hour run at W = {C.LONG_W} (seed {C.LONG_SEED}):\n\n" + table(
            ["Wall time (s)"] + [f"{t:,.0f}" for t in pts],
            [["Incumbent"] + [money(at_time(c, t)) for t in pts]]) + f"\n\nDual bound at the end {money(m['bound'])}; "
                                                                     f"first above g3 at "
            + (f"{first_above(c, e['g3']):,.0f} s" if first_above(c, e['g3']) is not None else "never")
            + ", above g10 at " + (f"{first_above(c, e['g10']):,.0f} s" if first_above(c, e['g10']) is not None else "never")
            + f", above the median seed at " + (f"{first_above(c, e['gmed']):,.0f} s" if first_above(c, e['gmed']) is not None
                                                 else "never") + ".")
    return "\n\n".join(out)


def sweep_data() -> Dict[str, Dict[str, Any]]:
    R = ledger_runs()
    out = {}
    for P in C.ALL_SWEEP:
        if P == "ALTERNATING_92":
            g, rr, hh, lpr = R.get(f"F-g{C.SWEEP_W}"), C.EXISTING["rule_s0"][C.SWEEP_W], R.get(f"F-h{C.SWEEP_W}"), \
                C.EXISTING["lp"][C.SWEEP_W]
        else:
            g, rr, hh, lpr = R.get(f"S-{P}-g"), R.get(f"S-{P}-r"), R.get(f"S-{P}-h"), R.get(f"S-{P}-r")
        st = C.pattern_stats(DEMAND_PATTERNS[P])
        e: Dict[str, Any] = {"P": P, "stats": st, "runs": [x for x in (g, rr, hh) if x]}
        mg, mr, mh, ml = metrics(g), metrics(rr), metrics(hh), metrics(lpr)
        if mg:
            prof = {s["seed"]: s["profit"] for s in mg["seeds"]}
            e.update(g3=max(prof[s] for s in (0, 1, 2)), g10=max(prof.values()), gmed=float(np.median(list(prof.values()))),
                     best_rule=mg["best_rule"], rule=mg["best_rule_profit"], ref_agree=bool(mg.get("reference_agrees")))
        if mr:
            e.setdefault("rule", mr["best_rule_profit"])
            e.setdefault("best_rule", mr["best_rule"])
            e.update(cp_rule=mr["incumbent"], ceiling=mr["ceiling"], commander=mr["commander"],
                     agree_r=bool(mr.get("all_three_sims_agree")))
            lp = (ml or {}).get("lp")
            e["lp"] = lp["bound"] if lp and lp.get("status") == "OPTIMAL" else None
            e["ub"] = min(x for x in (e["lp"], e["ceiling"]) if x is not None)
            log = (RUNS_DIR / rr / "log.txt").read_text().splitlines()
            e["open_line"] = next((ln for ln in log if ln.startswith("open state (reference sim)")), "")
        if mh:
            e["cp_grad"] = mh["incumbent"]
            e["agree_h"] = bool(mh.get("all_three_sims_agree"))
        out[P] = e
    return out


def sweep_verdicts(S) -> List[List[str]]:
    P = C.PRED
    texts = {k: (t, p) for k, t, p in C.PRED_TEXT}
    rows = []

    def add(k, ok, detail=""):
        t, p = texts[k]
        rows.append([k, t, f"{p:.2f}", verdict(ok) + (f": {detail}" if detail else "")])
    done = {k: e for k, e in S.items() if all(x in e for x in ("g3", "cp_rule", "cp_grad"))}
    complete = len(done) == len(S)
    if complete:
        same = len({e["open_line"] for e in S.values()}) == 1 and len({round(e["ceiling"], 6) for e in S.values()}) == 1
        agree = all(e["ref_agree"] and e["agree_r"] and e["agree_h"] for e in S.values())
        new = [r for k, e in S.items() if k != "ALTERNATING_92" for r in e["runs"][1:]]
        alone = all(metrics(r)["wall"] >= C.PRED["F0"]["min_budget_share"] * params(r)["budget"]
                    and metrics(r)["load"]["load_mean"] <= params(r)["workers"] + C.PRED["F0"]["load_slack"] for r in new)
        lp_ok = all(e["lp"] is not None for e in S.values())
        add("S0", same and agree and alone and lp_ok, f"one opening state {'yes' if same else 'NO'}; scorers agree "
            f"{'yes' if agree else 'NO'}; alone with full budget {'yes' if alone else 'NO'}; LP optimal everywhere "
            f"{'yes' if lp_ok else 'NO'}")
        near = [k for k, e in S.items() if e["rule"] / e["ub"] >= P["S1"]["rule_share_min"]]
        add("S1", (all(S[k]["g3"] < S[k]["rule"] for k in near) if near else None),
            ", ".join(f"{k}: rule {pct(S[k]['rule'] / S[k]['ub'])} of bound, g3 {signed(S[k]['g3'] - S[k]['rule'])}"
                      for k in near) or "no pattern has a rule at ≥ 99% of the LP bound: not testable")
        nf = [k for k, e in S.items() if e["stats"]["front_load"] == 0]
        ba = [S[k]["stats"]["build_ahead"] for k in nf]
        rho2 = spearman(ba, [S[k]["rule"] / S[k]["ub"] for k in nf])
        rho3 = spearman(ba, [S[k]["g3"] - S[k]["rule"] for k in nf])
        add("S2", rho2 <= P["S2"]["rho_max"], f"ρ = {rho2:.2f} over {len(nf)} patterns")
        add("S3", rho3 >= P["S3"]["rho_min"], f"ρ = {rho3:.2f} over {len(nf)} patterns")
        big = [k for k, e in S.items() if e["stats"]["build_ahead"] >= P["S4"]["build_min"]]
        add("S4", all(S[k]["g3"] > S[k]["rule"] for k in big),
            ", ".join(f"{k} {signed(S[k]['g3'] - S[k]['rule'])}" for k in big))
        weak = [k for k, e in S.items() if e["rule"] / e["ub"] < P["S5"]["rule_share_below"]]
        add("S5", all(S[k]["g3"] > S[k]["cp_rule"] for k in weak),
            ", ".join(f"{k} g3 {signed(S[k]['g3'] - S[k]['cp_rule'])} vs CP-SAT" for k in weak))
        win = [k for k, e in S.items() if e["g3"] > e["rule"]]
        add("S6", all(S[k]["cp_grad"] >= max(S[k]["cp_rule"], S[k]["g10"], S[k]["rule"]) for k in win),
            ", ".join(f"{k} {'yes' if S[k]['cp_grad'] >= max(S[k]['cp_rule'], S[k]['g10'], S[k]['rule']) else 'NO'}"
                      for k in win))
        e = S["SHAPE_PPLL"]
        add("S7", e["rule"] > e["g3"], f"best rule {signed(e['rule'] - e['g3'])} vs g3")
    else:
        for k in ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7"):
            add(k, None, f"{len(done)} of {len(S)} patterns complete" if k == "S0" else "")
    return rows


def sweep_table(S) -> str:
    rows = []
    for k, e in S.items():
        st = e["stats"]
        if "g3" not in e and "cp_rule" not in e:
            rows.append([f"`{k}`", f"{st['build_ahead']:.0f}", f"{st['front_load']:.0f}"] + ["pending"] * 8)
            continue
        ub = e.get("ub")
        sh = (lambda x: "pending" if x is None else f"{money(x)} ({pct(x / ub)})" if ub else money(x))
        vals = [e.get(k) for k in ("g10", "cp_rule", "cp_grad", "rule")]
        best = max(vals) if all(v is not None for v in vals) else None
        rows.append([f"`{k}`", f"{st['build_ahead']:.0f}", f"{st['front_load']:.0f}",
                     money(e["lp"]) if e.get("lp") is not None else "pending", money(e["commander"]) if "commander" in e else "pending", sh(e.get("rule")), sh(e.get("g3")), sh(e.get("g10")),
                     sh(e.get("cp_rule")), sh(e.get("cp_grad")), sh(best) if best is not None else "pending"])
    return table(["Pattern", "Build-ahead", "Front-load", "LP bound", "Commander", "Best rule", "g3", "g10",
                  "CP-SAT from rule, 1,800 s", "CP-SAT from gradient, 600 s", "Best found"], rows)


def sec_campaign() -> str:
    L = C.load_ledger()
    F, S = firmup_data(), sweep_data()
    steps = [[s["id"], s["what"], f"{s['est'] / 60:.0f} min", step_status(L, s["id"])] for s in C.STEPS]
    hF = sum(s["est"] for s in C.STEPS if s["phase"] == "F") / 3600
    hS = sum(s["est"] for s in C.STEPS if s["phase"] == "S") / 3600
    cmds = "\n".join(f"{s['id']:<16} {C.command(s, L if L['steps'] else None)}" for s in C.STEPS)
    chk = metrics(CHECK_RUN)
    chk_line = (f"Pre-flight check {r_(CHECK_RUN)}: {headline(CHECK_RUN)}. (The same check passed unlogged before launch; "
                "it was re-run as a logged run during the first campaign step.)" if chk else "Pre-flight check: not logged.")
    nF = sum(1 for s in C.STEPS if s["phase"] == "F" and step_status(L, s["id"]).startswith("done"))
    nS = sum(1 for s in C.STEPS if s["phase"] == "S" and step_status(L, s["id"]).startswith("done"))
    totF = sum(1 for s in C.STEPS if s["phase"] == "F")
    totS = sum(1 for s in C.STEPS if s["phase"] == "S")
    g = C.GRAD
    defs = "\n".join(f"- *{k}*: {v.format(**{'fg0': chk['hashes']['ALTERNATING_92']['init_fg'], 'started': chk['hashes']['ALTERNATING_92']['open']['started']}) if chk else v}"
                     for k, v in C.DEFINITIONS)
    return f"""## 5. The campaign: firm-up of ALTERNATING_92 (F) and a pattern sweep (S)

**Status:** phase F {nF}/{totF} runs done, phase S {nS}/{totS} (pre-registered 2026-11-12 in [[publication_plan]]
§2.7.2 before any campaign run). Single source of truth: `tensorfab/minifab/campaign.py`; the runs and their ids
are recorded in `tensorfab/runs/campaign_firmup_sweep.json`. {chk_line}

**Why.** Every comparison so far rests on one demand pattern, on the best of 3 gradient seeds, and on one CP-SAT run
per configuration (CP-SAT with several workers is not deterministic). Phase F measures both spreads and how long
CP-SAT needs to match the gradient. Phase S asks whether the gradient's edge follows the build-ahead the demand forces,
or is a property of one instance.

### 5.1 Phase F: firm-up (~{hF:.1f} h)

**Question.** Does "the gradient beats CP-SAT from the rule on ALTERNATING_92" survive repeat CP-SAT runs, more
gradient seeds, and a much longer solve?

**Changed**
- gradient seed: 0–9 at each opening state (was 0–2);
- CP-SAT seed: 1 and 2 at {C.CPSAT['rule_budget']:,.0f} s from the best rule at each opening state (seed 0 is the
  earlier run), giving three draws per state;
- CP-SAT's hint: also the best of the 10 gradient seeds ({C.CPSAT['grad_budget']:,.0f} s, seed 1);
- CP-SAT budget: one {C.CPSAT['long_budget']:,.0f} s ({C.CPSAT['long_budget'] / 3600:.0f} h) solve from the best rule at
  W = {C.LONG_W} (seed {C.LONG_SEED}), where the margin is thinnest.

**Held fixed:** ALTERNATING_92; opening states W = {', '.join(map(str, sorted(C.FIRMUP_WARMUPS)))}; the gradient
recipe (Adam lr {g['lr']}, {g['steps']} steps, batch {g['batch']}, clip {g['clip']:,.0f}, the same initialisation);
CP-SAT model, default parameters, {C.CPSAT['workers']} workers, alone; the best rule re-picked per state as before.

**Measured:** each seed's profit and wall/CPU time; seeds 0–2 against the earlier runs (must match); each CP-SAT
draw's incumbent at {C.CPSAT['rule_budget']:,.0f} s and its spread; π; the long run's incumbent over time and the
first time it passes g3, g10 and the median seed; whether gradient → CP-SAT stays the best schedule.

### 5.2 Phase S: pattern sweep (~{hS:.1f} h)

**Question.** Across demand patterns, does the gradient's advantage over the rules (and over CP-SAT) grow with the
build-ahead the demand forces, and vanish where the rules are near-optimal?

**Changed:** the weekly split of demand only: {len(C.SWEEP)} new patterns in three families (below).

**Held fixed:** total demand {C.SWEEP_TOTAL} lots in 4 weeks for every pattern, so the warm-up rate, the opening state
(W = {C.SWEEP_W}), the ceiling and the gradient's initial scores are identical across all {len(C.ALL_SWEEP)} (checked
before launch: one state hash); everything in §1; the same methods and budgets for every pattern (gradient seeds
0–9; CP-SAT {C.CPSAT['rule_budget']:,.0f} s from the best rule and {C.CPSAT['grad_budget']:,.0f} s from the gradient's
best of 10, seed 0; LP bound by HiGHS interior point). ALTERNATING_92 joins from phase F and the earlier W = 14 runs;
its from-rule comparison uses the seed-0 draw, like every other pattern.

**Measured:** per pattern: the LP bound and ceiling, Commander, the best of {len(DISPATCH_FULL) * len(LOOK_SHIFTS) * len(CAPS)}
rules, g3, g10 and the median seed, CP-SAT from the rule and from the gradient, the best schedule found; their shares
of the LP bound; rank correlations against build-ahead.

{table(C.PATTERN_HEAD, C.pattern_rows())}

- *Peak family* [L, L, P, P]: the peak weeks from 100% to 145% of capacity, the low weeks taking up the rest of the
  {C.SWEEP_TOTAL} lots. ALTERNATING_92 is its 133% member.
- *Shape family:* the other orders of ALTERNATING_92's weeks. SHAPE_PPLL puts both peaks first, so no build-ahead is
  possible and part of the demand must ship late.
- *Random family:* `campaign.draw_random_pattern(seed)`, seeds {', '.join(map(str, C.RANDOM_SEEDS))}: Dirichlet({C.RANDOM_ALPHA:g})
  shares of {C.SWEEP_TOTAL} lots, largest-remainder rounding, weeks redrawn if outside {C.RANDOM_LO}–{C.RANDOM_HI}; accepted
  as drawn (all three came out front-loaded).

### 5.3 Terms

{defs}

### 5.4 Predictions and verdicts (pre-registered; verdicts computed from the runs)

{table(['', 'Prediction', 'My probability', 'Verdict'], firmup_verdicts(F) + sweep_verdicts(S))}

**Decision rules**
{bullets([f"*{ph}.* {t}" for ph, t in C.DECISIONS])}

### 5.5 Results, phase F

{firmup_tables(F)}

### 5.6 Results, phase S

{sweep_table(S)}

### 5.7 Steps

Sequential and alone: before each step the 1-minute load must fall below {C.IDLE_LOAD:g} (waited for up to
{C.IDLE_WAIT_S // 60} min, recorded).

{table(['Step', 'What', 'Estimate', 'Status'], steps)}

Commands (`@step` arguments resolve to that step's run id at execution):

```
{cmds}
```"""


# --------------------------------------------------------------------------------------
# 7-9
# --------------------------------------------------------------------------------------
def cores(D) -> Dict[str, Optional[float]]:
    """Cores kept busy (CPU-seconds / wall seconds), from the runs that recorded both."""
    g = [s["grad_cpu_s"] / s["grad_wall_s"] for s in (D["cpu"] or {}).get("seeds", []) if s.get("grad_cpu_s")]
    c = [x["m"]["load"]["cpu_s"] / x["m"]["wall"] for x in D["rolling"]
         if x["m"]["workers"] == 8 and x["m"].get("load", {}).get("cpu_s")]
    return {"gradient": float(np.median(g)) if g else None, "cpsat8": float(np.median(c)) if c else None}


def sec_not_shown(D) -> str:
    k = cores(D)
    comp = (f"the gradient keeps ~{k['gradient']:.1f} cores busy and 8-worker CP-SAT ~{k['cpsat8']:.1f}"
            if k["gradient"] and k["cpsat8"] else "core counts differ between the methods")
    return f"""## 6. What none of this shows yet

- **One pattern carries the gradient-vs-CP-SAT result** until phase S reports; three opening states, one formulation.
- **CP-SAT is one time-indexed formulation**, mostly with default parameters. Not tried: a terminal value or other
  coupling between rolling windows, an interval model, other solver parameters.
- **Optimality:** the best schedules sit a few percent below the LP bound; how that splits into the bound's slack
  (whole lots, batches, setups relaxed) and profit the solvers miss is not shown.
- **Robustness to disturbances:** every schedule is open-loop, tailored to one known future, in a deterministic fab.
  Rules react; the gradient's tape does not. Phase 3 of the plan covers this.
- **PM is off.** Headline numbers for a paper should be re-run with `pm=True` (open question 8).
- **Equal-compute comparison:** {comp}; wall times are on one Mac.
- **SimpleFab's PPO results** were only ever compared with a push rule; a demand-gated rule there is untested."""


def catalogued(D) -> set:
    s = set(NOT_RESULTS) | {CHECK_RUN}
    for v in XRUNS.values():
        s |= set(v)

    def walk(x):
        if isinstance(x, str):
            s.add(x)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(WU.RUNS)
    walk(C.EXISTING)
    s |= {r for r in ledger_runs().values() if r}
    return s


def reg_command(run: str) -> str:
    """The command that produced a run, rebuilt from its recorded arguments (dict-valued records are not CLI flags)."""
    if run == CHECK_RUN:
        return "`python -m tensorfab.minifab.campaign --check`"
    import shlex
    name = run.split("_", 1)[1].split("-")[0]
    parts = ["python", "-m", "tensorfab.minifab." + name[len("minifab_"):]]
    for k, v in params(run).items():
        flag = "--" + k.replace("_", "-")
        if v is None or v == "" or v is False or isinstance(v, dict):
            continue
        if v is True:
            parts.append(flag)
        elif isinstance(v, list):
            parts += [flag] + [shlex.quote(str(x)) for x in v]
        else:
            parts += [flag, shlex.quote(str(v))]
    return "`" + " ".join(parts) + "`"


def sec_runs(D) -> str:
    rows = [[r_(r), why] for r, why in sorted(NOT_RESULTS.items())]
    allr = sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir() and "_minifab_" in p.name)
    cat = catalogued(D)
    running = [r for r in allr if not (RUNS_DIR / r / "meta.json").exists()]
    loose = [r for r in allr if r not in cat and r not in running]
    loose_txt = ("Every finished Mini-Fab run directory is catalogued in this note." if not loose else
                 "**Not yet catalogued** (a finished run that no card or list mentions): " + ", ".join(r_(r) for r in loose))
    if running:
        loose_txt += " In progress when this note was generated: " + ", ".join(r_(r) for r in running) + "."
    idx = [[r_(r), headline(r)[:160].replace("|", "\\|"), reg_command(r)] for r in allr
           if r in cat and r not in NOT_RESULTS and r not in running]
    return f"""## 7. Smoke tests, failed and superseded runs

{table(['Run', 'Why it is not a result'], rows)}

{loose_txt}

## 8. Run index

Every result run, its logged headline (truncated) and the command rebuilt from its recorded arguments. Full detail in
`tensorfab/runs/<id>/`.

{table(['Run', 'Headline', 'Command'], idx)}"""


def index_rows(D, F, S) -> List[List[str]]:
    L = C.load_ledger()
    nF = sum(1 for s in C.STEPS if s["phase"] == "F" and step_status(L, s["id"]).startswith("done"))
    nS = sum(1 for s in C.STEPS if s["phase"] == "S" and step_status(L, s["id"]).startswith("done"))
    totF = sum(1 for s in C.STEPS if s["phase"] == "F")
    totS = sum(1 for s in C.STEPS if s["phase"] == "S")
    M = D["margins"]
    rob = D["robust"]["ALTERNATING_92"]
    wins = sum(s["vs_best_rule"] > 0 for c in rob for s in c["seeds"])
    n = sum(len(c["seeds"]) for c in rob)
    others = [s["vs_best_rule"] for p in WU.PATTERN_ORDER if p != "ALTERNATING_92" for c in D["robust"][p] for s in c["seeds"]]
    st = lambda done, tot: "done" if done == tot else ("planned" if done == 0 else f"running ({done}/{tot})")
    return [
        ["G1", day(WU.RUNS["gates"]), "Do the four implementations agree?", "done",
         headline(WU.RUNS["gates"])],
        ["X1", day(XRUNS["speed"][0]), "How fast is the exact tensor tick?", "done (re-run pending)",
         "memory-bound; faster exact variants exist, one of them gradient-safe"],
        ["X2", day(XRUNS["scaling"][0]), "Does the speed-up survive a bigger register?", "done",
         "it shrinks as the register grows; speed is not the claim"],
        ["X3", day(XRUNS["stage_a"][0]), "Can the gradient reach the rules from random scores?", "superseded",
         "K1 FAIL, K2 only by the letter"],
        ["X4", day(XRUNS["objective"][0]), "What does the fixed-release objective reward?", "correction",
         "throughput plus earliness; X3's gains were single lots"],
        ["X5", day(XRUNS["horizon"][0]), "How long must a run be?", "decided",
         "300 shifts, score shifts 20–295"],
        ["X6", day(XRUNS["long_horizon"][0]), "Does the gradient need a planning window?", "correction",
         "no; only CP-SAT does"],
        ["X7", day(XRUNS["cost"][0]), "Which cost terms (fixed releases)?", "superseded",
         "holding alone ranks schedules; neither gradient kept up at 300 shifts"],
        ["D1", day(WU.RUNS["warmup"]), "How long a warm-up?", "decided", "W = 14 default; small differences are noise"],
        ["D2", day(WU.RUNS["probe"]), "Baselines; what the gradient sees; first optimisation", "done",
         "rules near the ceiling except ALTERNATING_92, where the gradient beats them"],
        ["D3", day(WU.RUNS["grad"][14]), "Is the gradient's win real?", "done",
         "yes on every seed; the reference sim agrees"],
        ["D4", day(WU.RUNS["robust"]["ALTERNATING_92"]), "Robust to opening state, seed, load?", "done",
         f"beats the best rule on ALTERNATING_92 {wins}/{n}; elsewhere {sum(x > 0 for x in others)}/{len(others)}"],
        ["D5", day(WU.RUNS["cpsat_rule"][14][0]), "CP-SAT against the gradient, W = 14", "done",
         f"gradient {signed(M[14]['grad_minus_cp'])} vs 1,800 s of CP-SAT; gradient → CP-SAT best"],
        ["D6", day(WU.RUNS["load"]), "How loaded is the fab?", "done", "only ALTERNATING_92 forces build-ahead"],
        ["D7", day(WU.RUNS["grad"][7]), "Replication at W = 7, 10", "done",
         ", ".join(f"W = {W} {signed(M[W]['grad_minus_cp'])}" for W in sorted(M)) + " (gradient vs CP-SAT)"],
        ["D8", day(D["rolling"][0]["run"]), "A stronger CP-SAT (rolling, parameters)?", "done",
         "no variant beat monolithic CP-SAT; rolling without a terminal value is fragile"],
        ["D9", day(WU.RUNS["lp_probe"][14]), "Where does the LP bound sit?", "done",
         "its gap to the ceiling is all holding cost"],
        ["F", "2026-11-12", "Firm-up: repeat CP-SAT, 10 seeds, a 4-hour solve", st(nF, totF), "see §5"],
        ["S", "2026-11-12", "Pattern sweep: 10 patterns, one opening state", st(nS, totS), "see §5"],
    ]


def build(out_dir: Path) -> Path:
    D = WU.load_all()
    F, S = firmup_data(), sweep_data()
    idx = table(["ID", "Date", "Question", "Status", "In one line"], index_rows(D, F, S))
    head = f"""# Mini-Fab experiment register

*Generated by `tensorfab/minifab/experiment_register.py` on {datetime.now():%Y-%m-%d %H:%M} from the logged runs,
`minifab/config.py` and `tensorfab/minifab/campaign.py`. Do not edit by hand: re-run the script. Every number is read
from a run directory or computed from the code.*

**Related notes:** {LINKS}

## How to read this note

- **One card per experiment**, always in the same order: the question; what it **changed**; what it **held fixed**
  (beyond the standing setup of §1); what it **measured**; the **predictions** written into [[publication_plan]]
  before it ran, with their verdicts; the **result**; how to **read** it; what it does **not show**; the **runs**.
- **IDs:** G = verification; X = the fixed-release experiments ([T97]'s framing, before 2026-11-11), kept for the
  record; D = the demand problem; F and S = the campaign under way.
- **Status words:** done · decided (it set a parameter) · correction (it overturned an earlier reading) · superseded
  (the framing changed) · running · planned.
- Run ids are directories under `tensorfab/runs/`. "Settings" lines list every parameter a run recorded, verbatim.

## Index

{idx}"""
    text = "\n\n".join([head, sec_setup(D), "## 2. Verification\n\n" + card_G1(),
                        "## 3. Fixed-release experiments (superseded framing)\n\n" + "\n\n".join(x_cards()),
                        "## 4. The demand problem\n\n" + "\n\n".join([card_D1(D), card_D2(D), card_D3(D), card_D4(D),
                                                                      card_D5(D), card_D6(D), card_D7(D), card_D8(D),
                                                                      card_D9(D)]),
                        sec_campaign(), sec_not_shown(D), sec_runs(D)]) + "\n"
    note = out_dir / NOTE
    note.write_text(text)
    return note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(VAULT))
    a = ap.parse_args()
    print(f"wrote {build(Path(a.out))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
