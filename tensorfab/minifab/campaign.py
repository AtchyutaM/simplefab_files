"""
campaign — the firm-up of ALTERNATING_92 (phase F) and the demand-pattern sweep (phase S).

Pre-registered in the vault plan (`publication_plan.md` §2.7.2, "Firm-up and pattern sweep") before
any of these runs. The full design, with every parameter, is section 5 of the vault note
"Mini-Fab experiment register", generated from this file by `experiment_register.py`.

This module is the single source of truth for the campaign: the note reads PATTERN_FAMILIES, STEPS,
EXISTING and PRED from here, and `--execute` runs exactly STEPS, nothing else.

    python -m tensorfab.minifab.campaign --check               # patterns, random draws, opening states, old runs
    python -m tensorfab.minifab.campaign --list [--phase F]    # every command, in order, with time estimates
    python -m tensorfab.minifab.campaign --prereg              # the pre-registration block for the plan
    caffeinate -i -m -s python -m tensorfab.minifab.campaign --execute --phase F

Execution is sequential and alone. Before each step the 1-minute load average must fall below
IDLE_LOAD (waited for up to IDLE_WAIT_S; the load at the start is recorded either way). Each step's
run directory is found by listing tensorfab/runs before and after it, and is recorded in LEDGER with
its exit code and times. A re-run skips completed steps, so an interrupted campaign resumes where it
stopped; a step whose input step failed is skipped and recorded as such.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from minifab.config import DEMAND_PATTERNS, E_CAPACITY_PER_SHIFT_PM_OFF, SHIFTS_PER_WEEK
from tensorfab.logbook import RUNS_DIR

ROOT = Path(__file__).resolve().parents[2]
LEDGER = RUNS_DIR / "campaign_firmup_sweep.json"
STEP_LOGS = RUNS_DIR / "campaign_firmup_sweep_logs"
IDLE_LOAD = 4.0              # 1-minute load average below which the machine counts as idle
IDLE_WAIT_S = 1800           # longest wait for idle before a step starts anyway (flagged)

# --------------------------------------------------------------------------------------
# patterns
# --------------------------------------------------------------------------------------
CAP_WEEK = E_CAPACITY_PER_SHIFT_PM_OFF * SHIFTS_PER_WEEK     # E's nominal weekly capacity, 93.33 lots (PM off)
SWEEP_TOTAL = 342                                            # ALTERNATING_92's 4-week demand, kept by every sweep pattern
RANDOM_SEEDS = (0, 1, 2)
RANDOM_ALPHA = 2.0                                           # Dirichlet concentration of the weekly shares
RANDOM_LO, RANDOM_HI = 28, 140                               # 0.3x and 1.5x of 93.33, rounded: weeks outside are redrawn

PATTERN_FAMILIES: Dict[str, List[str]] = {
    "peak": ["PEAK_100", "PEAK_110", "PEAK_120", "ALTERNATING_92", "PEAK_145"],
    "shape": ["ALTERNATING_92", "SHAPE_LPLP", "SHAPE_LPPL", "SHAPE_PPLL"],
    "random": [f"RANDOM_{s}" for s in RANDOM_SEEDS],
}
# run order of the sweep; ALTERNATING_92 at W = 14 is supplied by phase F and the earlier runs
SWEEP = ["PEAK_100", "PEAK_110", "PEAK_120", "PEAK_145", "SHAPE_LPLP", "SHAPE_LPPL", "SHAPE_PPLL",
         "RANDOM_0", "RANDOM_1", "RANDOM_2"]
ALL_SWEEP = ["ALTERNATING_92"] + SWEEP


def draw_random_pattern(seed: int, total: int = SWEEP_TOTAL) -> List[int]:
    """Weekly demand for the random family: Dirichlet(RANDOM_ALPHA) shares of `total`, rounded by largest
    remainder so the weeks sum to `total`; a draw with any week outside RANDOM_LO..RANDOM_HI is redrawn
    from the same generator. Accepted as drawn: no other selection."""
    rng = np.random.default_rng(seed)
    while True:
        x = total * rng.dirichlet([RANDOM_ALPHA] * 4)
        d = np.floor(x).astype(int)
        d[np.argsort(-(x - d), kind="stable")[: total - int(d.sum())]] += 1
        if d.min() >= RANDOM_LO and d.max() <= RANDOM_HI:
            return [int(v) for v in d]


def pattern_stats(weekly: List[int], cap: float = CAP_WEEK) -> Dict[str, Any]:
    """What a pattern asks of the fab, from the pattern alone (fluid, at E's nominal capacity, ignoring the
    opening state). carry[k] = lots that must already be in stock at the start of week k+1 to ship weeks
    k+1.. on time when no week makes more than `cap`: carry[k] = max(0, d[k] + carry[k+1] - cap).
      build_ahead  sum of carry over weeks 2-4: the fewest lot-weeks of stock the window itself must build
      front_load   carry at week 1: lots the window would need in hand at its start (only the opening
                   WIP and the 4 lots of initial FG can supply them; otherwise they ship late)"""
    c = [0.0] * (len(weekly) + 1)
    for k in range(len(weekly) - 1, -1, -1):
        c[k] = max(0.0, weekly[k] + c[k + 1] - cap)
    c = c[:-1]
    return {"weekly": list(weekly), "total": int(sum(weekly)), "mean_load": sum(weekly) / len(weekly) / cap,
            "peak_load": max(weekly) / cap, "carry": c, "build_ahead": float(sum(c[1:])), "front_load": float(c[0])}


# --------------------------------------------------------------------------------------
# the fixed recipes (every value passed explicitly, so params.json records it)
# --------------------------------------------------------------------------------------
GRAD = {"seeds": list(range(10)), "batch": 8, "steps": 300, "lr": 0.1, "clip": 1000.0}
CPSAT = {"workers": 8, "rule_budget": 1800.0, "grad_budget": 600.0, "long_budget": 14400.0}
LP = {"lp": "HIGHS_LP", "lp_params": "solver=ipm"}
FIRMUP_WARMUPS = (14, 10, 7)
FIRMUP_NEW_SEEDS = (1, 2)       # CP-SAT seeds for the repeat draws; seed 0 is the earlier run
LONG_W, LONG_SEED = 10, 3
SWEEP_W = 14

# earlier runs the campaign builds on (all ALTERNATING_92; checked by --check)
EXISTING = {
    "rule_s0": {7: "20261112-001037_minifab_demand_cpsat", 10: "20261112-005710_minifab_demand_cpsat",
                14: "20261111-223341_minifab_demand_cpsat"},          # CP-SAT from the rule, 1,800 s, seed 0
    "rule_s0_600": {14: "20261111-212501_minifab_demand_cpsat"},       # the first 600 s solve (second draw at 600 s)
    "grad_s0": {7: "20261112-004651_minifab_demand_cpsat", 10: "20261112-013325_minifab_demand_cpsat",
                14: "20261111-222322_minifab_demand_cpsat"},          # CP-SAT from the gradient (best of 3), 600 s
    "grad3": {7: "20261112-000131_minifab_demand_check", 10: "20261112-000604_minifab_demand_check",
              14: "20261111-190128_minifab_demand_check"},            # gradient seeds 0-2
    "lp": {7: "20261112-001037_minifab_demand_cpsat", 10: "20261112-005710_minifab_demand_cpsat",
           14: "20261111-221809_minifab_demand_cpsat"},               # LP bound (HiGHS interior point)
}

# measured durations (s) of the same commands in earlier runs, for the time estimates
EST = {"grad10": 870, "rule": 1820, "rule_lp": 2175, "grad_hint": 620, "long": 14420}


def _grad_args(pattern: str, W: int) -> Dict[str, Any]:
    return {"pattern": pattern, "warmup": W, **GRAD}


def _cp_args(pattern: str, W: int, budget: float, seed: int, hint: str, grad_step: str, lp: bool = False):
    a = {"pattern": pattern, "warmup": W, "budget": budget, "workers": CPSAT["workers"], "seed": seed,
         "hint": hint, "grad_run": "@" + grad_step}
    if lp:
        a.update(LP)
    return a


def build_steps() -> List[Dict[str, Any]]:
    S: List[Dict[str, Any]] = []
    for W in FIRMUP_WARMUPS:
        S.append({"id": f"F-g{W}", "phase": "F", "module": "demand_check", "args": _grad_args("ALTERNATING_92", W),
                  "est": EST["grad10"], "what": f"gradient, seeds 0–9, ALTERNATING_92, W = {W}"})
    for W in FIRMUP_WARMUPS:
        for s in FIRMUP_NEW_SEEDS:
            S.append({"id": f"F-r{W}-s{s}", "phase": "F", "module": "demand_cpsat",
                      "args": _cp_args("ALTERNATING_92", W, CPSAT["rule_budget"], s, "best-rule", f"F-g{W}"),
                      "est": EST["rule"], "what": f"CP-SAT from the best rule, 1,800 s, seed {s}, W = {W}"})
    for W in FIRMUP_WARMUPS:
        S.append({"id": f"F-h{W}", "phase": "F", "module": "demand_cpsat",
                  "args": _cp_args("ALTERNATING_92", W, CPSAT["grad_budget"], 1, "gradient", f"F-g{W}"),
                  "est": EST["grad_hint"], "what": f"CP-SAT from the gradient's best of 10, 600 s, seed 1, W = {W}"})
    S.append({"id": f"F-long{LONG_W}", "phase": "F", "module": "demand_cpsat",
              "args": _cp_args("ALTERNATING_92", LONG_W, CPSAT["long_budget"], LONG_SEED, "best-rule", f"F-g{LONG_W}"),
              "est": EST["long"], "what": f"CP-SAT from the best rule, 4 h, seed {LONG_SEED}, W = {LONG_W}"})
    for P in SWEEP:
        S.append({"id": f"S-{P}-g", "phase": "S", "module": "demand_check", "args": _grad_args(P, SWEEP_W),
                  "est": EST["grad10"], "what": f"gradient, seeds 0–9, {P}, W = {SWEEP_W}"})
        S.append({"id": f"S-{P}-r", "phase": "S", "module": "demand_cpsat",
                  "args": _cp_args(P, SWEEP_W, CPSAT["rule_budget"], 0, "best-rule", f"S-{P}-g", lp=True),
                  "est": EST["rule_lp"], "what": f"LP bound, then CP-SAT from the best rule, 1,800 s, {P}"})
        S.append({"id": f"S-{P}-h", "phase": "S", "module": "demand_cpsat",
                  "args": _cp_args(P, SWEEP_W, CPSAT["grad_budget"], 0, "gradient", f"S-{P}-g"),
                  "est": EST["grad_hint"], "what": f"CP-SAT from the gradient's best of 10, 600 s, {P}"})
    return S


STEPS = build_steps()

# --------------------------------------------------------------------------------------
# follow-ups, pre-registered 2026-11-13 after phase S (vault plan §2.11.2, item 3a). Not part of the campaign
# as first registered: they run only when named with --phase, and the register reports them separately.
# --------------------------------------------------------------------------------------
# Phase B: the LP bound again on the six patterns where phase S's LP gave no answer. Diagnosis (logs of the S-*-r
# steps): the interior point converged in ~215 s (relative gap ~5e-11), crossover came out "imprecise", and the simplex
# clean-up after it made no progress for the remaining ~1,500 s, so a longer limit alone is unlikely to help. Phase B
# skips crossover. HiGHS still checks the optimality conditions of the post-solved point and reports OPTIMAL only if
# they hold within its tolerances (on a maximisation it does not, so lp_bound's minimisation form matters). Two
# patterns whose phase S LP solved with crossover are re-run the same way as controls.
LP_NOX = {"lp": "HIGHS_LP", "lp_params": "solver=ipm\nrun_crossover=off"}
L_CONTROLS = ["RANDOM_1", "SHAPE_LPLP"]
L_FAILED = ["PEAK_100", "PEAK_110", "PEAK_120", "SHAPE_LPPL", "RANDOM_0", "RANDOM_2"]
EST["lp_nox"] = 420


def build_followups() -> List[Dict[str, Any]]:
    S: List[Dict[str, Any]] = []
    for P in L_CONTROLS + L_FAILED:
        a = {"pattern": P, "warmup": SWEEP_W, "budget": 0.0, "workers": CPSAT["workers"], "seed": 0,
             "hint": "best-rule", "grad_run": "@" + f"S-{P}-g", **LP_NOX}
        S.append({"id": f"B-{P}", "phase": "B", "module": "demand_cpsat", "args": a, "est": EST["lp_nox"],
                  "what": f"LP bound only, interior point without crossover, {P}"
                          + (" (control: its phase S LP solved with crossover)" if P in L_CONTROLS else "")})
    return S


# Phase EA: why the cold gradient misses early demand. On the five front-loaded patterns (front-load > 0) the gradient's
# best of seeds 0-2 loses $885-$3,214 to the best rule, mostly on backorder cost. Step EA-diag replays both week by
# week (diagnostic). Then two arms change only the initial scores, everything else as phase S (seeds 0-2, batch 8,
# 300 Adam steps, lr 0.1, clip 1,000, W = 14): 'profile' (idle score per week from the fluid plan's load instead of the
# window's mean; demand_check.init_profile) and 'rule' (warm start from the best rule's tape). ALTERNATING_92 and
# PEAK_145, where the cold gradient wins, are the controls.
EA_FRONT = ["SHAPE_PPLL", "RANDOM_0", "RANDOM_2", "RANDOM_1", "SHAPE_LPPL"]
EA_CONTROL = ["ALTERNATING_92", "PEAK_145"]
EA_SEEDS = [0, 1, 2]
EA_MARGIN = 4.0
# Amended before any EA run (same day): the warm start uses lr 0.01, not phase S's 0.1. Stage A's post-hoc runs
# (20261108-094906, -095317) found rule-start runs at lr 0.1 collapse within ~8 steps (Adam moves every score by ~lr per
# step, so all decisions leaning the same way flip together) while lr <= 0.01 polishes the rule; the plan's item also
# said "at low learning rate". The profile arm keeps lr 0.1, so for it only the start changes.
EA_WARM_LR = 0.01
EST["grad3"] = 330


def build_ea() -> List[Dict[str, Any]]:
    S: List[Dict[str, Any]] = [{"id": "EA-diag", "phase": "EA", "module": "early_demand",
                                "args": {"patterns": EA_FRONT + EA_CONTROL, "warmup": SWEEP_W}, "est": 120,
                                "what": "diagnostic: weekly anatomy of the best rule and the cold g3, reference sim"}]
    for init, extra, what in (("profile", {}, "initial idle scores from the weekly load profile"),
                              ("rule", {"lr": EA_WARM_LR, "init_margin": EA_MARGIN},
                               f"warm start from the best rule, lr {EA_WARM_LR}")):
        for P in EA_FRONT + EA_CONTROL:
            a = {"pattern": P, "warmup": SWEEP_W, **GRAD, "seeds": EA_SEEDS, "init": init}
            a.update(extra)
            S.append({"id": f"EA-{P}-{init[0]}", "phase": "EA", "module": "demand_check", "args": a,
                      "est": EST["grad3"], "what": f"gradient, seeds 0–2, {what}, {P}"})
    return S


FOLLOWUP_STEPS = build_followups() + build_ea()
FOLLOWUP_PHASES = ("B", "EA")
FOLLOWUP_PRED = {"B0": {"tol": 0.01}, "EA2": {"min_wins": 4, "min_closed": 0.5}, "EA3": {"max_loss": 100.0},
                 "EA4": {"min_gain": 100.0, "min_count": 5}, "EA5": {"min_count": 4}}
FOLLOWUP_PRED_TEXT = [
    ("B0", "Control: on RANDOM_1 and SHAPE_LPLP the bound without crossover equals phase S's bound with crossover "
           "within $0.01.", 0.9),
    ("B1", "All six re-runs end OPTIMAL (HiGHS's own optimality check passes) within the 1,800 s limit.", 0.75),
    ("B2", "Validity: on all eight, best schedule found ≤ LP bound ≤ ceiling (to $0.000001).", 0.95),
    ("EA0", "Plumbing: every phase EA schedule agrees between the tensor and reference sims; the diagnostic's replays "
            "reproduce the logged profits; every warm start's step-0 best is ≥ the best rule's profit − $0.01.", 0.9),
    ("EA1", "Diagnostic: on each of the 5 front-loaded patterns, at the end of week 2 the cold g3 has more late lots "
            "than the best rule, and E's busy share over weeks 1–2 is lower for g3 than for the rule.", 0.6),
    ("EA2", "Profile init, front-loaded patterns: its g3 beats the cold g3 on ≥ 4 of 5, and the median share of the "
            "cold g3's gap to the best rule that it closes is ≥ 50%.", 0.3),
    ("EA3", "Profile init, controls: on ALTERNATING_92 and PEAK_145 its g3 is no more than $100 below the cold g3.",
     0.6),
    ("EA4", "Warm start from the rule: its g3 beats the best rule by ≥ $100 on ≥ 5 of the 7 patterns.", 0.5),
    ("EA5", "Warm start from the rule: its g3 beats CP-SAT from the rule (the 1,800 s seed-0 draw of phase F/S) on "
            "≥ 4 of the 7 patterns.", 0.35),
]
FOLLOWUP_DECISIONS = [
    ("B", "If B0 and B2 hold, phase B's bounds stand in for the missing phase S bounds, labelled, and S1, S2 and S5 are "
          "re-scored on them; S0 stays as registered (the LP did not solve in phase S). If B0 or B2 fails, phase B's "
          "numbers are reported as interior-point estimates only and the phase S verdicts stand unchanged."),
    ("EA", "If EA2 holds, the early-demand loss is chiefly an initialisation effect: the profile init becomes the "
           "gradient's candidate default and a sweep re-run with it is proposed (registered separately)."),
    ("EA", "If EA2 fails and EA4 holds, the cold gradient does not find early-ramp schedules but improves on rule "
           "schedules: the method claim is restated as the hybrid rule → gradient, reported against rule → CP-SAT "
           "with wall-clock times."),
    ("EA", "If EA2 and EA4 both fail, the cause stays open and only the diagnostic is reported."),
    ("EA", "If EA1 fails, the profile arm is reported as a test of the registered hypothesis only, with no mechanism "
           "claim either way."),
    ("B", "Disclosure: before registering, the failed PEAK_100 log was read; its interior-point objective implies "
          "about $19,364.81. No other failed log was read for a value, and no prediction is made about the values."),
]

# Phase SP: a TRAINING-ONLY price per E setup (user go-ahead 2026-11-15). The gradient climbs profit - price x E's
# setups (diffsim Relax.setup_price; both setups of a switch priced through the carried last step); every schedule is
# still scored on true profit. Pre-registered 2026-11-15 before any SP run (plan §2.11.2 item 7). SP-sig first checks
# that the price's setup-count gradient points the right way (a gate: the phase stops if it fails). Calibration (SPC):
# prices $0/2/4/8/16 on 4 patterns at W = 10, an opening state the test does not use, seeds 0-2. The chosen price is
# the one with the highest total over the 4 cases of the best-of-3 profit (ties within $1 go to the lower price); if
# that is $0, the phase stops. Test (SPT): the chosen price on the 11 campaign patterns at W = 14, seeds 0-2, compared
# with the campaign's logged g3 (the same seeds, price $0) and the best rule.
SP_PRICES = [0.0, 2.0, 4.0, 8.0, 16.0]
SP_CAL = ["ALTERNATING_92", "PEAK_120", "SHAPE_PPLL", "RANDOM_1"]
SP_CAL_W = 10
SP_SEEDS = [0, 1, 2]
SP_TIE = 1.0
EST["grad3_sp"] = 320


def build_spc() -> List[Dict[str, Any]]:
    S: List[Dict[str, Any]] = [{"id": "SP-sig", "phase": "SPC", "module": "setup_price_check", "args": {}, "est": 120,
                                "gate": True, "what": "gate: does the price's setup-count gradient point the right way?"}]
    for P in SP_CAL:
        for x in SP_PRICES:
            a = {"pattern": P, "warmup": SP_CAL_W, **GRAD, "seeds": SP_SEEDS, "setup_price": x}
            S.append({"id": f"SPC-{P}-{x:g}", "phase": "SPC", "module": "demand_check", "args": a,
                      "est": EST["grad3_sp"], "what": f"calibration: gradient seeds 0–2, price ${x:g}/setup, {P}, "
                                                      f"W = {SP_CAL_W}"})
    return S


SP_STEPS = build_spc()


def sp_choice(L: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The calibration's chosen price, from the SPC runs (None until all are done)."""
    L = load_ledger() if L is None else L
    tot: Dict[float, Optional[float]] = {}
    for x in SP_PRICES:
        t: Optional[float] = 0.0
        for P in SP_CAL:
            rec = L["steps"].get(f"SPC-{P}-{x:g}", {})
            if rec.get("exit") != 0 or not rec.get("run"):
                t = None
                break
            m = json.loads((RUNS_DIR / rec["run"] / "metrics.json").read_text())
            t += max(sd["profit"] for sd in m["seeds"])
        tot[x] = t
    sig = L["steps"].get("SP-sig", {})
    ready = all(v is not None for v in tot.values()) and sig.get("exit") == 0
    chosen = None
    if ready:
        best = max(tot.values())
        chosen = min(x for x, v in tot.items() if v >= best - SP_TIE)
    return {"totals": tot, "ready": ready, "chosen": chosen, "gate_ok": sig.get("exit") == 0}


def build_spt(L: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    c = sp_choice(L)
    if not c["ready"] or not c["chosen"]:
        return []
    x = c["chosen"]
    return [{"id": f"SPT-{P}", "phase": "SPT", "module": "demand_check",
             "args": {"pattern": P, "warmup": SWEEP_W, **GRAD, "seeds": SP_SEEDS, "setup_price": x},
             "est": EST["grad3_sp"], "what": f"test: gradient seeds 0–2, price ${x:g}/setup, {P}, W = {SWEEP_W}"}
            for P in ALL_SWEEP]


SP_PRED = {"SP1": {"min_agree": 0.75}, "SP3": {"max_ratio": 0.5, "min_count": 9}, "SP4": {"min_count": 7},
           "SP5": {"min_count": 4}, "SP6": {"min_closed": 0.5}, "SP7": {"max_loss": 100.0}}
SP_PRED_TEXT = [
    ("SP0", "Plumbing: the $0 arm on ALTERNATING_92 at W = 10 reproduces the campaign's F-g10 seeds 0–2 to $0.01; every "
            "SP schedule agrees between the tensor and reference sims.", 0.9),
    ("SP1", "Gate (SP-sig): on phase SG's E flips that change E's setup count, the sign of the price's setup-count "
            "gradient agrees with the exact change on ≥ 75% and above the majority-sign bar. Fails → the phase stops.",
     0.8),
    ("SP2", "The calibration chooses $4 or $8.", 0.5),
    ("SP3", "Test: g3's E setup count is at most half the default g3's on ≥ 9 of 11 patterns.", 0.7),
    ("SP4", "Test: g3 beats the default g3 (campaign, same seeds) on ≥ 7 of 11 patterns.", 0.55),
    ("SP5", "Test: g3 beats the best rule on ≥ 4 of 11 patterns (the default g3: 2).", 0.3),
    ("SP6", "Test: on the 5 front-loaded patterns the median share of the default g3's gap to the best rule that the "
            "priced g3 closes is ≥ 50%.", 0.25),
    ("SP7", "Test: on ALTERNATING_92 and PEAK_145 the priced g3 is no more than $100 below the default g3.", 0.6),
]
SP_DECISIONS = [
    "SP1 fails → stop before calibration: the price's gradient does not steer setups the right way.",
    "The calibration chooses $0 → stop: no price helps on the calibration cases; no test.",
    "SP4 fails → the price does not reliably improve the gradient; report, no further runs.",
    "SP4 holds and SP5 fails → it helps but does not change the picture against the rules; report, and propose the "
    "rule-dispatch + gradient-release split (registered separately).",
    "SP5 holds → propose seeds 0–9 and CP-SAT comparisons at the chosen price (registered separately).",
    "Disclosure: before registering, the gates' D5 diagnostic with a $4 price was seen (random scores, release-mode "
    "line, 167 flips that move profit: 69% sign agreement vs the default's 66%, bar 56%), and the smoke runs of "
    "phase SG. No optimisation with a price has been run.",
]


# --------------------------------------------------------------------------------------
# pre-registered predictions (thresholds used by experiment_register to give verdicts)
# --------------------------------------------------------------------------------------
PRED = {
    "F0": {"rep_tol": 0.005, "load_slack": 1.5, "min_budget_share": 0.95},
    "F1": {"max_spread": 150.0},
    "F5": {"min_gain": 50.0, "min_states": 2},
    "S1": {"rule_share_min": 0.99},
    "S2": {"rho_max": -0.8},
    "S3": {"rho_min": 0.6},
    "S4": {"build_min": 50.0},
    "S5": {"rule_share_below": 0.97},
}
# (id, prediction, my probability). g3 = best of gradient seeds 0-2 (the protocol so far); g10 = best of
# seeds 0-9; terms are defined in DEFINITIONS below.
PRED_TEXT = [
    ("F0", "Plumbing: at every W, gradient seeds 0–2 reproduce the earlier runs' profits within $0.005; every "
           "schedule agrees across the reference sim, the tensor sim and the pinned model; every CP-SAT solve uses "
           "≥ 95% of its budget with mean load ≤ workers + 1.5.", 0.9),
    ("F1", "The three 1,800 s CP-SAT draws from the rule span ≤ $150 at every W.", 0.55),
    ("F2", "At W = 7 and W = 14, g3 beats all three 1,800 s draws.", 0.75),
    ("F3", "At W = 10, g3 beats all three 1,800 s draws.", 0.35),
    ("F4", "π ≥ 0.5 at W = 7 and W = 14, and π < 0.5 at W = 10.", 0.45),
    ("F5", "g10 exceeds g3 by ≥ $50 at 2 or more of the 3 opening states.", 0.5),
    ("F6", "The 4-hour run at W = 10 passes g3 within 4 h.", 0.75),
    ("F7", "The 4-hour run at W = 10 passes g10 within 4 h.", 0.5),
    ("F8", "At every W, the best schedule found comes from gradient → CP-SAT.", 0.85),
    ("S0", "Plumbing: all 11 sweep patterns (ALTERNATING_92 and the 10 new ones) share one opening state (identical state hash); every schedule agrees "
           "across the three scorers; every solve alone with its full budget; the LP solves to optimality on every "
           "pattern.", 0.9),
    ("S1", "Control: wherever the best rule reaches ≥ 99% of the LP bound (expected: PEAK_100), g3 is below the "
           "best rule.", 0.7),
    ("S2", "Rules' dose-response: over the 6 patterns with no front-load, the best rule's share of the LP bound "
           "falls with build-ahead (Spearman ρ ≤ −0.8).", 0.7),
    ("S3", "Gradient's dose-response: over the same 6, g3 − best rule rises with build-ahead (Spearman ρ ≥ 0.6).",
     0.6),
    ("S4", "Over all 11 patterns, g3 beats the best rule on every pattern with build-ahead ≥ 50 lot-weeks.", 0.55),
    ("S5", "On every pattern where the best rule is below 97% of the LP bound, g3 beats CP-SAT from the rule at "
           "1,800 s.", 0.45),
    ("S6", "On every pattern where g3 beats the best rule, gradient → CP-SAT is the best schedule found.", 0.8),
    ("S7", "Front-loaded SHAPE_PPLL: the best rule beats g3.", 0.55),
    ("S8", "On every pattern that phase SX flags, the sign of g3 − CP-SAT from the rule is the same against the median "
           "of its three 1,800 s draws as against the seed-0 draw alone.", 0.7),
]
DECISIONS = [
    ("F", "If the median of the three 1,800 s draws beats g3 at an opening state, \"the gradient beats CP-SAT at 30 "
          "minutes\" is withdrawn for that state and the per-state result is reported instead."),
    ("F", "If π < 0.5 at two or more states, the claim is stated for the best of 3 restarts (with their CPU cost), "
          "not for a single gradient run."),
    ("F", "The 4-hour run gives CP-SAT's time to match the gradient, reported as a number or as \"more than 4 h\"."),
    ("F", "Kill: if the median draw beats g10 at two or more states, \"the gradient beats CP-SAT\" is withdrawn for "
          "ALTERNATING_92. The sweep still runs, framed as \"how far are the rules from optimal, and does "
          "gradient → CP-SAT help\"."),
    ("S", "If S3 holds, the claim becomes \"the gradient's advantage over demand-gated rules grows with the "
          "build-ahead the demand forces\". If not, the sweep is reported pattern by pattern with no mechanism "
          "claim."),
    ("S", "If g3 loses to CP-SAT from the rule on more than half of the patterns where the best rule is below 97% "
          "of the LP bound, \"the gradient beats CP-SAT\" is restricted to ALTERNATING_92 and called "
          "instance-specific."),
    ("S", "If S1 fails (the gradient beats a rule that is ≥ 99% of the LP bound), the \"rules' build-ahead blind "
          "spot\" reading is revised."),
    ("SX", "Phase SX (extra CP-SAT draws for phase S, pre-registered 2026-11-12 before phase S): δ = the largest spread of the three "
          "1,800 s draws at any opening state in phase F. On every new sweep pattern where |g3 − the seed-0 draw| < δ, run "
          "two more draws (seeds 1, 2; 1,800 s from the best rule, 8 workers, alone). S5 and the S decision rules are "
          "scored as pre-registered, on the seed-0 draw; on flagged patterns they are also scored against the median of "
          "the three draws, and if any verdict differs the write-up reports both."),
]


# --------------------------------------------------------------------------------------
# commands and the ledger
# --------------------------------------------------------------------------------------
def argv_of(args: Dict[str, Any], ledger: Optional[Dict[str, Any]] = None) -> Optional[List[str]]:
    """CLI arguments for a step; '@step' values become that step's run id (None if it has none yet)."""
    out: List[str] = []
    for k, v in args.items():
        if isinstance(v, str) and v.startswith("@"):
            if ledger is None:
                v = f"<run of {v[1:]}>"
            else:
                rec = ledger["steps"].get(v[1:], {})
                if rec.get("exit") != 0 or not rec.get("run"):
                    return None
                v = rec["run"]
        flag = "--" + k.replace("_", "-")
        if isinstance(v, list):
            out += [flag] + [str(x) for x in v]
        else:
            out += [flag, str(v)]
    return out


def command(step: Dict[str, Any], ledger=None) -> str:
    a = argv_of(step["args"], ledger)
    return "python -m tensorfab.minifab." + step["module"] + " " + " ".join(shlex.quote(x) for x in (a or []))


def load_ledger() -> Dict[str, Any]:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"campaign": "firm-up of ALTERNATING_92 (F) and pattern sweep (S)", "created": datetime.now().isoformat(
        timespec="seconds"), "steps": {}}


def save_ledger(L: Dict[str, Any]) -> None:
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(L, indent=2))
    tmp.replace(LEDGER)


def headline_of(run: Optional[str]) -> str:
    if not run:
        return ""
    p = RUNS_DIR / run / "log.txt"
    hs = [ln[4:] for ln in p.read_text().splitlines() if ln.startswith(">>> ")] if p.exists() else []
    return hs[-1] if hs else ""


def wait_idle() -> Dict[str, Any]:
    t0 = time.time()
    while os.getloadavg()[0] > IDLE_LOAD and time.time() - t0 < IDLE_WAIT_S:
        time.sleep(15)
    return {"load_at_start": round(os.getloadavg()[0], 2), "waited_s": round(time.time() - t0),
            "busy_start": os.getloadavg()[0] > IDLE_LOAD}


EXTRA = {"seeds": (1, 2), "budget": 1800.0}      # phase SX: the extra draws on patterns where one draw cannot decide


def _incumbent(run: Optional[str]) -> Optional[float]:
    p = RUNS_DIR / run / "metrics.json" if run else None
    return json.loads(p.read_text()).get("incumbent") if p and p.exists() else None


def _seed_profits(run: Optional[str]) -> Optional[Dict[int, float]]:
    p = RUNS_DIR / run / "metrics.json" if run else None
    if not (p and p.exists()):
        return None
    return {s["seed"]: s["profit"] for s in json.loads(p.read_text())["seeds"]}


def extra_plan(L: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Phase SX, computed from phase F and phase S results: δ (the largest spread of phase F's three draws at any
    opening state) and the sweep patterns where |g3 − seed-0 draw| < δ. None/empty until the inputs exist."""
    L = L or load_ledger()
    run = lambda sid: (L["steps"].get(sid, {}).get("run") if L["steps"].get(sid, {}).get("exit") == 0 else None)
    spreads = {}
    for W in FIRMUP_WARMUPS:
        d = [_incumbent(EXISTING["rule_s0"][W])] + [_incumbent(run(f"F-r{W}-s{s}")) for s in FIRMUP_NEW_SEEDS]
        if all(x is not None for x in d):
            spreads[W] = max(d) - min(d)
    delta = max(spreads.values()) if len(spreads) == len(FIRMUP_WARMUPS) else None
    rows, steps = [], []
    for P in SWEEP:
        g, c0 = _seed_profits(run(f"S-{P}-g")), _incumbent(run(f"S-{P}-r"))
        if delta is None or g is None or c0 is None:
            rows.append({"pattern": P, "ready": False})
            continue
        g3 = max(g[s] for s in (0, 1, 2))
        flag = abs(g3 - c0) < delta
        rows.append({"pattern": P, "ready": True, "g3": g3, "draw0": c0, "diff": g3 - c0, "flag": flag})
        if flag:
            for sd in EXTRA["seeds"]:
                steps.append({"id": f"SX-{P}-s{sd}", "phase": "SX", "module": "demand_cpsat",
                              "args": _cp_args(P, SWEEP_W, EXTRA["budget"], sd, "best-rule", f"S-{P}-g"),
                              "est": EST["rule"], "what": f"extra CP-SAT draw from the best rule, 1,800 s, seed {sd}, {P}"})
    return {"spreads": spreads, "delta": delta, "rows": rows, "steps": steps}


def execute(phase: Optional[str]) -> int:
    L = load_ledger()
    STEP_LOGS.mkdir(parents=True, exist_ok=True)
    if phase == "SX":
        xp = extra_plan(L)
        if xp["delta"] is None or not all(r["ready"] for r in xp["rows"]):
            print("phase SX needs phase F's three draws at every opening state and every phase S pattern; not ready")
            return 1
        print(f"phase SX: δ = ${xp['delta']:,.2f}; flagged: "
              + (", ".join(r["pattern"] for r in xp["rows"] if r["flag"]) or "none"), flush=True)
        todo = xp["steps"]
    elif phase in FOLLOWUP_PHASES:
        todo = [s for s in FOLLOWUP_STEPS if s["phase"] == phase]
    elif phase == "SPC":
        todo = SP_STEPS
    elif phase == "SPT":
        c = sp_choice(L)
        print(f"phase SPT: calibration totals {c['totals']}; gate ok {c['gate_ok']}; chosen price {c['chosen']}", flush=True)
        todo = build_spt(L)
        if not todo:
            print("phase SPT: nothing to run (calibration not complete, gate failed, or $0 chosen)", flush=True)
            return 0
    else:
        todo = [s for s in STEPS if phase is None or s["phase"] == phase]
    print(f"[{datetime.now():%H:%M:%S}] campaign: {len(todo)} steps" + (f" (phase {phase})" if phase else ""), flush=True)
    bad = 0
    for st in todo:
        rec = L["steps"].get(st["id"])
        if rec and rec.get("exit") == 0 and rec.get("run"):
            print(f"  {st['id']}: done before ({rec['run']}), skipped", flush=True)
            continue
        argv = argv_of(st["args"], L)
        if argv is None:
            L["steps"][st["id"]] = {"skipped": "an input step has no successful run", "exit": None}
            save_ledger(L)
            print(f"  {st['id']}: SKIPPED (input step failed)", flush=True)
            bad += 1
            continue
        idle = wait_idle()
        before = set(os.listdir(RUNS_DIR))
        log = STEP_LOGS / f"{st['id']}.log"
        start = datetime.now()
        print(f"[{start:%H:%M:%S}] {st['id']}: {st['what']} (est. {st['est'] / 60:.0f} min; load "
              f"{idle['load_at_start']})", flush=True)
        with log.open("w") as fh:
            rc = subprocess.run([sys.executable, "-u", "-m", f"tensorfab.minifab.{st['module']}", *argv],
                                cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        new = sorted(d for d in set(os.listdir(RUNS_DIR)) - before if f"_minifab_{st['module']}" in d)
        run = new[0] if len(new) == 1 else None
        disturbed = None
        if run and (RUNS_DIR / run / "metrics.json").exists():
            disturbed = json.loads((RUNS_DIR / run / "metrics.json").read_text()).get("disturbed")
        L["steps"][st["id"]] = {"run": run, "exit": rc if run else (rc or 99), "start": start.isoformat(
            timespec="seconds"), "end": datetime.now().isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - start).total_seconds()), "log": str(log.relative_to(ROOT)),
            "argv": argv, **idle, "disturbed": disturbed, "new_dirs": new}
        save_ledger(L)
        ok = rc == 0 and run is not None
        bad += not ok
        print(f"  -> {'ok' if ok else 'FAILED'} exit {rc}, run {run}" + ("  ** DISTURBED **" if disturbed else "")
              + f"\n     {headline_of(run)}", flush=True)
        if not ok and st.get("gate"):
            print(f"  {st['id']} is a gate and failed: the phase stops here", flush=True)
            break
    print(f"[{datetime.now():%H:%M:%S}] campaign finished: {bad} step(s) failed or skipped", flush=True)
    return 1 if bad else 0


# --------------------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------------------
def check() -> int:
    """Pre-flight checks, logged as a run (`minifab_campaign_check`) so the audit trail holds them."""
    from tensorfab.logbook import Run
    with Run("minifab_campaign_check", params={"steps": len(STEPS)},
             note="campaign pre-flight: random draws reproduce, one opening state for every sweep pattern, the "
                  "earlier runs the campaign builds on have the expected parameters") as run:
        out = {"draws": {}, "patterns": {}, "existing": {}, "hashes": {}}
        ok = True
        run.log("random family, re-drawn:")
        for s in RANDOM_SEEDS:
            d, cfgd = draw_random_pattern(s), DEMAND_PATTERNS[f"RANDOM_{s}"]
            run.log(f"  seed {s}: drawn {d}, config {cfgd}: {'match' if d == cfgd else 'MISMATCH'}")
            out["draws"][s] = {"drawn": d, "config": cfgd, "match": d == cfgd}
            ok &= d == cfgd
        run.log(f"\npatterns (E's nominal capacity {CAP_WEEK:.2f} lots/week):")
        run.log(f"  {'pattern':<16}{'weekly':<22}{'total':>6}{'mean':>7}{'peak':>7}{'build-ahead':>13}{'front-load':>12}")
        for P in ALL_SWEEP:
            st = pattern_stats(DEMAND_PATTERNS[P])
            out["patterns"][P] = st
            run.log(f"  {P:<16}{str(st['weekly']):<22}{st['total']:>6}{st['mean_load']:>7.1%}{st['peak_load']:>7.1%}"
                    f"{st['build_ahead']:>13.1f}{st['front_load']:>12.1f}")
            ok &= st["total"] == SWEEP_TOTAL
        run.log("\nearlier runs:")
        for kind, d in EXISTING.items():
            for W, r in d.items():
                p = RUNS_DIR / r / "params.json"
                if not p.exists():
                    run.log(f"  {kind} W={W}: {r} MISSING")
                    out["existing"][f"{kind}/{W}"] = False
                    ok = False
                    continue
                pa = json.loads(p.read_text())
                good = pa.get("pattern") == "ALTERNATING_92" and int(pa.get("warmup")) == W
                if kind.startswith("rule_s0"):
                    good &= pa.get("hint") == "best-rule" and int(pa.get("seed", 0)) == 0
                if kind == "grad_s0":
                    good &= pa.get("hint") == "gradient"
                if kind == "grad3":
                    good &= pa.get("seeds") == [0, 1, 2]
                run.log(f"  {kind} W={W}: {r} {'ok' if good else 'UNEXPECTED PARAMS ' + json.dumps(pa)}")
                out["existing"][f"{kind}/{W}"] = bool(good)
                ok &= good
        run.log(f"\nopening states at W = {SWEEP_W} (tensor sim; one warm-up per pattern):")
        from tensorfab import device
        device.configure()
        from minifab.config import make_demand_config
        from tensorfab.minifab.demand import Problem
        from tensorfab.minifab.demand_probe import ceiling, open_summary
        from tensorfab.minifab.demand_robust import state_hash
        for P in ALL_SWEEP:
            pb = Problem(make_demand_config(P, warmup_shifts=SWEEP_W))
            o = open_summary(pb)
            out["hashes"][P] = {"hash": state_hash(pb), "warmup_rate": pb.cfg["demand"]["warmup_rate"], "open": o,
                                "ceiling": ceiling(pb)["ceiling"], "init_fg": int(pb.spec.init_fg)}
            run.log(f"  {P:<16} hash {out['hashes'][P]['hash']}  warm-up rate {pb.cfg['demand']['warmup_rate']:.4f}/shift; "
                    f"started lots {o['started']} (raw in b1 {o['raw_b1']}); ceiling ${out['hashes'][P]['ceiling']:,.2f}")
        same = len({h["hash"] for h in out["hashes"].values()}) == 1
        run.log(f"  one opening state for all {len(out['hashes'])}: {'yes' if same else 'NO'}")
        ok &= same
        hF = sum(s["est"] for s in STEPS if s["phase"] == "F") / 3600
        hS = sum(s["est"] for s in STEPS if s["phase"] == "S") / 3600
        run.log(f"\n{len(STEPS)} steps: phase F {sum(s['phase'] == 'F' for s in STEPS)} (~{hF:.1f} h), phase S "
                f"{sum(s['phase'] == 'S' for s in STEPS)} (~{hS:.1f} h)")
        run.set_metrics(**out, one_opening_state=same, passed=bool(ok))
        run.headline(f"campaign check {'PASSED' if ok else 'FAILED'}: random draws reproduce "
                     f"{all(d['match'] for d in out['draws'].values())}; one opening state for {len(out['hashes'])} "
                     f"patterns {same}; earlier runs as expected {all(out['existing'].values())}")
    return 0 if ok else 1


def family_of(P: str) -> str:
    return ", ".join(f for f, ps in PATTERN_FAMILIES.items() if P in ps)


def pattern_rows() -> List[List[str]]:
    """The sweep patterns as table rows (all values computed from the config)."""
    rows = []
    for P in ALL_SWEEP:
        st = pattern_stats(DEMAND_PATTERNS[P])
        rows.append([f"`{P}`", family_of(P), " / ".join(map(str, st["weekly"])),
                     " / ".join(f"{x / CAP_WEEK:.0%}" for x in st["weekly"]), f"{st['peak_load']:.0%}",
                     f"{st['build_ahead']:.1f}", f"{st['front_load']:.1f}"])
    return rows


PATTERN_HEAD = ["Pattern", "Family", "Weekly demand (lots)", f"Weekly load (of {CAP_WEEK:.1f})", "Peak", "Build-ahead (lot-weeks)",
                "Front-load (lots)"]


def md_table(head: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def opening_facts() -> Dict[str, Any]:
    """The opening state every sweep pattern shares, and the size of the rule grid (computed, never typed)."""
    from tensorfab import device
    device.configure()
    from minifab.config import make_demand_config
    from tensorfab.minifab.demand import Problem
    from tensorfab.minifab.demand_probe import CAPS, DISPATCH_FULL, LOOK_SHIFTS, open_summary
    pb = Problem(make_demand_config("ALTERNATING_92", warmup_shifts=SWEEP_W))
    o = open_summary(pb)
    return {"fg0": int(pb.spec.init_fg), "started": int(o["started"]), "rules": len(DISPATCH_FULL) * len(LOOK_SHIFTS) * len(CAPS),
            "dispatch": len(DISPATCH_FULL), "gates": len(LOOK_SHIFTS) * len(CAPS)}


DEFINITIONS = [
    ("g3", "best of gradient seeds 0–2 (the protocol of every earlier comparison)"),
    ("g10", "best of gradient seeds 0–9"),
    ("draw", "one CP-SAT run's incumbent at its full budget (CP-SAT with several workers is not deterministic, "
             "so each run is one draw)"),
    ("π", "share of the 30 (gradient seed, CP-SAT draw) pairs at one opening state in which the seed is higher"),
    ("build-ahead", "the fewest lot-weeks of stock the window must build to ship every week on time, from the "
                    f"pattern alone at E's nominal {CAP_WEEK:.1f} lots/week (fluid; `campaign.pattern_stats`)"),
    ("front-load", "lots that would already have to be finished at the window's start to ship everything on "
                   "time; the opening state has {fg0} in finished goods and {started} part-processed, so most of a "
                   "front-load ships late"),
]


def prereg() -> str:
    nF = [s for s in STEPS if s["phase"] == "F"]
    nS = [s for s in STEPS if s["phase"] == "S"]
    hF = sum(s["est"] for s in nF) / 3600
    hS = sum(s["est"] for s in nS) / 3600
    g, o = GRAD, opening_facts()
    lines = [
        "*Phase F, firm-up (ALTERNATING_92 at W = 7, 10, 14; " + f"{len(nF)} runs, ~{hF:.1f} h):*",
        f"- Gradient seeds 0–9 at each W, the same recipe as before (cold per-tick scores, Adam lr {g['lr']}, "
        f"{g['steps']} steps, batch {g['batch']}, clip {g['clip']:,.0f}). Seeds 0–2 must reproduce the earlier runs.",
        f"- CP-SAT from the best rule, {CPSAT['rule_budget']:,.0f} s, {CPSAT['workers']} workers: two new draws "
        f"(seeds {', '.join(map(str, FIRMUP_NEW_SEEDS))}) at each W. With the earlier seed-0 run that makes three draws "
        "per opening state.",
        f"- CP-SAT from the gradient's best of 10, {CPSAT['grad_budget']:,.0f} s, seed 1, at each W.",
        f"- One {CPSAT['long_budget'] / 3600:.0f}-hour CP-SAT from the best rule at W = {LONG_W} (seed {LONG_SEED}): "
        "the time CP-SAT needs to match the gradient, where the margin is thinnest.",
        "",
        f"*Phase S, pattern sweep (W = {SWEEP_W}; {len(nS)} runs, ~{hS:.1f} h):* {len(SWEEP)} new weekly patterns. "
        f"Each totals ALTERNATING_92's {SWEEP_TOTAL} lots, so the warm-up rate, the opening state, the ceiling and "
        f"the gradient's initial scores are identical across all {len(ALL_SWEEP)} (checked: one state hash). Only the "
        f"weekly split changes. Per pattern: the {o['rules']}-rule grid and Commander, gradient seeds 0–9, the LP bound (HiGHS interior "
        f"point), CP-SAT from the best rule {CPSAT['rule_budget']:,.0f} s (seed 0), and CP-SAT from the gradient's "
        f"best of 10, {CPSAT['grad_budget']:,.0f} s (seed 0). ALTERNATING_92 joins from phase F and the earlier "
        "W = 14 runs (its CP-SAT comparison uses the seed-0 draw, like the other patterns).",
        "",
        md_table(PATTERN_HEAD, pattern_rows()),
        "",
        "Terms: " + "; ".join(f"*{k}* = {v.format(**o)}" for k, v in DEFINITIONS) + ".",
        "",
        "Predictions (my probability in brackets):"]
    lines += [f"- *{k}.* {t} (≈ {p:.2f})" for k, t, p in PRED_TEXT]
    lines += ["", "Decision rules:"] + [f"- *{ph}.* {t}" for ph, t in DECISIONS]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--list", action="store_true")
    g.add_argument("--prereg", action="store_true")
    g.add_argument("--execute", action="store_true")
    ap.add_argument("--phase", choices=("F", "S", "SX") + FOLLOWUP_PHASES + ("SPC", "SPT"))
    a = ap.parse_args()
    if a.check:
        return check()
    if a.prereg:
        print(prereg())
        return 0
    if a.list:
        L = load_ledger()
        lst = (FOLLOWUP_STEPS if a.phase in FOLLOWUP_PHASES else SP_STEPS if a.phase == "SPC"
               else build_spt(L) if a.phase == "SPT" else STEPS)
        for s in lst:
            if a.phase and s["phase"] != a.phase:
                continue
            rec = L["steps"].get(s["id"], {})
            state = f"done {rec['run']}" if rec.get("exit") == 0 else ("failed" if rec else "pending")
            print(f"{s['id']:<18} ~{s['est'] / 60:>4.0f} min  [{state}]  {command(s)}")
        return 0
    return execute(a.phase)


if __name__ == "__main__":
    sys.exit(main())
