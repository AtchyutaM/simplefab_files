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


def execute(phase: Optional[str]) -> int:
    L = load_ledger()
    STEP_LOGS.mkdir(parents=True, exist_ok=True)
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
    ap.add_argument("--phase", choices=("F", "S"))
    a = ap.parse_args()
    if a.check:
        return check()
    if a.prereg:
        print(prereg())
        return 0
    if a.list:
        L = load_ledger()
        for s in STEPS:
            if a.phase and s["phase"] != a.phase:
                continue
            rec = L["steps"].get(s["id"], {})
            state = f"done {rec['run']}" if rec.get("exit") == 0 else ("failed" if rec else "pending")
            print(f"{s['id']:<18} ~{s['est'] / 60:>4.0f} min  [{state}]  {command(s)}")
        return 0
    return execute(a.phase)


if __name__ == "__main__":
    sys.exit(main())
