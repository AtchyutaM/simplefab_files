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
import os
import subprocess
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
RESCORE_RUN = "20261113-123253_minifab_pinned_rescore"     # follow-up: F-h7's incumbent re-scored with every start pinned
COSTS_RUN = "20261113-214231_minifab_pattern_costs"        # §5.13: the best rule's cost terms on every campaign case
TIMING_RUN = "20261113-215012_minifab_rule_timing"         # §5.13: wall/CPU time of the 768-rule search and one rule
EA_FLAT_RUN = "20261113-215057_minifab_early_demand"       # §5.11 post-hoc: the EA diagnostic on the 4 flat patterns
SG_GATES_RUN = "20261115-101403_minifab_gates"             # §5.14: differentiable gates, default and setup_grad
SG_CHECK_RUN = "20261115-101651_minifab_setup_grad_check"  # §5.14: the registered sign test (K1, K2, P1-P3)
SG_TIMING_RUN = "20261115-101858_minifab_setup_grad_timing"  # §5.14: per-seed time, default vs setup_grad (P4)
SG_VALUE_RUN = "20261115-104008_minifab_setup_value"      # §5.14 follow-up: dollar cost of one E setup
SP_GATES_RUN = "20261115-110841_minifab_gates"             # phase SP: differentiable gates incl. setup_price
SP_POSTHOC_RUN = "20261115-111357_minifab_setup_price_check"  # phase SP, post-hoc: gate SP1 split by change size
RQ_GATES_RUN = "20261115-113306_minifab_gates"             # phase RQ step 1: differentiable + release-quota gates
RQ_FULL_GATES_RUN = "20261115-113448_minifab_gates"        # phase RQ step 1: every suite after the rule refactor
RQ_CHECK_RUN: Optional[str] = "20261115-114423_minifab_quota_check"  # phase RQ step 2: the slope check
RQ_RETEST_RUN: Optional[str] = "20261115-115227_minifab_quota_retest"  # phase RQ 8a: the fair re-test (timing moves)
RO_CAL_RUN: Optional[str] = "20261115-120302_minifab_release_opt"                            # phase RO: step-size calibration (W = 10)
RO_TEST_RUN: Optional[str] = "20261115-121225_minifab_release_opt"                           # phase RO: the 11-pattern optimisation test
STEP0_RUN: Optional[str] = "20261206-004057_minifab_step0"                                  # agent Step 0: value of choosing a rule (plan §3.5.7)
STEP0B_GATE_RUN = "20261206-005151_minifab_step0b_gate"                                     # Step 0b: disruption gate DR-C1, DR-C2, mutation
STEP0B_RUN: Optional[str] = "20261206-012401_minifab_step0b"                                                         # agent Step 0b: room under disruptions, gate G0 (plan §3.5.8)
STEP0C_RUN: Optional[str] = "20261206-031055_minifab_step0c"                                 # agent Step 0c: rolling re-selection baseline (plan §3.5.9)
STEP0D_RUN: Optional[str] = "20261206-044235_minifab_step0d"                                 # agent Step 0d: rolling re-selection on known demand (plan §3.5.10)
STEP0E_GATE_RUN: Optional[str] = "20261206-043257_minifab_step0e_gate"                       # Step 0e gate: K=1 nominal == Step 0c; sampler moments; timing
STEP0E_RUN: Optional[str] = "20261206-050350_minifab_step0e"                                                            # agent Step 0e: sampled-future MPC vs nominal MPC (plan §3.5.11)
ENV_GATE_RUN: Optional[str] = "20261209-235017_minifab_env_gate"                              # agent environment gates E1-E9 (plan §3.5.13)
STEP0F_RUN: Optional[str] = "20261209-235254_minifab_step0f"                                                            # agent Step 0f: release vs dispatch (plan §3.5.13)
ROWDEM_ENV_GATE_RUN: Optional[str] = "20261219-120815_minifab_env_gate"                       # environment gates E1-E14 (demand per fab)
ROWDEM_GATES_RUN: Optional[str] = "20261219-115848_minifab_gates"                             # every suite after demand per fab
A2_ENV_GATE_RUN: Optional[str] = "20261220-102736_minifab_env_gate"                          # E1-E14 with A1/A2's release settings
LATEST_ENV_GATE_RUN: Optional[str] = A2_ENV_GATE_RUN or ROWDEM_ENV_GATE_RUN or ENV_GATE_RUN                       # what the environment doc reports
# the GPU machine's first run (RTX 4080, WSL2; exploratory: verification and benchmarks, expectations sent beforehand)
PC1_RUNS: Dict[str, str] = {
    "gates": "20261219-114932_minifab_gates", "env_gate": "20261219-120546_minifab_env_gate",
    "bench_gpu": "20261219-122004_minifab_bench", "bench_cpu": "20261219-122944_minifab_bench",
    "rules_gpu": "20261219-125109_minifab_rule_timing", "rules_cpu": "20261219-125237_minifab_rule_timing",
    "env_gpu": "20261219-125345_minifab_step0f_smoke", "env_cpu": "20261219-125540_minifab_step0f_smoke",
}
# the PC's follow-up (allocator settings per its HANDOFF message of 2026-12-19) and the same timings on the Mac
PC2_RUNS: Dict[str, str] = {
    "bench_noprealloc": "20261219-130056_minifab_bench",      # XLA_PYTHON_CLIENT_PREALLOCATE=false
    "bench_frac06": "20261219-130949_minifab_bench",          # XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
    "env_gate": "20261219-131846_minifab_env_gate",           # E1-E14 on the GPU, after demand per fab
    "sweep": "20261219-133238_minifab_bench",                 # B = 10k..100k, PREALLOCATE=false
}
MONTHS_GATE_RUN: Optional[str] = "20261219-164102_minifab_months_gate"                         # training and test months, gates M1-M9
MONTHS_FULL_RUNS: Dict[str, str] = {"gates": "20261219-164114_minifab_gates",                  # every suite after the months
                                    "env_gate": "20261219-165046_minifab_env_gate",            # its environment sub-run
                                    "months_gate": "20261219-165335_minifab_months_gate"}      # its months sub-run
BASELINES_RUN: Optional[str] = "20261219-174215_minifab_baselines"   # stage 1 baselines, 855 test months (PC GPU)
LP_BOUNDS_RUN: Optional[str] = "20261219-174324_minifab_lp_bounds"   # LP bounds of the test months' profiles (Mac)
A2_PROBE_RUN: Optional[str] = "20261220-092949_minifab_a2_grid_probe"   # A2's release settings probe (Mac, plan §3.5.17)
TEACHER_LOG_GATE_RUN: Optional[str] = "20261220-100545_minifab_teacher_log_gate"   # teacher-logger checks TL1-TL10 (Mac, --quick)
TEACHER_LOG_RUN: Optional[str] = "20261220-113017_minifab_teacher_log"           # stage 4: the logging run (PC GPU)
# the PC's runs pulled with the teacher log (db17c7e)
PC4_RUNS: Dict[str, str] = {"env_gate_gpu": "20261220-110749_minifab_env_gate",            # 33/33 before the log
                            "teacher_log_gate_gpu": "20261220-112132_minifab_teacher_log_gate",  # 10/10, 13 months
                            "env_speed_3": "20261219-204544_minifab_env_speed",        # fresh-process re-timing
                            "env_speed_4": "20261219-204737_minifab_env_speed",        # order test
                            "env_speed_5": "20261219-204918_minifab_env_speed"}        # order test, repeat
CPSAT_SAMPLE_RUN: Optional[str] = "20261220-143147_minifab_cpsat_sample"   # stage 3: CP-SAT on 20 test months (Mac, §3.5.18)
PLANNER_GATE_RUNS: Dict[str, str] = {"mac_quick": "20261221-112753_minifab_planner_gate",   # stage 2 checks P1-P7
                                     "pc_gpu": "20261221-121657_minifab_planner_gate"}     # on the PC (7/7, relayed)
LEARNER_GATE_RUNS: Dict[str, str] = {"mac_quick_1": "20261221-114701_minifab_learner_gate",   # learner checks L1-L8
                                     "mac_quick_2": "20261221-115214_minifab_learner_gate",   # L7 FAIL (value scale)
                                     "mac_quick": "20261221-120406_minifab_learner_gate",     # after the fix: 8/8
                                     "pc_gpu": "20261221-122302_minifab_learner_gate",        # on the PC (8/8)
                                     "pc_gpu_retest": "20261226-193512_minifab_learner_gate"} # after the kernel panic (8/8, relayed)
EVAL_GATE_RUNS: Dict[str, str] = {"mac_check": "20261221-123314_minifab_evaluate_gate",      # stage 7 checks V1-V4
                                  "mac_check_amendment_2": "20261231-204633_minifab_evaluate_gate",      # V1-V5
                                  "pc_gpu": "20261231-211059_minifab_evaluate_gate"}                     # V1-V5 on the PC, before stage 7
EVALUATION_RUN: Optional[str] = "20261231-211705_minifab_evaluate"        # stage 7: gate G1 on the test months (PC GPU, run once)
TIE_RUNS = ("20270101-090028_minifab_tie_check", "20270101-103507_minifab_tie_check")      # why seed 2's two ways of running part (PC GPU)
RESUME_GATE_RUNS: Dict[str, str] = {"mac": "20261226-205116_minifab_resume_gate",           # PPO save and resume, R1-R6
                                    "pc_gpu": "20261226-205638_minifab_resume_gate"}
PPO_RUNS: Dict[int, str] = {0: "20261226-210407_minifab_ppo", 1: "20261227-035810_minifab_ppo",  # stage 6, by seed (PC GPU,
                            2: "20261227-104630_minifab_ppo"}                                     # plan §3.5.21, amendment 1)
STAGE2_RUN: Optional[str] = "20261221-123316_minifab_sampled_planner"     # stage 2 on T1's 44 breakdown months (PC GPU)
IMITATION_RUN: Optional[str] = "20261221-163338_minifab_imitation"        # stage 5 (PC GPU, plan §3.5.21)
# the PC's runs pulled with the baselines (14a14ca)
PC3_RUNS: Dict[str, str] = {"months_gate_gpu": "20261219-165435_minifab_months_gate",
                            "env_speed_1": "20261219-170048_minifab_env_speed",      # interrupted on request; rows in log
                            "env_speed_2": "20261219-173547_minifab_env_speed",
                            "baselines_gate_gpu": "20261219-173651_minifab_baselines_gate"}
BASELINES_GATE_RUN: Optional[str] = "20261219-170908_minifab_baselines_gate"                    # batched baselines, gates B0-B5
MAC_CMP_RUNS: Dict[str, str] = {"bench": "20261219-161122_minifab_bench", "env": "20261219-162348_minifab_step0f_smoke"}
# runs that are not results, with the reason (listed in section 8; every other minifab run must be catalogued)
NOT_RESULTS = {
    "20270101-090841_minifab_tie_check": "the same test after the check got its full-precision setting; not a result",
    "20261231-230546_minifab_tie_check": "the near-tie check's own test on the Mac, with an untrained network; not a result",
    "20261226-193903_minifab_ppo": "PPO seed 0, second attempt (its one allowed restart), cut off at round 32 of 1,000 by a "
                                   "second WSL kernel panic on the PC (fatal machine check, same status word, 2026-12-26 "
                                   "19:53 MST); only partial.json; not a result; its validation scores were seen",
    "20261221-122702_minifab_imitation_smoke": "imitation entry point on the PC (2 shards, 1 epoch): plumbing, not a result",
    "20261221-164101_minifab_ppo": "PPO seed 0, cut off at round 811 of 1,000 when the PC's WSL kernel panicked (fatal "
                                   "machine check, 2026-12-21 22:20 MST); only partial.json exists; restarted from its "
                                   "start on 2026-12-26 (its one allowed restart, plan §3.5.21); its validation curve "
                                   "was seen before the restart (disclosed in the plan); not a result",
    "20261221-122254_minifab_sampled_planner_smoke": "stage 2's whole entry point on the Mac after the fix (one month each, "
                                                     "controls included, K = 2): plumbing, not a result",
    "20261221-122153_minifab_sampled_planner": "stage 2's first start on the PC: crashed after 1.6 s, before any control "
                                               "ran (NameError in main: the LP bounds were never bound to the rows; a "
                                               "harness bug); fixed and smoke-tested on the Mac; nothing was measured",
    "20261221-121746_minifab_ppo_smoke": "PPO entry-point smoke on the Mac (8 months, 3 rounds): found that a round with fewer "
                                         "decisions than one minibatch skipped every update; fixed in ppo.py",
    "20261221-121800_minifab_ppo_smoke": "PPO entry-point smoke on the Mac after that fix (8 months, 3 rounds): plumbing only",
    "20261112-014452_minifab_gates": "superseded by `20261113-085627` (gates re-run after the campaign); it counted one "
                                     "Q6 window twice (CP-SAT 114/114)",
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
    "20261113-131218_minifab_early_demand": "phase EA smoke test of the diagnostic, SHAPE_PPLL only (after registration, before EA-diag; "
                     "the same deterministic computation EA-diag repeats)",
    "20261113-131256_minifab_demand_check": "phase EA smoke test, profile init, SHAPE_PPLL (2 Adam steps)",
    "20261113-131314_minifab_demand_check": "phase EA smoke test, warm start, SHAPE_PPLL (2 Adam steps; step-0 best "
                                            "equals the rule)",
    "20261113-214224_minifab_pattern_costs": "crashed before any replay (a wrong constant name); re-run as "
                                             "`20261113-214231`",
    "20261115-101636_minifab_setup_grad_check": "phase SG smoke test of the sign test, PEAK_100 only, 64 control and "
                                                "16 busy-tick flips (after registration; plumbing)",
    "20261115-103915_minifab_setup_value": "superseded by `20261115-104008` (same numbers; that run also logs the cost "
                                           "terms and refused requests)",
    "20261115-111209_minifab_demand_check": "phase SP smoke test, PEAK_100, $4 training price (2 Adam steps; plumbing)",
    "20261115-115212_minifab_quota_retest": "phase RQ re-test smoke test, PEAK_120 only (after registration; plumbing)",
    "20261115-120241_minifab_release_opt": "phase RO smoke test, PEAK_120, 5 s per method (after registration; plumbing)",
    "20261206-010339_minifab_step0c_smoke": "agent Step 0c timing smoke test, UNIFORM D1 seed 0 (not a test pattern; plumbing and timing)",
    "20261206-005408_minifab_step0b_smoke": "agent Step 0b timing smoke test on UNIFORM (not a test pattern), one "
                                            "scenario each of D1, D2, Q1 (after the gate; plumbing and timing)",
    "20261209-234617_minifab_env_gate": "quick variant of the environment gates (fewer cases), before the full run",
    "20261219-165715_minifab_env_speed_smoke": "environment speed test smoke on the Mac that crashed at start-up (a "
                                               "wrong load-monitor call), no data; re-run as `20261219-165725`",
    "20261220-100145_minifab_teacher_log_smoke": "teacher-logger smoke on the Mac (2 validation + 1 training month), plumbing "
                                                 "before the checks; not a result",
    "20261220-131044_minifab_cpsat_sample_smoke": "stage-3 CP-SAT sample smoke on the Mac (one month, 30 s), plumbing before "
                                                  "the pre-registration (disclosed in plan §3.5.18); not a result",
    "20261220-131134_minifab_cpsat_sample_smoke": "stage-3 CP-SAT sample smoke on the Mac (one control + one month, 30 s "
                                                  "each), plumbing; disclosed in plan §3.5.18; not a result",
    "20261220-092919_minifab_a2_grid_probe_smoke": "A2 grid probe smoke on the Mac (2 training months), plumbing before the "
                                                   "registered probe; seen before it ran (disclosed in plan §3.5.17)",
    "20261219-171913_minifab_baselines_smoke": "baselines smoke on the Mac (one month per set, 3 replays), plumbing before the PC run; its "
                                          "numbers were seen before the baseline pre-registration was approved",
    "20261219-170432_minifab_baselines_gate": "quick variant of the batched-baseline gates (one month in B3 and B5), "
                                              "before the full run",
    "20261219-165725_minifab_env_speed_smoke": "environment speed test, smoke on the Mac (256 fabs, both timings), plumbing before the PC run",
    "20261219-164045_minifab_months_gate": "quick variant of the months gates (fewer draws, 4 rows in M9), before the "
                                           "full run `20261219-164102`; its M9 label overstated the conditions covered",
    "20261209-234715_minifab_env_gate": "full environment gates, superseded by `20261209-235017`, which adds the check "
                                        "that latency changes the outcome (all passed in both)",
    "20261209-234815_minifab_step0f_smoke": "agent Step 0f timing smoke test on UNIFORM D1 seed 0 (not a test pattern), "
                                            "while the gates ran",
    "20261209-231424_minifab_bench": "smoke test of the benchmark's new run logging (B = 1, 64; one repeat), Mac CPU, before the GPU machine was set up",
    "20261206-003742_minifab_step0_smoke": "agent Step 0 smoke test on UNIFORM / UNIFORM_50 (not test patterns), one sweep "
                                           "each (after registration; plumbing and timing)",
    "20261113-085627_minifab_gates": "superseded by `20261115-113448` (every suite re-run after the rule refactor; now 7 "
                                     "suites, 312 checks)",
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


UNTESTABLE = "untestable"      # a prediction whose registered measurement is missing (e.g. an LP with no answer)
VACUOUS = "vacuous"            # a prediction about a set that turned out empty


def verdict(ok: Any) -> str:
    if isinstance(ok, str):
        return {UNTESTABLE: "**not testable as registered**", VACUOUS: "not tested (nothing to test)"}[ok]
    return "pending" if ok is None else ("Held" if ok else "**WRONG**")


def rho_range(x: List[float], fixed: List[Optional[float]],
              intervals: List[Optional[Tuple[float, float]]]) -> Tuple[float, float]:
    """Smallest and largest Spearman ρ(x, y) over every y with y[i] = fixed[i] where it is known and y[i] anywhere in
    intervals[i] where it is not. ρ depends on ranks only, so each unknown is tried at its interval's ends and just
    either side of every known value and interval end inside it."""
    import itertools
    pts = sorted({v for v in fixed if v is not None} | {b for iv in intervals if iv for b in iv})
    cand = []
    for v, iv in zip(fixed, intervals):
        if v is not None:
            cand.append([v])
            continue
        a, b = iv
        c = {a, b}
        for p in pts:
            if a <= p <= b:
                c.update({max(a, p - 1e-9), min(b, p + 1e-9)})
        cand.append(sorted(c))
    rs = [spearman(x, list(y)) for y in itertools.product(*cand)]
    return min(rs), max(rs)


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
    "diff sim, setup_grad": "the same gates on `Relax(setup_grad=True)` (the differentiable last step on E), plus: "
                            "the carried last step equals the exact one; forward identical to the default relaxation "
                            "bit for bit; gradient finite and different from the default's; a no-op without setups",
    "diff sim, setup_price": "the same gates with the training-only setup price ($4), plus: forward identical to "
                             "the default bit for bit; the differentiable setup count equals E's; the value returned "
                             "is the true profit; gradient finite and different from the default's",
    "agent environment": "the agent's choice spaces, its flexible rule against the compiled rules, thinking time, "
                         "release plans, Step 0c replayed, random choices against the reference simulator, events, "
                         "and demand per fab (a mixed batch equals each scenario alone); planted errors caught",
    "training and test months": "load x shape months: totals, shares, the held-out single-spike family and the test "
                                "patterns never trained on, disjoint seeds, set sizes, Steps 0b-0f reproduced, the "
                                "warm-up cap, and new extreme months against the reference simulator",
    "teacher logging": "the logger == stage 1's teacher; logged scores (the 768 and the A2 changes) == one fab "
                       "scored alone; replaying the logged choices reproduces every observation and profit; reference "
                       "replays; scores == realised profit without disruptions; the months regenerate, none a "
                       "validation or test month; deterministic; planted errors caught; every A0 rule is an A2 rule",
    "batched baselines": "the 768 rule names in A0's order; batched scoring == one fab at a time; fixed-rule tables "
                         "independent of batching; the batched teacher == each month alone; F == phase RO's best "
                         "rule; the shift-only teacher == Step 0c's logged results",
    "release quota": "the release-plan rule (phase RQ): an unlimited plan equals the base rule; tensor equals "
                     "reference on the rule's own, zero and random plans; the differentiable rule's forward equals the "
                     "tensor rule tick for tick, hard and straight-through; plan gradient zero in hard mode, finite "
                     "otherwise; a planted one-lot error caught",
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
        ["Nothing outside the fixed cases: the suites check that the implementations agree, not that a schedule is "
         "good. Re-run after the campaign (2026-11-13), with the sweep patterns in `minifab/config.py`."],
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


def sweep_data(use_b: bool = True) -> Dict[str, Dict[str, Any]]:
    """Per-pattern results of phase S. e["lp_S"] is phase S's own LP (None where it gave no answer). e["lp"] is the
    bound used for shares: phase S's, or, where that is missing and phase B passed B0 and B2 (its pre-registered
    condition), phase B's re-run of the same LP, marked e["lp_src"] = "B"."""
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
            e["lp_S"] = e["lp"]
            e["lp_fail"] = (f"no answer ({lp.get('status')}) in {lp.get('wall', 0):,.0f} s"
                            if lp and lp.get("status") != "OPTIMAL" else None)
            # Where the LP gave no answer the share is taken on the ceiling instead. LP ≤ ceiling (checked on every
            # pattern where both exist), so a share on the ceiling is a lower bound on the share on the LP.
            e["ub"] = min(x for x in (e["lp"], e["ceiling"]) if x is not None)
            log = (RUNS_DIR / rr / "log.txt").read_text().splitlines()
            e["open_line"] = next((ln for ln in log if ln.startswith("open state (reference sim)")), "")
        if mh:
            e["cp_grad"] = mh["incumbent"]
            e["agree_h"] = bool(mh.get("all_three_sims_agree"))
        found = [e.get(k) for k in ("rule", "g10", "cp_rule", "cp_grad")]
        if all(v is not None for v in found):
            e["best_found"] = max(found)       # a feasible schedule, so a lower bound on the optimum and on the LP
        out[P] = e
    if use_b:
        B = phase_b(out)
        if B["use"]:
            for P, b in B["res"].items():
                e = out.get(P)
                if e is not None and e.get("lp_S") is None and b["bound"] is not None:
                    e["lp"], e["lp_src"] = b["bound"], "B"
                    e["ub"] = min(e["lp"], e["ceiling"])
    return out


def phase_b(S) -> Dict[str, Any]:
    """Phase B (follow-up): the LP again, interior point without crossover, on phase S's failures plus two controls."""
    R = ledger_runs()
    res = {}
    for P in C.L_CONTROLS + C.L_FAILED:
        run = R.get(f"B-{P}")
        lp = (metrics(run) or {}).get("lp")
        res[P] = {"run": run, "status": lp.get("status") if lp else None, "wall": lp.get("wall") if lp else None,
                  "bound": lp["bound"] if lp and lp.get("status") == "OPTIMAL" else None}
    done = all(r["run"] for r in res.values()) and all("best_found" in S.get(P, {}) for P in res)
    out = {"res": res, "done": done, "B0": None, "B1": None, "B2": None, "use": False, "d0": "", "d1": "", "d2": ""}
    if not done:
        return out
    tol = C.FOLLOWUP_PRED["B0"]["tol"]
    ctrl = [(P, res[P]["bound"], S[P]["lp_S"]) for P in C.L_CONTROLS]
    out["B0"] = all(b is not None and s0 is not None and abs(b - s0) <= tol for _, b, s0 in ctrl)
    out["d0"] = ", ".join(f"{P}: {money(b, 2)} vs {money(s0, 2)} with crossover ({'n/a' if b is None or s0 is None else f'{b - s0:+.4f}'})"
                          for P, b, s0 in ctrl)
    out["B1"] = all(res[P]["status"] == "OPTIMAL" and res[P]["wall"] <= 1800 for P in C.L_FAILED)
    out["d1"] = ", ".join(f"{P} {res[P]['status']} in {res[P]['wall']:,.0f} s" for P in C.L_FAILED)
    have = [P for P in res if res[P]["bound"] is not None]
    chk = {P: S[P]["best_found"] <= res[P]["bound"] + 1e-6 and res[P]["bound"] <= S[P]["ceiling"] + 1e-6 for P in have}
    out["B2"] = all(chk.values()) and len(have) == len(res)
    out["d2"] = (", ".join(f"{P} {'yes' if v else 'NO'}" for P, v in chk.items())
                 + ("" if len(have) == len(res) else f"; no bound to check on {', '.join(P for P in res if P not in have)}"))
    out["use"] = bool(out["B0"]) and all(chk.values())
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
        lp_ok = all(e["lp_S"] is not None for e in S.values())
        missing_S = [k for k, e in S.items() if e["lp_S"] is None]
        missing = [k for k, e in S.items() if e["lp"] is None]
        from_b = [k for k, e in S.items() if e.get("lp_src") == "B"]
        # Shares on the ceiling stand in for shares on the LP only as a one-sided bound, which needs LP ≤ ceiling.
        lp_le_ceiling = all(e["lp"] <= e["ceiling"] + 1e-6 for e in S.values() if e["lp"] is not None)
        add("S0", same and agree and alone and lp_ok, f"one opening state {'yes' if same else 'NO'}; scorers agree "
            f"{'yes' if agree else 'NO'}; alone with full budget {'yes' if alone else 'NO'}; LP optimal everywhere "
            + ("yes" if lp_ok else f"NO, no answer within the time limit on {len(missing_S)} of {len(S)} patterns ("
               + ", ".join(missing_S) + ")" + (f"; phase B later supplied {len(from_b)} of them (§5.10), which does "
                                              "not change S0" if from_b else "")))
        miss_note = (f"; the LP gave no answer on {', '.join(missing)}, where the share is taken on the ceiling, a lower "
                     f"bound on the share of the LP (LP ≤ ceiling on every pattern where both exist: "
                     f"{'yes' if lp_le_ceiling else 'NO'})") if missing else ""
        if from_b:
            miss_note += (f"; the LP on {', '.join(from_b)} is phase B's re-run of the same LP (interior point without "
                          "crossover, §5.10), used because phase B passed its pre-registered checks")

        near = [k for k, e in S.items() if e["rule"] / e["ub"] >= P["S1"]["rule_share_min"]]
        ok1 = (all(S[k]["g3"] < S[k]["rule"] for k in near) if near else None)
        # A pattern without its LP can only gain share, so it may belong in `near`; it can break S1 only if g3 ≥ rule there.
        could1 = [k for k in missing if k not in near]
        robust1 = lp_le_ceiling and all(S[k]["g3"] < S[k]["rule"] for k in could1)
        det1 = (", ".join(f"{k}: rule {pct(S[k]['rule'] / S[k]['ub'])} of the bound, g3 {signed(S[k]['g3'] - S[k]['rule'])}"
                          for k in near) or "no pattern has a rule at ≥ 99% of the LP bound")
        if missing or from_b:
            det1 += miss_note + ("" if not missing else ("; the verdict cannot change: g3 is below the best rule on every pattern without its LP"
                                 if robust1 else "; the patterns without their LP could change the verdict"))
        add("S1", ok1 if (ok1 is False or robust1) else UNTESTABLE, det1)

        nf = [k for k, e in S.items() if e["stats"]["front_load"] == 0]
        ba = [S[k]["stats"]["build_ahead"] for k in nf]
        rho2 = spearman(ba, [S[k]["rule"] / S[k]["ub"] for k in nf])
        rho3 = spearman(ba, [S[k]["g3"] - S[k]["rule"] for k in nf])
        miss2 = [k for k in nf if S[k]["lp"] is None]
        if not miss2:
            b2 = [k for k in nf if S[k].get("lp_src") == "B"]
            add("S2", rho2 <= P["S2"]["rho_max"], f"ρ = {rho2:.2f} over {len(nf)} patterns"
                + (f" (the LP on {', '.join(b2)} from phase B, §5.10)" if b2 else ""))
        else:
            lo, hi = rho_range(ba, [None if S[k]["lp"] is None else S[k]["rule"] / S[k]["lp"] for k in nf],
                               [(S[k]["rule"] / S[k]["ceiling"], S[k]["rule"] / S[k]["best_found"])
                                if S[k]["lp"] is None else None for k in nf])
            add("S2", UNTESTABLE,
                f"it needs the best rule's share of the LP bound on all {len(nf)} patterns, and the LP gave no answer on "
                f"{', '.join(miss2)}. Labelled substitutes: with the ceiling in place of the missing LPs ρ = {rho2:.2f}; "
                f"over every LP value still possible there (between the best schedule found and the ceiling) "
                f"ρ ranges from {lo:.2f} to {hi:.2f}, against the registered bar ρ ≤ {P['S2']['rho_max']}")
        add("S3", rho3 >= P["S3"]["rho_min"], f"ρ = {rho3:.2f} over {len(nf)} patterns")
        big = [k for k, e in S.items() if e["stats"]["build_ahead"] >= P["S4"]["build_min"]]
        add("S4", all(S[k]["g3"] > S[k]["rule"] for k in big),
            ", ".join(f"{k} {signed(S[k]['g3'] - S[k]['rule'])}" for k in big))

        weak = [k for k, e in S.items() if e["rule"] / e["ub"] < P["S5"]["rule_share_below"]]
        ok5 = all(S[k]["g3"] > S[k]["cp_rule"] for k in weak)
        # A pattern without its LP can only gain share, so it may leave `weak` but none can join it: a "held" cannot
        # turn wrong, and a "wrong" stands if it fails on a pattern whose LP is known.
        sure_fail5 = [k for k in weak if S[k]["lp"] is not None and not S[k]["g3"] > S[k]["cp_rule"]]
        robust5 = lp_le_ceiling and (ok5 or bool(sure_fail5))
        det5 = ", ".join(f"{k} g3 {signed(S[k]['g3'] - S[k]['cp_rule'])} vs CP-SAT"
                         + (" (share on the ceiling)" if S[k]["lp"] is None else "") for k in weak)
        if missing or from_b:
            det5 += miss_note + ("" if not missing else ("; the verdict cannot change" if robust5 else "; the missing LPs could change the verdict"))
        add("S5", ok5 if robust5 else UNTESTABLE, det5)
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


def decisions_applied(F, S) -> List[str]:
    """Each pre-registered decision rule, evaluated on the runs (or 'pending' until its data are in)."""
    out = []
    ready_F = all(len(e.get("draws", {})) == 1 + len(C.FIRMUP_NEW_SEEDS) and "seeds" in e for e in F.values())
    if ready_F:
        med = {W: float(np.median(list(e["draws"].values()))) for W, e in F.items()}
        pi = {W: float(np.mean([s > d for s in e["seeds"].values() for d in e["draws"].values()])) for W, e in F.items()}
        lost = [W for W in F if med[W] > F[W]["g3"]]
        out.append("*F, median draw vs g3:* " + (f"the median draw beats g3 at W = {', '.join(map(str, lost))}: the "
                                                  "claim is withdrawn there" if lost else
                                                  "the median draw beats g3 at no opening state: not triggered"))
        low = [W for W in F if pi[W] < 0.5]
        out.append("*F, π:* " + (f"π < 0.5 at W = {', '.join(map(str, low))}" if low else "π ≥ 0.5 at every opening state")
                   + (": the claim is stated for the best of 3 restarts" if len(low) >= 2 else ": not triggered"))
        e = F.get(C.LONG_W, {})
        if "long" in e:
            c = e["long"]["curve"]
            t = {k: first_above(c, e[k]) for k in ("g3", "g10", "gmed")}
            fmt = lambda x: f"{x:,.0f} s" if x is not None else f"more than {C.CPSAT['long_budget'] / 3600:.0f} h"
            out.append(f"*F, time to match:* CP-SAT from the best rule at W = {C.LONG_W} passes g3 at {fmt(t['g3'])}, "
                       f"the median seed at {fmt(t['gmed'])}, g10 at {fmt(t['g10'])}")
        kill = [W for W in F if med[W] > F[W]["g10"]]
        out.append("*F, kill:* " + (f"the median draw beats g10 at W = {', '.join(map(str, kill))}"
                                    + (": \"the gradient beats CP-SAT\" is withdrawn" if len(kill) >= 2 else ": not triggered")
                                    if kill else "the median draw beats g10 at no opening state: not triggered"))
    else:
        out.append("*F:* pending")
    rows = {r[0]: r[3] for r in sweep_verdicts(S)}
    if all(k in S and "best_found" in S[k] for k in S):
        s3 = rows.get("S3", "")
        out.append("*S, mechanism:* " + ("S3 held, so the claim becomes \"the gradient's advantage over demand-gated rules "
                                         "grows with the build-ahead the demand forces\" (over the patterns with no "
                                         "front-load, the set S3 was registered on)" if s3.startswith("Held")
                                         else "S3 did not hold: the sweep is reported pattern by pattern, with no "
                                              "mechanism claim"))
        weak = [k for k, e in S.items() if e["rule"] / e["ub"] < C.PRED["S5"]["rule_share_below"]]
        sure = [k for k in weak if S[k]["lp"] is not None]
        lose = [k for k in weak if S[k]["g3"] < S[k]["cp_rule"]]
        # Patterns without their LP can only leave `weak`; report the count both ways when that could matter.
        trig = len(lose) > len(weak) / 2
        trig_sure = len([k for k in lose if k in sure]) > len(sure) / 2
        out.append(f"*S, instance-specific:* g3 loses to CP-SAT from the rule on {len(lose)} of the {len(weak)} patterns "
                   f"where the best rule is below 97% of the bound ({', '.join(weak) or 'none'}"
                   + (f"; {len(sure)} of them with their LP" if len(sure) < len(weak) else "") + "): "
                   + ("more than half, so \"the gradient beats CP-SAT\" is restricted to ALTERNATING_92 and called "
                      "instance-specific" if trig else "not more than half: not triggered")
                   + ("" if trig == trig_sure else " (counting only patterns with their LP the outcome differs)"))
        s1 = rows.get("S1", "")
        out.append("*S, blind spot:* " + ("S1 failed, so the \"rules' build-ahead blind spot\" reading is revised"
                                          if "WRONG" in s1 else
                                          "S1 is not testable as registered, so this rule cannot be applied"
                                          if "not testable" in s1 else "S1 held: not triggered"))
    else:
        out.append("*S:* pending")
    return out


def sweep_table(S) -> str:
    rows = []
    for k, e in S.items():
        st = e["stats"]
        if "g3" not in e and "cp_rule" not in e:
            rows.append([f"`{k}`", f"{st['build_ahead']:.0f}", f"{st['front_load']:.0f}"] + ["pending"] * 8)
            continue
        ub = e.get("ub")
        mark = "†" if e.get("lp") is None and e.get("lp_fail") else ("‡" if e.get("lp_src") == "B" else "")
        sh = (lambda x: "pending" if x is None else f"{money(x)} ({pct(x / ub)}{mark})" if ub else money(x))
        vals = [e.get(k) for k in ("g10", "cp_rule", "cp_grad", "rule")]
        best = max(vals) if all(v is not None for v in vals) else None
        lpcell = (money(e["lp"]) + ("‡" if e.get("lp_src") == "B" else "") if e.get("lp") is not None
                  else f"{e['lp_fail']}†" if e.get("lp_fail") else "pending")
        rows.append([f"`{k}`", f"{st['build_ahead']:.0f}", f"{st['front_load']:.0f}",
                     lpcell, money(e["commander"]) if "commander" in e else "pending", sh(e.get("rule")), sh(e.get("g3")), sh(e.get("g10")),
                     sh(e.get("cp_rule")), sh(e.get("cp_grad")), sh(best) if best is not None else "pending"])
    note = ("\n\nPercentages are shares of the LP bound. † The LP (HiGHS interior point, "
            f"{C.LP['lp_params']}) gave no answer within its time limit, so the share is taken on the ceiling "
            f"({money(next(iter(S.values()))['ceiling'])}) instead, a lower bound on the share of the LP."
            if any(e.get("lp") is None and e.get("lp_fail") for e in S.values()) else "\n\nPercentages are shares of the LP bound.")
    if any(e.get("lp_src") == "B" for e in S.values()):
        note += (f" ‡ Phase S's LP ({C.LP['lp_params']}) gave no answer within its time limit on this pattern; the bound is "
                 "phase B's re-run of the same LP without crossover (§5.10), used because phase B passed its "
                 "pre-registered checks (B0 controls, B2 validity).")
    return table(["Pattern", "Build-ahead", "Front-load", "LP bound", "Commander", "Best rule", "g3", "g10",
                  "CP-SAT from rule, 1,800 s", "CP-SAT from gradient, 600 s", "Best found"], rows) + note


def x_section(L) -> Tuple[str, List[List[str]]]:
    """Phase SX: δ from phase F, the flagged sweep patterns, their extra draws, and the X1 verdict."""
    xp = C.extra_plan(L)
    texts = {k: (t, p) for k, t, p in C.PRED_TEXT}
    rule = [t for ph, t in C.DECISIONS if ph == "SX"][0]
    if xp["delta"] is None:
        head = "δ: pending (needs phase F's three draws at every opening state)."
    else:
        head = (f"δ = {money(xp['delta'])}, the largest of the phase F spreads ("
                + ", ".join(f"W = {W} {money(v)}" for W, v in sorted(xp["spreads"].items())) + ").")
    rows, signs = [], {}
    R = ledger_runs()
    for r in xp["rows"]:
        P = r["pattern"]
        if not r["ready"]:
            rows.append([f"`{P}`", "pending", "pending", "pending", "pending", "—", "—"])
            continue
        extra = [metrics(R.get(f"SX-{P}-s{sd}")) for sd in C.EXTRA["seeds"]] if r["flag"] else []
        got = [m["incumbent"] for m in extra if m]
        med = float(np.median([r["draw0"]] + got)) if r["flag"] and len(got) == len(C.EXTRA["seeds"]) else None
        if med is not None:
            signs[P] = (r["diff"] > 0) == (r["g3"] - med > 0)
        rows.append([f"`{P}`", money(r["g3"]), money(r["draw0"]), signed(r["diff"]), "yes" if r["flag"] else "no",
                     (" / ".join(money(x) for x in got) or "pending") if r["flag"] else "—",
                     (f"{money(med)} (g3 {signed(r['g3'] - med)})" if med is not None else "pending") if r["flag"] else "—"])
    flagged = [r["pattern"] for r in xp["rows"] if r.get("flag")]
    ready = xp["delta"] is not None and all(r["ready"] for r in xp["rows"])
    if not ready:
        ok, det = None, ""
    elif not flagged:
        ok, det = VACUOUS, "no pattern flagged (on every pattern g3 and the seed-0 draw differ by at least δ), so phase SX ran no draws"
    elif len(signs) < len(flagged):
        ok, det = None, f"{len(signs)} of {len(flagged)} flagged patterns have their extra draws"
    else:
        ok = all(signs.values())
        det = ", ".join(f"{P} {'same' if v else 'FLIPPED'}" for P, v in signs.items())
    t, pr = texts["S8"]
    vrow = [["S8", t, f"{pr:.2f}", verdict(ok) + (f": {det}" if det else "")]]
    md = (f"{rule}\n\n{head}\n\n" + table(["Pattern", "g3", "Seed-0 draw", "g3 − draw", "Flagged (g3 − draw within ±δ)",
                                               "Extra draws (seeds 1 / 2)", "Median of three"], rows))
    return md, vrow


def shell_arg(v: str) -> str:
    """A shell-quoted argument; one with a newline in ANSI-C form ($'a\\nb'), so it stays on one line and still runs."""
    import shlex
    if "\n" in v:
        return "$'" + v.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n") + "'"
    return shlex.quote(v)


def followup_command(st: Dict[str, Any], L) -> str:
    a = C.argv_of(st["args"], L if L["steps"] else None) or []
    return "python -m tensorfab.minifab." + st["module"] + " " + " ".join(shell_arg(x) for x in a)


def phase_ea(S) -> Dict[str, Any]:
    """Phase EA (follow-up): the diagnostic and the two initialisation arms, with the EA verdicts.
    arms[P]["prof"] / ["warm"] hold the profile-init and warm-start runs (g3 = best of seeds 0-2)."""
    R = ledger_runs()
    PR = C.FOLLOWUP_PRED
    pats = C.EA_FRONT + C.EA_CONTROL
    diag_run = R.get("EA-diag")
    diag = metrics(diag_run)
    arms: Dict[str, Dict[str, Any]] = {}
    for P in pats:
        e = S[P]
        a = {"rule": e.get("rule"), "best_rule": e.get("best_rule"), "cold": e.get("g3"), "cp_rule": e.get("cp_rule"),
             "front": e["stats"]["front_load"]}
        for key, init in (("prof", "profile"), ("warm", "rule")):
            run = R.get(f"EA-{P}-{init[0]}")
            m = metrics(run)
            if not m:
                continue
            seeds = [x for x in m["seeds"] if x["seed"] in C.EA_SEEDS]
            a[key] = {"run": run, "g3": max(x["profit"] for x in seeds), "agree": bool(m.get("reference_agrees")),
                      "same_rule": m["best_rule"] == e.get("best_rule") and abs(m["best_rule_profit"] - e["rule"]) < 1e-6,
                      "step0": min(x.get("step0_best", float("nan")) for x in seeds),
                      "grad_wall": sum(x["grad_wall_s"] for x in seeds)}
        arms[P] = a
    out: Dict[str, Any] = {"diag_run": diag_run, "diag": diag, "arms": arms, "v": {}}
    full = lambda key: all(key in arms[P] for P in pats)
    yn = lambda b: "yes" if b else "NO"
    if diag and full("prof") and full("warm"):
        agree = all(arms[P][k]["agree"] for P in pats for k in ("prof", "warm"))
        same = all(arms[P][k]["same_rule"] for P in pats for k in ("prof", "warm"))
        floor = all(arms[P]["warm"]["step0"] >= arms[P]["rule"] - 0.01 for P in pats)
        out["v"]["EA0"] = (diag.get("replay_mismatches") == 0 and agree and same and floor,
                           f"diagnostic replay mismatches {diag.get('replay_mismatches')}; tensor and reference agree on "
                           f"every arm run: {yn(agree)}; every arm re-picked the same best rule: {yn(same)}; every warm "
                           f"start's step-0 best ≥ the rule − $0.01: {yn(floor)}")
    if diag:
        dp = diag["patterns"]
        det, ok = [], True
        for P in C.EA_FRONT:
            r, g = dp[P]["rule"]["weeks"], dp[P]["g3"]["weeks"]
            busy_r, busy_g = (r[0]["E_busy"] + r[1]["E_busy"]) / 2, (g[0]["E_busy"] + g[1]["E_busy"]) / 2
            ok = ok and g[1]["late_end"] > r[1]["late_end"] and busy_g < busy_r
            det.append(f"{P}: late lots at end of week 2 g3 {g[1]['late_end']} vs rule {r[1]['late_end']}, "
                       f"E busy wk 1–2 g3 {pct(busy_g)} vs rule {pct(busy_r)}")
        out["v"]["EA1"] = (ok, "; ".join(det))
    if full("prof"):
        wins = [P for P in C.EA_FRONT if arms[P]["prof"]["g3"] > arms[P]["cold"]]
        closed = {P: (arms[P]["prof"]["g3"] - arms[P]["cold"]) / (arms[P]["rule"] - arms[P]["cold"]) for P in C.EA_FRONT}
        med = float(np.median(list(closed.values())))
        out["v"]["EA2"] = (len(wins) >= PR["EA2"]["min_wins"] and med >= PR["EA2"]["min_closed"],
                           f"beats the cold g3 on {len(wins)} of {len(C.EA_FRONT)}; share of the gap to the rule closed: "
                           + ", ".join(f"{P} {pct(v, 0)}" for P, v in closed.items()) + f"; median {pct(med, 0)}")
        out["v"]["EA3"] = (all(arms[P]["prof"]["g3"] >= arms[P]["cold"] - PR["EA3"]["max_loss"] for P in C.EA_CONTROL),
                           ", ".join(f"{P} {signed(arms[P]['prof']['g3'] - arms[P]['cold'])} vs cold" for P in C.EA_CONTROL))
    if full("warm"):
        gain = {P: arms[P]["warm"]["g3"] - arms[P]["rule"] for P in pats}
        n4 = sum(v >= PR["EA4"]["min_gain"] for v in gain.values())
        out["v"]["EA4"] = (n4 >= PR["EA4"]["min_count"], f"{n4} of {len(pats)}: "
                           + ", ".join(f"{P} {signed(v)}" for P, v in gain.items()))
        vs = {P: arms[P]["warm"]["g3"] - arms[P]["cp_rule"] for P in pats}
        n5 = sum(v > 0 for v in vs.values())
        out["v"]["EA5"] = (n5 >= PR["EA5"]["min_count"], f"{n5} of {len(pats)}: "
                           + ", ".join(f"{P} {signed(v)} vs CP-SAT" for P, v in vs.items()))
    return out


def flat_note() -> str:
    """Post-hoc, run after phase EA: the same diagnostic on the 4 patterns with no front-load that phase EA left out."""
    fm = metrics(EA_FLAT_RUN)
    if not fm:
        return "The 4 no-front-load patterns: pending."
    dp = fm["patterns"]
    pats = list(dp)
    su = lambda w: sum(x["E_setup"] for x in w) / len(w)
    bz = lambda w: sum(x["E_busy"] for x in w) / len(w)
    fin = lambda w: sum(x["outs"] for x in w)
    rng = lambda xs, f: f"{f(min(xs))}–{f(max(xs))}"
    p1 = lambda x: pct(x, 1)
    s_up = sum(su(dp[P]["g3"]["weeks"]) > su(dp[P]["rule"]["weeks"]) for P in pats)
    wip = {P: (dp[P]["rule"]["costs"]["wip_step"], dp[P]["g3"]["costs"]["wip_step"]) for P in pats}
    dfin = [fin(dp[P]["g3"]["weeks"]) - fin(dp[P]["rule"]["weeks"]) for P in pats]
    return (f"Extended after phase EA to the {len(pats)} patterns with no front-load ({', '.join(pats)}; run "
            f"{r_(EA_FLAT_RUN)}, same script, replays matched: {'yes' if fm['replay_mismatches'] == 0 else 'NO'}): the "
            f"set-up share is again higher for g3 on {s_up} of {len(pats)} (g3 "
            f"{rng([su(dp[P]['g3']['weeks']) for P in pats], p1)}, rule {rng([su(dp[P]['rule']['weeks']) for P in pats], p1)}); "
            f"E is busier under g3 (g3 {rng([bz(dp[P]['g3']['weeks']) for P in pats], p1)}, rule "
            f"{rng([bz(dp[P]['rule']['weeks']) for P in pats], p1)}) yet g3 finishes {min(dfin):+d} to {max(dfin):+d} lots "
            f"against the rule over the 4 weeks, and its lots wait longer (WIP cost "
            + ", ".join(f"{P} {money(r)} rule vs {money(g)} g3" for P, (r, g) in wip.items()) + ").")


def ea_after_the_fact(E) -> Tuple[str, str]:
    """Phase EA: the design weaknesses found after the runs, and the post-hoc observations, both computed from the
    logged diagnostic and arm runs (nothing typed by hand)."""
    if not E["diag"] or not all("warm" in a for a in E["arms"].values()):
        return "pending", "pending"
    dp = E["diag"]["patterns"]
    pats = C.EA_FRONT + C.EA_CONTROL
    wk = lambda P, who: dp[P][who]["weeks"]
    zero = sum(wk(P, w)[1]["late_end"] == 0 for P in pats for w in ("rule", "g3"))
    busy = sum((wk(P, "g3")[0]["E_busy"] + wk(P, "g3")[1]["E_busy"]) < (wk(P, "rule")[0]["E_busy"] + wk(P, "rule")[1]["E_busy"])
               for P in C.EA_FRONT)
    n_steps, lr = C.GRAD["steps"], C.EA_WARM_LR
    flat = [P for P in pats if abs(E["arms"][P]["warm"]["g3"] - E["arms"][P]["rule"]) < 0.5]
    weak = bullets([
        f"EA1's first measure could not separate the schedules. Demand arrives at the start of each week and is late one "
        f"week later, so at the end of week 2 only week 1's lots still unshipped count as late, and both schedules had "
        f"shipped week 1's demand by then: {zero} of {2 * len(pats)} cells are 0. The SHAPE_PPLL smoke test showed 0 / 0 "
        f"before EA-diag ran; the measure was kept as registered. The second measure (E busier for the rule in weeks 1–2) "
        f"held on {busy} of {len(C.EA_FRONT)}.",
        f"The warm start was too stiff to move far. Adam moves a score by at most about lr per step, so {n_steps} steps "
        f"at lr {lr} move a score by about {n_steps * lr:g}, while the rule's option starts {C.EA_MARGIN:g} above the "
        f"others (before the N(0,1) noise): a row can switch an option only if the gradient pushes the same way for most "
        f"of the run. On {len(flat)} of {len(pats)} patterns ({', '.join(flat)}) no evaluated iterate beat the rule. EA4 "
        f"and EA5 test this one setting, not warm starts in general; lr 0.1 collapsed in stage A and nothing in between "
        f"was tried."])
    setup = lambda P, w: sum(x["E_setup"] for x in wk(P, w)) / len(wk(P, w))
    fin = lambda P, w: wk(P, w)[0]["outs"] + wk(P, w)[1]["outs"]
    llt = lambda P, w: sum(x["late_lot_ticks"] for x in wk(P, w))
    s_up = [P for P in pats if setup(P, "g3") > setup(P, "rule")]
    f_lo = [P for P in pats if fin(P, "g3") < fin(P, "rule")]
    l_hi = [P for P in C.EA_FRONT if llt(P, "g3") > llt(P, "rule")]
    rng = lambda xs: f"{pct(min(xs), 1)}–{pct(max(xs), 1)}"
    gaps = [fin(P, "rule") - fin(P, "g3") for P in pats]
    rel = [sum(wk(P, "g3")[k]["releases"] - wk(P, "rule")[k]["releases"] for k in (0, 1)) for P in pats]
    inv = {P: (dp[P]["rule"]["costs"]["inventory"], dp[P]["g3"]["costs"]["inventory"]) for P in C.EA_CONTROL}
    post = bullets([
        f"E's set-up share over the 4 weeks is higher for the cold g3 than for the best rule on {len(s_up)} of "
        f"{len(pats)} patterns, controls included (g3 {rng([setup(P, 'g3') for P in pats])}, rule "
        f"{rng([setup(P, 'rule') for P in pats])}). This fits a known property of the differentiable sim: its backward "
        f"pass holds each machine's last recipe fixed (`diffsim.py`), so the gradient does not see the set-ups a switch "
        f"causes later. Not tested here.",
        f"The cold g3 finishes fewer lots in weeks 1–2 than the rule on {len(f_lo)} of {len(pats)} patterns (by "
        f"{min(gaps)}–{max(gaps)} lots), while its weeks 1–2 releases differ from the rule's by {min(rel):+d} to "
        f"{max(rel):+d} lots. On the front-loaded patterns that shows up "
        f"as late lot-ticks (higher for g3 on {len(l_hi)} of {len(C.EA_FRONT)}), which the backorder cost charges; on the "
        f"controls demand comes later, and finishing later saves holding cost instead ("
        + ", ".join(f"{P} inventory {money(r)} rule vs {money(g)} g3" for P, (r, g) in inv.items()) + ").",
        flat_note(),
        "Together, this is consistent with the cold gradient's schedules being slower at E (more set-ups) rather than "
        "released at the wrong time, which costs little where the fab has slack before demand and a lot where it does "
        "not. The profile init changes only the idle "
        "scores, not the recipe choices, which is consistent with it closing only part of the gap (EA2). A set-up-aware "
        "gradient, or rule-chosen recipes with gradient-chosen timing, would test this; neither is registered."])
    return weak, post


def followups_section(S) -> str:
    L = C.load_ledger()
    texts = {k: (t, pr) for k, t, pr in C.FOLLOWUP_PRED_TEXT}
    vrow = lambda k, ok, det: [k, texts[k][0], f"{texts[k][1]:.2f}", verdict(ok) + (f": {det}" if det else "")]
    # re-score
    rm = metrics(RESCORE_RUN)
    rs = ("pending" if not rm else
          f"Run {r_(RESCORE_RUN)} (`pinned_rescore.py`, user go-ahead 2026-11-13). F-h7's incumbent "
          f"({r_(rm['source'])}) had objective {money(rm['incumbent'], 6)}. With every start pinned the model solves to "
          f"{rm['pinned_status']} at {money(rm['pinned'], 6)}; the reference replay gives {money(rm['reference'], 6)} "
          f"({'equal' if rm['pinned_equals_reference'] else '**different**'}); shipments equal min(cumulative demand, "
          f"opening stock + cumulative completions) at every tick: {'yes' if rm['shipments_tight'] else 'NO'}. So the "
          f"{money(rm['pinned'] - rm['incumbent'], 2)} was slack in a non-optimal incumbent (it shipped later than it "
          "could), not a modelling error. F0 stays wrong as registered, because its check compares the incumbent's own "
          "objective.")
    # phase B
    B = phase_b(sweep_data(use_b=False))
    S0 = sweep_data(use_b=False)
    brow = []
    for P, b in B["res"].items():
        e = S0.get(P, {})
        sS = ("OPTIMAL " + money(e["lp_S"], 2)) if e.get("lp_S") is not None else (e.get("lp_fail") or "pending")
        brow.append([f"`{P}`" + (" (control)" if P in C.L_CONTROLS else ""), sS,
                     b["status"] or "pending", money(b["bound"], 2) if b["bound"] is not None else "—",
                     f"{b['wall']:,.0f} s" if b["wall"] is not None else "—",
                     money(e.get("best_found")) if e.get("best_found") is not None else "—",
                     r_(b["run"]) if b["run"] else "pending"])
    bv = [vrow("B0", B["B0"], B["d0"]), vrow("B1", B["B1"], B["d1"]), vrow("B2", B["B2"], B["d2"])]
    before = {r[0]: r[3] for r in sweep_verdicts(sweep_data(use_b=False))}
    after = {r[0]: r[3] for r in sweep_verdicts(S)}
    trail = [[k, before.get(k, "pending"), after.get(k, "pending")] for k in ("S0", "S1", "S2", "S5")]
    b_dec = ("pending" if not B["done"] else
             ("B0 and B2 held, so phase B's bounds stand in for the missing phase S bounds (marked ‡ in §5.6) and S1, S2 "
              "and S5 are re-scored on them; S0 stays as registered." if B["use"] else
              "B0 or B2 failed, so phase B's numbers are reported as interior-point estimates only and the phase S "
              "verdicts stand unchanged."))
    # phase EA
    E = phase_ea(sweep_data())
    ev = [vrow(k, E["v"].get(k, (None, ""))[0], E["v"].get(k, (None, ""))[1]) for k in
          ("EA0", "EA1", "EA2", "EA3", "EA4", "EA5")]
    drow = []
    if E["diag"]:
        for P in C.EA_FRONT + C.EA_CONTROL:
            d = E["diag"]["patterns"][P]
            r, g = d["rule"]["weeks"], d["g3"]["weeks"]
            pair = lambda f: " / ".join(f(w) for w in (r, g))
            drow.append([f"`{P}`", str(d["rule"]["weeks"][0]["demand"]) + "–" + str(d["rule"]["weeks"][1]["demand"]),
                         pair(lambda w: f"{w[0]['releases'] + w[1]['releases']}"),
                         pair(lambda w: f"{w[0]['outs'] + w[1]['outs']}"),
                         pair(lambda w: pct((w[0]['E_busy'] + w[1]['E_busy']) / 2, 0)),
                         pair(lambda w: pct((w[0]['E_setup'] + w[1]['E_setup']) / 2, 1)),
                         pair(lambda w: f"{w[1]['late_end']}"),
                         pair(lambda w: f"{sum(x['late_lot_ticks'] for x in w):,}")])
    arow = []
    for P, a in E["arms"].items():
        pr, wr = a.get("prof"), a.get("warm")
        arow.append([f"`{P}`", f"{a['front']:.0f}", money(a["rule"]), money(a["cold"]) + f" ({signed(a['cold'] - a['rule'])})",
                     (money(pr["g3"]) + f" ({signed(pr['g3'] - a['cold'])} vs cold)") if pr else "pending",
                     (money(wr["g3"]) + f" ({signed(wr['g3'] - a['rule'])} vs rule)") if wr else "pending",
                     money(a["cp_rule"]),
                     " / ".join(f"{x['grad_wall']:,.0f} s" for x in (pr, wr) if x) or "pending"])
    PR = C.FOLLOWUP_PRED
    dec = []
    v = {k: E["v"].get(k, (None, ""))[0] for k in ("EA1", "EA2", "EA4")}
    if v["EA2"] is None or v["EA4"] is None:
        dec.append("pending (the arms have not all run)")
    elif v["EA2"]:
        dec.append("EA2 held: the early-demand loss is chiefly an initialisation effect; a sweep re-run with the profile "
                   "init is proposed (to be registered separately).")
    elif v["EA4"]:
        dec.append("EA2 failed and EA4 held: the cold gradient does not find early-ramp schedules but improves on rule "
                   "schedules; the method claim is restated as the hybrid rule → gradient, against rule → CP-SAT with "
                   "wall times.")
    else:
        dec.append("EA2 and EA4 both failed: the cause stays open; only the diagnostic is reported.")
    if v["EA1"] is False:
        dec.append("EA1 failed: no mechanism claim from the profile arm, whichever way it went.")
    weak, post = ea_after_the_fact(E)
    steps = [[st["id"], st["what"], f"{st['est'] / 60:.0f} min", step_status(L, st["id"])] for st in C.FOLLOWUP_STEPS]
    cmds = "\n".join(f"{st['id']:<20} {followup_command(st, L)}" for st in C.FOLLOWUP_STEPS)
    return f"""### 5.9 Follow-up: F-h7's $0.04 (the F0 disagreement)

{rs}

### 5.10 Follow-up phase B: the LP bound where phase S's LP gave no answer (pre-registered 2026-11-13)

**Why and what changed.** Phase S's LP ({C.LP['lp_params']}) gave no answer on {len(C.L_FAILED)} patterns. Its logs show
the interior point converging in a few minutes; crossover then came out "imprecise" and the simplex clean-up after it
stalled until the time limit. Phase B re-solves the same LP with the interior point and **no crossover**
({' and '.join(f'`{x}`' for x in C.LP_NOX['lp_params'].split(chr(10)))}, one option per line as HiGHS's option string
requires; HiGHS still checks the optimality conditions and reports OPTIMAL
only if they hold), LP only, each run alone, and re-runs two patterns whose phase S LP did solve as controls.
**Held fixed:** the model, the opening state (W = {C.SWEEP_W}), HiGHS 1.12, the 1,800 s limit.

{table(['', 'Prediction', 'My probability', 'Verdict'], bv)}

**Decision rules**
{bullets([f"*{ph}.* {t}" for ph, t in C.FOLLOWUP_DECISIONS if ph == 'B'])}

**Applied:** {b_dec}

{table(['Pattern', 'Phase S LP', 'Phase B status', 'Phase B bound', 'Wall', 'Best schedule found', 'Run'], brow)}

Verdicts before and after phase B (S0 is always scored on phase S's own LPs):

{table(['', 'On phase S LPs only', 'With phase B bounds where phase S had none'], trail)}

### 5.11 Follow-up phase EA: why the gradient misses early demand (pre-registered 2026-11-13)

**Question.** On the {len(C.EA_FRONT)} front-loaded patterns the cold gradient's g3 loses to the best rule, mostly on
backorder cost. Where does it lose, and is it the starting point?
**Changed:** only the initial scores. *profile*: the idle score set week by week from the fluid plan's load
(`demand_check.init_profile`, upper utilisation clip 0.99) instead of the window's mean load; *rule*: a warm start from
the best rule's tape (score {C.EA_MARGIN:g} on its option, N(0,1) noise on 7 of the 8 batch rows, row 0 exactly the
rule, so the result cannot fall below the rule), at lr {C.EA_WARM_LR} (amended before any EA run: at lr 0.1 rule-start
runs collapsed within ~8 steps in stage A's post-hoc runs). **Held fixed:** seeds {', '.join(map(str, C.EA_SEEDS))}, batch
{C.GRAD['batch']}, {C.GRAD['steps']} Adam steps, lr {C.GRAD['lr']} (profile arm), clip {C.GRAD['clip']:,.0f}, W = {C.SWEEP_W}; the cold
g3, the best rule and CP-SAT from the rule are phase F/S's runs. Controls: {', '.join(C.EA_CONTROL)}, where the cold
gradient wins.

{table(['', 'Prediction', 'My probability', 'Verdict'], ev)}

**Decision rules**
{bullets([f"*{ph}.* {t}" for ph, t in C.FOLLOWUP_DECISIONS if ph == 'EA'])}

**Applied:** {' '.join(dec)}

Diagnostic ({r_(E['diag_run']) if E['diag_run'] else 'pending'}; reference sim; each cell is *best rule / cold g3*;
weeks 1–2 unless stated):

{table(['Pattern', 'Demand wk 1–2', 'Released', 'Finished', 'E busy', 'E set-up', 'Late lots, end wk 2', 'Late lot-ticks, 4 wk'], drow) if drow else 'pending'}

Arms (g3 = best of seeds 0–2; wall = gradient seconds summed over the 3 seeds, profile / rule):

{table(['Pattern', 'Front-load', 'Best rule', 'Cold g3', 'Profile init g3', 'Warm start g3', 'CP-SAT from rule, 1,800 s', 'Gradient wall'], arow)}

**Design weaknesses, found after the runs** (the verdicts above stand as registered):
{weak}

**Post-hoc observations from the diagnostic** (not registered, so no claim; each is a candidate for a registered test):
{post}

### 5.12 Follow-up steps

{table(['Step', 'What', 'Estimate', 'Status'], steps)}

```
{cmds}
```"""


def glance_data(S) -> List[Dict[str, Any]]:
    """Every campaign case (ALTERNATING_92 at W = 7, 10, 14; the sweep at W = 14): demand, the best rule, the gradient,
    CP-SAT from the rule (all draws), gradient → CP-SAT, the LP bound, and each schedule's cost terms. All from logged
    runs; the best rule's cost terms from COSTS_RUN."""
    R, F = ledger_runs(), firmup_data()
    rc = (metrics(COSTS_RUN) or {}).get("cases", {})
    out = []
    for P, W in [("ALTERNATING_92", W) for W in (7, 10, 14)] + [(P, C.SWEEP_W) for P in C.SWEEP]:
        if P == "ALTERNATING_92":
            g, cps, h = R[f"F-g{W}"], list(F[W]["draw_runs"].values()), R[f"F-h{W}"]
        else:
            g, cps, h = R[f"S-{P}-g"], [R[f"S-{P}-r"]], R[f"S-{P}-h"]
        if not (g and h and all(cps)):
            continue
        G, CM, H = metrics(g), [metrics(r) for r in cps], metrics(h)
        lp_m = (CM[0].get("lp") or {})
        if W == C.SWEEP_W:
            lp, lp_src = S[P]["lp"], S[P].get("lp_src")
        else:
            lp, lp_src = (lp_m.get("bound") if lp_m.get("status") == "OPTIMAL" else None), None
        seeds = {x["seed"]: x for x in G["seeds"]}
        best10 = max(G["seeds"], key=lambda x: x["profit"])
        cbest = max(CM, key=lambda c: c["incumbent"])
        mid = lambda c: next(v for k, v in c["incumbent_at"].items() if k not in ("30s", "300s") and float(k[:-1]) < 1000)
        mid_key = next(k for k in CM[0]["incumbent_at"] if k not in ("30s", "300s") and float(k[:-1]) < 1000)
        rule_c = rc.get(f"{P}@{W}", {})
        rterms = None
        if rule_c:
            k = rule_c["costs"]
            rterms = {"revenue": k["revenue"], "production": k["production"], "wip": k["wip"] + k["wip_step"],
                      "fg": k["inventory"], "backorder": k["backorder"]}
        sched = {"rule": G["best_rule_profit"], "g10": best10["profit"], "cp": cbest["incumbent"], "hyb": H["incumbent"]}
        out.append({
            "P": P, "W": W, "weekly": make_weekly(P), "stats": S.get(P, {}).get("stats"),
            "rule_name": G["best_rule"], "rule": G["best_rule_profit"],
            "g_seed0": seeds[0]["profit"], "g_med": float(np.median([x["profit"] for x in G["seeds"]])),
            "g3": max(seeds[i]["profit"] for i in (0, 1, 2)), "g10": best10["profit"], "n_seeds": len(G["seeds"]),
            "g_wall": float(np.median([x["grad_wall_s"] for x in G["seeds"]])),
            "cp_mid": max(mid(c) for c in CM), "mid_key": mid_key, "cp_final": cbest["incumbent"], "n_draws": len(CM),
            "cp_draws": [c["incumbent"] for c in CM], "hyb": H["incumbent"], "hyb30": H["incumbent_at"]["30s"],
            "lp": lp, "lp_src": lp_src, "ceiling": CM[0].get("ceiling"),
            "best": max(sched, key=sched.get), "best_val": max(sched.values()),
            "terms": {"rule": rterms, "g10": {k: best10[k] for k in ("revenue", "production", "wip", "fg", "backorder")},
                      "cp": cbest["terms"], "hyb": H["terms"]},
            "profit": sched, "runs": {"grad": g, "cp": cps, "hyb": h}})
    return out


def rule_time() -> str:
    tm = metrics(TIMING_RUN)
    if not tm:
        return "finding it (a grid of rules on the tensor sim) is not timed."
    v = list(tm["cases"].values())
    f = lambda k: f"{min(x[k] for x in v):.1f}–{max(x[k] for x in v):.1f}"
    return (f"finding it is cheap: the {tm['n_rules']}-rule grid search on the tensor sim takes {f('grid_cold_s')} s wall "
            f"({f('grid_cold_cpu_s')} CPU-s) from a fresh process and one rule in the reference sim "
            f"{min(x['one_rule_reference_s'] for x in v):.2f}–{max(x['one_rule_reference_s'] for x in v):.2f} s "
            f"(run {r_(TIMING_RUN)}, {len(v)} cases timed; it picked the same best rules); CP-SAT's clock does not include "
            "it.")


def make_weekly(P: str) -> List[int]:
    from minifab.config import DEMAND_PATTERNS
    return list(DEMAND_PATTERNS[P])


def sec_glance(S) -> str:
    rows = glance_data(S)
    if not rows:
        return "### 5.13 Every campaign case at a glance\n\npending"
    NAME = {"rule": "best rule", "g10": "gradient, best of 10", "cp": "CP-SAT from the rule", "hyb": "gradient → CP-SAT"}
    lab = lambda e: f"`{e['P']}`" + ("" if e["W"] == C.SWEEP_W else f" (W = {e['W']})")
    dem = []
    for e in rows:
        st = e["stats"] or {}
        dem.append([lab(e), e["W"], *e["weekly"], sum(e["weekly"]),
                    pct(st.get("peak_load"), 0) if st else "—",
                    f"{st['build_ahead']:.0f}" if st else "—", f"{st['front_load']:.0f}" if st else "—"])
    at88 = []
    for e in rows:
        d = e["g_seed0"] - e["cp_mid"]
        at88.append([lab(e), " / ".join(map(str, e["weekly"])), money(e["rule"]),
                     money(e["g_seed0"]) + f" ({signed(e['g_seed0'] - e['rule'])})",
                     money(e["g_med"]) + f" ({signed(e['g_med'] - e['rule'])})",
                     money(e["cp_mid"]) + f" ({signed(e['cp_mid'] - e['rule'])})",
                     ("**gradient** " if d > 0 else "CP-SAT ") + signed(abs(d))])
    fin = []
    for e in rows:
        lp = e["lp"]
        fin.append([lab(e), money(e["rule"]),
                    money(e["g3"]) + f" ({signed(e['g3'] - e['rule'])})",
                    money(e["g10"]) + f" ({signed(e['g10'] - e['rule'])})",
                    money(e["cp_final"]) + f" ({signed(e['cp_final'] - e['rule'])})"
                    + (f", {e['n_draws']} draws" if e["n_draws"] > 1 else ""),
                    money(e["hyb"]) + f" ({signed(e['hyb'] - e['rule'])})",
                    (money(lp) + ("‡" if e["lp_src"] == "B" else "")) if lp is not None else "—",
                    pct(e["best_val"] / lp, 1) if lp else "—", NAME[e["best"]]])
    cost = []
    for e in rows:
        for k in ("rule", "g10", "cp", "hyb"):
            t = e["terms"][k]
            if t is None:
                cost.append([lab(e), NAME[k], "pending", "", "", "", "", money(e["profit"][k])])
                continue
            cost.append([lab(e), NAME[k], money(t["revenue"]), money(t["production"]), money(t["wip"]),
                         money(t["fg"]), money(t["backorder"]), money(e["profit"][k])])
    walls = [e["g_wall"] for e in rows]
    keys = sorted({e["mid_key"] for e in rows})
    win88 = sum(e["g_seed0"] > e["cp_mid"] for e in rows)
    winF = [e for e in rows if e["best"] in ("g10", "hyb")]
    return f"""### 5.13 Every campaign case at a glance

One product, one opening state per row (W = warm-up shifts), the 4-week window scored at the prices in §1.2. Demand in
lots arriving at the start of each week; *peak* is the largest week against E's {C.CAP_WEEK:.1f} lots/week; build-ahead
and front-load as in §1.3. UNIFORM, UNIFORM_50 and ALTERNATING_50 were run in D4 (gradient against the rules only, no
CP-SAT), so they are not here; see D4.

{table(['Pattern', 'W', 'Wk 1', 'Wk 2', 'Wk 3', 'Wk 4', 'Total', 'Peak', 'Build-ahead (lot-weeks)', 'Front-load (lots)'], dem)}

**At one gradient run's wall time.** One gradient seed (300 Adam steps, batch 8) took {min(walls):.0f}–{max(walls):.0f} s
(median per case) on ~1.4 cores; CP-SAT's incumbent is read at its {', '.join(k[:-1] + ' s' for k in keys)} checkpoint of the solve (8 workers,
started from the best rule's schedule; the best of its draws where there are several). The best rule is shown for
reference; {rule_time()} Seed 0 is one draw of the gradient; the median of
the {rows[0]['n_seeds']} seeds is the typical single run. The gradient's seed 0 is ahead on {win88} of {len(rows)} cases.

{table(['Pattern', 'Weekly demand', 'Best rule', 'Gradient, seed 0', 'Gradient, median seed', f'CP-SAT at {keys[-1][:-1]} s', 'Ahead at that time'], at88)}

**Final.** Gradient best of 3 = seeds 0–2 (~3 × {np.median(walls):.0f} s run one after another), best of 10 = all seeds
(~10 ×); CP-SAT from the rule ran 1,800 s (ALTERNATING_92: 3 draws, the best shown); gradient → CP-SAT is CP-SAT for
600 s started from the gradient's best of 10, so its cost is the 10 gradient runs plus the solve. LP = the certified upper
bound (‡ from phase B, §5.10). The best schedule is the gradient or gradient → CP-SAT on {len(winF)} of {len(rows)}
cases ({', '.join(sorted({e['P'] for e in winF}))}).

{table(['Pattern', 'Best rule', 'Gradient, best of 3', 'Gradient, best of 10', 'CP-SAT from the rule, 1,800 s', 'Gradient → CP-SAT, 600 s', 'LP bound', 'Best found, of LP', 'Best schedule'], fin)}

**Cost terms of the final schedules** (reference-sim accounting; WIP = waiting lots at the step-dependent rates, FG =
finished-goods holding; the best rule's terms from {r_(COSTS_RUN)}, the others from their own runs):

{table(['Pattern', 'Schedule', 'Revenue', 'Production', 'WIP', 'FG holding', 'Backorder', 'Profit'], cost)}"""


def sec_campaign() -> str:
    L = C.load_ledger()
    F, S = firmup_data(), sweep_data()
    xmd, xrow = x_section(L)
    steps = [[s["id"], s["what"], f"{s['est'] / 60:.0f} min", step_status(L, s["id"])]
             for s in C.STEPS + C.extra_plan(L)["steps"]]
    hF = sum(s["est"] for s in C.STEPS if s["phase"] == "F") / 3600
    hS = sum(s["est"] for s in C.STEPS if s["phase"] == "S") / 3600
    cmds = "\n".join(f"{s['id']:<16} {C.command(s, L if L['steps'] else None)}" for s in C.STEPS)
    cmds += "\n# phase SX (extra draws) is computed after phase S: python -m tensorfab.minifab.campaign --execute --phase SX"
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

{table(['', 'Prediction', 'My probability', 'Verdict'], firmup_verdicts(F) + sweep_verdicts(S) + xrow)}

**Decision rules**
{bullets([f"*{ph}.* {t}" for ph, t in C.DECISIONS])}

**Decision rules, applied (computed from the runs)**
{bullets(decisions_applied(F, S))}

### 5.5 Results, phase F

{firmup_tables(F)}

### 5.6 Results, phase S

{sweep_table(S)}

### 5.7 Phase SX: extra CP-SAT draws for phase S (pre-registered after phase F began, before phase S)

{xmd}

### 5.8 Steps

Sequential and alone: before each step the 1-minute load must fall below {C.IDLE_LOAD:g} (waited for up to
{C.IDLE_WAIT_S // 60} min, recorded).

{table(['Step', 'What', 'Estimate', 'Status'], steps)}

Commands (`@step` arguments resolve to that step's run id at execution):

```
{cmds}
```

{followups_section(S)}

{sec_glance(S)}

{sec_sg()}

{sec_sp()}

{sec_rq()}

{sec_ro()}

{sec_step0()}

{sec_step0b()}

{sec_step0c()}

{sec_step0d()}

{sec_step0e()}

{sec_step0f()}

{sec_rowdemand()}

{sec_pc_first()}

{sec_months()}

{sec_baselines()}

{sec_a2_grid()}

{sec_teacher_log()}

{sec_cpsat_sample()}

{sec_learner_code()}

{sec_stage2()}

{sec_imitation()}

{sec_ppo()}

{sec_evaluation()}"""


def sec_ro() -> str:
    """Phase RO: optimise the release plan with slope A against an exact local search (and the campaign's methods)."""
    head = """### 5.17 Phase RO: optimising the release plan

**Question:** with a rule dispatching and the plan of lots per shift as the decision, does a gradient (slope A) find
better plans than an exact local search over the same one-lot timing moves, at the same wall time, and how do both
compare with the best rule, the campaign's gradient and CP-SAT from the rule? User go-ahead 2026-11-15; pre-registered
in [[publication_plan]] §2.11.2 item 9 and `release_opt.py` before any RO run.

**Changed:** `release_opt.py`. RA: Adam on q with slope A made zero-sum (8 rows: the rule's plan q0 and 7 zero-sum
perturbations, σ = 1 lot, seed 0), clipped at 0 and rescaled to q0's total; best row kept, re-scored exactly. LS: exact
steepest ascent over every one-lot move between neighbouring shifts, batch padded to a fixed size. Both start at q0,
keep the total fixed, keep the best seen, same wall budget per pattern, compilation before the clock.
**Fixed:** the 11 campaign patterns at W = 14; each pattern's best rule (the campaign's); baselines from the logged
campaign (best rule, gradient g3/g10, CP-SAT from the rule at 1,800 s, gradient → CP-SAT, LP bound)."""
    cm = metrics(RO_CAL_RUN) if RO_CAL_RUN else None
    tm = metrics(RO_TEST_RUN) if RO_TEST_RUN else None
    if not cm:
        return head + "\n\n**Calibration:** pending."
    cal = (f"**Calibration** (run {r_(RO_CAL_RUN)}; W = 10; ALTERNATING_92, PEAK_120, RANDOM_1; 60 s each): total final "
           "profit " + ", ".join(f"step {float(k):g} → {money(v)}" for k, v in cm["totals"].items())
           + f"; chosen step size {cm['chosen_lr']:g} lots.")
    if not tm:
        return head + "\n\n" + cal + "\n\n**Test:** pending."
    pr = params(RO_TEST_RUN)
    R = tm["patterns"]
    rows = [[P, r["rule"], money(r["rule_profit"]), money(r["plan_profit"]), money(r["RA"]), money(r["LS"]),
             signed(r["RA"] - r["rule_profit"]), signed(r["LS"] - r["rule_profit"]), money(r["g3"]), money(r["cp"]),
             money(r["lp"]), f"{r['RA_steps']} / {r['LS_moves']}{' (local opt.)' if r['LS_converged'] else ''}"]
            for P, r in R.items()]
    v = tm["verdict"]
    pred = [["O0", "every final plan replays in the reference to 1e-6 $", "gate · 0.95",
             verdict(v["O0"]) + ("" if v["O0"] else f" ({'; '.join(v['O0_failures'])})")],
            ["O1", "LS beats the best rule on ≥ 10 of 11", "0.6", f"{verdict(v['O1'])}: {v['O1_count']} of 11"],
            ["O2", "RA ≥ LS on ≥ 6 of 11 (the main question)", "0.3", f"{verdict(v['O2'])}: {v['O2_count']} of 11"],
            ["O3", "RA beats the best rule on ≥ 9 of 11", "0.4", f"{verdict(v['O3'])}: {v['O3_count']} of 11"],
            ["O4", "the better of RA and LS beats the old g3 on ≥ 9 of 11", "0.75", f"{verdict(v['O4'])}: {v['O4_count']} of 11"],
            ["O5", "the better beats CP-SAT from the rule (1,800 s) on ≥ 4 of 11", "0.25", f"{verdict(v['O5'])}: {v['O5_count']} of 11"],
            ["O6", "the better's median gain over the best rule ≤ $150", "0.7", f"{verdict(v['O6'])}: {signed(v['O6_median_gain'])}"]]
    any_rows = []
    for c in next(iter(R.values()))["RA_at"]:
        any_rows.append([c, sum(r["RA_at"][c] >= r["LS_at"][c] for r in R.values()),
                         signed(float(np.median([r["RA_at"][c] - r["rule_profit"] for r in R.values()]))),
                         signed(float(np.median([r["LS_at"][c] - r["rule_profit"] for r in R.values()])))])
    stuck = [P for P, r in R.items() if abs(r["RA"] - r["plan_profit"]) < 1e-6]
    top2 = sorted(R, key=lambda P: -(R[P]["RA"] - R[P]["rule_profit"]))[:2]
    ls_ahead = [P for P, r in R.items() if r["LS"] > r["RA"]]
    dec = ("O2 held: the release-plan gradient has a case over local search; seeds and longer budgets are proposed "
           "(registered separately)." if v["O2"] else
           "O2 failed: an exact local search does as well or better on the release plan, and the gradient's "
           "contribution there is not established.")
    return head + f"""

{cal}

**Test** (run {r_(RO_TEST_RUN)}; step size {pr.get('lr')}; {pr.get('budget'):g} s per method per pattern):

{table(['Pattern', 'Rule used', 'Rule profit', "Rule's plan", 'RA', 'LS', 'RA − rule', 'LS − rule', 'Old g3', 'CP-SAT 1,800 s',
        'LP', 'RA steps / LS moves'], rows)}

Best-so-far over time (patterns where RA ≥ LS; median gain over the best rule):

{table(['After', 'RA ≥ LS', 'RA median gain', 'LS median gain'], any_rows)}

{table(['ID', 'Prediction', 'p / kind', 'Result'], pred)}

**Decision applied:** {dec} Nothing further runs without the user's go-ahead.

**Descriptive, not registered:** RA never improved on the rule's plan on {', '.join(stuck) or 'no pattern'}; LS stopped at a
plan no single move improves on {sum(r['LS_converged'] for r in R.values())} of {len(R)} patterns, well inside its budget.
RA's largest gains are on the patterns that need the most stock built ahead ({', '.join(f"{P} {signed(R[P]['RA'] - R[P]['rule_profit'])}" for P in top2)});
LS is ahead on {', '.join(ls_ahead)}. The two are complementary: taking the better of the two per pattern beats CP-SAT
from the rule (1,800 s, 8 cores) on {v['O5_count']} of {len(R)}, with {pr.get('budget'):g} s for each method
({2 * pr.get('budget'):g} s for both). Caveats: one seed, one
opening state, a step size calibrated on 3 patterns at W = 10; the release-plan methods search a smaller space (the rule
dispatches) than CP-SAT, so beating CP-SAT says CP-SAT's search falls short at this scale, not that the space is larger."""


def sec_step0() -> str:
    """Agent Step 0: the value of choosing a rule per pattern / week / shift on known demand (plan §3.5.7)."""
    head = """### 5.18 Agent Step 0: the value of choosing a rule (known demand)

**Question:** with demand known in advance, how much profit depends on choosing the rule once per pattern, once per
week, or once per shift? It bounds what the reactive agent can gain without disruptions and orders Step 2's action
designs. Pre-registered in [[publication_plan]] §3.5.7 (2026-12-06, 00:35 MST) before `step0.py` existed.

**Changed:** `step0.py`. M1 the per-pattern best of 768 rules; M2 one fixed rule for all 11 (in-sample best mean, and
leave-one-out); M3 one rule per week and M4 one rule per shift, each by coordinate ascent (all 768 rules tried per
segment with the others fixed, accept if better by more than $0.01; M3 from M1, at most 4 sweeps; M4 from M3, at most
3). On a switch, litho's campaign state carries over. M3 and M4 are local searches: lower bounds on switching's value.
**Fixed:** the 11 campaign patterns at W = 14 (one opening state); PM off; no disruptions; the 768-rule library; the
exact tensor simulator; each pattern's LP bound as phase RO used it. Deterministic, so no seeds."""
    m = metrics(STEP0_RUN) if STEP0_RUN else None
    if not m:
        return head + "\n\n**Result:** pending."
    if not m.get("c2_all_ok"):
        return head + "\n\n**Result:** withheld — the reference replay (VC-C2) did not match; see the run's log."
    R, T, v, d, c = m["results"], m["table"], m["predictions"], m["decisions"], m["controls"]
    c0 = sum(x["ok"] for x in c["c0"].values())
    c0n = sum(x["name_same"] for x in c["c0"].values())
    ctrl = (f"**Controls:** VC-C0 {c0} of {len(c['c0'])} patterns reproduce phase RO's best-rule profit "
            f"({c0n} with the same rule name); VC-C1 chained = straight to ${max(c['c1'].values()):.2f}; VC-C2 every "
            f"sequence replays in the reference to {max(max(x['abs_diff'].values()) for x in c['c2'].values()):.1e} $.")
    f = lambda x: f"{x:.2f}%"  # noqa: E731
    rows = [[P, money(T[P]["lp"]), R[P]["m1"], f(T[P]["m1_pct_lp"]), f(T[P]["fixed_in_loss_pct"]),
             f(T[P]["fixed_loo_loss_pct"]), f(T[P]["week_gain_pct"]), f(T[P]["shift_gain_pct"]),
             f(T[P]["m4_pct_lp"]), f(T[P]["ro_pct_lp"]), signed(T[P]["m4_minus_ro"]), str(R[P]["n_rules_m4"])]
            for P in R]
    any_p = next(iter(R))
    fixed = f"In-sample fixed rule: `{R[any_p]['m2_in']}`."
    def val(k):
        x = v[k]["value"]
        if isinstance(x, dict):
            return ", ".join(f"{P} {100 * y:.2f}%" for P, y in x.items())
        return f"{100 * x:.2f}%" if isinstance(x, float) else f"{x} of 11"
    pred = [[k, v[k]["text"], f"{v[k]['p']:.2f}", f"{verdict(v[k]['held'])}: {val(k)}"] for k in v]
    r1, r2, r3 = d["VC-R1"], d["VC-R2"], d["VC-R3"]
    dec = (f"VC-R1: median fixed-rule loss {r1['median_fixed_loss_pct']:.2f}% and median shift-switching gain "
           f"{r1['median_shift_gain_pct']:.2f}% of LP → known-demand case "
           f"{'**negligible**: H1 becomes a sanity check; the claims rest on disruptions' if r1['negligible'] else '**not negligible**: H1 stays'}. "
           f"VC-R2: shift switching beats RO's best plan on {r2['beats_ro']} of 11 → {r2['outcome']}. "
           f"VC-R3: leave-one-out fixed-rule loss median {r3['median_loo_loss_pct']:.2f}% of LP (in-sample "
           f"{r3['median_in_loss_pct']:.2f}%): what a demand-reading choice can recover.")
    return head + f"""

**Run** {r_(STEP0_RUN)}. {ctrl}

{table(['Pattern', 'LP', 'Best rule (M1)', 'M1 % of LP', 'Fixed loss (in)', 'Fixed loss (LOO)', 'Week gain',
        'Shift gain', 'M4 % of LP', 'RO best % of LP', 'M4 − RO', 'Rules in M4'], rows)}

Losses and gains are % of the LP bound, relative to M1. {fixed}

{table(['ID', 'Prediction', 'p', 'Result'], pred)}

**Decisions applied:** {dec}

**Not shown:** one opening state; no disruptions (Step 0b measures those); the in-sample fixed rule flatters fixing a
rule; M3/M4 are local optima of a coordinate search, so switching may be worth more; the action space is the 768-rule
library only (design A), not releases plus a dispatch rule (design B, phase RO's split)."""


def sec_step0b() -> str:
    """Agent Step 0b, gate G0: room to react under the §3.5.5 disruptions (plan §3.5.8)."""
    g = metrics(STEP0B_GATE_RUN) or {}
    head = f"""### 5.19 Agent Step 0b: room to react under disruptions (gate G0)

**Question:** when the §3.5.5 disruptions hit, how much better than keeping the best fixed rule can a rule policy do if
it re-chooses with hindsight? If even hindsight gains little, no agent can win on profit. Pre-registered in
[[publication_plan]] §3.5.8 (2026-12-06, 01:00 MST) after the disruption gate and before any test-pattern scenario.

**Changed:** `disrupt.py` (non-preemptive failures as a policy wrapper: a failed machine is presented as busy; D1
implant breakdowns per Kempf on a running-time clock, D2 litho outages on a calendar clock; order-book switching at a
demand change's announcement) and `step0b.py`. F = the undisrupted pattern's best rule kept all month; HB = the
hindsight best single rule; HS = per-shift re-choice by coordinate ascent from HB, 1 sweep; HR = reaction-only re-choice
after a demand change's announcement. **Fixed:** the 11 campaign patterns at W = 14; D1 and D2 two scripts each, Q1 and
Q2 one draw each (66 scenarios); notice 7 days; D2 one outage a week on average, 4–12 h.

**Gate** (run {r_(STEP0B_GATE_RUN)}): empty script = plain rule to {g.get('c1', float('nan')):.0e} $ on 768 rules;
tensor = reference to {g.get('c2_worst', float('nan')):.0e} $ over {g.get('c2_cases', 0)} random cases with
{g.get('c2_repairs', 0)} repairs; a reference that ignores disruptions is caught."""
    m = metrics(STEP0B_RUN) if STEP0B_RUN else None
    if not m:
        return head + "\n\n**Result:** pending."
    if m.get("status") != "complete":
        return head + f"\n\n**Result:** {m.get('status')}."
    rows, pred = m["rows"], m["predictions"]
    tab = []
    for c in ("D1", "D2", "Q1", "Q2"):
        xs = [x for x in rows if x["cond"] == c]
        if xs:
            react = [x["react"] for x in xs if x["react"] is not None]
            tab.append([c, str(len(xs)), f"{100 * np.mean([x['cost'] for x in xs]):.2f}%",
                        f"{100 * np.mean([x['hb_gain'] for x in xs]):.2f}%", f"{100 * np.mean([x['room'] for x in xs]):.2f}%",
                        f"{100 * np.max([x['room'] for x in xs]):.2f}%",
                        f"{100 * np.mean(react):.2f}%" if react else "—"])

    def val(k):
        x = pred[k]["value"]
        if isinstance(x, dict):
            return ", ".join(f"{q} {100 * y:.2f}%" for q, y in x.items())
        return "n/a" if x is None else f"{100 * x:.2f}%"
    pr = [[k, pred[k]["text"], f"{pred[k]['p']:.2f}", f"{verdict(pred[k]['held'])}: {val(k)}"] for k in pred]
    return head + f"""

**Run** {r_(STEP0B_RUN)}. Every schedule replays in the reference to {m['c3_worst']:.0e} $; demand-change scenarios
start from the original opening state: {m['same_open']}.

{table(['Condition', 'Scenarios', 'F loss vs undisrupted', 'HB − F', 'HS − F (room)', 'Max room', 'HR − F'], tab)}

% of each pattern's LP bound, means over scenarios.

{table(['ID', 'Prediction', 'p', 'Result'], pr)}

**Decision applied (G0):** mean room {100 * m['room_mean']:.2f}% of LP → {'**pass**: Steps 1–3 as scheduled' if m['g0_pass'] else '**fail**: the §3.5.6 pivot (speed claim, harder disruptions)'}.
{_step0b_beyond(rows)}

**Not shown:** HS knows machine failure times in advance (an upper reference for D1/D2; HR is the clean reaction
measure for demand changes); one sweep and per-shift (not per-event) switching make HS a lower bound on hindsight
switching; one opening state; conditions one at a time, not combined."""


def _step0b_beyond(rows) -> str:
    """Exploratory: Step 0b room minus the pattern's undisrupted switching gain (Step 0). Not pre-registered."""
    s0 = metrics(STEP0_RUN) if STEP0_RUN else None
    if not s0 or s0.get("status") != "complete":
        return ""
    from tensorfab.minifab.go_nogo import beyond_undisrupted
    inc = beyond_undisrupted(s0, rows)
    u = inc["undisrupted"]
    tab = [[c, f"{100 * inc[c]['mean']:.2f}%", f"{100 * inc[c]['median']:.2f}%", f"{inc[c]['neg']} of {inc[c]['n']}"]
           for c in ("D1", "D2", "Q1", "Q2", "all") if c in inc]
    return f"""
**Correction (found after the run, not pre-registered): G0's bar did not isolate disruption room.** Without any
disruption, per-shift switching already gains a mean {100 * np.mean(u):.2f}% of LP (median {100 * np.median(u):.2f}%;
§5.18), which clears 1% on its own. Room beyond each pattern's undisrupted gain (Step 0's three-sweep search, so this
errs low; the two searches differ, so differences near zero are search noise):

{table(['Condition', 'Mean added', 'Median added', 'Less room than undisrupted'], tab)}

{100 * inc['top_share']:.0f}% of the positive added room sits in the top {inc['top_k']} of {inc['all']['n']} scenarios.
"""


def sec_step0c() -> str:
    """Agent Step 0c: rolling re-selection of the best rule each shift, no foresight (plan §3.5.9)."""
    head = """### 5.20 Agent Step 0c: the rolling-rule baseline

**Question:** scoring all 768 rules takes about 6 s, so a reactive method without learning exists: every shift, score
every rule for the rest of the month from the current state, assuming no further failures, and run the best. How much
of Step 0b's hindsight room does it capture? Pre-registered in [[publication_plan]] §3.5.9 (2026-12-06, 01:10 MST)
before any test-pattern scenario and before Step 0b's results were seen.

**Changed:** `step0c.py` (MPC: candidates scored with future failures removed and known repairs ending at the expected
time, D1 84 ticks, D2 96; switch if better by more than $0.01; starts from F). **Fixed:** Step 0b's 44 machine-disruption
scenarios, identical scripts by seed. Demand changes excluded (scoring candidates before an announcement would leak
the changed demand compiled into the simulator)."""
    m = metrics(STEP0C_RUN) if STEP0C_RUN else None
    if not m:
        return head + "\n\n**Result:** pending."
    if m.get("status") != "complete":
        return head + f"\n\n**Result:** {m.get('status')}."
    rows, pred = m["rows"], m["predictions"]
    tab = []
    for c in ("D1", "D2"):
        xs = [x for x in rows if x["cond"] == c]
        if xs:
            sh = [x["share"] for x in xs if x["share"] is not None]
            tab.append([c, str(len(xs)), f"{100 * np.mean([x['mpc_gain'] for x in xs]):.2f}%",
                        f"{100 * np.mean([x['room'] for x in xs]):.2f}%",
                        f"{np.median(sh):.2f}" if sh else "—", f"{sum(x['mpc_gain'] < 0 for x in xs)} of {len(xs)}"])

    def val(k):
        x = pred[k]["value"]
        return "n/a" if x is None else (f"{100 * x:.2f}%" if k == "MR1" else f"{x:.2f}")
    pr = [[k, pred[k]["text"], f"{pred[k]['p']:.2f}", f"{verdict(pred[k]['held'])}: {val(k)}"] for k in pred]
    return head + f"""

**Run** {r_(STEP0C_RUN)} (against Step 0b {r_(m['step0b_run'])}). F matches Step 0b on every scenario:
{m['f_matches_step0b']}; every realised schedule replays in the reference to {m['c_ref_worst']:.0e} $. Measured decision
time: a mean {np.mean([r['wall_s'] / len(r['seq']) for r in m['results'].values()]):.1f} s per shift decision (whole
scenario's wall time / decisions; less late in the month), on one laptop CPU.

{table(['Condition', 'Scenarios', 'MPC − F', 'HS − F (Step 0b room)', 'Median share of room', 'MPC worse than F'], tab)}

{table(['ID', 'Prediction', 'p', 'Result'], pr)}

**Not shown:** per-shift re-selection only (not at events); candidates assume no further failures; machine disruptions
only; one opening state."""


def sec_step0d() -> str:
    """Agent Step 0d: rolling re-selection on known demand (plan §3.5.10)."""
    head = """### 5.21 Agent Step 0d: rolling re-selection on known demand

**Question:** without disruptions, how much of Step 0's hindsight per-shift gain does rolling re-selection (score all
768 rules for the rest of the month every shift, run the best) reach with no hindsight? Pre-registered in
[[publication_plan]] §3.5.10 (2026-12-06, 03:20 MST) after Step 0b's results, before any Step 0d run. Motivated by the
Step 0b correction (about half of G0's room exists without disruptions).

**Changed:** `step0d.py` (Step 0c's rolling re-selection with an empty script). **Fixed:** the 11 campaign patterns at
W = 14, start F = the per-pattern best rule, switch threshold $0.01."""
    m = metrics(STEP0D_RUN) if STEP0D_RUN else None
    if not m:
        return head + "\n\n**Result:** pending."
    if m.get("status") != "complete":
        return head + f"\n\n**Result:** {m.get('status')}."
    rows, pred, c = m["rows"], m["predictions"], m["controls"]
    tab = [[x["P"], f"{100 * x['hs_gain']:.2f}%", f"{100 * x['mpc_gain']:.2f}%", f"{100 * x['mpc_pct_lp']:.1f}%",
            "—" if x["share"] is None else f"{x['share']:.2f}"] for x in rows]

    def val(k):
        x = pred[k]["value"]
        return f"{x:.2f}" if k == "MN1" else f"{x} of 11"
    pr = [[k, pred[k]["text"], f"{pred[k]['p']:.2f}", f"{verdict(pred[k]['held'])}: {val(k)}"] for k in pred]
    return head + f"""

**Run** {r_(STEP0D_RUN)}. F equals Step 0's to {c['c1_f_equals_step0']:.0e} $; MPC − F ≥ ${c['c2_min_mpc_minus_f']:,.2f} on
every pattern; every schedule replays in the reference to {c['c3_ref']:.0e} $.

{table(['Pattern', 'Hindsight switching − F (Step 0)', 'Rolling − F', 'Rolling, % of LP', 'Share'], tab)}

{table(['ID', 'Prediction', 'p', 'Result'], pr)}

**Not shown:** one opening state; rollout over single rules only (no switching inside a candidate's continuation)."""


def sec_step0e() -> str:
    """Agent Step 0e: sampled-future MPC vs Step 0c's nominal MPC (plan §3.5.11)."""
    g = metrics(STEP0E_GATE_RUN) if STEP0E_GATE_RUN else {}
    s_ = g.get("sampler", {})
    head = f"""### 5.22 Agent Step 0e: does anticipating failures beat the rolling baseline?

**Question:** Step 0c's rolling re-selection scores rules assuming no further failures. Does scoring them over sampled
failure futures (what an agent could learn to anticipate) do better? Pre-registered in [[publication_plan]] §3.5.11
(2026-12-06, 03:20 MST) while Step 0c was running, before its results and before the gate.

**Changed:** `step0e.py` (MPC-S: each rule scored as the mean over K = 4 futures sampled from what is observable; D1
time to failure conditioned on the elapsed running clock, D2 Poisson outages from now on, repairs of machines already
down conditioned on elapsed time). **Fixed:** Step 0c's seed-0 scenarios (11 patterns × D1, D2 = 22), start F,
threshold $0.01; executed under the true script.

**Gate** (run {r_(STEP0E_GATE_RUN) if STEP0E_GATE_RUN else 'pending'}): K = 1 with the nominal future equals Step 0c's
MPC to {g.get('c1', float('nan')):.0e} $ ({'same' if g.get('same_choices') else '**different**'} choices); sampler moments over
2,000 draws: D1 time to failure mean {s_.get('ttf', float('nan')):.1f} ticks (model 600), repair {s_.get('rep', float('nan')):.2f}
(model 84), D2 outages per window {s_.get('d2_n', float('nan')):.2f} (model {s_.get('d2_expect', float('nan')):.2f}); MPC
{g.get('t_mpc', float('nan')):.0f} s, MPC-S {g.get('t_mpcs', float('nan')):.0f} s per scenario (UNIFORM, alone). Gate
{'passed' if g.get('ok') else '**failed**'}."""
    m = metrics(STEP0E_RUN) if STEP0E_RUN else None
    if not m:
        return head + "\n\n**Result:** pending."
    if "rows" not in m or m.get("status") == "CONTROL FAILED":
        return head + f"\n\n**Result:** {m.get('status')}."
    rows, pred = m["rows"], m["predictions"]
    tab = []
    for cnd in ("D1", "D2"):
        xs = [x for x in rows if x["cond"] == cnd]
        if xs:
            tab.append([cnd, str(len(xs)), f"{100 * np.mean([x['mpc_minus_f'] for x in xs]):.2f}%",
                        f"{100 * np.mean([x['ms_minus_f'] for x in xs]):.2f}%",
                        f"{100 * np.mean([x['ms_minus_mpc'] for x in xs]):.2f}%",
                        f"{sum(x['ms_minus_mpc'] > 0 for x in xs)} of {len(xs)}"])

    def val(k):
        x = pred[k]["value"]
        return "n/a" if x is None else (f"{100 * x:.2f}%" if k == "MS1" else f"{x}" if k == "MS2" else f"{x:.2f}")
    pr = [[k, pred[k]["text"], f"{pred[k]['p']:.2f}", f"{verdict(pred[k]['held'])}: {val(k)}"] for k in pred]
    d_ = [x["ms_minus_mpc"] for x in rows]
    wst = min(rows, key=lambda x: x["ms_minus_mpc"])
    dec_ = np.mean([r["wall_s"] / len(r["seq"]) for r in m["results"].values()])
    dec_c = np.mean([r["wall_s"] / len(r["seq"]) for r in metrics(STEP0C_RUN)["results"].values()])
    expl = (f"**Exploratory (after the run):** median MPC-S − MPC {100 * np.median(d_):.2f}% of LP (mean {100 * np.mean(d_):.2f}%); "
            f"{sum(v > 0.01 for v in d_)} scenarios above 1% carry the mean; worse than MPC on {sum(v <= 0 for v in d_)}, worst "
            f"{100 * wst['ms_minus_mpc']:.2f}% ({wst['key'].replace('|', ' ')}); below F on {sum(x['ms_minus_f'] < 0 for x in rows)}; "
            f"above Step 0b's hindsight switching on {sum(x['ms_minus_mpc'] > x['hs_minus_mpc'] for x in rows)} (a coordinate-ascent "
            f"yardstick, not a ceiling); {dec_:.1f} s per decision (Step 0c: {dec_c:.1f} s), under background load mean "
            f"{m.get('load', {}).get('load_mean', float('nan')):.1f} on {m.get('load', {}).get('cpus', '?')} CPUs. Futures seeded by "
            f"(pattern, condition, seed, 7), independent of the true script's (pattern, condition, seed).")
    return head + f"""

**Run** {r_(STEP0E_RUN)} ({m['status']}). F matches Step 0c: {m['f_matches']}; every schedule replays in the
reference to {m['c_ref_worst']:.0e} $.

{table(['Condition', 'Scenarios', 'MPC − F', 'MPC-S − F', 'MPC-S − MPC', 'MPC-S better'], tab)}

{table(['ID', 'Prediction', 'p', 'Result'], pr)}

{expl}

**Not shown:** K = 4 futures (sample noise; a lower bound on anticipation's value); one seed per condition; per shift,
not per event; one opening state."""


def sec_step0f() -> str:
    """The agent environment (gates E1-E9) and agent Step 0f: release vs dispatch (plan §3.5.13)."""
    g = metrics(ENV_GATE_RUN) if ENV_GATE_RUN else {}
    rows_g = g.get("gates", [])
    gl = [[x["gate"].split(" ", 1)[0], x["gate"].split(" ", 1)[1], "pass" if x["pass"] else "**FAIL**", x["detail"]]
          for x in rows_g]
    head = f"""### 5.23 The agent environment, and Step 0f: which half of the decision matters, release or dispatch?

**Built (2026-12-09, code, before any result):** `choices.py` (a choice space: each of a rule's six settings either
chosen, with its options and its scope — whole fab, per tool group, per machine — or fixed at a base rule; presets A0,
A1, A2, B, release_only, dispatch_only), `flexrule.py` (one rule that reads its settings per row and per machine, with
a separately written reference twin), `agent_env.py` (decisions every n-th shift and/or after events, thinking time
charged as fab time, exact profit as reward, enumeration scoring for any choice space, reference replay). Plan
[[publication_plan]] §3.5.13.

**Gates** (run {r_(ENV_GATE_RUN) if ENV_GATE_RUN else 'pending'}): {g.get('passed', '?')}/{g.get('total', '?')} passed.

{table(['Gate', 'Check', 'Verdict', 'Detail'], gl) if gl else ''}

**Step 0f question:** of what rolling re-selection gains over the best fixed rule F, how much comes from switching
only the release gate (R: 64 settings, dispatch fixed at F's) and how much from switching only dispatch (D: 12 rules,
gate fixed at F's), against both (RD: 768, Step 0c's method)? Pre-registered in [[publication_plan]] §3.5.13
(2026-12-09, 23:55 MST) before the run. **Fixed:** Step 0b's 66 scenarios, no foresight, decisions every shift start,
threshold $0.01, one opening state, PM off."""
    m = metrics(STEP0F_RUN) if STEP0F_RUN else None
    if not m:
        return head + "\n\n**Result:** running."
    if "rows" not in m:
        return head + f"\n\n**Result:** {m.get('status', 'incomplete')}."
    by, pred, c = m["gain_by_group"], m["predictions"], m["controls"]
    pc = lambda x: "n/a" if x is None else f"{100 * x:.2f}%"
    tab = [[grp, str(by[f"{grp}_RD"]["n"])] + [f"{pc(by[f'{grp}_{a}']['mean'])} ({pc(by[f'{grp}_{a}']['median'])})"
                                              for a in ("R", "D", "RD")] for grp in ("machine", "demand")]

    def val(k):
        v = pred[k]["value"]
        if isinstance(v, dict):
            return ", ".join(f"{a} {'n/a' if x is None else f'{x:.2f}'}" for a, x in v.items())
        return "n/a" if v is None else (pc(v) if k == "SF4" else f"{v:.2f}")
    pr = [[k, pred[k]["text"], f"{pred[k]['p']:.2f}", f"{verdict(pred[k]['held'])}: {val(k)}"] for k in pred]
    res = m["results"]
    dec = {a: np.mean([r[a]["decision_s"] for r in res.values()]) for a in ("R", "D", "RD")}
    from tensorfab.minifab.step0f import overlap
    ov = overlap(m)
    sf = m["SF-R1"]
    return head + f"""

**Run** {r_(STEP0F_RUN)} ({m['status']}). Controls: RD equals Step 0c's MPC on {c['SF-C1_n']} machine scenarios to
{c['SF-C1_worst']:.0e} $; every arm's schedule and F replay in the reference to {c['SF-C2_worst']:.0e} $; F equals
Step 0b's on {c['SF-C3_n']} to {c['SF-C3_worst']:.0e} $.

Gain over F, % of LP, mean (median):

{table(['Disruptions', 'Scenarios', 'R: release only', 'D: dispatch only', 'RD: both'], tab)}

{table(['ID', 'Prediction', 'p', 'Result'], pr)}

**Decision rule SF-R1:** median share of RD's gain captured by R over the {m['n_eligible']} scenarios where RD − F ≥
0.1% of LP = {'n/a' if sf['overall_median_share_R'] is None else f"{sf['overall_median_share_R']:.2f}"} → {sf['outcome']}.

**Exploratory** (computed after the run by `step0f.overlap`, not pre-registered):

{table(['Disruptions', 'Scenarios', 'D beats RD', 'R beats RD', 'A half beats RD', 'RD loses to F',
        'Median share R + share D'],
       [[g, str(ov[g]['n']), str(ov[g]['D_beats_RD']), str(ov[g]['R_beats_RD']), str(ov[g]['half_beats_RD']),
         str(ov[g]['RD_loses_to_F']), 'n/a' if ov[g]['share_sum_median'] is None else f"{ov[g]['share_sum_median']:.2f}"]
        for g in ('machine', 'demand')])}

The halves overlap rather than partition RD's gain (shares sum above 1), and on machine disruptions the larger space
does not dominate: greedy no-foresight re-selection over 768 rules is beaten by its own 12-rule dispatch half in
{ov['machine']['D_beats_RD']} of {ov['machine']['n']} scenarios. SF3 failed because D alone reaches a median share
above 0.8. Mean seconds per decision R {dec['R']:.2f}, D {dec['D']:.2f}, RD {dec['RD']:.2f} (Mac CPU, other work
running: not a timing claim).

**Not shown:** decisions at shift starts only (not at events); one seed per demand change; one opening state; the
halves' gains are not additive (each arm re-selects on its own)."""


def sec_rowdemand() -> str:
    """Demand per fab: one batch, many demand scenarios (code, no result)."""
    head = """### 5.24 Demand per fab (built 2026-12-19, code, no result)

**Changed:** every fab (row) in a batch can run its own demand scenario: its own orders (`tensor_sim.RowDemand`, in
the fab state), its own order book and announcement tick (`flexrule.RowBook`, in the rule state), its own disruption
script (as before) and its own warm-up (batched, one release rate per row). `AgentEnv.scenario(pattern, cond, seed)`
makes a scenario from a named pattern or any list of weekly orders (Steps 0b-0f's draws);
`reset(..., scenarios=[...])` gives one per row. Without per-row data the code takes the old path unchanged. Needed
before training: one batch can hold many demand months instead of one.

**Fixed:** the simulator's dynamics, prices, timeline (14-shift warm-up, 4 weeks), the choice spaces."""
    if not (ROWDEM_ENV_GATE_RUN and ROWDEM_GATES_RUN):
        return head + "\n\n**Gates:** pending."
    g, f = metrics(ROWDEM_ENV_GATE_RUN), metrics(ROWDEM_GATES_RUN)
    new = [x for x in g.get("gates", []) if x["gate"].split(" ", 1)[0] in ("E10", "E11", "E12", "E13", "E14")]
    esc = lambda s: s.replace("|", "\\|")                       # a pipe inside a cell would split the table
    gl = [[x["gate"].split(" ", 1)[0], esc(x["gate"].split(" ", 1)[1]), "pass" if x["pass"] else "**FAIL**",
           esc(x["detail"])] for x in new]
    su = f.get("suites", {})
    tot = sum(v["passed"] for v in su.values()), sum(v["total"] for v in su.values())
    suites = "; ".join(f"{k} {v['passed']}/{v['total']}" for k, v in su.items())
    return head + f"""

**Gates** (run {r_(ROWDEM_ENV_GATE_RUN)}): {g.get('passed', '?')}/{g.get('total', '?')} environment checks passed, of
which the new ones:

{table(['Gate', 'Check', 'Verdict', 'Detail'], gl)}

**Every suite re-run** (run {r_(ROWDEM_GATES_RUN)}, Mac CPU): {tot[0]}/{tot[1]} checks ({suites}).

**Not shown:** speed at training batch sizes (the GPU machine's first run measures the simulator; per-row data adds a
few numbers per fab); random training patterns (the generator is the next step)."""


def sec_pc_first() -> str:
    """The GPU machine's first run: gates and timings on the RTX 4080 and the same box's CPU (exploratory)."""
    R = PC1_RUNS
    head = """### 5.25 The GPU machine's first run (2026-12-19, exploratory)

**What:** the RTX 4080 PC (WSL2 Ubuntu, JAX 0.11.0, commit `4da3e9b`, before demand per fab) ran every verification
suite on the GPU, then three timings on the GPU and again on the same box's CPU (`JAX_PLATFORMS=cpu`), one job at a
time. Not a result run: no hypotheses; the Mac session's expectations were sent to the PC before it ran (the PC's
HANDOFF message of 2026-12-19 records them and the verdicts)."""
    try:
        g = metrics(R["gates"])
        bg, bc = metrics(R["bench_gpu"]), metrics(R["bench_cpu"])
        tg, tc = metrics(R["rules_gpu"]), metrics(R["rules_cpu"])
        eg, ec = metrics(R["env_gpu"]), metrics(R["env_cpu"])
    except Exception:
        return head + "\n\n**Runs:** not yet pulled."
    su = g.get("suites", {})
    tot = sum(v["passed"] for v in su.values()), sum(v["total"] for v in su.values())
    cpu = {x["B"]: x["ticks_per_s"] for x in bc["rows"]}
    mb = metrics(MAC_CMP_RUNS["bench"]) if MAC_CMP_RUNS.get("bench") else None
    mac = {x["B"]: x["ticks_per_s"] for x in mb["rows"]} if mb else {}
    gpu = {x["B"]: x["ticks_per_s"] for x in bg["rows"]}
    sw = metrics(PC2_RUNS["sweep"]) if PC2_RUNS.get("sweep") else None
    if sw:
        gpu.update({x["B"]: x["ticks_per_s"] for x in sw["rows"] if x["B"] not in gpu})
    f = lambda d, B: f"{d[B]:,}" if B in d else "not run"
    ratio = lambda x: f"{x:.1f}×" if x >= 1 else f"{x:.2f}×"
    rows = [[f"{B:,}", f(gpu, B), f(cpu, B), f(mac, B), ratio(gpu[B] / mac[B]) if B in mac else ""]
            for B in sorted(gpu)]
    warm = lambda m: (min(v["grid_warm_s"] for v in m["cases"].values()), max(v["grid_warm_s"] for v in m["cases"].values()))
    dec = lambda m, a: float(np.median([r[a]["decision_s"] for r in m["results"].values()]))
    (g0, g1), (c0, c1) = warm(tg), warm(tc)
    em = metrics(MAC_CMP_RUNS["env"]) if MAC_CMP_RUNS.get("env") else None
    env = [[a, n, f"{dec(eg, a):.2f} s", f"{dec(ec, a):.2f} s", f"{dec(em, a):.2f} s" if em else "not run"]
           for a, n in (("RD", "768"), ("R", "64"), ("D", "12"))]
    eg2 = metrics(PC2_RUNS["env_gate"]) if PC2_RUNS.get("env_gate") else {}
    return head + f"""

**Gates on the GPU** (run {r_(R['gates'])}): {tot[0]}/{tot[1]} checks; agent environment run {r_(R['env_gate'])}.

**Simulator throughput**, ticks per second, release mode (runs {r_(R['bench_gpu'])}, {r_(R['bench_cpu'])}; GPU
20k–50k from the sweep {r_(PC2_RUNS['sweep'])}; Mac: the same command on the Mac's M5 Pro CPU,
{r_(MAC_CMP_RUNS['bench'])}, run alone):

{table(['Fabs in the batch', 'GPU', 'PC CPU', 'Mac CPU', 'GPU / Mac'], rows)}

**The 768-rule search** (12 compiled rules one after another, 64 gates each; runs {r_(R['rules_gpu'])},
{r_(R['rules_cpu'])}): warm {g0:.1f}–{g1:.1f} s on the GPU, {c0:.1f}–{c1:.1f} s on the same box's CPU,
{warm(metrics(TIMING_RUN))[0]:.1f}–{warm(metrics(TIMING_RUN))[1]:.1f} s on the Mac (run {r_(TIMING_RUN)}). Batches of 64
are where the GPU gains nothing.

**One agent decision**, scoring every choice from the window start in the agent environment, one batch (Step 0f's
smoke scenario; runs {r_(R['env_gpu'])}, {r_(R['env_cpu'])}; Mac {r_(MAC_CMP_RUNS['env'])}):

{table(['Arm', 'Choices', 'GPU', 'PC CPU', 'Mac CPU'], env)}

**Follow-up on the PC.** JAX's default memory preallocation fails under WSL2 (it retries down to about 4 GiB). With
`XLA_PYTHON_CLIENT_PREALLOCATE=false` the start-up errors are gone, but large batches are no faster (run
{r_(PC2_RUNS['bench_noprealloc'])}; `MEM_FRACTION=0.6`, run {r_(PC2_RUNS['bench_frac06'])}, still fails at start-up).
The plain simulator peaks at 10,000 fabs per call and halves by 20,000 (sweep above); a cache limit is a hypothesis,
not tested. Environment gates on the GPU after demand per fab: {eg2.get('passed', '?')}/{eg2.get('total', '?')} (run
{r_(PC2_RUNS['env_gate'])})."""


def sec_months() -> str:
    """The training and test months: load x shape (plan §3.5.14; code, no result)."""
    from tensorfab.minifab import months as MO
    d = MO.describe()
    fam = [[f, d["family_names"][f], ", ".join("/".join(f"{x:g}" for x in v) for v in s.values()) if f != "F10"
            else "40, 55 or 70% in one week, the rest equal (12 shapes)"] for f, s in MO.FAMILIES.items()]
    fam.append(["F11", d["family_names"]["F11"], "Dirichlet, alpha " + ", ".join(f"{a:g}" for a in d["alphas"])])
    sets = [[k, str(v)] for k, v in d["sizes"].items()]
    head = f"""### 5.26 Training and test months: load x shape (built 2026-12-19, code, no result)

**Changed:** `months.py` makes every month the agent trains, is validated and is tested on (plan [[publication_plan]]
§3.5.14, approved by the user 2026-12-19). Load: the month's orders as a share of capacity, {d['cap_week']} lots a week
= {d['cap_month']} a month; training loads {d['loads_train'][0]}–{d['loads_train'][-1]}% in steps of 2 ({len(d['loads_train'])} levels).
Shape: the weekly split, from {len(MO.FAMILIES) + 1} families; {d['held_out']} (single spike) is held out of training
and validation, random shapes within L1 {d['radius']:g} of it are redrawn, and no training month equals a test pattern
exactly. Warm-up capped at capacity above 100% (`agent_env._base_rate`). Seeds: test {d['seeds']['test']}, validation
{d['seeds']['val']}, training {d['seeds']['train']}.

{table(['Family', 'Shape', 'Weekly shares, %'], fam)}

{table(['Set', 'Months'], sets)}"""
    if not MONTHS_GATE_RUN:
        return head + "\n\n**Gates:** pending."
    g = metrics(MONTHS_GATE_RUN)
    esc = lambda s: s.replace("|", "\\|")
    gl = [[x["gate"].split(" ", 1)[0], esc(x["gate"].split(" ", 1)[1]), "pass" if x["pass"] else "**FAIL**",
           esc(x["detail"])] for x in g.get("gates", [])]
    full = ""
    if MONTHS_FULL_RUNS.get("gates") and metrics(MONTHS_FULL_RUNS["gates"]):
        su = metrics(MONTHS_FULL_RUNS["gates"]).get("suites", {})
        tot = sum(v["passed"] for v in su.values()), sum(v["total"] for v in su.values())
        suites = "; ".join(f"{k} {v['passed']}/{v['total']}" for k, v in su.items())
        full = (f"\n\n**Every suite re-run** after the months and the warm-up cap (run {r_(MONTHS_FULL_RUNS['gates'])}, "
                f"Mac CPU): {tot[0]}/{tot[1]} checks ({suites}); its sub-runs {r_(MONTHS_FULL_RUNS['env_gate'])} and "
                f"{r_(MONTHS_FULL_RUNS['months_gate'])}.")
    return head + f"""

**Gates** (run {r_(MONTHS_GATE_RUN)}): {g.get('passed', '?')}/{g.get('total', '?')} passed.

{table(['Gate', 'Check', 'Verdict', 'Detail'], gl)}{full}"""


def _env_speed_rows() -> List[List[str]]:
    """Both env_speed runs on the PC: run 1 was stopped on request (its rows are only in log.txt), run 2 complete."""
    import re
    out = []
    pat = re.compile(r"B=\s*([\d,]+)\s+(\S+)\s+warm\s+([\d.]+) s.*steps\s+([\d,]+)\s+([\d,]+) fab-ticks/s\s+observe (\d+)%")
    for k in ("env_speed_1", "env_speed_2"):
        run = PC3_RUNS[k]
        for ln in (RUNS_DIR / run / "log.txt").read_text().splitlines():
            m = pat.search(ln)
            if m:
                out.append([r_(run), m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6) + "%"])
    return out


def sec_baselines() -> str:
    """Stage 1: F, the hindsight rule and the rolling teacher on the 855 test months (plan §3.5.15)."""
    head = """### 5.27 Stage 1: baselines on the test months (pre-registered, plan §3.5.15)

**Pre-registered** 2026-12-19 17:15 MST and approved by the user 17:42 (BL2 kept after a smoke run was seen; the plan
records the disclosure). **Run** on the PC's GPU, alone, after `verify_baselines` passed there (run
{g}). **Changed:** nothing in the simulator; `baselines.py` (F, hindsight rule, rolling teacher at shifts and events,
13 months per batch). **Fixed:** level A0, threshold $0.01, no thinking time, PM off.""".format(
        g=r_(PC3_RUNS["baselines_gate_gpu"]))
    if not BASELINES_RUN or not metrics(BASELINES_RUN):
        return head + "\n\n**Result:** running."
    from tensorfab.minifab.baselines_report import analyze, markdown as bl_md
    a = analyze(BASELINES_RUN, LP_BOUNDS_RUN)
    cond = [[c, str(v["n"]), f"{v['gain_T_pct']:.2f}", f"{v['gain_HF_pct']:.2f}"] for c, v in a["by_cond"].items()]
    load = [[k.split("@")[0], k.split("@")[1] + "%", str(v["n"]), f"{v['gain_T_pct']:.2f}", f"{v['gain_HF_pct']:.2f}"]
            for k, v in a["by_load"].items()]
    sp = _env_speed_rows()
    so_far = " (months with an LP bound so far)" if a["missing_lp"] else ""
    lm = metrics(LP_BOUNDS_RUN) if LP_BOUNDS_RUN else {}
    if lm.get("rows"):
        ctl = "; ".join(f"{c['pattern']} difference ${c['diff']:.1e}" for c in lm["control"])
        lp_line = (f"**LP bounds** (run {r_(LP_BOUNDS_RUN)}, Mac, alone; HiGHS interior point without crossover, as "
                   f"phase RO): control against phase RO {'pass' if lm['control_ok'] else 'FAIL'} ({ctl}); "
                   f"{len(lm['rows'])} order profiles, {len(lm['rows']) - lm['not_optimal']} optimal.\n\n")
    else:
        lp_line = f"**LP bounds** (run {r_(LP_BOUNDS_RUN)}): running.\n\n" if LP_BOUNDS_RUN else ""
    return head + f"""

{lp_line}**Result** (generated by `baselines_report.py`; gains as % of each month's LP bound where it exists):

{bl_md(a)}

By disruption type{so_far}:

{table(['Condition', 'Months', 'Teacher − F, % of LP', 'Hindsight − F, % of LP'], cond)}

By load, T2 and T3{so_far}:

{table(['Set', 'Load', 'Months', 'Teacher − F, % of LP', 'Hindsight − F, % of LP'], load)}

**Also pulled with it** (PC, exploratory): month gates on the GPU {r_(PC3_RUNS['months_gate_gpu'])}
({metrics(PC3_RUNS['months_gate_gpu']).get('passed', '?')}/{metrics(PC3_RUNS['months_gate_gpu']).get('total', '?')});
baseline gates on the GPU {r_(PC3_RUNS['baselines_gate_gpu'])}
({metrics(PC3_RUNS['baselines_gate_gpu']).get('passed', '?')}/{metrics(PC3_RUNS['baselines_gate_gpu']).get('total', '?')});
the agent-environment speed test (run 1 stopped on request during the large event batches):

{table(['Run', 'Fabs', 'Decisions', 'Warm month, s', 'Python stops', 'Fab-ticks/s', 'Observe share'], sp)}"""


def sec_a2_grid() -> str:
    """A2's release settings: which look-ahead and WIP-cap values A2 adds, and release quotas (plan §3.5.17)."""
    head = """### 5.28 A2's release settings: a design probe on training months (rule written first, plan §3.5.17)

**Question:** the agent is built with A2's heads from the start (plan §3.5.16, revised with the user 2026-12-20), so
A2's release settings must be fixed first. Which look-ahead and WIP-cap values beyond A0's pay at the training loads
(30–120%), and how do release quotas do? **Rule**, written before the run: greedy forward selection from A0's grids
over the candidates (look-ahead 1, 2, 4, 5, 10, 35, 49 shifts; WIP cap 3, 4, 5, 8, 10, 21, 30, 48 lots), stopping when
the best addition raises the mean best profit by less than $5 a month and by less than $20 in every load band; release
quantity off + 0–10, extended to 12 if the best quota sits at 10 in more than 5% of months. A 2-month smoke run was
seen first (disclosed in the plan). **Changed:** nothing in the simulator; `a2_grid_probe.py`. **Fixed:** 200 training
months (seed 20261221; no validation or test month), known orders, no disruptions, whole-month fixed rules, the
month's best A0 dispatch held fixed in the gate and quota tables; Mac."""
    m = (metrics(A2_PROBE_RUN) if A2_PROBE_RUN else None) or {}
    if not m.get("selection"):
        return head + "\n\n**Result:** running."
    c, s, q, e = m["controls"], m["selection"], m["quota"], m["edges"]
    bands = [b["band"] for b in q["by_band"]]
    steps = [[f"{st['candidates'][0]['setting']} = {st['candidates'][0]['value']}",
              money(st["candidates"][0]["mean_gain"], 2),
              " / ".join(money(x, 1) for x in st["candidates"][0]["band_gain"]),
              "added" if st["added"] else "stop"] for st in s["steps"]]
    qrows = [[b["band"], b["n"], money(b["mean_gain"], 1), pct(b["share_gain_over_1"])] for b in q["by_band"]]
    counts = ", ".join(f"{'off' if k == 'None' else k}: {v}" for k, v in q["best_q_counts"].items() if v)
    fmt = lambda xs: ", ".join("off" if x is None else str(x) for x in xs)
    return head + f"""

**Controls:** the fine gate table on A0's grids equals the A0 table (largest difference
${c['P1_gate_grid_vs_A0']:.1e}); the quota table with the quota off equals the A0 table (${c['P2_quota_off_vs_A0']:.1e})
— {'pass' if c['pass'] else '**FAIL**'}.

**Selection** (each step's best addition; band gains in the order {', '.join(bands)}):

{table(['Best addition', 'Mean gain a month', 'Gain by load band', 'Rule'], steps)}

**Result:** look-ahead {fmt(s['lookahead'])} shifts; WIP cap {fmt(s['wip_cap'])} lots; what the unselected candidates
would still add: {money(s['gap_to_full_mean'], 2)} a month on average. Release quantity: the best quota is 10 in
{pct(q['share_best_q_10'])} of months, so the grid {'extends to 12' if q['extend_to_12'] else 'stays off + 0–10'}.

**Quotas (reported, not part of the rule):** the best rule with a quota against the best gate alone, same dispatch:

{table(['Load band', 'Months', 'Mean gain', 'Months gaining > $1'], qrows)}

Best quota per month: {counts}. Edges of the fine grid: best look-ahead 49 in {pct(e['lookahead_at_49'])} of months,
WIP cap 48 in {pct(e['wip_cap_at_48'])}, WIP cap 3 in {pct(e['wip_cap_at_3'])}."""


def sec_teacher_log() -> str:
    """Stage 4: the teacher's scores at every decision of training months (plan §3.5.16)."""
    head = """### 5.29 Stage 4: teacher logging (design approved by the user 2026-12-20, plan §3.5.16)

**What it records:** at every decision of the 120 validation months and 3,000 training months (seed 20261220; every
third training month follows a perturbed teacher, one A0 head changed with probability 0.25 per decision), the 42
observations, the teacher's score for all 768 A0 rules and for the 25 single-setting A2 changes of the rule in force,
the rule in force, the teacher's and the applied choice, and the profit so far. No predictions (the run tests no
claim); its descriptive spread summary is the evidence for G1's bar (c). **Changed:** `teacher_log.py`,
`verify_teacher_log.py`; `agent_env.score_rows` takes per-row choices; levels A1 and A2 carry the release settings of
§3.5.17 (`choices.py`)."""
    ge = (metrics(A2_ENV_GATE_RUN) if A2_ENV_GATE_RUN else None) or {}
    if ge:
        head += (f" The environment's checks re-run with the new levels: {ge['passed']} of {ge['total']} pass (run "
                 f"{r_(A2_ENV_GATE_RUN)}, Mac).")
    g = (metrics(TEACHER_LOG_GATE_RUN) if TEACHER_LOG_GATE_RUN else None) or {}
    gate = ""
    if g.get("gates"):
        rows = [[x["gate"].split(" ")[0], " ".join(x["gate"].split(" ")[1:]), "pass" if x["pass"] else "**FAIL**",
                 x["detail"]] for x in g["gates"]]
        gate = (f"\n\n**Checks** (run {r_(TEACHER_LOG_GATE_RUN)}, Mac, `--quick`, 3 months): "
                f"{g['passed']} of {g['total']} pass.\n\n" + table(["Check", "What", "Result", "Evidence"], rows))
    m = (metrics(TEACHER_LOG_RUN) if TEACHER_LOG_RUN else None) or {}
    if not m.get("shards"):
        tail = ("\n\n**The logging run:** " + (f"running ({r_(TEACHER_LOG_RUN)})." if TEACHER_LOG_RUN else
                "not started; the PC runs it after its own checks pass (HANDOFF.md)."))
    else:
        tail = _teacher_log_result(m)
    return head + gate + tail


def _teacher_log_result(m: Dict[str, Any]) -> str:
    """The logging run's result: the PC's checks before it, validation months, the spread of the scores."""
    wall = json.loads((RUNS_DIR / TEACHER_LOG_RUN / "meta.json").read_text()).get("wall_seconds")
    g_env, g_tl = metrics(PC4_RUNS["env_gate_gpu"]) or {}, metrics(PC4_RUNS["teacher_log_gate_gpu"]) or {}
    v, s = m.get("validation", {}), m["summary"]
    a = s["all"]
    sh = m["shards"]
    disk = sum(x.get("bytes", 0) for x in sh)
    out = (f"\n\n**The logging run** ({r_(TEACHER_LOG_RUN)}, PC GPU, alone, {m['status']}): {len(m['months']):,} "
           f"months, {m['decisions']:,} decisions in {len(sh)} shards, {wall / 3600:.1f} h. Before it, on the PC: the "
           f"environment's checks {g_env.get('passed', '?')}/{g_env.get('total', '?')} ({r_(PC4_RUNS['env_gate_gpu'])}) "
           f"and the logger's checks on 13 months {g_tl.get('passed', '?')}/{g_tl.get('total', '?')} "
           f"({r_(PC4_RUNS['teacher_log_gate_gpu'])}).")
    if disk:
        out += f" The shards (`*.npz`, kept on the PC, SHA-256 in `metrics.json`) total {disk / 1e6:,.0f} MB."
    if v:
        out += (f"\n\n**Validation months** ({v['n']}): F {money(v['F'])}, hindsight rule {money(v['HF'])}, teacher "
                f"{money(v['teacher'])} a month on average; the teacher beats F in {v['teacher_beats_F']} of {v['n']}.")
    lab = {"regret_keep": "keep the rule in force", "regret_F": "F (the month's best fixed rule)",
           "regret_random": "a random rule (mean of the 768)", "gap_second": "best − second best",
           "regret_factored_10": "factored pick, temperature $10", "regret_factored_100": "factored pick, temperature $100",
           "a2_room": "best single A2 change − best A0 rule"}
    rows = [[lab[k], money(a[k]["mean"], 2), money(a[k]["median"], 2), money(a[k]["p90"], 2)] for k in lab]
    rows += [[f"rules within ${w} of the best", f"{a[f'within_{w}']['mean']:.1f}", f"{a[f'within_{w}']['median']:.0f}",
              f"{a[f'within_{w}']['p90']:.0f}"] for w in (1, 10, 100)]
    out += (f"\n\n**Spread of the teacher's scores** over the {a['n']:,} decisions of unperturbed training months "
            f"(regret = the best of the 768 rules' score minus the choice's score, in dollars of the rest of the month; "
            f"a factored pick takes each head's most likely option under a softmax of the scores at that temperature):"
            f"\n\n" + table(["Per decision", "Mean", "Median", "90th percentile"], rows))
    grp = []
    for gname, gk in (("Condition", "by_cond"), ("Decision", "by_kind"), ("Load", "by_band"), ("Week", "by_week")):
        for k, x in s[gk].items():
            if x.get("n"):
                grp.append([gname, k, f"{x['n']:,}", money(x["regret_keep"]["mean"], 2), money(x["regret_F"]["mean"], 2),
                            money(x["regret_factored_10"]["mean"], 2), money(x["a2_room"]["mean"], 2),
                            pct(x["a2_share_gain_over_1"])])
    out += ("\n\nBy group (means):\n\n" + table(["Group", "", "Decisions", "Keep", "F", "Factored, $10",
                                                   "A2 change − best A0", "A2 change wins by > $1"], grp))
    hd = s.get("a2_best_change_heads") or {}
    if hd:
        tot = sum(hd.values())
        out += ("\n\nWhere a single A2 change beats every A0 rule by more than $1 "
                f"({tot:,} decisions), the setting it changes: "
                + ", ".join(f"{k} {pct(n / tot)}" for k, n in sorted(hd.items(), key=lambda kv: -kv[1])) + ".")
    sp = []
    for k in ("env_speed_3", "env_speed_4", "env_speed_5"):
        r = PC4_RUNS[k]
        sp.append(f"{r_(r)} ({json.loads((RUNS_DIR / r / 'meta.json').read_text())['headline']})")
    out += ("\n\n**Also pulled with it** (PC, exploratory, from 2026-12-19 night): agent-environment speed re-timings "
            "in fresh processes and in a different batch order: " + "; ".join(sp) + ". The PC reports a warm month "
            "at 1,000–4,000 fabs of about 9–11 s either way, and GPU clock readings that look unreliable under WSL2; "
            "treated as noisy, cause untested.")
    return out



CPSAT_PRED = [("C0", "every F replay matches and every CP-SAT incumbent agrees in all three scorers, no refused action, "
                     "all 22 solves", "0.95"),
              ("C1", "both control re-solves within $50 of phase RO's draws", "0.8"),
              ("S1", "CP-SAT ≥ F in all 20 months", "0.9"),
              ("S2", "median share of F's gap to the LP bound closed by CP-SAT in 0.05–0.25", "0.6"),
              ("S3", "the teacher earns more than CP-SAT in at least 10 of the 20 months", "0.5"),
              ("S4", "CP-SAT's own bound looser than the LP bound in all 20 months", "0.9"),
              ("S5", "no solve stops short of its budget; no solve's mean machine load above 10.5", "0.85")]


def sec_learner_code() -> str:
    """Stage 2's planner and the learner: code and checks, before any result run (plan §3.5.19-3.5.20)."""
    head = """### 5.31 Stage 2's planner and the learner: code and checks (designs drafted and approved 2026-12-21)

**Drafted** 2026-12-21: the stage 2 design and pre-registration (plan §3.5.19) and the learner's design (§3.5.20), both
before any of their code; **approved by the user 2026-12-21 12:13 MST** (with the value-scale fix below already in). **Built the same day, before any result run:** `sampled_planner.py` (Step 0e's sampler on
the agent environment, the planner at shift starts and events), `verify_planner.py` (P1-P7); `agent_net.py` (the
network with A2's heads picked one after another, A0's masks, Adam by hand, the imitation loss), `loop_env.py` (the
policy inside the compiled tick loop; exact rewards from the integer accumulators), `imitation.py`, `ppo.py`,
`verify_learner.py` (L1-L8). Found while building: XLA's float32 division by a constant is not always correctly
rounded, so the in-loop observation divides by exact lookup tables made with numpy (otherwise it differed from
`env.observe` in the last bit). **Check L7 failed once** (run 20261221-115214, the first run whose months include both
breakdown kinds; the first run's months had no D1 and passed): the imitated agent's training regret stayed above keeping
the rule. Cause, found by re-running only L7 on the same months: the value output was in $1,000, so its squared error
(about 100) swamped the policy's loss in the shared body, and 120 optimiser steps were too few. Fixed in the code and in
the design: value and rewards in $10,000; L7 trains 100 epochs. All three runs are listed below.
**Added 2026-12-26, after two machine faults on the PC:** `ppo.py` saves its whole state after every round and `--resume`
continues a cut-off run in a new folder (`verify_resume.py`, R1-R6). The training itself is unchanged. **Not results:** these
runs check code; nothing here is a prediction."""
    rows = []
    for label, runs in (("planner", PLANNER_GATE_RUNS), ("learner", LEARNER_GATE_RUNS), ("evaluation", EVAL_GATE_RUNS),
                        ("save and resume", RESUME_GATE_RUNS)):
        for where, run in runs.items():
            m = metrics(run) or {}
            for gt in m.get("gates", []):
                rows.append([r_(run), where, gt["gate"], "pass" if gt["pass"] else "**FAIL**", gt.get("detail", "")])
    if not rows:
        return head + "\n\n**Checks:** running."
    out = head + "\n\n" + table(["Run", "Where", "Check", "Outcome", "Detail"], rows)
    for where, run in LEARNER_GATE_RUNS.items():
        tm = (metrics(run) or {}).get("timing")
        if tm:
            out += (f"\n\nIn-loop rollout timing ({where}, exploratory): {tm['B']:,} fabs, "
                    f"{tm['fab_ticks_per_s'] / 1e6:.2f} million fab-ticks a second warm ({tm['warm_s']} s a month).")
    return out


def sec_stage2() -> str:
    """Stage 2: the sampled-futures planner on T1's 44 breakdown months, G1 (b)'s comparator (plan §3.5.19)."""
    head = """### 5.32 Stage 2: the sampled-futures planner (pre-registered, plan §3.5.19)

**Pre-registered** 2026-12-21 and approved by the user 12:13 MST, before the run. **Run** on the PC's GPU, alone, after
`verify_planner` passed there; the first start crashed before any control ran (a harness bug, section 8). **Changed:**
nothing in the simulator; `sampled_planner.py`. **Fixed:** T1's 44 breakdown months; rolling re-selection over the 768
at shift starts and events, each rule scored by its mean over K sampled futures (Step 0e's sampler), switch above
$0.01, start from F, no thinking time. **Measured:** profit per month for K = 4 and K = 32, against stage 1's F and
teacher and the LP bound."""
    m = (metrics(STAGE2_RUN) if STAGE2_RUN else None) or {}
    if not m.get("rows"):
        return head + "\n\n**Result:** " + (f"running ({r_(STAGE2_RUN)})." if STAGE2_RUN else "not run.")
    mean, g, bt, c = m["mean"], m["gain_pct"], m["beats_teacher"], m["controls"]
    rows = [["F", money(mean["F"], 2), "–", "–"], ["Teacher (stage 1)", money(mean["teacher"], 2), f"{g['T']:.2f}", "–"],
            ["Planner, K = 4", money(mean["K4"], 2), f"{g['K4']:.2f}", f"{bt['K4']} of {m['n']}"],
            ["Planner, K = 32", money(mean["K32"], 2), f"{g['K32']:.2f}", f"{bt['K32']} of {m['n']}"]]
    ctl = (f"P-C1 (K = 1 without breakdowns == stage 1's teacher) {c['P-C1']['same_choices']} of {c['P-C1']['n']} months "
           f"identical, largest difference ${c['P-C1']['worst']:.1e}; P-C2 (== Step 0e) {c['P-C2']['n']} scenarios, "
           f"${c['P-C2']['worst']:.1e}; P-C3 sampler {'pass' if c['P-C3']['pass'] else 'FAIL'}; P-C4 reference replays "
           f"K = 4 ${c['P-C4 K4']['worst']:.1e}, K = 32 ${c['P-C4 K32']['worst']:.1e}")
    pr = "; ".join(f"**{k}** {'held' if v['held'] else 'WRONG'} ({v['text']}, p = {v['p']})" for k, v in m["predictions"].items())
    cb = m["g1b_comparator"]
    wall = json.loads((RUNS_DIR / STAGE2_RUN / "meta.json").read_text()).get("wall_seconds")
    return head + f"""

**Result** (run {r_(STAGE2_RUN)}, {m['status']}{f', {wall / 3600:.1f} h' if wall else ''}). Controls: {ctl}.

{table(['Over the 44 months', 'Mean profit', 'Gain over F, % of LP', 'Beats the teacher'], rows)}

Predictions: {pr}. **G1 (b)'s comparator** is K = {cb['K']}: mean gain over F {money(cb['mean_gain_over_F'], 2)}, so
the agent must gain at least {money(0.8 * cb['mean_gain_over_F'], 2)} over F on these months."""


def sec_imitation() -> str:
    """Stage 5: imitation of the teacher log (plan §3.5.21)."""
    head = """### 5.33 Stage 5: imitation (pre-registered, plan §3.5.21)

**Pre-registered** 2026-12-21 (training pre-registration, approved by the user 12:19 MST), after G1's bars were set.
**Run** on the PC's GPU, alone. **Fixed:** the teacher log's 3,000 training months train, its 120 validation months
choose; τ = $3, $10, $30, 20 epochs each, minibatches of 256, Adam 0.0003, seed 0; per τ the epoch with the lowest mean
validation regret is kept, and the τ with the lowest wins. **Measured:** the greedy rule's regret on the validation
decisions, beside keeping the rule in force on the same decisions."""
    m = (metrics(IMITATION_RUN) if IMITATION_RUN else None) or {}
    if not m.get("results"):
        return head + "\n\n**Result:** " + (f"running ({r_(IMITATION_RUN)})." if IMITATION_RUN else "not run.")
    rows = [[f"${r['tau']:g}", str(r["best"]["epoch"]), money(r["best"]["regret_mean"], 2),
             money(r["best"]["regret_median"], 2), money(r["best"]["regret_p90"], 2), f"{r['best']['value_mse']:.3f}"]
            for r in m["results"]]
    ch = m["chosen"]
    im1 = ch["regret_mean"] < ch["keep_mean"]
    return head + f"""

**Result** (run {r_(IMITATION_RUN)}; {m['n_train']:,} training and {m['n_val']:,} validation decisions). τ =
${m['chosen_tau']:g} chosen.

{table(['τ', 'Best epoch', 'Validation regret, mean', 'Median', '90th percentile', 'Value error'], rows)}

Keeping the rule in force on the same decisions: mean {money(ch['keep_mean'], 2)}, median {money(ch['keep_median'], 2)},
90th percentile {money(ch['keep_p90'], 2)}. **IM1 {'held' if im1 else 'WRONG'}** (the imitated agent's mean validation
regret below keeping's, p = 0.65): {money(ch['regret_mean'], 2)} against {money(ch['keep_mean'], 2)}. The imitated
agent's median regret is $0 like keeping's, but its 90th percentile is higher: it gives up small amounts at more
decisions than keeping the rule does. IM2 and IM3 are measured at PPO's round 0 (the same agent on the validation months, in
the loop). **PPO seed 0's first run was cut off** at round 811 by a kernel panic on the PC (section 8). It was restarted
from its start on 2026-12-26 (run 20261226-193903, its one allowed restart), after the machine passed the learner's checks
again (run 20261226-193512, 8 of 8). That attempt was cut off too, at round 32, by a second fatal machine check on the
PC (section 8). **Amendment 1** (plan §3.5.21, approved by the user 2026-12-26 20:54 MST, before any further run): a run cut
off by the machine resumes from its last saved state, each cut-off logged, and seed 0 starts once more from its start.
*Limitation found on the way:* PPO on the GPU is not
bit-reproducible between attempts (the first round's months and decisions are identical, the updates differ from the
eighth digit on: float32 rounding), so a re-run seed gives close but not identical numbers."""


def ppo_seeds() -> List[Dict[str, Any]]:
    """Each finished PPO seed on the 120 validation months, from its run files: start, best, end, and how often it was
    above its start; shares are of the teacher's gain over F on the same months (teacher log)."""
    val = (metrics(TEACHER_LOG_RUN) or {}).get("validation") or {}
    out = []
    for seed, run in PPO_RUNS.items():
        m = metrics(run) or {}
        v = [(h["round"], h["val_mean"]) for h in m.get("history", []) if h.get("val_mean") is not None and h["round"] > 0]
        if m.get("status") != "complete" or not v or not val:
            continue
        x = [q for _, q in v]
        r = {"seed": seed, "run": run, "rounds": m["history"][-1]["round"], "segments": m.get("segments"), "start": m["val_round0"],
             "best": m["best_val_mean"], "best_round": m["best_round"], "end": x[-1], "last20": sum(x[-20:]) / len(x[-20:]),
             "above": sum(q > m["val_round0"] for q in x), "n_val": len(x), "low": min(x)}
        r["share"] = {k: (r[k] - val["F"]) / (val["teacher"] - val["F"]) for k in ("start", "best", "end", "last20")}
        out.append(r)
    return out


def sec_ppo() -> str:
    """Stage 6: PPO from the imitated agent, three seeds (plan §3.5.21)."""
    head = """### 5.34 Stage 6: PPO from the imitated agent, three seeds (pre-registered, plan §3.5.21 and its amendment 1)

**Pre-registered** 2026-12-21; amendment 1 (a run cut off by the machine is resumed; seed 0 starts once more) 2026-12-26.
**Run** on the PC's GPU, one after another, alone. **Changed:** the training seed (months and sampling). **Fixed:** the starting
agent (§5.33), 4,096 fresh months a round, 1,000 rounds, all settings. **Measured:** the greedy agent's mean profit on
the 120 validation months, every 10 rounds; the best version is kept."""
    S = ppo_seeds()
    if len(S) < len(PPO_RUNS):
        return head + "\n\n**Result:** not all seeds are in."
    val = metrics(TEACHER_LOG_RUN)["validation"]
    pc = lambda x: f"{100 * x:.0f}%"
    rows = [[str(r["seed"]), r_(r["run"]), f"{money(r['best'], 2)} (round {r['best_round']})", pc(r["share"]["best"]), money(r["last20"], 2),
             pc(r["share"]["last20"]), f"{r['above']} of {r['n_val']}", money(r["low"], 2)] for r in S]
    w = lambda ok: "held" if ok else "WRONG"
    start = S[0]["start"]
    return head + f"""

**Result.** Every seed starts at {money(start, 2)}, which is {pc(S[0]['share']['start'])} of the teacher's gain over F on the same months (F {money(val['F'], 2)}, teacher
{money(val['teacher'], 2)}). All ran {S[0]['rounds']:,} rounds without a cut-off.

{table(['Seed', 'Run', 'Best validation mean', 'Share of the teacher gain', 'Last 20 validations, mean', 'Share', 'Above the start', 'Lowest'], rows)}

The best of {S[0]['n_val']} validations is picked on the same months, so it is optimistic. A seed that never beats its start keeps the imitated agent.

- **IM2 {w(start > val['F'])}** (the imitated agent's greedy validation mean above F's, p = 0.75).
- **IM3 {w(start >= val['teacher'])}** (at or above the teacher's, p = 0.25).
- **PP1 {w(all(r['best_round'] > 0 for r in S))}** (in every seed the kept version comes from a round after 0, p = 0.60).
- **PP2 {w(any(r['best'] > val['teacher'] for r in S))}** (at least one kept agent above the teacher on validation, p = 0.35).

**Found afterwards (2026-12-27): the agent is told when a repair really ends.** The protocol (plan §3.5.5) says it is told only how long a
machine has been down. Its inputs `X_down_left` are `down_until - t`, from the real repair length. This touches the teacher log's
observations, the imitated agent and all three seeds, not the methods they are compared with. **Amendment 2** (plan §3.5.21, approved by the user
2026-12-31, before any trained agent ran on a test month): stage 7 also runs each kept agent on T1 with the expected time left
(E-C3 in `evaluate.py`). A pass of G1 counts only if (a), (b) and (c) also hold that way; a fail stays a fail. Nothing is trained again."""


def g1_result() -> Optional[Dict[str, Any]]:
    """Stage 7 worked out again from the run's rows per month and the files of stages 1 and 2 (not from the script's own
    summary); raises if the two disagree. `seeds`: per seed the gains over F on T1, its 44 breakdown months and the
    other sets, as trained ("real") and with the expected repair end ("expected")."""
    m = (metrics(EVALUATION_RUN) if EVALUATION_RUN else None) or {}
    if not m.get("verdict"):
        return None
    base: Dict[str, List[Dict[str, Any]]] = {}
    for r in metrics(BASELINES_RUN)["rows"]:
        base.setdefault(r["set"], []).append(r)
    K = [r["K32"] - r["F"] for r in metrics(STAGE2_RUN)["rows"]]
    planner, t1 = float(np.mean(K)), base["T1"]
    brk = np.array([r["cond"] in ("D1", "D2") for r in t1])
    F = {k: np.array([r["F_actual"] for r in v]) for k, v in base.items()}
    out: Dict[str, Any] = {"run": EVALUATION_RUN, "planner": planner, "bar": 0.8 * planner, "n": len(t1), "n_brk": int(brk.sum()), "seeds": [],
                           "F": float(F["T1"].mean()), "teacher": float(np.mean([r["T_profit"] for r in t1]) - F["T1"].mean()),
                           "HF": float(np.mean([r["HF_profit"] for r in t1]) - F["T1"].mean()),
                           "teacher_sets": {k: [r["T_profit"] - r["F_actual"] for r in base[k]] for k in ("T2", "T3", "T4")}}
    split = lambda d: {"n": len(d), "gain": float(d.mean()), "median": float(np.median(d)), "above": int((d > 0.01).sum()), "below": int((d < -0.01).sum())}
    for i, s in enumerate(m["seeds"]):
        if [(r["pattern"], r["cond"], r["seed"]) for r in s["t1"]] != [(r["pattern"], r["cond"], r["seed"]) for r in t1]:
            raise RuntimeError("stage 7's months are not stage 1's")
        reg, keep = float(np.mean(s["decisions"]["regret"])), float(np.mean(s["decisions"]["keep"]))
        r = {"seed": i, "run": s["run"], "regret": reg, "keep": keep, "ms": s["g1"]["d"]["median_ms"], "controls": s["controls"],
             "expected_regret": s["expected_repair_end"]["g1"]["c"]["regret"]["mean"], "expected_keep": s["expected_repair_end"]["g1"]["c"]["keep"]["mean"]}
        for lab, p in (("real", [x["agent"] for x in s["t1"]]), ("expected", s["expected_repair_end"]["profit"])):
            d = np.asarray(p) - F["T1"]
            g = d[brk]
            r[lab] = {"all": split(d), "brk": {**split(g), "se": float(g.std(ddof=1) / np.sqrt(g.size)), "best": float(g.max())},
                      "a": bool(d.mean() > 0), "b": bool(g.mean() >= out["bar"])}
        r["real"]["c"], r["expected"]["c"], r["d"] = reg < keep, r["expected_regret"] < r["expected_keep"], r["ms"] < 50
        r["pass"] = all(r["real"][k] for k in "abc") and r["d"]
        r["sets"] = {k: split(np.asarray(s["other"][k]["profits"]) - F[k]) for k in ("T2", "T3", "T4")}
        out["seeds"].append(r)
    S = out["seeds"]
    out["verdict"] = {**{k: all(r["real"][k] for r in S) for k in "abc"}, "d": all(r["d"] for r in S), "e": len(S) >= 3 and all(r["pass"] for r in S)}
    out["expected_abc"] = all(r["expected"][k] for r in S for k in "abc")
    out["G1"] = out["verdict"]["e"] and out["expected_abc"]
    v = m["verdict"]
    if any(v[k] != out["verdict"][k] for k in "abcde") or v["G1"] != out["G1"] or v["expected_repair_end_abc"] != out["expected_abc"]:
        raise RuntimeError("stage 7's verdict does not follow from its rows")
    return out


def sec_evaluation() -> str:
    """Stage 7: gate G1 (plan §3.5.21 and amendment 2)."""
    head = """### 5.35 Stage 7: the trained agents on the test months, gate G1 (pre-registered, plan §3.5.21 and its amendment 2)

**Pre-registered** 2026-12-21 (the bars, before any training); amendment 2 on 2026-12-31, before any trained agent ran on a test
month. **Run once**, on the PC's GPU, alone, after the checks V1-V5 passed there. **Changed:** nothing. **Fixed:** each seed's kept agent,
its most probable rule at every decision, no thinking time. **Measured:** profit against F on T1 (66 months, the verdict) and T2-T4
(reported beside it), regret per decision from the agent's own state, decision time."""
    g = g1_result()
    if g is None:
        return head + "\n\n**Result:** not run."
    S, w = g["seeds"], lambda ok: "pass" if ok else "**FAIL**"
    sg = lambda x, d=0: f"{'-' if x < 0 else '+'}${abs(x):,.{d}f}"
    rows = [[str(r["seed"]), sg(r["real"]["all"]["gain"], 2), f"{sg(r['real']['brk']['gain'], 2)} (s.e. {r['real']['brk']['se']:.0f})",
             f"{100 * r['real']['brk']['gain'] / g['planner']:.0f}%", w(r["real"]["b"]), f"{money(r['regret'], 2)} / {money(r['keep'], 2)}", f"{r['ms']:.2f} ms",
             w(r["pass"]), f"{sg(r['expected']['brk']['gain'], 2)}, {w(all(r['expected'][k] for k in 'abc'))}"] for r in S]
    sets = [[f"{k} ({S[0]['sets'][k]['n'] if k != 'T1' else g['n']})"] + [f"{sg(x['gain'])}; {sg(x['median'], 1)}; {x['above']} / {x['below']}"
             for x in (r["real"]["all"] if k == "T1" else r["sets"][k] for r in S)]
            + [sg(g["teacher"] if k == "T1" else float(np.mean(g["teacher_sets"][k])))] for k in ("T1", "T2", "T3", "T4")]
    mean = float(np.mean([r["real"]["brk"]["gain"] for r in S]))
    e1, e2 = max(r["controls"]["E-C1"]["worst"] for r in S), [f"{r['controls']['E-C2']['same']} of {r['controls']['E-C2']['n']}" for r in S]
    parted = [(i, x) for i, s in enumerate(metrics(EVALUATION_RUN)["seeds"]) for x in s["t1"] if abs(x["agent"] - x["loop"]) > 0.01]
    if not all(r["sets"][k]["below"] > r["sets"][k]["n"] / 2 and r["sets"][k]["median"] < 0 for r in S for k in ("T2", "T3")):
        raise RuntimeError("the sentence on the typical month below is no longer true")
    v = g["verdict"]
    tm = metrics(TIE_RUNS[1])
    if not (tm["full_precision_agrees"] and [len(a["full"]["parted"]) for a in tm["agents"]] == [0, 0, 0]):
        raise RuntimeError("the sentence on the tie check below is no longer true")
    gains = [(a["default"]["breakdown_gain_over_F"], a["full"]["breakdown_gain_over_F"]) for a in tm["agents"]]
    if [x >= g["bar"] for x, _ in gains] != [x >= g["bar"] for _, x in gains]:
        raise RuntimeError("full precision would change a seed's bar (b)")
    tie = (f"**The cause is known since 2027-01-01** (runs {r_(TIE_RUNS[0])}, {r_(TIE_RUNS[1])}, `tie_check.py`): by default the graphics card multiplies the network's matrices at reduced precision, which tips "
           f"near-ties between two rules. In full precision no month parts for any seed, and bar (b) comes out the same for every seed: {', '.join(f'seed {i} {money(b, 2)} (default {money(a, 2)})' for i, (a, b) in enumerate(gains))}.")
    return head + f"""

**Result: G1 {'PASSED' if g['G1'] else 'FAILED'}** (run {r_(g['run'])}): {', '.join(f"({k}) {'pass' if v[k] else 'fail'}" for k in 'abcde')}. Bar (b) is a gain over F of at least
{money(g['bar'], 2)} a month on the {g['n_brk']} breakdown months, 80% of the 32-future planner's {money(g['planner'], 2)}; the three seeds average {money(mean, 2)}
({100 * mean / g['planner']:.0f}%). The verdict here is worked out again from the run's months and agrees with the script's.

{table(['Seed', 'Over F, all of T1', 'Over F, breakdown months', 'Share of the planner', '(b)', 'Regret / keeping, per decision', 'Decision', 'All bars', 'Expected repair end (E-C3)'], rows)}

On T1 the teacher is {sg(g['teacher'], 2)} over F and the hindsight rule {sg(g['HF'], 2)}. The registered guess was that G1 passes (p = 0.40): **WRONG**.

By test set: mean gain over F; median; months above / below F.

{table(['Set (months)', 'Seed 0', 'Seed 1', 'Seed 2', 'Teacher, mean'], sets)}

- **The averages hide the typical month.** On T2 and T3 every agent earns less than F in more than half the months (the median is below zero); a minority
  of big wins carries the mean. The teacher is above F in {sum(x > 0.01 for k in ('T2', 'T3') for x in g['teacher_sets'][k])} of those {sum(len(g['teacher_sets'][k]) for k in ('T2', 'T3'))} months. T4's loads (25% and 125%) lie outside the training range, and all three agents earn less than F there.
- **Seed 0 alone is not a result.** It clears (b) by {money(S[0]['real']['brk']['gain'] - g['bar'], 2)} with a standard error of ${S[0]['real']['brk']['se']:.0f}, and one month gives {money(S[0]['real']['brk']['best'])}. The rule that every seed
  must pass was set before training for this case.
- **Bar (c) passed narrowly:** regret is {min(100 * (1 - r['regret'] / r['keep']) for r in S):.0f}% to {max(100 * (1 - r['regret'] / r['keep']) for r in S):.0f}% below keeping's.
- **The repair-time input did not decide it:** with the expected time left, the same two seeds miss (b).

Controls: E-C1 (six months per agent in the reference simulator) largest difference ${e1:.1e}; E-C2 (stepped against the compiled loop) {', '.join(e2)} months
the same. {'; '.join(f"Seed {i}, {x['pattern']}, {x['cond']}, seed {x['seed']}: {money(x['agent'], 2)} stepped, {money(x['loop'], 2)} in the loop, {money(abs(x['agent'] - x['loop']) / g['n_brk'], 2)} a month over the {g['n_brk']}" for i, x in parted)}; this cannot change the verdict.
{tie}
The PC's timer ran about 2% fast, which does not matter at 50 ms."""


def sec_cpsat_sample() -> str:
    """Stage 3: CP-SAT from F on 20 clean test months, against F, the teacher and the LP bound (plan §3.5.18)."""
    head = """### 5.30 Stage 3: CP-SAT on a sample of test months (pre-registered, plan §3.5.18)

**Pre-registered** 2026-12-20 13:15 MST and approved by the user 14:31, with one change from §3.5.14: T1's months
without disruptions are the eleven patterns phase RO already solved this way, so two of them are re-solved as a
control and T2 and T3 get 10 months each (22 solves, not 24). Two 30-second smoke runs came first (plumbing; disclosed
in the plan, listed in section 8). **Changed:** nothing in the simulator or the CP-SAT model; `cpsat_sample.py`.
**Fixed:** each month's known orders without disruptions, the 14-shift warm-up; CP-SAT 1,800 s, 8 workers, random
seed 0, default parameters, hinted with F's schedule (phase RO's set-up). **Measured:** CP-SAT's incumbent (at 60,
120, 300, 600 and 1,800 s), against F and the no-foresight teacher from stage 1 and the LP bound."""
    m = (metrics(CPSAT_SAMPLE_RUN) if CPSAT_SAMPLE_RUN else None) or {}
    if not m.get("rows"):
        return head + "\n\n**Result:** " + (f"running ({r_(CPSAT_SAMPLE_RUN)})." if CPSAT_SAMPLE_RUN else "not run.")
    wall = json.loads((RUNS_DIR / CPSAT_SAMPLE_RUN / "meta.json").read_text()).get("wall_seconds")
    v, R, ctl = m["verdicts"], m["rows"], m["control"]
    crow = [[c["family"], money(c["ro_cp"], 2), money(c["cp"], 2), money(c["diff"], 2), str(c["load"]["load_mean"]),
             "pass" if c["control_ok"] else "**FAIL**"] for c in ctl]

    def passes(r):
        return next((s for s, p, *_ in r["curve"] if p > r["teacher"] + 1e-6), None)

    rows = []
    for r in R:
        gap = r["lp"] - r["F_ref"]
        sh = lambda x: f"{(x - r['F_ref']) / gap:.2f}" if gap > 1e-6 else "n/a"
        fp = passes(r)
        rows.append([r["set"], f"{r['u']:g}%", f"{r['family']} {r['setting']}", " ".join(str(x) for x in r["weekly"]),
                     money(r["F_ref"], 2), money(r["teacher"], 2), money(r["cp"], 2), money(r["lp"], 2), sh(r["teacher"]),
                     sh(r["cp"]), signed(r["teacher"] - r["cp"]), sh(r["at"]["60s"]), sh(r["at"]["300s"]),
                     "never" if fp is None else f"{fp:.0f} s"])
    loads = sorted({r["u"] for r in R})
    lrow = []
    for u in loads:
        rs = [r for r in R if r["u"] == u]
        d = [r["teacher"] - r["cp"] for r in rs]
        lrow.append([f"{u:g}%", str(len(rs)), str(sum(x > 1e-6 for x in d)), money(float(np.mean(d)), 2),
                     money(float(np.mean([r["cp"] - r["F_ref"] for r in rs])), 2),
                     money(float(np.mean([r["teacher"] - r["F_ref"] for r in rs])), 2)])
    mean = lambda k: float(np.mean([r[k] for r in R]))
    share = lambda k: float(np.median([(r[k] - r["F_ref"]) / (r["lp"] - r["F_ref"]) for r in R]))
    meas = {"C0": "all agree" if v["C0"] else "a disagreement", "C1": "; ".join(f"{c['family']} {signed(c['diff'])}" if abs(c["diff"]) >= 0.5 else f"{c['family']} {money(c['diff'], 2)}" for c in ctl),
            "S1": f"{v['S1_count']} of {v['n']}", "S2": f"{v['S2_median_share']:.3f}",
            "S3": f"{v['S3_teacher_beats_cp']} of {v['n']}", "S4": f"{v['S4_cp_bound_looser']} of {v['n']}",
            "S5": f"{v['S5_short']} short, {v['S5_load_flag']} above 10.5"}
    prow = [[k, txt, p, meas[k], "held" if v[k] else "**wrong**"] for k, txt, p in CPSAT_PRED]
    fps = [passes(r) for r in R if r["cp"] > r["teacher"] + 1e-6]
    fps = [x for x in fps if x is not None]
    lo = [r for r in R if r["u"] <= 55]
    hi = [r for r in R if r["u"] >= 75]
    return head + f"""

**Run** {r_(CPSAT_SAMPLE_RUN)} (Mac, alone, {wall / 3600:.1f} h; stopped: {m['stopped'] or 'no'}; re-runs: {len(m['reruns'])}).

**Controls** (against phase RO's seed-0 draws, tolerance $50):

{table(['Pattern', 'Phase RO', 'This run', 'Difference', 'Mean load', 'Control'], crow)}

**Every month** (shares = the method's gain over F as a share of F's gap to the LP bound; "passes" = when CP-SAT's
incumbent first exceeds the teacher's profit):

{table(['Set', 'Load', 'Shape', 'Weekly orders', 'F', 'Teacher', 'CP-SAT', 'LP bound', 'Teacher share', 'CP-SAT share', 'Teacher − CP-SAT', 'CP-SAT share at 60 s', 'at 300 s', 'CP-SAT passes the teacher'], rows)}

**By load:**

{table(['Load', 'Months', 'Teacher ahead', 'Teacher − CP-SAT, mean', 'CP-SAT − F, mean', 'Teacher − F, mean'], lrow)}

Means over the {len(R)} months: F {money(mean('F_ref'))}, CP-SAT {money(mean('cp'))}, teacher {money(mean('teacher'))},
LP bound {money(mean('lp'))}. Median share of F's gap to the LP bound: teacher {share('teacher'):.3f}, CP-SAT
{share('cp'):.3f}.

**Predictions** (written before the run; verdicts computed by `cpsat_sample.verdicts`):

{table(['', 'Prediction', 'Prior', 'Measured', 'Verdict'], prow)}

*Reading (not pre-registered).* At 35–55% load CP-SAT ends ahead in {sum(r['cp'] > r['teacher'] + 1e-6 for r in lo)} of
{len(lo)} months (CP-SAT − teacher averages {money(float(np.mean([r['cp'] - r['teacher'] for r in lo])), 2)} over the
{len(lo)}); at 75–115% the teacher ends ahead in {sum(r['teacher'] > r['cp'] + 1e-6 for r in hi)} of {len(hi)} (teacher −
CP-SAT averages {money(float(np.mean([r['teacher'] - r['cp'] for r in hi])), 2)} over the {len(hi)}). Where CP-SAT ends ahead it first passes the teacher
after {min(fps):.0f}–{max(fps):.0f} s (median {float(np.median(fps)):.0f} s). S3 held exactly at its threshold. Both
methods leave most of F's gap to the LP bound open, and this run cannot say how much of that gap is the bound's
looseness. One CP-SAT draw per month, default parameters, one hint (F)."""


def sec_rq() -> str:
    """Phase RQ: the rule dispatches, a release plan sets lots per shift; steps 1-2 (build, slope check)."""
    gq, gf = metrics(RQ_GATES_RUN), metrics(RQ_FULL_GATES_RUN)
    gate_line = lambda r, m: (f"{r_(r)}: " + ", ".join(f"{k} {v['passed']}/{v['total']}" for k, v in m["suites"].items())
                              if m else f"{r_(r)}: pending")
    head = f"""### 5.16 Phase RQ: the rule dispatches, a release plan decides how many lots enter

**Question:** phases SG and SP and the setup-value follow-up found that on the gradient's open-loop tape a single
decision's effect is mostly a knock-on through later requests. If a rule makes every dispatch decision, reacting to the
fab, and the decision variable is only the lots allowed to start step 1 in each shift (56 numbers at W = 14), does a
slope of profit with respect to that plan point the right way? User go-ahead 2026-11-15 for steps 1–2 only;
pre-registered in [[publication_plan]] §2.11.2 item 8 and `quota_check.py` before step 2 ran.

**Changed (step 1):** `QuotaPolicy` (reference) and `QuotaRule` (tensor): the best rule's priority, A/B min batch and E
campaign with its release gate replaced by the plan, read from one integer table so both agree exactly; `release.py`
(plan helpers, `QuotaRunner`, method B `perturbation_grad`, method A `DiffQuota`: the rule inside `DiffMiniFab`,
forward exactly the rule, backward each machine's choice its priority order over sigmoid lots tests); `DiffMiniFab.start`
takes a policy's choice (default path unchanged); `DispatchRule.core` factored out of the tensor rule. Gates
{gate_line(RQ_GATES_RUN, gq)}; every suite after the refactor {gate_line(RQ_FULL_GATES_RUN, gf)}.

**Design change before registering (smoke tests, disclosed):** spreading each shift's allowance evenly made a min-batch-1
rule start diffusion with single lots (the rule's own plan replayed at $9,125 on PEAK_120 against the rule's $18,894);
the registered design allows each shift's lots from its first tick."""
    m = metrics(RQ_CHECK_RUN) if RQ_CHECK_RUN else None
    if not m:
        return head + "\n\n**Step 2:** pending."
    rows = [[P, r["base_rule"], money(r["rule_profit"]), money(r["plan_profit"]), r["n_nudges"], r["moved"],
             money(r["median_abs_change"], 1), pct(r["A"]["agree"]), pct(r["B"]["agree"]), pct(r["A"]["bar"]),
             f"{r['A']['rho']:+.2f} / {r['B']['rho']:+.2f}"] for P, r in m["patterns"].items()]
    pa, pb = m["pooled"]["A"], m["pooled"]["B"]
    rows.append(["**pooled**", "", "", "", sum(r["n_nudges"] for r in m["patterns"].values()), pa["moved"], "",
                 f"**{pct(pa['agree'])}**", f"**{pct(pb['agree'])}**", f"**{pct(pa['bar'])}**",
                 f"{pa['rho']:+.2f} / {pb['rho']:+.2f}"])
    v = m["verdict"]
    pred = [["C0", "the reference reproduces each rule plan's profit to 1e-6 $", "gate",
             verdict(v["C0"]) + ("" if v["C0"] else f" ({'; '.join(v['C0_failures'])})")],
            ["Q1", "the rule's own plan within $200 of the best rule on ≥ 9 of 11", "0.75", f"{verdict(v['Q1'])}: {v['Q1_count']} of 11"],
            ["KA", "slope A (differentiable rule): pooled agreement ≥ bar + 5 points", "kill · 0.4",
             f"{verdict(v['KA'])}: {pct(pa['agree'])} vs bar {pct(pa['bar'])}"],
            ["KB", "slope B (perturbation): pooled agreement ≥ bar + 5 points", "kill · 0.6",
             f"{verdict(v['KB'])}: {pct(pb['agree'])} vs bar {pct(pb['bar'])}"],
            ["Q2", "≥ 80% of one-lot nudges move the exact profit", "0.7", f"{verdict(v['Q2'])}: {pct(v['Q2_share'])}"],
            ["Q3", "median size of a one-lot nudge's profit change ≤ $100", "0.6", f"{verdict(v['Q3'])}: {money(v['Q3_median'], 1)}"],
            ["Q4", "B's pooled agreement ≥ A's", "0.6", f"{verdict(v['Q4'])}: {pct(pb['agree'])} vs {pct(pa['agree'])}"]]
    if not v["KA"] and not v["KB"]:
        dec = "KA and KB both failed, so the phase stops: neither slope predicts one-lot nudges of the release plan."
    elif v["KB"] and not v["KA"]:
        dec = ("KB held and KA failed: the optimisation test (registered separately, after the user's go-ahead) would "
               "use slope B.")
    else:
        dec = ("KA held" + (" and KB held" if v["KB"] else "") + ": the optimisation test (registered separately, after "
               "the user's go-ahead) would compare the passing slopes at equal wall time.")
    return head + f"""

**Step 2** (run {r_(RQ_CHECK_RUN)}, `quota_check.py`): around each pattern's own rule plan, every one-lot nudge q0 ± e_k
replayed exactly; slope A from the differentiable rule, slope B from {params(RQ_CHECK_RUN).get('n_pairs')} antithetic
pairs at σ = {params(RQ_CHECK_RUN).get('sigma')} lot. One slope estimate takes {m['time_A_s']:.2f} s (A) and
{m['time_B_s']:.1f} s (B), median over patterns.

{table(['Pattern', 'Base rule', 'Rule', 'Its plan', 'Nudges', 'Move profit', 'Median size of change', 'A right', 'B right',
        'Bar', 'Rank corr A / B'], rows)}

{table(['ID', 'Prediction', 'p / kind', 'Result'], pred)}

**Decision applied:** {dec} Nothing beyond step 2 runs without the user's go-ahead.

{rq_design_error(m)}

{rq_retest()}"""


def rq_retest() -> str:
    """Phase RQ item 8a: the fair re-test with timing moves at a fixed total."""
    m = metrics(RQ_RETEST_RUN) if RQ_RETEST_RUN else None
    if not m:
        return "**The fair re-test (item 8a):** pending."
    po, v = m["pooled"], m["verdict"]
    rows = []
    for P, r in m["patterns"].items():
        q0 = r["bases"]["q0"]
        sc = [b for k, b in r["bases"].items() if k != "q0"]
        rows.append([P, money(q0["profit"]), f"{q0['improving']} of {q0['n_moves']}", signed(q0["best_move"]),
                     pct(q0["M1A"]["agree"], 0), pct(q0["M1B"]["agree"], 0), pct(q0["M1A"]["bar"], 0),
                     " / ".join(pct(b["signA"]["agree"], 0) for b in sc), " / ".join(pct(b["signB"]["agree"], 0) for b in sc),
                     " / ".join(pct(b["signA"]["bar"], 0) for b in sc)])
    rows.append(["**pooled**", "", f"{v['R3_improving']} of {v['R3_moves']}", "", f"**{pct(po['M1A']['agree'])}**",
                 f"**{pct(po['M1B']['agree'])}**", f"**{pct(po['M1A']['bar'])}**", f"**{pct(po['M2A']['agree'])}**",
                 f"**{pct(po['M2B']['agree'])}**", f"**{pct(po['M2A']['bar'])}**"])
    pred = [["C0", "tensor = reference on every base plan", "gate", verdict(v["C0"])],
            ["TA", "slope A, scrambled plans: pooled sign agreement ≥ bar + 5 points", "kill · 0.5",
             f"{verdict(v['TA'])}: {pct(po['M2A']['agree'])} vs bar {pct(po['M2A']['bar'])} (rank corr {po['M2A']['rho']:+.2f})"],
            ["TB", "slope B, scrambled plans: pooled sign agreement ≥ bar + 5 points", "kill · 0.6",
             f"{verdict(v['TB'])}: {pct(po['M2B']['agree'])} vs bar {pct(po['M2B']['bar'])} (rank corr {po['M2B']['rho']:+.2f})"],
            ["R1", "slope A, rule's plan: picks the better neighbour move ≥ bar + 5 points", "0.35",
             f"{verdict(v['R1'])}: {pct(po['M1A']['agree'])} vs bar {pct(po['M1A']['bar'])}"],
            ["R2", "slope B, rule's plan: same", "0.4", f"{verdict(v['R2'])}: {pct(po['M1B']['agree'])} vs bar {pct(po['M1B']['bar'])}"],
            ["R3", "fewer than 10% of timing moves at the rule's plan improve profit", "0.6",
             f"{verdict(v['R3'])}: {v['R3_improving']} of {v['R3_moves']} ({pct(v['R3_share'])})"]]
    dec = ("TA held and TB failed: per the registration, an optimisation test with slope A is proposed (registered "
           "separately, after the user's go-ahead). R1 failed, so from the rule's own plan slope A does not reliably pick "
           "the better of two neighbouring moves; R3 failed the other way: the rule's release timing is not a local "
           "optimum, so there is room to gain." if v["TA"] and not v["TB"] else
           "See the verdicts; decisions as registered in [[publication_plan]] §2.11.2 item 8a.")
    gains = list(m["best_gain_at_q0"].values())
    return f"""**The fair re-test (item 8a; run {r_(RQ_RETEST_RUN)}, `quota_retest.py`; pre-registered after step 2's result,
before this ran).** Moves keep the total fixed: one lot from shift k to k+1 or back, each replayed exactly; slopes
recomputed at the rule's plan and at 2 scrambled plans per pattern (20 random one-lot moves, same total).

{table(['Pattern', "Rule's plan", 'Moves that improve', 'Best single move', 'M1 A', 'M1 B', 'M1 bar',
        'M2 A (scr. 1 / 2)', 'M2 B', 'M2 bar'], rows)}

{table(['ID', 'Prediction', 'p / kind', 'Result'], pred)}

**Decision applied:** {dec} The best single timing move at the rule's plan gains {signed(min(gains))} to
{signed(max(gains))} depending on the pattern; any optimisation test must include an exact local search over the same
moves (cheap here) as a baseline, or the gradient's gains would be measured against a straw man."""


def rq_design_error(m) -> str:
    """Found after step 2 ran: the one-lot nudges changed the TOTAL released, so both directions usually lose."""
    both = both_lose = moved = lower = 0
    full = []
    for P, r in m["patterns"].items():
        k, d, act = (series(RQ_CHECK_RUN, f"{P}_{x}") for x in ("k", "d", "act"))
        mv = np.abs(act) > 1e-6
        moved += int(mv.sum())
        lower += int((act[mv] < 0).sum())
        if r["A"]["bar"] >= 1.0 - 1e-12:
            full.append(P)
        for kk in np.unique(k):
            sel = k == kk
            if sel.sum() == 2:
                both += 1
                both_lose += int(np.all(act[sel] < -1e-6))
    return f"""**Design error, found after the run (mine; the verdicts stand as registered).** Each nudge changed the
*total* number of lots released over the window, not only their timing. At the rule's plan the total is already right,
so one more lot costs production and holding and one fewer loses a sale or a due date: {pct(lower / max(moved, 1))} of
the nudges that moved profit lowered it, on {both_lose} of {both} shifts ({pct(both_lose / max(both, 1))}) where both
directions were tried both lowered it, and on {len(full)} of {len(m['patterns'])} patterns every moving nudge lowered it
(bar 100%). A slope predicts opposite signs for +1 and −1 on the same shift, so where both lose it scores at most half
of that pair: no slope method could clear such a bar. The test asked "how many lots" when the decision that matters is
"when". A fair version moves one lot between neighbouring shifts and keeps the total fixed; it is not run (it needs its
own registration and the user's go-ahead)."""


def sec_sp() -> str:
    """Phase SP: a training-only price per E setup, computed from the ledger and the logged runs."""
    L = C.load_ledger()
    rec = L["steps"].get("SP-sig", {})
    gr = rec.get("run")
    gm = metrics(gr) if gr else None
    if not gm:
        return "### 5.15 Phase SP: a training-only price per setup\n\nPending."
    c = C.sp_choice(L)
    pm = metrics(SP_POSTHOC_RUN)
    pf, ph = gm["pooled"]["full"], gm["pooled"]["half"]
    rows = [[P, r["full"]["n"], pct(r["full"]["agree"]), pct(r["half"]["agree"]), pct(r["full"]["bar"])]
            for P, r in gm["patterns"].items()]
    rows.append(["**pooled**", pf["n"], f"**{pct(pf['agree'])}**", pct(ph["agree"]), f"**{pct(pf['bar'])}**"])
    ran = [k for k, v in L["steps"].items() if k.startswith(("SPC-", "SPT-")) and v.get("run")]
    preds = table(["ID", "Prediction", "p", "Result"],
                  [[i, t, f"{q:g}", ("**WRONG** (gate)" if i == "SP1" and not gm["SP1"] else
                                     ("Held" if i == "SP1" else "not tested (the phase stopped at SP1)"))]
                   for i, t, q in C.SP_PRED_TEXT])
    size = ""
    if pm and pm.get("by_size"):
        size = table(["Exact change in E's setups from one flip", "Flips", "Price gradient", "Last step fixed", "Bar"],
                     [[{"|change| = 2": "±2 (one switch, directly)", "|change| 4-8": "±4 to ±8",
                        "|change| >= 10": "±10 or more"}.get(k, k), v["full"]["n"], pct(v["full"]["agree"]),
                       pct(v["half"]["agree"]), pct(v["full"]["bar"])] for k, v in pm["by_size"].items()])
    sg = metrics(SG_CHECK_RUN)
    import numpy as _np
    d = _np.concatenate([series(SG_CHECK_RUN, f"{P}_dsetups")[:r["n_flips"]["E"]] for P, r in sg["patterns"].items()])
    d = d[d != 0]
    return f"""### 5.15 Phase SP: a training-only price per setup (stopped at the gate)

**Question:** does pricing E's setups during optimisation only (the gradient climbs profit − price × setups; every
schedule still scored on true profit) improve the gradient? User go-ahead 2026-11-15; pre-registered the same day in
`campaign.py` (`SP_PRED_TEXT`, `SP_DECISIONS`) and [[publication_plan]] §2.11.2 item 7 before any result.

**Changed:** `Relax(setup_price=X)` in `diffsim.py`, off by default; the setup count is differentiable and prices both
setups of a switch (through the switching choice and through the last step carried from phase SG); it never enters the
dynamics or the score. Gates run {r_(SP_GATES_RUN)}: {headline(SP_GATES_RUN)}. `demand_check.py --setup-price` (default 0)
also logs each schedule's E setups. Smoke test (2 Adam steps): plumbing only (§7).

**Gate SP-sig** (run {r_(gr)}, `setup_price_check.py`): on phase SG's single E flips around each pattern's g3 that change
E's setup count, does the sign of the count's gradient match the exact change?

{table(['Pattern', 'Flips that change setups', 'Price gradient', 'Last step fixed', 'Bar'], rows)}

{preds}

**Decision applied:** SP1 failed, so the phase stopped before calibration (no price was tried; calibration steps run:
{len(ran)}).

**Post-hoc, not registered** (run {r_(SP_POSTHOC_RUN)}, the same computation split by the size of the exact change). A
single flip changes E's setup count by a median of {float(_np.median(_np.abs(d))):.0f}; {pct(float(_np.mean(_np.abs(d) <= 2)))}
of the changes are the ±2 one switch makes directly, and {pct(float(_np.mean(_np.abs(d) >= 10)))} are 10 or more:

{size}

The count's gradient is somewhat right about the direct effect and no better than guessing once the change ripples
through the tape; pricing the setup back out (the carried last step) makes almost no difference. On an open-loop tape a
change to E's timing re-aligns which later requests run, so most of a decision's effect on setups is that knock-on,
which no local slope sees. Phase SG's sign test (§5.14) and the setup-value follow-up (the g3 tape gets worse when E is
made faster) point the same way."""


def sg_campaign_time(ratio: Optional[float], per_seed: Optional[float]) -> str:
    """What a setup_grad re-run of the campaign's gradient side would take, from the logged campaign steps."""
    L = C.load_ledger()["steps"]
    g = [k for k in L if k.endswith("-g") or k in ("F-g7", "F-g10", "F-g14")]
    h = [k for k in L if k.endswith("-h") or k in ("F-h7", "F-h10", "F-h14")]
    tg, th = sum(L[k]["wall_s"] for k in g), sum(L[k]["wall_s"] for k in h)
    if ratio is None or per_seed is None:
        return f"logged campaign: gradient side {tg / 3600:.2f} h ({len(g)} steps), hybrids {th / 3600:.2f} h."
    n11 = len(C.SWEEP) + 1
    return (f"The campaign's gradient side was {len(g)} steps of 10 seeds, {tg / 3600:.2f} h logged; at the measured "
            f"×{ratio:.3f} it would be about {tg * ratio / 3600:.1f} h. The gradient → CP-SAT hybrids were {len(h)} "
            f"steps, {th / 3600:.2f} h (a fixed 600 s budget each, unchanged). Seeds 0–2 on the {n11} patterns at "
            f"W = {C.SWEEP_W} alone: {3 * n11} seeds × {per_seed:.0f} s ≈ {3 * n11 * per_seed / 60:.0f} min. CP-SAT "
            "from the rule and the LP bounds would not need re-running. All of it sequential, alone.")


def sg_value() -> str:
    """Follow-up to phase SG (user question 2026-11-15, not registered): what one E setup costs in dollars."""
    vm = metrics(SG_VALUE_RUN)
    if not vm:
        return ""
    rows, g_down, g_ship = [], 0, []
    for P, r in vm["patterns"].items():
        a, z = r["runs"]["as is"], r["runs"]["none"]
        ds = z["g3_terms"]["shipped"] - a["g3_terms"]["shipped"]
        g_down += r["g3_setup_dollars"] < 0
        g_ship.append(ds)
        rows.append([P, r["best_rule"], f"{a['rule_setups']:.0f}", signed(r["rule_setup_dollars"]),
                     money(r["rule_marginal_per_setup"], 2), f"{a['g3_setups']:.0f}", signed(r["g3_setup_dollars"]),
                     f"{a['g3_terms']['shipped']:.0f} → {z['g3_terms']['shipped']:.0f}"])
    md = vm["medians"]
    marg = [r["rule_marginal_per_setup"] for r in vm["patterns"].values()]
    rd = [r["rule_setup_dollars"] for r in vm["patterns"].values()]
    return f"""**Follow-up, not registered: what one E setup costs in dollars** (user question 2026-11-15; run
{r_(SG_VALUE_RUN)}, `setup_value.py`; same warmed opening state, only the window changes; replays matched the logged
profits: {'yes' if vm['replay_mismatches'] == 0 else 'NO'}). Mini-Fab has no setup cost in dollars, only E's 10-minute
setup time. "Removed" sets E's setup time to 0; "+1 tick" makes every setup 3 ticks; marginal = the profit lost to the
extra tick, per setup, scaled to 2 ticks.

{table(['Pattern', 'Best rule', 'Rule setups', 'Rule: setups removed', 'Rule: marginal $/setup', 'g3 setups',
        'g3: setups removed', 'g3 lots shipped (as is → removed)'], rows)}

The rule barely notices its setups: removing them moves its profit by {signed(min(rd))} to {signed(max(rd))}. At the
margin a setup costs it {money(min(marg), 2)}–{money(max(marg), 2)}, median {money(md['rule_marginal_per_setup'], 2)}.
The gradient's open-loop tape gets *worse* on {g_down} of {len(rows)} patterns when its bottleneck is made faster, and
ships fewer lots on {sum(d < 0 for d in g_ship)}: the timetable is fitted to its own timing, so a timing change
breaks the alignment of its later requests instead of being used."""


def sec_sg() -> str:
    """Phase SG: the set-up-aware gradient, steps 1-2 (build, check, time), computed from the logged runs."""
    cm, gm, tm = metrics(SG_CHECK_RUN), metrics(SG_GATES_RUN), metrics(SG_TIMING_RUN)
    if not cm:
        return "### 5.14 Phase SG: a set-up-aware gradient\n\nPending."
    pats = list(cm["patterns"])
    ps = lambda st: f"{pct(st['agree'])} / bar {pct(st['bar'])}"
    rows = []
    for P in pats:
        r = cm["patterns"][P]
        d, s = r["modes"]["default"]["stats"], r["modes"]["setup_grad"]["stats"]
        rows.append([P, r["g3_seed"], f"{r['base_E_setups']:.0f}", d["E_setup"]["moved"], pct(d["E_setup"]["agree"]),
                     pct(s["E_setup"]["agree"]), pct(d["E_setup"]["bar"]), d["E_nosetup"]["moved"],
                     pct(d["E_nosetup"]["agree"]), pct(s["E_nosetup"]["agree"]), pct(d["E_nosetup"]["bar"]),
                     pct(d["ctrl"]["agree"]), pct(s["ctrl"]["agree"])])
    pd, pq = cm["pooled"]["default"], cm["pooled"]["setup_grad"]
    rows.append(["**pooled**", "", "", pd["E_setup"]["moved"], f"**{pct(pd['E_setup']['agree'])}**",
                 f"**{pct(pq['E_setup']['agree'])}**", f"**{pct(pd['E_setup']['bar'])}**", pd["E_nosetup"]["moved"],
                 pct(pd["E_nosetup"]["agree"]), pct(pq["E_nosetup"]["agree"]), pct(pd["E_nosetup"]["bar"]),
                 pct(pd["ctrl"]["agree"]), pct(pq["ctrl"]["agree"])])
    # descriptive (not registered): which way the set-up-changing flips go, and what kind of flip they are
    worse, swap, n_su = 0, 0, 0
    for P in pats:
        r = cm["patterns"][P]
        tape = np.load(RUNS_DIR / r["grad_run"] / "schedules.npz")[f"seed{r['g3_seed']}"]
        t, m, new = (series(SG_CHECK_RUN, f"{P}_{k}") for k in ("ticks", "mach", "new"))
        act, dsu = series(SG_CHECK_RUN, f"{P}_act"), series(SG_CHECK_RUN, f"{P}_dsetups")
        n_e = r["n_flips"]["E"]
        sel = (np.arange(len(t)) < n_e) & (dsu != 0) & (np.abs(act) > 1e-6)
        old = tape[t, m]
        n_su += int(sel.sum())
        worse += int((act[sel] < 0).sum())
        swap += int(((old[sel] > 0) & (new[sel] > 0)).sum())
    v = cm["verdict"]
    p4 = tm.get("P4") if tm else None
    med = tm["median_wall_s"] if tm else None
    ratio = tm["ratio"] if tm else None
    vt = [["C0", "plumbing: base replays match the log; in-graph = exact window profit; busy-tick flips change nothing",
           "gate", verdict(v["C0"]) + ("" if v["C0"] else f" ({'; '.join(v['C0_failures'])})")],
          ["K1", "pooled, set-up-changing E flips: setup_grad ≥ default + 5 points AND above the majority bar",
           "kill", f"{verdict(v['K1'])}: {pct(pq['E_setup']['agree'])} vs {pct(pd['E_setup']['agree'])}, bar "
                   f"{pct(pq['E_setup']['bar'])}"],
          ["K2", "pooled, no harm: setup_grad ≥ default − 2 points on E flips with no set-up change and on A–D flips",
           "kill", f"{verdict(v['K2'])}: {pct(pq['E_nosetup']['agree'])} vs {pct(pd['E_nosetup']['agree'])}; "
                   f"{pct(pq['ctrl']['agree'])} vs {pct(pd['ctrl']['agree'])}"],
          ["P1", "the default agrees less on set-up-changing E flips than on E flips that change none", "0.7",
           f"{verdict(v['P1'])}: {pct(pd['E_setup']['agree'])} vs {pct(pd['E_nosetup']['agree'])}"],
          ["P2", "setup_grad beats the default on set-up-changing E flips on ≥ 8 of 11 patterns", "0.5",
           f"{verdict(v['P2'])}: {v['P2_patterns_better']} of {len(pats)}"],
          ["P3", "K1 holds", "0.45", verdict(v["P3"])],
          ["P4", "setup_grad takes 90–110 s per seed (default 87–89 s in the campaign)", "0.7",
           verdict(p4) + (f": {med['setup_grad']:.1f} s vs default {med['default']:.1f} s (×{ratio:.3f})" if tm else "")]]
    gates = (f"Gates run {r_(SG_GATES_RUN)}: " + ", ".join(f"{k} {x['passed']}/{x['total']}" for k, x in gm["suites"].items())
             if gm else "Gates: not logged.")
    timing = ("Timing: pending." if not tm else
              f"Timing run {r_(SG_TIMING_RUN)} (ALTERNATING_92, W = 14, seed 0, the campaign's loop, modes alternating, "
              f"{len(tm['runs']['default'])} each, schedules discarded): per seed "
              + ", ".join(f"{k} " + " / ".join(f"{x['wall_s']:.1f}" for x in rr) + " s" for k, rr in tm["runs"].items())
              + f"; medians {med['default']:.1f} and {med['setup_grad']:.1f} s (×{ratio:.3f}). "
              + sg_campaign_time(ratio, med["setup_grad"]))
    return f"""### 5.14 Phase SG: a set-up-aware gradient (steps 1–2: build, check, time)

**Question:** does letting the backward pass see E's last step make the gradient predict E's set-up-changing decisions
better? The user asked for the change, its checks and its timing, and a report before any campaign. Pre-registered
2026-11-15 in [[publication_plan]] §2.11.2 item 6 before either test ran.

**Changed:** `Relax(setup_grad=True)` in `diffsim.py`, off by default (every earlier run is unchanged and
reproducible). On E only, the state carries the last started step as a one-hot whose tangent comes from the score that
chose it; each start's completion slot is blended over it in the backward pass. The forward pass is unchanged to the
bit. A first version that updated the last step at job completions blew the gradient norm up from 6.2e5 to 3.7e11 in a
smoke test (positive feedback); it was replaced before any test. {gates}.

**Disclosure, seen before registering:** the smoke tests (forward identical; E's option gradients ~39% different on
one random batch; one gradient step 302 → 344 ms) and the gates' D5 diagnostic (random scores on the release-mode
line: setup_grad 64% sign agreement, default 66%, bar 56%, 167 flips that moved profit).

**Fixed:** the cold gradient's g3 schedule on each of the {len(pats)} campaign patterns at W = 14; scores 2 × one-hot
around it; every E flip at E-free ticks (both alternatives), {params(SG_CHECK_RUN).get('n_ctrl')} A–D flips at free
ticks, {params(SG_CHECK_RUN).get('n_busy')} E flips at busy ticks; each replayed exactly (run {r_(SG_CHECK_RUN)}).

**Measured** (sign agreement on flips that move the exact profit; "bar" is always guessing the majority sign):

{table(['Pattern', 'g3 seed', 'E set-ups', 'Set-up-changing E flips', 'default', 'setup_grad', 'bar',
        'Other E flips', 'default', 'setup_grad', 'bar', 'A–D default', 'A–D setup_grad'], rows)}

{table(['ID', 'Prediction', 'p / kind', 'Result'], vt)}

**Decision applied:** {"K1 failed, so the phase stops here: the set-up-aware gradient as built does not predict E's decisions better, and no campaign is run." if not v['K1'] else ("K1 and K2 held: report to the user with a campaign design, registered separately." if v['K2'] else "K2 failed: stop, no campaign.")}

{timing}

**Descriptive, not registered:** of the {n_su:,} set-up-changing E flips that moved profit, {pct(worse / max(n_su, 1))}
lowered it, and {pct(swap / max(n_su, 1))} were swaps between E's two steps (the rest start or stop a job). On them
the default gets {pct(pd['E_setup']['agree'])} of signs right and setup_grad {pct(pq['E_setup']['agree'])},
{'both below' if max(pd['E_setup']['agree'], pq['E_setup']['agree']) < pd['E_setup']['bar'] else 'not both below'} the
{pct(pd['E_setup']['bar'])} bar; on E flips that change no set-ups they get {pct(pd['E_nosetup']['agree'])} and
{pct(pq['E_nosetup']['agree'])}, {'both above' if min(pd['E_nosetup']['agree'], pq['E_nosetup']['agree']) > pd['E_nosetup']['bar'] else 'not both above'}
their {pct(pd['E_nosetup']['bar'])} bar. That fits a gradient that cannot see what a set-up costs, but these flips also
differ in kind from the others, so it does not prove it. What the change shows is narrower: holding `last` fixed is not
the missing piece, or not one a straight-through blend can supply. An untested candidate: a set-up delays everything E
does after it by 2 ticks, which on an open-loop tape changes which later requests are refused, a discrete cascade that
no local slope represents.

{sg_value()}"""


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

- **The original (timetable) gradient beats CP-SAT only on ALTERNATING_92 and PEAK_145** (§5.6–5.7): large build-ahead,
  no early demand. PEAK_145 rests on one opening state and a small margin; CP-SAT is one formulation.
- **The release-plan results (§5.17) rest on one seed and one opening state**, with 120 s budgets and a step size
  calibrated on 3 patterns at W = 10; seeds, other opening states and longer budgets are not run. CP-SAT was not given
  the release-plan formulation, and no method combining RA and LS was run.
- **Why the cold gradient loses on early demand is open** (§5.11): the set-up lead is post-hoc, and the warm start was
  tried at one step size only. A set-up-aware gradient (E's last step made differentiable) did not predict E's
  set-up-changing decisions any better than the default (§5.14), so it was not run as an optimiser; a training-only
  setup price stopped at its gate for the same reason (§5.15): on the gradient's open-loop tape most of a decision's
  effect on setups is a knock-on through later requests, which no local slope sees.
- **The release-plan gradient's slope is weak** (§5.16): it predicts timing moves above the bar but only just (rank
  correlation about 0.2), and not at the rule's own plan. Phase RO (§5.17) then ran the optimisation, against an exact
  local search over the same moves.
- **CP-SAT is one time-indexed formulation**, mostly with default parameters. Not tried: a terminal value or other
  coupling between rolling windows, an interval model, other solver parameters.
- **Optimality:** the best schedules sit a few percent below the LP bound; how that splits into the bound's slack
  (whole lots, batches, setups relaxed) and profit the solvers miss is not shown.
- **Robustness to disturbances:** the schedules of §3–5.17 are open-loop, tailored to one known future, in a deterministic
  fab. From §5.18 on, every method decides again at each shift and event, under breakdowns and order changes.
- **The trained agent failed its gate** (G1, §5.35): one of three seeds reached the bar on breakdown months, and every seed had to.
- **One small fab:** five machines, one product. Nothing here shows what survives on a fab of realistic size.
- **PM is off.** Headline numbers for a paper should be re-run with `pm=True` (open question 8).
- **Equal-compute comparison:** {comp}; wall times are on one Mac.
- **SimpleFab's PPO results** were only ever compared with a push rule; a demand-gated rule there is untested."""


def catalogued(D) -> set:
    s = set(NOT_RESULTS) | {CHECK_RUN, RESCORE_RUN, COSTS_RUN, TIMING_RUN, EA_FLAT_RUN, SG_GATES_RUN, SG_CHECK_RUN,
                            SG_TIMING_RUN, SG_VALUE_RUN, SP_GATES_RUN, SP_POSTHOC_RUN, RQ_GATES_RUN,
                            RQ_FULL_GATES_RUN} | ({RQ_CHECK_RUN} if RQ_CHECK_RUN else set()) \
        | ({RQ_RETEST_RUN} if RQ_RETEST_RUN else set()) | {r for r in (RO_CAL_RUN, RO_TEST_RUN, STEP0_RUN, STEP0B_GATE_RUN, STEP0B_RUN, STEP0C_RUN, STEP0D_RUN, STEP0E_GATE_RUN, STEP0E_RUN, ENV_GATE_RUN, STEP0F_RUN, ROWDEM_ENV_GATE_RUN, ROWDEM_GATES_RUN, MONTHS_GATE_RUN, BASELINES_GATE_RUN) if r} | set(PC1_RUNS.values()) | set(PC2_RUNS.values()) | set(MAC_CMP_RUNS.values()) | set(MONTHS_FULL_RUNS.values()) | set(PC3_RUNS.values()) | {BASELINES_RUN} | ({LP_BOUNDS_RUN} if LP_BOUNDS_RUN else set()) | ({A2_PROBE_RUN} if A2_PROBE_RUN else set()) | {r for r in (TEACHER_LOG_GATE_RUN, TEACHER_LOG_RUN, A2_ENV_GATE_RUN, CPSAT_SAMPLE_RUN) if r} | set(PC4_RUNS.values()) | set(PLANNER_GATE_RUNS.values()) | set(LEARNER_GATE_RUNS.values()) | set(EVAL_GATE_RUNS.values()) | set(RESUME_GATE_RUNS.values()) | {r for r in (STAGE2_RUN, IMITATION_RUN, EVALUATION_RUN) if r} | set(PPO_RUNS.values())
    s |= {v['run'] for k, v in C.load_ledger()['steps'].items() if k.startswith('SP') and v.get('run')}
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
            parts += [flag, shell_arg(str(v))]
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


def index_rows(D, F, S, private: bool = False) -> List[List[str]]:
    """The index; `private` adds the other repository's cards, which must stay off the public study page (explainer.py)."""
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
    fu = lambda ph: (sum(1 for x in C.FOLLOWUP_STEPS if x["phase"] == ph and step_status(L, x["id"]).startswith("done")),
                     sum(1 for x in C.FOLLOWUP_STEPS if x["phase"] == ph))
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
        ["RS", "2026-11-13", "Was F-h7's $0.04 scorer gap a model error?", "done" if metrics(RESCORE_RUN) else "planned",
         "no: slack in a non-optimal incumbent (§5.9)"],
        ["B", "2026-11-13", "The LP bound where phase S's LP gave no answer", st(*fu("B")), "see §5.10"],
        ["EA", "2026-11-13", "Why does the gradient miss early demand?", st(*fu("EA")), "see §5.11"],
        ["VC", "2026-12-06", "Agent Step 0: what is choosing the rule worth on known demand?",
         ("done" if (STEP0_RUN and metrics(STEP0_RUN)) else "running"), "see §5.18"],
        ["DR", "2026-12-06", "Agent Step 0b (gate G0): room to react under disruptions?",
         ("done" if (STEP0B_RUN and metrics(STEP0B_RUN)) else "running"), "see §5.19"],
        ["MR", "2026-12-06", "Agent Step 0c: how much does rolling rule re-selection capture?",
         ("done" if (STEP0C_RUN and metrics(STEP0C_RUN)) else "running"), "see §5.20"],
        ["MN", "2026-12-06", "Agent Step 0d: does rolling re-selection reach the known-demand room?",
         ("done" if (STEP0D_RUN and metrics(STEP0D_RUN)) else "running"), "see §5.21"],
        ["MS", "2026-12-06", "Agent Step 0e: does anticipating failures beat the rolling baseline?",
         ("done" if (STEP0E_RUN and metrics(STEP0E_RUN)) else "running"), "see §5.22"],
        ["SF", "2026-12-09", "Agent environment built; Step 0f: which half matters, release or dispatch?",
         ("done" if (STEP0F_RUN and metrics(STEP0F_RUN)) else "running"), "see §5.23"],
        ["RO", "2026-11-15", "Optimise the release plan: gradient vs exact local search",
         ("done" if (RO_TEST_RUN and metrics(RO_TEST_RUN)) else "running"), "see §5.17"],
        ["RQ", "2026-11-15", "Rule dispatches, gradient plans releases: does its slope point the right way?",
         ("step 2 and re-test done" if (RQ_RETEST_RUN and metrics(RQ_RETEST_RUN)) else
          "step 2 done" if (RQ_CHECK_RUN and metrics(RQ_CHECK_RUN)) else "step 1 done, step 2 pending"), "see §5.16"],
        ["SP", "2026-11-15", "Does a training-only setup price improve the gradient?",
         ("stopped at its gate (SP1)" if (C.load_ledger()["steps"].get("SP-sig", {}).get("exit") not in (0, None))
          else ("done" if C.load_ledger()["steps"].get("SP-sig") else "planned")), "see §5.15"],
        ["SG", "2026-11-15", "Does a set-up-aware gradient predict E's decisions better?",
         ("stopped (K1 failed)" if not (metrics(SG_CHECK_RUN) or {}).get("verdict", {}).get("K1", True) else "done")
         if metrics(SG_CHECK_RUN) else "planned", "see §5.14"],
    ] + stage_rows() + (other_repository()["index"] if private else [])


def stage_rows() -> List[List[str]]:
    """The agent's training stages in the index, one line each, results read from the runs (progress.py's texts)."""
    from tensorfab.minifab import progress as PG
    return [
        ["ST1", "2026-12-19", "Stage 1: what does re-choosing the rule gain on the 855 test months?", "done",
         f"{PG.r_baselines()} (§5.27)"],
        ["A2", "2026-12-20", "Which release settings should level A2 have?", "decided", f"{PG.r_a2()} (§5.28)"],
        ["ST4", "2026-12-20", "Stage 4: the teacher's score for every choice at every decision", "done",
         f"{PG.r_teacher_log()} (§5.29)"],
        ["ST3", "2026-12-20", "Stage 3: how good is 30 minutes of CP-SAT on test months?", "done", f"{PG.r_cpsat()} (§5.30)"],
        ["ST2", "2026-12-21", "Stage 2: what does planning for breakdowns gain?", "done", f"{PG.r_planner()} (§5.32)"],
        ["ST5", "2026-12-21", "Stage 5: does an agent that imitates the teacher beat keeping the rule?", "done",
         f"{PG.r_learner()} (§5.33)"],
        ["ST6", "2026-12-26", "Stage 6: does PPO improve on the imitated agent?", "done",
         f"{PG.r_ppo()} (§5.34)"],
        ["ST7", "2026-12-31", "Stage 7: does the agent pass gate G1 on the test months?", "done",
         f"{PG.r_g1()} (§5.35)"],
    ]


def other_repository() -> Dict[str, Any]:
    """Cards of the experiments logged in the repository that holds the optimised simulator, written there from its runs
    (docs/register_cards.json: {"index": [[ID, date, question, status, one line]], "text": markdown}). Empty without it."""
    f = Path(os.environ.get("MINIFAB_OTHER_CARDS", RUNS_DIR.resolve().parents[2] / "minifab_metal" / "docs" / "register_cards.json"))
    return json.loads(f.read_text()) if f.exists() else {"index": [], "text": ""}


def build(out_dir: Path) -> Path:
    D = WU.load_all()
    F, S = firmup_data(), sweep_data()
    idx = table(["ID", "Date", "Question", "Status", "In one line"], index_rows(D, F, S, private=True))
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
  record; D = the demand problem; F and S = the November campaign and RS to RO its follow-ups; VC to SF = the agent's Steps 0 to
  0f; ST = the numbered stages of the agent's training (December); O = work done in the repository that holds the optimised
  simulator (§5A).
- **Status words:** done · decided (it set a parameter) · correction (it overturned an earlier reading) · superseded
  (the framing changed) · running · planned.
- Run ids are directories under `tensorfab/runs/` (those of §5A under `runs/` in the other repository). "Settings" lines list every parameter a run recorded, verbatim.

## Index

{idx}"""
    text = "\n\n".join([head, sec_setup(D), "## 2. Verification\n\n" + card_G1(),
                        "## 3. Fixed-release experiments (superseded framing)\n\n" + "\n\n".join(x_cards()),
                        "## 4. The demand problem\n\n" + "\n\n".join([card_D1(D), card_D2(D), card_D3(D), card_D4(D),
                                                                      card_D5(D), card_D6(D), card_D7(D), card_D8(D),
                                                                      card_D9(D)]),
                        sec_campaign()] + ([other_repository()["text"]] if other_repository()["text"] else []) +
                       [sec_not_shown(D), sec_runs(D)]) + "\n"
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
