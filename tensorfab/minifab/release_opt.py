"""
release_opt — phase RO: optimise the release plan (lots per shift; a rule dispatches) with slope A, against an exact
local search over the same timing moves, the best rule, the campaign's gradient and CP-SAT from the rule.

Pre-registered 2026-11-15 before any RO run (publication plan §2.11.2 item 9). Both methods start from the rule's own
plan q0 (`release.rule_plan`), keep the total released fixed (the fair re-test, item 8a, showed the rule's total is
already right and slope A informative only for timing), keep the best plan seen, and get the same wall-clock budget
per pattern (compilation done before the clock starts, and reported).

  RA  projected gradient ascent with slope A (`release.DiffQuota`): Adam on q [8 rows: q0, and q0 + 7 zero-sum
      Gaussian perturbations, sigma 1 lot, seed 0], each step's gradient made zero-sum (total fixed), q clipped at 0
      and rescaled to q0's total. Every step's forward profit is exact (the differentiable rule's forward pass is the
      rule); the best row seen is kept and re-scored exactly at the end. Step size from calibration (below).
  LS  steepest-ascent local search, exact: every one-lot move between neighbouring shifts (as the re-test) is scored
      in one batch (padded to a fixed size, so it compiles once); take the best if it improves, repeat until none does
      or the budget runs out.

Calibration (`--calibrate`): RA at step sizes 0.1, 0.3 and 1.0 lots on ALTERNATING_92, PEAK_120 and RANDOM_1 at W = 10
(an opening state the test does not use), 60 s each; chosen = the highest total of final profits, ties within $1 to the
smaller step. Test: the 11 campaign patterns at W = 14, BUDGET s each method.

    python -m tensorfab.minifab.release_opt --calibrate           # ~10 min, alone
    python -m tensorfab.minifab.release_opt --lr <chosen>         # ~50 min, alone
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.release import (SPREAD, DiffQuota, QuotaRunner, allowed_table, reference_quota,  # noqa: E402
                                       rule_plan)

BUDGET = 120.0
CAL_BUDGET = 60.0
CAL_LRS = [0.1, 0.3, 1.0]
CAL_PATTERNS = ["ALTERNATING_92", "PEAK_120", "RANDOM_1"]
CAL_W = 10
ROWS, SIGMA0, SEED = 8, 1.0, 0
CHECKPOINTS = (15.0, 30.0, 60.0, 120.0)


def best_rule_at(P: str, W: int) -> Tuple[str, float]:
    """The best of the 768 rules at this opening state (the campaign's choice at W = 14; searched afresh otherwise)."""
    from tensorfab.minifab import campaign as C
    L = C.load_ledger()["steps"]
    sid = f"F-g{W}" if P == "ALTERNATING_92" else (f"S-{P}-g" if W == C.SWEEP_W else None)
    if sid and L.get(sid, {}).get("run"):
        m = json.loads((RUNS_DIR / L[sid]["run"] / "metrics.json").read_text())
        return m["best_rule"], float(m["best_rule_profit"])
    from tensorfab.minifab.demand_probe import DISPATCH_FULL, grid_eval
    pb = Problem(make_demand_config(P, warmup_shifts=W))
    rules = grid_eval(pb, DISPATCH_FULL)
    name = max(rules, key=lambda n: rules[n]["profit"])
    return name, float(rules[name]["profit"])


def fix_total(Q: np.ndarray, total: float) -> np.ndarray:
    Q = np.maximum(Q, 0.0)
    return Q * (total / np.maximum(Q.sum(axis=1, keepdims=True), 1e-12))


def at_times(hist: List[Tuple[float, float]], f0: float) -> Dict[str, float]:
    out = {}
    for c in CHECKPOINTS:
        vals = [f for t, f in hist if t <= c]
        out[f"{c:g}s"] = max(vals) if vals else f0
    return out


def run_ra(pb: Problem, name: str, q0: np.ndarray, lr: float, budget: float) -> Dict[str, Any]:
    dq = DiffQuota(pb, name)
    rng = np.random.default_rng(SEED)
    total = float(q0.sum())
    noise = rng.normal(0, SIGMA0, (ROWS - 1, q0.size))
    Q = np.vstack([q0[None], q0[None] + noise - noise.mean(axis=1, keepdims=True)])
    Q = fix_total(Q, total)
    tc = time.perf_counter()
    jax.block_until_ready(dq.value_and_grad(Q))                          # compile, before the clock
    compile_s = time.perf_counter() - tc
    m, v = np.zeros_like(Q), np.zeros_like(Q)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_f, best_q, hist, step = -np.inf, q0.copy(), [], 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < budget:
        p, g = dq.value_and_grad(Q)
        p, g = np.asarray(p, np.float64), np.asarray(g, np.float64)
        j = int(p.argmax())
        if p[j] > best_f:
            best_f, best_q = float(p[j]), Q[j].copy()
        hist.append((time.perf_counter() - t0, best_f))
        g = g - g.mean(axis=1, keepdims=True)                             # the total stays fixed
        step += 1
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        Q = fix_total(Q + lr * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps), total)
    return {"q": best_q, "f_graph": best_f, "steps": step, "compile_s": compile_s, "hist": hist,
            "wall_s": time.perf_counter() - t0}


def run_ls(runner: QuotaRunner, q0: np.ndarray, budget: float) -> Dict[str, Any]:
    S = runner.pb.spec.shift_ticks
    nmax = 2 * (q0.size - 1)

    def moves(q):
        out = []
        for k in range(q.size - 1):
            if q[k] >= 1:
                p = q.copy(); p[k] -= 1; p[k + 1] += 1; out.append(p)
            if q[k + 1] >= 1:
                p = q.copy(); p[k] += 1; p[k + 1] -= 1; out.append(p)
        return out

    def score(plans):
        n = len(plans)
        pad = plans + [plans[0]] * (nmax - n)
        return runner.profit(allowed_table(np.stack(pad), S))[:n]

    tc = time.perf_counter()
    score(moves(q0))                                                     # compile, before the clock
    compile_s = time.perf_counter() - tc
    q = q0.copy()
    f = float(runner.profit(allowed_table(q, S))[0])
    hist, it, converged = [(0.0, f)], 0, False
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < budget:
        mv = moves(q)
        prof = score(mv)
        j = int(prof.argmax())
        if prof[j] <= f + 1e-9:
            converged = True
            break
        q, f = mv[j], float(prof[j])
        it += 1
        hist.append((time.perf_counter() - t0, f))
    return {"q": q, "f": f, "steps": it, "converged": converged, "compile_s": compile_s, "hist": hist,
            "wall_s": time.perf_counter() - t0}


def calibrate(run) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    tot = {lr: 0.0 for lr in CAL_LRS}
    for P in CAL_PATTERNS:
        name, rp = best_rule_at(P, CAL_W)
        pb = Problem(make_demand_config(P, warmup_shifts=CAL_W))
        runner = QuotaRunner(pb, name)
        q0 = rule_plan(pb, name)
        f0 = float(runner.profit(allowed_table(q0, pb.spec.shift_ticks))[0])
        out[P] = {"rule": name, "rule_profit": rp, "plan_profit": f0, "lr": {}}
        for lr in CAL_LRS:
            r = run_ra(pb, name, q0, lr, CAL_BUDGET)
            f = float(runner.profit(allowed_table(r["q"], pb.spec.shift_ticks))[0])
            tot[lr] += f
            out[P]["lr"][str(lr)] = {"final": f, "steps": r["steps"], "compile_s": r["compile_s"]}
            run.log(f"calibration {P:<15} W={CAL_W} lr {lr:<4} final ${f:,.2f} (plan ${f0:,.2f}, rule ${rp:,.2f}); "
                    f"{r['steps']} steps")
    best = max(tot.values())
    chosen = min(lr for lr, v in tot.items() if v >= best - 1.0)
    return {"patterns": out, "totals": {str(k): v for k, v in tot.items()}, "chosen_lr": chosen}


def main() -> int:
    from tensorfab.minifab import campaign as C
    from tensorfab.minifab import experiment_register as ER
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--patterns", nargs="+", default=list(C.ALL_SWEEP))
    args = ap.parse_args()
    if args.calibrate:
        with Run("minifab_release_opt", params={"calibrate": True, "lrs": CAL_LRS, "patterns": CAL_PATTERNS,
                                                "warmup": CAL_W, "budget": CAL_BUDGET, "rows": ROWS, "sigma0": SIGMA0,
                                                "seed": SEED, "spread": SPREAD},
                 note="phase RO calibration: slope-A step size on W = 10 (pre-registered, plan §2.11.2 item 9)") as run, \
                LoadMonitor() as lm:
            c = calibrate(run)
            run.set_metrics(**c, load=lm.summary())
            run.headline(f"RO calibration: totals " + ", ".join(f"lr {k} ${v:,.0f}" for k, v in c["totals"].items())
                         + f"; chosen lr {c['chosen_lr']}")
        return 0
    if args.lr is None:
        ap.error("--lr is required for the test (the calibration's choice)")
    rows = {r["P"]: r for r in ER.glance_data(ER.sweep_data()) if r["W"] == C.SWEEP_W}
    with Run("minifab_release_opt", params={"calibrate": False, "lr": args.lr, "budget": args.budget,
                                            "patterns": args.patterns, "warmup": C.SWEEP_W, "rows": ROWS,
                                            "sigma0": SIGMA0, "seed": SEED, "spread": SPREAD},
             note="phase RO test: release plan by slope A vs exact local search, against the rule, the campaign's "
                  "gradient and CP-SAT (pre-registered, plan §2.11.2 item 9)") as run, LoadMonitor() as lm:
        out: Dict[str, Any] = {}
        bad: List[str] = []
        for P in args.patterns:
            name, rp = best_rule_at(P, C.SWEEP_W)
            cfg = make_demand_config(P, warmup_shifts=C.SWEEP_W)
            pb = Problem(cfg)
            S = pb.spec.shift_ticks
            runner = QuotaRunner(pb, name)
            q0 = rule_plan(pb, name)
            f0 = float(runner.profit(allowed_table(q0, S))[0])
            ra = run_ra(pb, name, q0, args.lr, args.budget)
            ls = run_ls(runner, q0, args.budget)
            f_ra = float(runner.profit(allowed_table(ra["q"], S))[0])
            ref_ra, _, _ = reference_quota(cfg, name, allowed_table(ra["q"], S)[0], pb.t_s)
            ref_ls, _, _ = reference_quota(cfg, name, allowed_table(ls["q"], S)[0], pb.t_s)
            if abs(ref_ra - f_ra) > 1e-6 or abs(ref_ls - ls["f"]) > 1e-6:
                bad.append(f"{P}: RA ${f_ra:,.4f} vs ref ${ref_ra:,.4f}; LS ${ls['f']:,.4f} vs ref ${ref_ls:,.4f}")
            g = rows[P]
            out[P] = {"rule": name, "rule_profit": rp, "plan_profit": f0, "RA": f_ra, "LS": ls["f"],
                      "RA_graph": ra["f_graph"], "RA_steps": ra["steps"], "LS_moves": ls["steps"],
                      "LS_converged": ls["converged"], "RA_compile_s": ra["compile_s"], "LS_compile_s": ls["compile_s"],
                      "RA_wall_s": ra["wall_s"], "LS_wall_s": ls["wall_s"],
                      "RA_at": at_times(ra["hist"], f0), "LS_at": at_times(ls["hist"], f0),
                      "g3": g["g3"], "g10": g["g10"], "cp": g["cp_final"], "hyb": g["hyb"], "lp": g["lp"],
                      "q0": q0.tolist(), "q_RA": ra["q"].tolist(), "q_LS": ls["q"].tolist()}
            run.save_series(**{f"{P}_RA_hist": np.array(ra["hist"]), f"{P}_LS_hist": np.array(ls["hist"])})
            run.log(f"{P:<16} rule ${rp:,.0f}, its plan ${f0:,.0f}; RA ${f_ra:,.0f} ({ra['steps']} steps), LS "
                    f"${ls['f']:,.0f} ({ls['steps']} moves{', converged' if ls['converged'] else ''}); old g3 "
                    f"${g['g3']:,.0f}, CP-SAT ${g['cp_final']:,.0f}, LP ${g['lp']:,.0f}")
        R = out.values()
        better = lambda r: max(r["RA"], r["LS"])
        v = {"O0": not bad, "O0_failures": bad,
             "O1": sum(r["LS"] > r["rule_profit"] for r in R) >= 10, "O1_count": sum(r["LS"] > r["rule_profit"] for r in R),
             "O2": sum(r["RA"] >= r["LS"] for r in R) >= 6, "O2_count": sum(r["RA"] >= r["LS"] for r in R),
             "O3": sum(r["RA"] > r["rule_profit"] for r in R) >= 9, "O3_count": sum(r["RA"] > r["rule_profit"] for r in R),
             "O4": sum(better(r) > r["g3"] for r in R) >= 9, "O4_count": sum(better(r) > r["g3"] for r in R),
             "O5": sum(better(r) > r["cp"] for r in R) >= 4, "O5_count": sum(better(r) > r["cp"] for r in R),
             "O6_median_gain": float(np.median([better(r) - r["rule_profit"] for r in R])),
             "O6": float(np.median([better(r) - r["rule_profit"] for r in R])) <= 150.0}
        run.set_metrics(patterns=out, verdict=v, load=lm.summary())
        run.log(f"verdict {v}; load {lm.summary()}")
        run.headline(f"release plan, {len(out)} patterns, {args.budget:.0f} s each: slope A ≥ local search on "
                     f"{v['O2_count']}; beats the rule: A {v['O3_count']}, LS {v['O1_count']}; best of the two beats the "
                     f"old g3 on {v['O4_count']}, CP-SAT on {v['O5_count']}; median gain over the rule "
                     f"{signed(v['O6_median_gain'])}; O0 {'held' if not bad else 'FAILED'}")
    return 0 if not bad else 1


def signed(x: float) -> str:
    return ("+" if x >= 0 else "−") + f"${abs(x):,.0f}"


if __name__ == "__main__":
    sys.exit(main())
