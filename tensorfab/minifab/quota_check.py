"""
quota_check — phase RQ step 2: around the rule's own release plan, does either slope method predict which way profit
moves when one shift's release quota changes by one lot?

Pre-registered 2026-11-15 before this ran (publication plan §2.11.2 item 8). Setting: the 11 campaign patterns at
W = 14; base rule = the campaign's best rule per pattern; its dispatch kept, its release gate replaced by a plan of
lots per shift (`release.py`, allowance from each shift's first tick). Base plan q0 = the rule's own step-1 starts per
shift. Nudges: q0 + e_k and q0 - e_k for every shift k (the second only where q0[k] >= 1), each replayed exactly.

  A  `DiffQuota`: d profit / d q at q0, the rule inside the differentiable sim (relaxed lots tests)
  B  `perturbation_grad`: 256 antithetic pairs, sigma = 1 lot per shift, seed 0, 512 exact runs

predicted change = direction x slope[k]; measured on the nudges that move the exact profit: sign agreement against the
majority-sign bar, rank correlation; per pattern and pooled. Wall time of one slope estimate, each method, warm.

  C0 (gate)  the reference sim reproduces the q0 plan's tensor profit to 1e-6 $ on all 11 patterns
  Q1         q0's profit is within $200 of the best rule's on >= 9 of 11 (0.75; 4 patterns seen in smoke tests)
  KA (kill)  A's pooled sign agreement >= the majority bar + 5 points (0.4)
  KB (kill)  B's pooled sign agreement >= the majority bar + 5 points (0.6)
  Q2         >= 80% of nudges move the exact profit (0.7)
  Q3         the median |profit change| of a one-lot nudge is <= $100 (0.6)
  Q4         B's pooled agreement >= A's (0.6)

Decisions: KA and KB fail -> stop, the plan's slope is not predictable by either method. KB holds, KA fails -> the
optimisation test (registered separately) uses B. KA holds -> both, compared at equal wall time. Report to the user
before any optimisation either way.

    python -m tensorfab.minifab.quota_check          # ~3 min, alone
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_probe import flip_stats  # noqa: E402
from tensorfab.minifab.release import (SPREAD, DiffQuota, QuotaRunner, allowed_table, perturbation_grad,  # noqa: E402
                                       reference_quota, rule_plan)

N_PAIRS, SIGMA, SEED = 256, 1.0, 0


def best_rule(P: str, W: int):
    from tensorfab.minifab import campaign as C
    L = C.load_ledger()["steps"]
    g = L[f"F-g{W}" if P == "ALTERNATING_92" else f"S-{P}-g"]["run"]
    m = json.loads((RUNS_DIR / g / "metrics.json").read_text())
    return m["best_rule"], float(m["best_rule_profit"])


def main() -> int:
    from tensorfab.minifab import campaign as C
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", default=list(C.ALL_SWEEP))
    ap.add_argument("--warmup", type=int, default=14)
    args = ap.parse_args()
    with Run("minifab_quota_check", params={**vars(args), "n_pairs": N_PAIRS, "sigma": SIGMA, "seed": SEED,
                                            "spread": SPREAD},
             note="phase RQ step 2: do the release-plan slopes (A differentiable rule, B perturbation) predict "
                  "one-lot nudges? (pre-registered, plan §2.11.2 item 8)") as run, LoadMonitor() as lm:
        out: Dict[str, Any] = {}
        pool = {"A": ([], []), "B": ([], [])}
        all_act, c0_bad = [], []
        for P in args.patterns:
            name, rule_profit = best_rule(P, args.warmup)
            cfg = make_demand_config(P, warmup_shifts=args.warmup)
            pb = Problem(cfg)
            S = pb.spec.shift_ticks
            runner = QuotaRunner(pb, name)
            q0 = rule_plan(pb, name)
            nS = q0.shape[0]
            base = float(runner.profit(allowed_table(q0, S))[0])
            ref, _, _ = reference_quota(cfg, name, allowed_table(q0, S)[0], pb.t_s)
            if abs(ref - base) > 1e-6:
                c0_bad.append(f"{P}: reference ${ref:,.4f} vs tensor ${base:,.4f}")
            ks, ds = [], []
            for k in range(nS):
                for d in (1, -1):
                    if d < 0 and q0[k] < 1:
                        continue
                    ks.append(k)
                    ds.append(d)
            ks, ds = np.array(ks), np.array(ds, dtype=np.float64)
            plans = np.repeat(q0[None, :], len(ks), axis=0)
            plans[np.arange(len(ks)), ks] += ds
            act = runner.profit(allowed_table(plans, S)) - base

            dq = DiffQuota(pb, name)
            dq.value_and_grad(q0)                                   # compile
            t0 = time.perf_counter()
            pA, gA = dq.value_and_grad(q0)
            gA = np.asarray(jax.block_until_ready(gA), np.float64)[0]
            tA = time.perf_counter() - t0
            perturbation_grad(runner, q0, N_PAIRS, SIGMA, SEED + 1000)  # compile the batch shape
            t0 = time.perf_counter()
            gB = perturbation_grad(runner, q0, N_PAIRS, SIGMA, SEED)["grad"]
            tB = time.perf_counter() - t0
            predA, predB = ds * gA[ks], ds * gB[ks]
            stA, stB = flip_stats(predA, act), flip_stats(predB, act)
            for k_, pr in (("A", predA), ("B", predB)):
                pool[k_][0].append(pr)
                pool[k_][1].append(act)
            all_act.append(act)
            out[P] = {"base_rule": name, "rule_profit": rule_profit, "plan_profit": base, "reference": ref,
                      "plan": q0.tolist(), "plan_total": float(q0.sum()), "n_nudges": int(len(ks)),
                      "moved": int((np.abs(act) > 1e-6).sum()), "median_abs_change": float(np.median(np.abs(act))),
                      "A": stA, "B": stB, "time_A_s": tA, "time_B_s": tB,
                      "grad_A_norm": float(np.linalg.norm(gA)), "grad_B_norm": float(np.linalg.norm(gB))}
            run.save_series(**{f"{P}_k": ks, f"{P}_d": ds, f"{P}_act": act, f"{P}_gA": gA, f"{P}_gB": gB})
            run.log(f"{P:<16} {name:<24} rule ${rule_profit:,.0f}, its plan ${base:,.0f} (reference ${ref:,.0f}); "
                    f"{len(ks)} nudges, {out[P]['moved']} move profit, median |change| ${out[P]['median_abs_change']:,.1f}; "
                    f"A {stA['agree']:.1%}, B {stB['agree']:.1%}, bar {stA['bar']:.1%}; rho A {stA['rho']:+.2f}, "
                    f"B {stB['rho']:+.2f}; one slope: A {tA:.2f} s, B {tB:.2f} s")
        pooled = {k: flip_stats(np.concatenate(v[0]), np.concatenate(v[1])) for k, v in pool.items()}
        acts = np.concatenate(all_act)
        within = sum(abs(r["plan_profit"] - r["rule_profit"]) <= 200 for r in out.values())
        v = {"C0": not c0_bad, "C0_failures": c0_bad, "Q1": within >= 9, "Q1_count": int(within),
             "KA": pooled["A"]["agree"] >= pooled["A"]["bar"] + 0.05,
             "KB": pooled["B"]["agree"] >= pooled["B"]["bar"] + 0.05,
             "Q2": float(np.mean(np.abs(acts) > 1e-6)) >= 0.8, "Q2_share": float(np.mean(np.abs(acts) > 1e-6)),
             "Q3": float(np.median(np.abs(acts))) <= 100.0, "Q3_median": float(np.median(np.abs(acts))),
             "Q4": pooled["B"]["agree"] >= pooled["A"]["agree"]}
        run.set_metrics(patterns=out, pooled=pooled, verdict=v, load=lm.summary(),
                        time_A_s=float(np.median([r["time_A_s"] for r in out.values()])),
                        time_B_s=float(np.median([r["time_B_s"] for r in out.values()])))
        for k_ in ("A", "B"):
            run.log(f"POOLED {k_}: {pooled[k_]['moved']} nudges that move profit, agree {pooled[k_]['agree']:.1%}, bar "
                    f"{pooled[k_]['bar']:.1%}, rho {pooled[k_]['rho']:+.2f}")
        run.log(f"verdict {v}; load {lm.summary()}")
        run.headline(f"release-plan slopes, {len(out)} patterns: A (differentiable rule) {pooled['A']['agree']:.1%}, "
                     f"B (perturbation) {pooled['B']['agree']:.1%}, bar {pooled['A']['bar']:.1%}; KA "
                     f"{'held' if v['KA'] else 'FAILED'}, KB {'held' if v['KB'] else 'FAILED'}; C0 "
                     f"{'held' if v['C0'] else 'FAILED'}")
    return 0 if not c0_bad else 1


if __name__ == "__main__":
    sys.exit(main())
