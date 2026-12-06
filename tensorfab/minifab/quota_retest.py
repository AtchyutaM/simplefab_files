"""
quota_retest — phase RQ step 2, the fair re-test: do the release-plan slopes predict TIMING moves (one lot moved
between neighbouring shifts, the total released unchanged)?

Why: step 2 (`quota_check.py`, run 20261115-114423) nudged one shift by ±1 lot, which changes the total released; the
rule's total is already right, so 91% of nudges lost money and no slope could pass (design error, register §5.16).
Pre-registered 2026-11-15 after seeing that result and before this ran (publication plan §2.11.2 item 8a); the design
below was chosen knowing that the rule's plan is a local optimum for total changes and may be one for timing too.

Moves: for neighbouring shifts k, k+1, "later" = one lot from k to k+1 (needs q[k] >= 1), "earlier" = one lot from k+1
to k (needs q[k+1] >= 1). A slope g predicts a move v's change as g . v. Each move is replayed exactly.
Bases: q0 = the rule's own plan; and 2 scrambled plans per pattern = q0 with 20 random one-lot moves of up to 4
shifts (seeds 1, 2), same total, not at an optimum. Slopes A (`DiffQuota`) and B (`perturbation_grad`, 256 antithetic
pairs, sigma 1, seed 0) are recomputed at every base. 11 patterns, W = 14.

  M1  at q0, for every k where both moves are possible: does the slope pick the better of the two (sign of
      g . (later - earlier) against the sign of the exact difference)? Bar: always picking the more often better one.
      Fair at an optimum: even when both moves lose, one loses less.
  M2  at the scrambled plans: sign agreement of each move's predicted change with its exact change, against the
      majority-sign bar.

  C0 (gate)  every base plan's tensor profit equals the reference's (to 1e-6 $)
  TA (kill)  slope A's pooled M2 agreement >= bar + 5 points (0.5)
  TB (kill)  slope B's pooled M2 agreement >= bar + 5 points (0.6)
  R1         slope A's pooled M1 agreement >= bar + 5 points (0.35)
  R2         slope B's pooled M1 agreement >= bar + 5 points (0.4)
  R3         fewer than 10% of the timing moves at q0 improve profit (0.6)

Decisions: TA and TB fail -> stop, neither slope guides the release plan. Either holds -> propose an optimisation test
(registered separately, after the user's go-ahead) with the passing slope(s); R1/R2 and R3 say what to expect from q0.

    python -m tensorfab.minifab.quota_retest          # ~2 min, alone
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Dict, List

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_probe import flip_stats  # noqa: E402
from tensorfab.minifab.quota_check import best_rule  # noqa: E402
from tensorfab.minifab.release import (SPREAD, DiffQuota, QuotaRunner, allowed_table, perturbation_grad,  # noqa: E402
                                       reference_quota, rule_plan)

N_PAIRS, SIGMA, SEED = 256, 1.0, 0
N_SCRAMBLE, SCRAMBLE_MOVES, SCRAMBLE_REACH = 2, 20, 4


def scramble(q0: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = q0.copy()
    for _ in range(SCRAMBLE_MOVES):
        i = int(rng.choice(np.nonzero(q >= 1)[0]))
        j = int(np.clip(i + rng.choice([d for d in range(-SCRAMBLE_REACH, SCRAMBLE_REACH + 1) if d]), 0, q.size - 1))
        if j != i:
            q[i] -= 1
            q[j] += 1
    return q


def timing_moves(q: np.ndarray):
    """(kind 0 = later / 1 = earlier, k, plan) for every feasible one-lot move between shifts k and k+1."""
    out = []
    for k in range(q.size - 1):
        if q[k] >= 1:
            p = q.copy(); p[k] -= 1; p[k + 1] += 1
            out.append((0, k, p))
        if q[k + 1] >= 1:
            p = q.copy(); p[k] += 1; p[k + 1] -= 1
            out.append((1, k, p))
    return out


def pairwise(kinds, ks, pred, act) -> Dict[str, Any]:
    """M1: for each k with both moves, does sign(pred_later - pred_earlier) match sign(act_later - act_earlier)?"""
    ps, acs = [], []
    for k in np.unique(ks):
        a = np.nonzero((ks == k) & (kinds == 0))[0]
        b = np.nonzero((ks == k) & (kinds == 1))[0]
        if len(a) and len(b):
            ps.append(pred[a[0]] - pred[b[0]])
            acs.append(act[a[0]] - act[b[0]])
    return {"p": np.array(ps), "a": np.array(acs)}


def main() -> int:
    from tensorfab.minifab import campaign as C
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", default=list(C.ALL_SWEEP))
    ap.add_argument("--warmup", type=int, default=14)
    args = ap.parse_args()
    with Run("minifab_quota_retest", params={**vars(args), "n_pairs": N_PAIRS, "sigma": SIGMA, "seed": SEED,
                                             "spread": SPREAD, "n_scramble": N_SCRAMBLE, "scramble_moves": SCRAMBLE_MOVES,
                                             "scramble_reach": SCRAMBLE_REACH},
             note="phase RQ fair re-test: do the release-plan slopes predict timing moves at a fixed total? "
                  "(pre-registered, plan §2.11.2 item 8a)") as run, LoadMonitor() as lm:
        out: Dict[str, Any] = {}
        pool: Dict[str, Dict[str, List[np.ndarray]]] = {f"{m}{s}": {"p": [], "a": []}
                                                         for m in ("M1", "M2", "S0") for s in ("A", "B")}
        c0_bad, improving, n_q0_moves, best_gain = [], 0, 0, {}
        for P in args.patterns:
            t0 = time.perf_counter()
            name, rule_profit = best_rule(P, args.warmup)
            cfg = make_demand_config(P, warmup_shifts=args.warmup)
            pb = Problem(cfg)
            S = pb.spec.shift_ticks
            runner = QuotaRunner(pb, name)
            dq = DiffQuota(pb, name)
            q0 = rule_plan(pb, name)
            bases = [("q0", q0)] + [(f"scr{i}", scramble(q0, i)) for i in range(1, N_SCRAMBLE + 1)]
            rec: Dict[str, Any] = {"base_rule": name, "rule_profit": rule_profit, "bases": {}}
            for lab, q in bases:
                f0 = float(runner.profit(allowed_table(q, S))[0])
                ref, _, _ = reference_quota(cfg, name, allowed_table(q, S)[0], pb.t_s)
                if abs(ref - f0) > 1e-6:
                    c0_bad.append(f"{P} {lab}: reference ${ref:,.4f} vs tensor ${f0:,.4f}")
                mv = timing_moves(q)
                kinds = np.array([m[0] for m in mv])
                ks = np.array([m[1] for m in mv])
                act = runner.profit(allowed_table(np.stack([m[2] for m in mv]), S)) - f0
                _, gA = dq.value_and_grad(q)
                gA = np.asarray(jax.block_until_ready(gA), np.float64)[0]
                gB = perturbation_grad(runner, q, N_PAIRS, SIGMA, SEED)["grad"]
                vec = lambda g: np.where(kinds == 0, g[ks + 1] - g[ks], g[ks] - g[ks + 1])
                preds = {"A": vec(gA), "B": vec(gB)}
                b = {"profit": f0, "total": float(q.sum()), "n_moves": len(mv),
                     "moved": int((np.abs(act) > 1e-6).sum()), "improving": int((act > 1e-6).sum()),
                     "best_move": float(act.max()), "median_abs_change": float(np.median(np.abs(act)))}
                for s, pr in preds.items():
                    pw = pairwise(kinds, ks, pr, act)
                    b[f"M1{s}"] = flip_stats(pw["p"], pw["a"])
                    b[f"sign{s}"] = flip_stats(pr, act)
                    if lab == "q0":
                        pool[f"M1{s}"]["p"].append(pw["p"]); pool[f"M1{s}"]["a"].append(pw["a"])
                        pool[f"S0{s}"]["p"].append(pr); pool[f"S0{s}"]["a"].append(act)
                    else:
                        pool[f"M2{s}"]["p"].append(pr); pool[f"M2{s}"]["a"].append(act)
                if lab == "q0":
                    improving += b["improving"]
                    n_q0_moves += len(mv)
                    best_gain[P] = b["best_move"]
                rec["bases"][lab] = b
                run.save_series(**{f"{P}_{lab}_kind": kinds, f"{P}_{lab}_k": ks, f"{P}_{lab}_act": act,
                                   f"{P}_{lab}_gA": gA, f"{P}_{lab}_gB": gB, f"{P}_{lab}_q": q})
            out[P] = rec
            q0b = rec["bases"]["q0"]
            sc = [rec["bases"][f"scr{i}"] for i in range(1, N_SCRAMBLE + 1)]
            run.log(f"{P:<16} q0 ${q0b['profit']:,.0f}: {q0b['n_moves']} timing moves, {q0b['improving']} improve (best "
                    f"{q0b['best_move']:+,.1f}); M1 A {q0b['M1A']['agree']:.0%} B {q0b['M1B']['agree']:.0%} (bar "
                    f"{q0b['M1A']['bar']:.0%}); scrambled ${sc[0]['profit']:,.0f}/${sc[1]['profit']:,.0f}: M2 A "
                    + "/".join(f"{x['signA']['agree']:.0%}" for x in sc) + " B "
                    + "/".join(f"{x['signB']['agree']:.0%}" for x in sc) + " bar "
                    + "/".join(f"{x['signA']['bar']:.0%}" for x in sc) + f"; {time.perf_counter() - t0:.0f}s")
        pooled = {k: flip_stats(np.concatenate(v["p"]), np.concatenate(v["a"])) for k, v in pool.items()}
        ok = lambda k: pooled[k]["agree"] >= pooled[k]["bar"] + 0.05
        v = {"C0": not c0_bad, "C0_failures": c0_bad, "TA": ok("M2A"), "TB": ok("M2B"), "R1": ok("M1A"),
             "R2": ok("M1B"), "R3": improving / max(n_q0_moves, 1) < 0.10, "R3_share": improving / max(n_q0_moves, 1),
             "R3_improving": int(improving), "R3_moves": int(n_q0_moves)}
        run.set_metrics(patterns=out, pooled=pooled, verdict=v, best_gain_at_q0=best_gain, load=lm.summary())
        for k in ("M1A", "M1B", "M2A", "M2B", "S0A", "S0B"):
            run.log(f"POOLED {k}: n {pooled[k]['moved']}, agree {pooled[k]['agree']:.1%}, bar {pooled[k]['bar']:.1%}, "
                    f"rho {pooled[k]['rho']:+.2f}")
        run.log(f"verdict {v}; load {lm.summary()}")
        run.headline(f"fair re-test (timing moves, fixed total), {len(out)} patterns: scrambled plans A "
                     f"{pooled['M2A']['agree']:.1%} / B {pooled['M2B']['agree']:.1%} vs bar {pooled['M2A']['bar']:.1%}; "
                     f"at the rule's plan, picking the better move A {pooled['M1A']['agree']:.1%} / B "
                     f"{pooled['M1B']['agree']:.1%} vs bar {pooled['M1A']['bar']:.1%}; {improving} of {n_q0_moves} moves "
                     f"at the rule's plan improve; TA {'held' if v['TA'] else 'FAILED'}, TB {'held' if v['TB'] else 'FAILED'}")
    return 0 if not c0_bad else 1


if __name__ == "__main__":
    sys.exit(main())
