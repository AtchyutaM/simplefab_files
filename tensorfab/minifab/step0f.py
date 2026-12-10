"""
step0f — agent Step 0f: which half of the decision matters, release or dispatch? (pre-registered in the publication
plan §3.5.13 on 2026-12-09, before this file ran.)

Rolling re-selection (Step 0c's method, run in the agent environment): at every shift start, score every choice in a
choice space from the current state to the month's end with no foresight (future failures removed, repairs at their
expected length, the order book and demand as known), switch if the best beats the current one by more than $0.01.
Three choice spaces, everything they do not choose fixed at F (the pattern's best fixed rule, phase RO):

  R   release only    the 64 gate settings (look-ahead x WIP cap); dispatch fixed at F's
  D   dispatch only   the 12 dispatch rules (priority x min batch x campaign); gate fixed at F's
  RD  both            the 768 rules (= Step 0c on the machine-disruption scenarios)

on Step 0b's 66 scenarios (11 patterns x D1 seeds 0,1, D2 seeds 0,1, Q1 seed 0, Q2 seed 0).
Controls: SF-C1 RD == Step 0c's MPC on the 44 machine scenarios; SF-C2 every arm's realised schedule replays in the
reference simulator; SF-C3 F == Step 0b's F. All to 1e-6.

    python -m tensorfab.minifab.step0f --smoke       # plumbing + timing, UNIFORM (not a test pattern)
    python -m tensorfab.minifab.step0f               # the registered run, alone
    python -m tensorfab.minifab.step0f --analyze <run_id>   # score a partial run (stop rule)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing, rolling  # noqa: E402
from tensorfab.minifab.choices import preset  # noqa: E402
from tensorfab.minifab.step0 import RO_RUN  # noqa: E402

STEP0B_RUN = "20261206-012401_minifab_step0b"
STEP0C_RUN = "20261206-031055_minifab_step0c"
CONDS = [("D1", 0), ("D1", 1), ("D2", 0), ("D2", 1), ("Q1", 0), ("Q2", 0)]
ARMS = {"R": "release_only", "D": "dispatch_only", "RD": "A0"}
ELIGIBLE = 0.001          # shares are computed where RD - F >= 0.1% of the LP bound (as Step 0c)
TOL = 1e-6
SHIFTS = Timing(every_shifts=1, on_events=False, latency_ticks=0)


def one(P: str, cond: str, seed: int, f_rule: str, log) -> Dict[str, Any]:
    env = AgentEnv(P, cond=cond, seed=seed)
    out: Dict[str, Any] = {}
    a0 = preset(env.spec, "A0", base=f_rule)
    es = env.reset(1, a0, Timing(every_shifts=56, on_events=False))
    es, _ = env.step(es, a0.action_for(f_rule)[None])
    out["F"] = float(env.profit(es)[0])
    out["F_ref"] = env.reference_profit(es, 0)
    for arm, name in ARMS.items():
        space = preset(env.spec, name, base=f_rule)
        t0 = time.perf_counter()
        r = rolling(env, space, space.action_for(f_rule), timing=SHIFTS)
        ref = env.reference_profit(r["env_state"], 0)
        labels = [space.values(a) for _, a in r["seq"]]
        out[arm] = {"profit": r["profit"], "ref": ref, "c_ref": abs(ref - r["profit"]), "switches": r["switches"],
                    "decision_s": r["decision_s"], "wall_s": round(time.perf_counter() - t0, 1),
                    "n_choices": space.n_choices, "seq": labels}
    log(f"  {P} {cond} seed {seed}: F {out['F']:.2f}  R {out['R']['profit'] - out['F']:+.2f}  "
        f"D {out['D']['profit'] - out['F']:+.2f}  RD {out['RD']['profit'] - out['F']:+.2f}  "
        f"({out['R']['wall_s'] + out['D']['wall_s'] + out['RD']['wall_s']:.0f} s)")
    return out


def score(res: Dict[str, Any], lp: Dict[str, float]) -> Dict[str, Any]:
    b = json.loads((RUNS_DIR / STEP0B_RUN / "metrics.json").read_text())["results"]
    c = json.loads((RUNS_DIR / STEP0C_RUN / "metrics.json").read_text())["results"]
    rows = []
    for key, r in res.items():
        P, cond, _ = key.split("|")
        g = {arm: (r[arm]["profit"] - r["F"]) / lp[P] for arm in ARMS}
        elig = g["RD"] >= ELIGIBLE
        rows.append({"key": key, "cond": cond, "group": "machine" if cond in ("D1", "D2") else "demand",
                     "gain_R": g["R"], "gain_D": g["D"], "gain_RD": g["RD"], "eligible": elig,
                     "share_R": g["R"] / g["RD"] if elig else None, "share_D": g["D"] / g["RD"] if elig else None})
    med = lambda xs: float(np.median(xs)) if xs else None
    sh = lambda grp, arm: [x[f"share_{arm}"] for x in rows if x["eligible"] and (grp is None or x["group"] == grp)]
    c1 = [abs(r["RD"]["profit"] - c[k]["MPC"]) for k, r in res.items() if k in c]
    c2 = max(max(r[a]["c_ref"] for a in ARMS) for r in res.values())
    c2 = max(c2, max(abs(r["F_ref"] - r["F"]) for r in res.values()))
    c3 = [abs(r["F"] - b[k]["F"]) for k, r in res.items() if k in b]
    mR, mD = med(sh("machine", "R")), med(sh("machine", "D"))
    dR = med(sh("demand", "R"))
    allR = med(sh(None, "R"))
    meanR = float(np.mean([x["gain_R"] for x in rows])) if rows else None
    pred = {
        "SF1": {"text": "on machine disruptions, D captures a larger median share of RD's gain than R", "p": 0.55,
                "value": {"R": mR, "D": mD}, "held": mR is not None and mD is not None and mD > mR},
        "SF2": {"text": "on demand changes (Q1, Q2), R captures >= 50% of RD's gain (median share)", "p": 0.55,
                "value": dR, "held": dR is not None and dR >= 0.5},
        "SF3": {"text": "on machine disruptions, neither half alone captures >= 80% of RD's gain (median share)",
                "p": 0.50, "value": {"R": mR, "D": mD},
                "held": mR is not None and mD is not None and mR < 0.8 and mD < 0.8},
        "SF4": {"text": "R gains over F on average over all scenarios (mean > 0)", "p": 0.70, "value": meanR,
                "held": meanR is not None and meanR > 0},
    }
    rule = ("releases grow with dial A; design B becomes a level in part 2" if allR is not None and allR >= 0.5 else
            "releases stay at the 64 gate settings at every level" if allR is not None and allR < 0.25 else
            "design B tested once at A0 in part 1; dial A unchanged")
    by = {}
    for grp in ("machine", "demand"):
        for arm in ARMS:
            xs = [x[f"gain_{arm}"] for x in rows if x["group"] == grp]
            by[f"{grp}_{arm}"] = {"mean": float(np.mean(xs)) if xs else None, "median": med(xs), "n": len(xs)}
    return {"rows": rows, "predictions": pred, "SF-R1": {"overall_median_share_R": allR, "outcome": rule},
            "gain_by_group": by, "n_eligible": sum(x["eligible"] for x in rows),
            "controls": {"SF-C1_worst": max(c1) if c1 else None, "SF-C1_n": len(c1), "SF-C2_worst": c2,
                         "SF-C3_worst": max(c3) if c3 else None, "SF-C3_n": len(c3)},
            "status": "complete" if ((not c1 or max(c1) <= TOL) and c2 <= TOL and (not c3 or max(c3) <= TOL))
            else "CONTROL FAILED"}


def overlap(m: Dict[str, Any]) -> Dict[str, Any]:
    """Exploratory, computed after the run (not pre-registered): do the halves add up, and is the bigger space
    better? Per disruption group: scenarios where D (or R, or the better half) beats RD, scenarios where RD loses to
    F, and the median of share_R + share_D over eligible scenarios (1 = the halves partition RD's gain; above 1 =
    they overlap: either half gets much of the same gain)."""
    out: Dict[str, Any] = {}
    for grp in ("machine", "demand"):
        rs = [x for x in m["rows"] if x["group"] == grp]
        el = [x for x in rs if x["eligible"]]
        out[grp] = {"n": len(rs), "n_eligible": len(el),
                    "D_beats_RD": sum(x["gain_D"] > x["gain_RD"] for x in rs),
                    "R_beats_RD": sum(x["gain_R"] > x["gain_RD"] for x in rs),
                    "half_beats_RD": sum(max(x["gain_R"], x["gain_D"]) > x["gain_RD"] for x in rs),
                    "RD_loses_to_F": sum(x["gain_RD"] < 0 for x in rs),
                    "share_sum_median": float(np.median([x["share_R"] + x["share_D"] for x in el])) if el else None}
    res = m["results"].values()
    out["decision_s_median"] = {a: float(np.median([r[a]["decision_s"] for r in res])) for a in ARMS}
    out["switches_mean"] = {a: float(np.mean([r[a]["switches"] for r in res])) for a in ARMS}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", default=None, help="score a partial run's results (stop rule)")
    args = ap.parse_args()
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    lp = {P: float(v["lp"]) for P, v in ro.items()}
    if args.analyze:
        res = json.loads((RUNS_DIR / args.analyze / "partial.json").read_text())
        print(json.dumps(score(res, lp)["predictions"], indent=1))
        return 0
    pats = ["UNIFORM"] if args.smoke else list(ro)
    conds = [("D1", 0)] if args.smoke else CONDS
    name = "minifab_step0f_smoke" if args.smoke else "minifab_step0f"
    with Run(name, params={"patterns": pats, "conditions": conds, "arms": ARMS, "eps": 0.01, "eligible": ELIGIBLE,
                           "prereg": "publication_plan.md §3.5.13"},
             note="agent Step 0f: rolling re-selection over release only / dispatch only / both") as run:
        res: Dict[str, Any] = {}
        with LoadMonitor() as lm:
            for P in pats:
                f_rule = ro[P]["rule"] if P in ro else "fbfs-mb2-camp6-L14"
                for cond, sd in conds:
                    res[f"{P}|{cond}|{sd}"] = one(P, cond, sd, f_rule, run.log)
                    (run.dir / "partial.json").write_text(json.dumps(res))
            load = lm.summary()
        out: Dict[str, Any] = {"results": res, "load": load}
        if not args.smoke:
            out.update(score(res, lp))
            p = out["predictions"]
            run.headline(f"Step 0f: {len(res)} scenarios; " + ", ".join(
                f"{k} {'held' if v['held'] else 'WRONG'}" for k, v in p.items()) +
                f"; SF-R1: {out['SF-R1']['outcome']}; {out['status']}")
        else:
            run.headline(f"Step 0f SMOKE: {len(res)} scenario(s)")
        run.set_metrics(**out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
