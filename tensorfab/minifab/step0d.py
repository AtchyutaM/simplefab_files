"""
step0d — agent Step 0d: rolling rule re-selection on KNOWN demand, no disruptions (plan §3.5.10).

Step 0 found that re-choosing the rule every shift with hindsight (coordinate ascent) beats the best single rule. Step 0c's
rolling re-selection (score all 768 rules for the rest of the month from the current state, run the best for one shift)
needs no hindsight. Without disruptions the simulator is exact, so rolling re-selection is a rollout policy: it can never
end below the rule it starts from (control MN-C2). The question is how much of Step 0's hindsight gain it reaches.

    python -m tensorfab.minifab.step0d          # alone
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any, Dict

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.step0 import EPS, RO_RUN  # noqa: E402
from tensorfab.minifab.step0b import CaseB  # noqa: E402
from tensorfab.minifab.step0c import rolling  # noqa: E402

STEP0_RUN = "20261206-004057_minifab_step0"


def main() -> int:
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    s0 = json.loads((RUNS_DIR / STEP0_RUN / "metrics.json").read_text())
    pats = list(ro)
    with Run("minifab_step0d", params={"patterns": pats, "eps": EPS, "step0_run": STEP0_RUN,
                                       "prereg": "publication_plan.md §3.5.10"},
             note="agent Step 0d: rolling re-selection on known demand, no disruptions") as run:
        res: Dict[str, Any] = {}
        with LoadMonitor() as lm:
            for P in pats:
                t0 = time.perf_counter()
                cs = CaseB(P)
                m1 = ro[P]["rule"]
                sh = cs.bounds(56)
                F = cs.evaluate([m1], [(cs.t_s, cs.H)])
                seq, MPC, sw = rolling(cs, sh, m1)
                ref, _ = cs.reference(seq, sh)
                res[P] = {"F": F, "MPC": MPC, "switches": sw, "rules": len(set(seq)), "seq": seq, "ref": ref,
                          "c_ref": abs(ref - MPC), "wall_s": round(time.perf_counter() - t0, 1)}
                run.log(f"  {P}: {time.perf_counter() - t0:.0f} s, {sw} switches, MPC - F ${MPC - F:,.0f}, "
                        f"reference diff {abs(ref - MPC):.1e}")
            load = lm.summary()
        R0 = s0["results"]
        lp = {P: float(ro[P]["lp"]) for P in pats}
        rows = []
        for P in pats:
            r = res[P]
            hs = (R0[P]["m4_profit"] - R0[P]["m1_profit"]) / lp[P]
            g = (r["MPC"] - r["F"]) / lp[P]
            rows.append({"P": P, "mpc_gain": g, "hs_gain": hs, "share": g / hs if hs > 0.001 else None,
                         "mpc_minus_ro": r["MPC"] - max(ro[P]["RA"], ro[P]["LS"]),
                         "mpc_pct_lp": r["MPC"] / lp[P]})
        c1 = max(abs(res[P]["F"] - R0[P]["m1_profit"]) for P in pats)
        c2 = min(res[P]["MPC"] - res[P]["F"] for P in pats)
        c3 = max(res[P]["c_ref"] for P in pats)
        sh_ = [x["share"] for x in rows if x["share"] is not None]
        beats_ro = sum(x["mpc_minus_ro"] > 0 for x in rows)
        pred = {
            "MN1": {"text": "rolling re-selection reaches >= half of Step 0's per-shift hindsight gain (median share)",
                    "p": 0.45, "value": float(np.median(sh_)), "held": float(np.median(sh_)) >= 0.5},
            "MN2": {"text": "rolling re-selection beats phase RO's best release plan on >= 6 of 11", "p": 0.40,
                    "value": beats_ro, "held": beats_ro >= 6},
            "MN3": {"text": "rolling re-selection beats Step 0's hindsight switching on >= 2 of 11", "p": 0.25,
                    "value": sum(x["mpc_gain"] > x["hs_gain"] for x in rows),
                    "held": sum(x["mpc_gain"] > x["hs_gain"] for x in rows) >= 2},
        }
        ok = c1 <= 1e-6 and c2 >= -56 * EPS and c3 <= 1e-6
        run.set_metrics(results=res, rows=rows, predictions=pred, load=load,
                        controls={"c1_f_equals_step0": c1, "c2_min_mpc_minus_f": c2, "c3_ref": c3},
                        status="complete" if ok else "CONTROL FAILED")
        run.headline(f"Step 0d: rolling re-selection reaches a median {np.median(sh_):.2f} of Step 0's hindsight gain; "
                     f"beats RO on {beats_ro} of 11; controls {'ok' if ok else 'FAILED'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
