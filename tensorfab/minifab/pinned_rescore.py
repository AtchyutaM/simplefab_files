"""
pinned_rescore — re-score a demand_cpsat run's saved schedule with every start pinned.

A CP-SAT incumbent that is not proven optimal can carry slack in its derived variables: the model bounds
shipments from above (`S ≤ D`, `S ≤ fg0 + C`), so an incumbent may ship later than it could, and its objective
then under-counts the schedule's profit. `cpsat.evaluate` pins every start and solves the rest to optimality,
which removes that slack. If the pinned profit equals the reference replay, a model-vs-reference gap in the
original run was search slack in the incumbent, not a modelling error.

    python -m tensorfab.minifab.pinned_rescore --run 20261112-151942_minifab_demand_cpsat
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from minifab import cpsat
from minifab.config import make_demand_config
from tensorfab.logbook import RUNS_DIR, Run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a minifab_demand_cpsat run directory with cpsat_schedule.npz")
    args = ap.parse_args()
    src = RUNS_DIR / args.run
    p = json.loads((src / "params.json").read_text())
    m = json.loads((src / "metrics.json").read_text())
    with Run("minifab_pinned_rescore", params={"run": args.run, "pattern": p["pattern"], "warmup": p["warmup"]},
             note=f"pinned re-score of {args.run}'s incumbent (shipping slack vs model error)") as run:
        cfg = make_demand_config(p["pattern"], warmup_shifts=p["warmup"])
        w, _ = cpsat.open_window(cfg)
        z = np.load(src / "cpsat_schedule.npz")
        st = {k: z[k] for k in cpsat.START_KEYS}
        ev = cpsat.evaluate(w, st)
        p_ref, c_ref, _ = cpsat.replay(cfg, cpsat.TapePolicy(cfg, z["tape_ref"], w.t0))
        inc = m.get("incumbent")
        D = len(w.backlog) + np.cumsum(w.demand)
        tight = bool((ev.values["S"] == np.minimum(D, w.fg + ev.values["C"])).all())
        run.log(f"source run {args.run}: {p['pattern']} W={p['warmup']}, its incumbent objective ${inc:,.6f}")
        run.log(f"pinned model: {ev.status} ${ev.profit:,.6f}  terms " + ", ".join(f"{k} {v:,.6f}" for k, v in ev.terms.items()))
        run.log(f"reference:    ${p_ref:,.6f}  terms " + ", ".join(f"{k} {float(v):,.6f}" for k, v in c_ref.items()))
        run.log(f"pinned − reference ${ev.profit - p_ref:+.8f}; pinned − incumbent ${ev.profit - inc:+.6f}")
        run.log(f"pinned shipments equal min(cumulative demand, fg0 + cumulative completions) at every tick: {tight}")
        agree = ev.status == "OPTIMAL" and abs(ev.profit - p_ref) < 1e-6
        run.set_metrics(source=args.run, incumbent=inc, pinned=ev.profit, pinned_status=ev.status, reference=p_ref,
                        pinned_terms={k: float(v) for k, v in ev.terms.items()},
                        reference_terms={k: float(v) for k, v in c_ref.items()},
                        shipments_tight=tight, pinned_equals_reference=agree)
        run.headline(f"{args.run[:15]}: pinned ${ev.profit:,.4f} vs reference ${p_ref:,.4f} "
                     f"({'equal' if agree else 'DIFFERENT'}); incumbent ${inc:,.4f}, so the incumbent under-counted by "
                     f"${ev.profit - inc:,.4f}; shipments tight: {tight}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
