"""
pattern_costs — the best rule's cost terms on every campaign case (ALTERNATING_92 at W = 7, 10, 14; the sweep at W = 14).

The gradient and CP-SAT runs log their schedules' cost terms; the best rule's were only ever logged as a profit. This
replays each case's best rule (the one its gradient run picked) in the REFERENCE simulator and records revenue,
production, WIP, finished-goods holding and backorder, plus lots shipped and lots unshipped at the end. Each replay must
reproduce the logged best-rule profit. Pure Python (no JAX); a few seconds in all.

    python -m tensorfab.minifab.pattern_costs
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Tuple

from minifab import cpsat
from minifab.config import make_demand_config
from minifab.policies import make_policy
from tensorfab.logbook import RUNS_DIR, Run


def cases() -> List[Tuple[str, int, str]]:
    """(pattern, W, gradient run) for every campaign case, from the ledger."""
    from tensorfab.minifab import campaign as C
    L = C.load_ledger()["steps"]
    out = [("ALTERNATING_92", W, L[f"F-g{W}"]["run"]) for W in (7, 10, 14)]
    out += [(P, C.SWEEP_W, L[f"S-{P}-g"]["run"]) for P in C.SWEEP]
    return out


def main() -> int:
    with Run("minifab_pattern_costs", params={"cases": "campaign: ALTERNATING_92 W 7/10/14, sweep W 14"},
             note="best rule's cost terms per campaign case, replayed in the reference sim") as run:
        out: Dict[str, Any] = {}
        bad = 0
        for P, W, g in cases():
            m = json.loads((RUNS_DIR / g / "metrics.json").read_text())
            cfg = make_demand_config(P, warmup_shifts=W)
            profit, costs, fab = cpsat.replay(cfg, make_policy(cfg, m["best_rule"]))
            ok = abs(profit - m["best_rule_profit"]) < 1e-2
            bad += not ok
            d = cfg["demand"]
            shipped = len(fab.fills)
            out[f"{P}@{W}"] = {"pattern": P, "warmup": W, "grad_run": g, "best_rule": m["best_rule"], "profit": profit,
                               "logged": m["best_rule_profit"], "matches": ok,
                               "costs": {k: float(v) for k, v in costs.items()},
                               "weekly": list(d["weekly"]), "shipped": shipped,
                               "unshipped_end": len(fab.demand_q)}
            run.log(f"{P:<16} W={W:<3} {m['best_rule']:<28} ${profit:>10,.2f} ({'matches' if ok else 'DIFFERS FROM'} "
                    f"logged ${m['best_rule_profit']:,.2f}); " + ", ".join(f"{k} {v:,.2f}" for k, v in costs.items())
                    + f"; shipped {shipped}, unshipped at end {len(fab.demand_q)}")
        run.set_metrics(cases=out, replay_mismatches=bad)
        run.headline(f"best-rule cost terms on {len(out)} campaign cases; replay mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
