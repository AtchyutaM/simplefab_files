"""
early_demand — where, week by week, the cold gradient loses to the best rule (phase EA, diagnostic step).

Pre-registered 2026-11-13 (`campaign.FOLLOWUP_PRED_TEXT`, EA1) before this ran. For each pattern it replays two
schedules in the REFERENCE simulator from the shared W = 14 opening state: the best demand-gated rule (closed loop) and
the gradient's best of seeds 0-2 (g3, an open-loop option tape from the sweep's gradient run). For each week it records
the anatomy of `demand_load.measure` (lots released, finished, shipped; E's busy and set-up share; finished goods,
backlog and late lots at week end) plus the late lot-ticks in the week, which is what the backorder cost charges.
Both replays must reproduce the logged profits. Pure Python (no JAX): the reference sim only, a few seconds per schedule.

    python -m tensorfab.minifab.early_demand --patterns SHAPE_PPLL RANDOM_0 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

import numpy as np

from minifab import cpsat
from minifab.config import make_demand_config
from minifab.policies import make_policy
from tensorfab.logbook import RUNS_DIR, Run
from tensorfab.minifab.demand_load import measure
from tensorfab.minifab.spec import option_action, spec_from_config


class Tape:
    """Reference policy that plays an option tape from tick t0 on (as demand_check.Tape, without importing JAX)."""

    def __init__(self, spec, tape, t0):
        self.spec, self.tape, self.t0 = spec, np.asarray(tape), int(t0)

    def decide(self, state):
        row = self.tape[state["Time"] - self.t0]
        return {m: option_action(self.spec, i, int(row[i])) for i, m in enumerate(self.spec.machines)}


def grad_run_of(P: str) -> str:
    from tensorfab.minifab import campaign as C
    L = C.load_ledger()["steps"]
    sid = f"F-g{C.SWEEP_W}" if P == "ALTERNATING_92" else f"S-{P}-g"
    return L[sid]["run"]


def anatomy(cfg, fab) -> Dict[str, Any]:
    ms = measure(cfg, fab)
    d = cfg["demand"]
    t_s, wk = int(d["start"]), int(d["week_ticks"])
    late = np.asarray(fab.late_log)
    for k, w in enumerate(ms["weeks"]):
        w["late_lot_ticks"] = int(late[t_s + k * wk: t_s + (k + 1) * wk].sum())
    return ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", required=True)
    ap.add_argument("--warmup", type=int, default=14)
    args = ap.parse_args()
    with Run("minifab_early_demand", params=vars(args).copy(),
             note="week-by-week anatomy of the best rule and the cold gradient's g3 on the sweep patterns") as run:
        out: Dict[str, Any] = {}
        bad = 0
        for P in args.patterns:
            cfg = make_demand_config(P, warmup_shifts=args.warmup)
            sp = spec_from_config(cfg)
            t_s = int(cfg["demand"]["start"])
            g = grad_run_of(P)
            m = json.loads((RUNS_DIR / g / "metrics.json").read_text())
            s3 = max((s for s in m["seeds"] if s["seed"] in (0, 1, 2)), key=lambda s: s["profit"])
            tape = np.load(RUNS_DIR / g / "schedules.npz")[f"seed{s3['seed']}"]
            p_rule, c_rule, f_rule = cpsat.replay(cfg, make_policy(cfg, m["best_rule"]))
            p_g, c_g, f_g = cpsat.replay(cfg, Tape(sp, tape, t_s))
            ok_rule = abs(p_rule - m["best_rule_profit"]) < 1e-2
            ok_g = abs(p_g - s3["reference_profit"]) < 1e-6
            bad += (not ok_rule) + (not ok_g)
            a_rule, a_g = anatomy(cfg, f_rule), anatomy(cfg, f_g)
            out[P] = {"grad_run": g, "g3_seed": s3["seed"], "best_rule": m["best_rule"],
                      "rule": {"profit": p_rule, "logged": m["best_rule_profit"], "matches": ok_rule,
                               "costs": {k: float(v) for k, v in c_rule.items()}, **a_rule},
                      "g3": {"profit": p_g, "logged": s3["reference_profit"], "matches": ok_g,
                             "costs": {k: float(v) for k, v in c_g.items()}, **a_g}}
            run.log(f"\n{P} (weekly demand {cfg['demand']['weekly']}): best rule {m['best_rule']} ${p_rule:,.2f} "
                    f"({'matches' if ok_rule else 'DIFFERS FROM'} logged), g3 = seed {s3['seed']} of {g[:15]} ${p_g:,.2f} "
                    f"({'matches' if ok_g else 'DIFFERS FROM'} logged)")
            run.log(f"  {'':<6}{'week':>5}{'demand':>8}{'released':>10}{'out':>6}{'shipped':>9}{'E busy':>8}"
                    f"{'E setup':>9}{'FG end':>8}{'late end':>10}{'late lot-ticks':>16}")
            for name, a in (("rule", a_rule), ("g3", a_g)):
                for k, w in enumerate(a["weeks"], 1):
                    run.log(f"  {name:<6}{k:>5}{w['demand']:>8}{w['releases']:>10}{w['outs']:>6}{w['shipped']:>9}"
                            f"{w['E_busy']:>8.1%}{w['E_setup']:>9.1%}{w['fg_end']:>8}{w['late_end']:>10}"
                            f"{w['late_lot_ticks']:>16,}")
            run.log("  cost terms, rule vs g3: " + ", ".join(f"{k} {c_rule[k]:,.0f} vs {c_g[k]:,.0f}" for k in c_rule))
        run.set_metrics(patterns=out, replay_mismatches=bad)
        run.headline(f"weekly anatomy of best rule vs g3 on {len(args.patterns)} patterns; replay mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
