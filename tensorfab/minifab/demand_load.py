"""
demand_load — how loaded is the Mini-Fab in each demand pattern, really?

Replays schedules through the REFERENCE simulator (warm-up, then the scored
window) and measures, week by week: how busy each station is (E split into
processing and setups), A/B batch sizes, starts, outs, shipments, finished goods,
backlog. Also the E work the demand alone requires (105 min per lot, no setups).

    python -m tensorfab.minifab.demand_load
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict

import numpy as np

from minifab import cpsat
from minifab.config import make_demand_config
from minifab.policies import make_policy
from tensorfab.logbook import RUNS_DIR, Run

BEST = {"UNIFORM": "lbfs-mb1-L0-N15", "UNIFORM_50": "lbfs-mb1-L0-N6", "ALTERNATING_50": "lbfs-mb1-L0-N12",
        "ALTERNATING_92": "fbfs-mb2-camp6-L14"}          # best of 768 at W = 14 (runs -210441, -211520*)


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def measure(cfg, fab) -> Dict[str, Any]:
    d = cfg["demand"]
    t_s, wk, H = int(d["start"]), int(d["week_ticks"]), int(cfg["horizon"])
    weeks = [(t_s + k * wk, min(H, t_s + (k + 1) * wk)) for k in range((H - t_s) // wk)]
    out: Dict[str, Any] = {"weeks": []}
    e_lot = cfg["steps"][3]["occupancy"] + cfg["steps"][6]["occupancy"]
    ab_lots, ab_jobs = 0, 0
    for k, (a, b) in enumerate(weeks):
        busy = {m: 0 for m in fab.tools}
        e_setup, e_setups, rel = 0, 0, 0
        for m, tool in fab.tools.items():
            for j in tool.event_log:
                if j.kind != "RUN":
                    continue
                busy[m] += overlap(j.start, j.finish, a, b)
                if m == "E" and j.setup:
                    e_setup += overlap(j.start, j.start + j.setup, a, b)
                    e_setups += int(a <= j.start < b)
                if m in ("A", "B") and a <= j.start < b:
                    ab_jobs += 1
                    ab_lots += len(j.lots)
                    rel += len(j.lots) if j.step == 1 else 0
        L = b - a
        outs = sum(1 for lot in fab.lots.values() if lot.out_tick is not None and a <= lot.out_tick < b)
        shipped = sum(1 for _, s in fab.fills if a <= s < b)
        dem = int(sum(d["schedule"][a:b]))
        out["weeks"].append({
            "demand": dem, "E_work_needed": dem * e_lot / L, "releases": rel, "outs": outs, "shipped": shipped,
            "E_busy": busy["E"] / L, "E_setup": e_setup / L, "E_setups": e_setups,
            "AB_busy": (busy["A"] + busy["B"]) / (2 * L), "CD_busy": (busy["C"] + busy["D"]) / (2 * L),
            "fg_end": fab.fg_log[b - 1], "backlog_end": fab.backlog_log[b - 1], "late_end": fab.late_log[b - 1]})
    out["ab_batch"] = ab_lots / max(1, ab_jobs)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--grad-run", default="20261111-190128_minifab_demand_check")
    ap.add_argument("--cpsat-run", default="20261111-222322_minifab_demand_cpsat")
    args = ap.parse_args()
    with Run("minifab_demand_load", params=vars(args).copy(),
             note="How loaded the Mini-Fab is per demand pattern: station busy time per week, setups, batch "
                  "sizes, flows; best rules, Commander, and on ALTERNATING_92 the gradient and CP-SAT") as run:
        res = {}
        for pattern in ("UNIFORM", "ALTERNATING_92", "UNIFORM_50", "ALTERNATING_50"):
            cfg = make_demand_config(pattern, warmup_shifts=args.warmup)
            pols = {"Commander": make_policy(cfg, "lbfs-mb3"), f"best rule {BEST[pattern]}": make_policy(cfg, BEST[pattern])}
            if pattern == "ALTERNATING_92":
                from tensorfab.minifab.demand_check import Tape
                from tensorfab.minifab.spec import spec_from_config
                sp = spec_from_config(cfg)
                g = np.load(RUNS_DIR / args.grad_run / "schedules.npz")["seed0"]
                pols["gradient seed 0"] = Tape(sp, g, cfg["demand"]["start"])
                c = np.load(RUNS_DIR / args.cpsat_run / "cpsat_schedule.npz")["tape_ref"]
                pols["CP-SAT (from gradient, 600 s)"] = cpsat.TapePolicy(cfg, c, cfg["demand"]["start"])
            run.log(f"\n=== {pattern}: weekly demand {cfg['demand']['weekly']}, raw {cfg['demand']['raw_per_week']}/week ===")
            res[pattern] = {}
            for name, pol in pols.items():
                p, _, fab = cpsat.replay(cfg, pol)
                ms = measure(cfg, fab)
                ms["profit"] = p
                res[pattern][name] = ms
                run.log(f"  {name}: window profit ${p:,.0f}; A/B mean batch {ms['ab_batch']:.2f} lots")
                run.log(f"    {'week':>4}{'demand':>7}{'E needed':>9}{'E busy':>8}{'of which setup':>15}{'setups':>7}"
                        f"{'A/B busy':>9}{'C/D busy':>9}{'starts':>7}{'outs':>5}{'shipped':>8}{'FG end':>7}{'backlog':>8}{'late':>5}")
                for k, w in enumerate(ms["weeks"], 1):
                    run.log(f"    {k:>4}{w['demand']:>7}{w['E_work_needed']:>9.0%}{w['E_busy']:>8.0%}{w['E_setup']:>15.1%}"
                            f"{w['E_setups']:>7}{w['AB_busy']:>9.0%}{w['CD_busy']:>9.0%}{w['releases']:>7}{w['outs']:>5}"
                            f"{w['shipped']:>8}{w['fg_end']:>7}{w['backlog_end']:>8}{w['late_end']:>5}")
        run.set_metrics(**res)
        bits = []
        for pattern, r in res.items():
            k = next(n for n in r if n.startswith("best rule"))
            bits.append(f"{pattern} best rule: E busy " + "/".join(f"{w['E_busy']:.0%}" for w in r[k]["weeks"]))
        run.headline("; ".join(bits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
