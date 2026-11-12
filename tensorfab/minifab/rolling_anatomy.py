"""
rolling_anatomy — what rolling-horizon CP-SAT schedules do week by week.

Replays each saved rolling schedule (`rolling_schedule.npz` of a demand_rolling run) in the
reference sim from its own opening state, checks the replayed profit equals the run's, and
records the weekly anatomy of `demand_load.measure` (lots started, finished, shipped, E and
A/B busy, finished goods, backlog and late lots at week end). For comparison it does the
same for the best rule and the gradient's best seed at each opening state that appears.
Single process, a few seconds per schedule.

    python -m tensorfab.minifab.rolling_anatomy --runs 20261112-015807_minifab_demand_rolling ...
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from minifab import cpsat
from minifab.config import make_demand_config
from minifab.policies import make_policy
from tensorfab.logbook import RUNS_DIR, Run
from tensorfab.minifab.demand_check import Tape
from tensorfab.minifab.demand_load import measure
from tensorfab.minifab.spec import spec_from_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="demand_rolling run ids")
    args = ap.parse_args()
    with Run("minifab_rolling_anatomy", params=vars(args).copy(),
             note="weekly anatomy of rolling-horizon CP-SAT schedules, best rules and gradient seeds") as run:
        out, refs, bad = {"schedules": {}, "references": {}}, {}, 0
        for rid in args.runs:
            m = json.loads((RUNS_DIR / rid / "metrics.json").read_text())
            p = json.loads((RUNS_DIR / rid / "params.json").read_text())
            cfg = make_demand_config(m["pattern"], warmup_shifts=int(m["warmup"]))
            t_s = int(cfg["demand"]["start"])
            tape = np.load(RUNS_DIR / rid / "rolling_schedule.npz")["tape_ref"]
            prof, _, fab = cpsat.replay(cfg, cpsat.TapePolicy(cfg, tape, t_s))
            ok = abs(prof - m["profit"]) < 1e-6
            bad += not ok
            ms = measure(cfg, fab)
            ms.update(profit=prof, logged_profit=m["profit"], replay_matches=ok, warmup=m["warmup"],
                      commit_shifts=m["commit_shifts"], lookahead_shifts=m["lookahead_shifts"], budget=m["budget"],
                      workers=m["workers"], cp_params=m["cp_params"])
            out["schedules"][rid] = ms
            run.log(f"{rid}: W={m['warmup']} {m['commit_shifts']}+{m['lookahead_shifts']} {m['budget']:.0f}s "
                    f"{m['workers']}w '{m['cp_params']}': replay ${prof:,.2f} ({'matches' if ok else 'DIFFERS FROM'} "
                    f"logged ${m['profit']:,.2f})")
            run.log("   " + "; ".join(f"wk{k} start {w['releases']} out {w['outs']} ship {w['shipped']} late {w['late_end']} "
                                      f"E {w['E_busy']:.0%}" for k, w in enumerate(ms["weeks"], 1)))
            W = int(m["warmup"])
            if W not in refs:
                refs[W] = (cfg, m["best_rule"], p.get("grad_run"))
        for W, (cfg, rule, grad_run) in sorted(refs.items()):
            t_s = int(cfg["demand"]["start"])
            pols = {f"best rule {rule}": make_policy(cfg, rule)}
            if grad_run:
                sp = spec_from_config(cfg)
                gz = np.load(RUNS_DIR / grad_run / "schedules.npz")
                best = max(gz.files, key=lambda k: cpsat.replay(cfg, Tape(sp, gz[k], t_s))[0])
                pols[f"gradient {best}"] = Tape(sp, gz[best], t_s)
            out["references"][W] = {}
            for name, pol in pols.items():
                prof, _, fab = cpsat.replay(cfg, pol)
                ms = measure(cfg, fab)
                ms["profit"] = prof
                out["references"][W][name] = ms
                run.log(f"W={W} {name}: ${prof:,.2f}")
                run.log("   " + "; ".join(f"wk{k} start {w['releases']} out {w['outs']} ship {w['shipped']} late "
                                          f"{w['late_end']} E {w['E_busy']:.0%}" for k, w in enumerate(ms["weeks"], 1)))
        run.set_metrics(**out, replay_mismatches=bad)
        run.headline(f"{len(args.runs)} rolling schedules replayed ({bad} mismatches); references at W = "
                     + ", ".join(map(str, sorted(refs))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
