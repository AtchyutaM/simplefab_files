"""
demand_rolling — rolling-horizon CP-SAT on the demand window (`minifab.cpsat.rolling`),
against the best rule, the cold gradient and the LP bound, from the same opening state.

Each window opens on the reference sim's exact state, plans `commit + lookahead`
ticks, commits `commit`, and rolls. The final committed schedule is scored three
ways (reference sim, tensor sim, pinned full-window model); all must agree.
Machine load is sampled during the whole rolling solve (solve ALONE).

    python -m tensorfab.minifab.demand_rolling --warmup 14 --commit-shifts 14 --lookahead-shifts 14 --budget 1800
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from tensorfab import device

device.configure()

from minifab import cpsat  # noqa: E402
from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_check import Tape  # noqa: E402
from tensorfab.minifab.demand_cpsat import to_tensor_tape  # noqa: E402
from tensorfab.minifab.demand_probe import DISPATCH_FULL, ceiling, exact_terms, grid_eval  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ALTERNATING_92")
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--commit-shifts", type=int, default=14)
    ap.add_argument("--lookahead-shifts", type=int, default=14)
    ap.add_argument("--budget", type=float, default=1800.0, help="total CP-SAT seconds, split equally over windows")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cp-params", default="", help="extra CP-SAT parameters (text-format SatParameters)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hint-rule", default="", help="default: the best of the 768 rules from this opening state")
    ap.add_argument("--grad-run", default="", help="demand_check run with the gradient's schedules.npz")
    ap.add_argument("--lp-run", default="", help="demand_cpsat run whose metrics hold the LP bound")
    args = ap.parse_args()
    with Run("minifab_demand_rolling", params=vars(args).copy(),
             note=f"Rolling-horizon CP-SAT ({args.pattern}, W={args.warmup}, commit {args.commit_shifts} + look-ahead "
                  f"{args.lookahead_shifts} shifts, {args.budget:.0f}s total, {args.workers} workers"
                  + (f", params '{args.cp_params}'" if args.cp_params else "") + ")") as run:
        run.log(device.describe())
        cfg = make_demand_config(args.pattern, warmup_shifts=args.warmup)
        pb = Problem(cfg)
        sp, S = pb.spec, pb.spec.shift_ticks
        rules = grid_eval(pb, DISPATCH_FULL)
        best = max(rules, key=lambda n: rules[n]["profit"])
        hint_rule = args.hint_rule or best
        ceil = ceiling(pb)["ceiling"]
        ub, lp_bound = ceil, None
        if args.lp_run:
            m = json.loads((RUNS_DIR / args.lp_run / "metrics.json").read_text())
            if m.get("lp") and m["lp"].get("status") == "OPTIMAL":
                lp_bound = float(m["lp"]["bound"])
                ub = min(ub, lp_bound)
        grads = []
        if args.grad_run:
            gz = np.load(RUNS_DIR / args.grad_run / "schedules.npz")
            for k in sorted(gz.files):
                p, _, _ = cpsat.replay(cfg, Tape(sp, gz[k], pb.t_s))
                grads.append(p)
        grads.sort()
        run.log(f"{pb.describe()}\nbest rule {best} ${rules[best]['profit']:,.2f}; hint rule {hint_rule}; "
                f"gradient seeds {[round(g, 2) for g in grads]}; ceiling ${ceil:,.2f}; LP bound "
                f"{'n/a' if lp_bound is None else f'${lp_bound:,.2f}'}")
        run.log(f"\nrolling: commit {args.commit_shifts} shifts, look-ahead {args.lookahead_shifts} shifts, "
                f"{args.budget:.0f}s total on {args.workers} workers" + (f", '{args.cp_params}'" if args.cp_params else ""))
        c0 = time.process_time()
        with LoadMonitor() as lm:
            out = cpsat.rolling(cfg, args.commit_shifts * S, args.lookahead_shifts * S, args.budget, hint_rule,
                                workers=args.workers, params=args.cp_params, seed=args.seed, log=run.log)
        load = lm.summary()
        load["cpu_s"] = round(time.process_time() - c0, 1)
        w_full = out["w_full"]
        tape = cpsat.to_tape(w_full, out["starts"])
        p_ten = float(exact_terms(pb, to_tensor_tape(cfg, sp, tape)[:, None, :])[-1, 0])
        pin = cpsat.evaluate(w_full, out["starts"])
        agree = (out["refused"] == 0 and pin.profit is not None and abs(pin.profit - out["profit"]) < 1e-6
                 and abs(p_ten - out["profit"]) < 1e-2)
        np.savez_compressed(run.dir / "rolling_schedule.npz", tape_ref=tape, **out["starts"])
        P = out["profit"]
        run.log(f"\n  rolling schedule: reference ${P:,.2f}, tensor ${p_ten:,.2f}, pinned full model "
                f"${(pin.profit or float('nan')):,.2f}, refused {out['refused']}: {'agree' if agree else 'DISAGREE'}")
        run.log(f"  total wall {out['wall']:.0f}s ({out['per_window_budget']:.0f}s CP-SAT per window); machine load "
                f"mean {load['load_mean']}, max {load['load_max']} ({load['cpus']} CPUs); CPU {load['cpu_s']:.0f}s")
        rows = [("best rule " + best, rules[best]["profit"])]
        if grads:
            rows += [(f"gradient, median of {len(grads)} seeds", float(np.median(grads))), ("gradient, best seed", grads[-1])]
        rows += [("rolling CP-SAT", P)]
        run.log(f"\n  {'':<34}{'profit':>11}{'of bound':>10}")
        for label, v in rows:
            run.log(f"  {label:<34}{v:>11,.2f}{v / ub:>10.2%}")
        run.log("  terms: " + ", ".join(f"{k} {out['terms'][k]:,.2f}" for k in
                                       ("revenue", "production", "wip_step", "inventory", "backorder")))
        run.set_metrics(pattern=args.pattern, warmup=args.warmup, commit_shifts=args.commit_shifts,
                        lookahead_shifts=args.lookahead_shifts, budget=args.budget, workers=args.workers,
                        cp_params=args.cp_params, profit=P, tensor=p_ten, pinned=pin.profit, refused=out["refused"],
                        agree=agree, wall=out["wall"], load=load, windows=out["windows"], terms=out["terms"],
                        best_rule=best, best_rule_profit=rules[best]["profit"], gradient=grads, ceiling=ceil,
                        lp_bound=lp_bound, upper_bound=ub)
        vs = f"; vs gradient best {P - grads[-1]:+,.0f}" if grads else ""
        run.headline(f"{args.pattern} W={args.warmup} rolling {args.commit_shifts}+{args.lookahead_shifts} shifts, "
                     f"{args.budget:.0f}s, {args.workers}w{(' ' + args.cp_params) if args.cp_params else ''}: "
                     f"${P:,.0f} ({P / ub:.1%} of bound){vs}; vs best rule {P - rules[best]['profit']:+,.0f}; "
                     f"agree {agree}; load {load['load_mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
