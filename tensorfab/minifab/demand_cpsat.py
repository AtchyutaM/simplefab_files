"""
demand_cpsat — CP-SAT on the demand problem's 4-week window, against the cold
gradient and the best rule, from the same opening state.

The model is `minifab/cpsat.py` (time-indexed, aggregate, exact against the
reference sim: `python -m minifab.verify_cpsat`). Every schedule compared here
is scored three ways: the reference sim, the tensor exact sim, and the CP-SAT
model pinned to it; all three must agree.

Reported: CP-SAT's incumbent over time (anytime curve) and its dual bound; the
gradient's and the best rule's distance to that bound; the time CP-SAT needs to
match the gradient. Solve ALONE: concurrent load silently degrades incumbents
(memory: project_cpsat_load_sensitivity); the wall time is checked against the
budget.

    python -m tensorfab.minifab.demand_cpsat --pattern ALTERNATING_92 --warmup 14 --budget 600 --hint best-rule
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

from tensorfab import device

device.configure()

import jax.numpy as jnp  # noqa: E402

from minifab import cpsat  # noqa: E402
from minifab.config import make_demand_config  # noqa: E402
from minifab.policies import make_policy  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_check import Tape  # noqa: E402
from tensorfab.minifab.demand_probe import DISPATCH_FULL, TERMS, ceiling, exact_terms, grid_eval  # noqa: E402
from tensorfab.minifab.spec import option_action  # noqa: E402

LOG_RE = re.compile(r"^#(\S+)\s+([\d.]+)s\s+best:(\S+)\s+next:\[(\S+),(\S+)\]")


def to_tensor_tape(cfg, spec, tape_ref: np.ndarray) -> np.ndarray:
    """Reference option indices [n, 5] -> tensor option indices [n, 5]."""
    ref_idx = cpsat.option_index(cfg)
    inv = []
    for j, m in enumerate(spec.machines):
        mp = {}
        for o in range(spec.n_opts):
            try:
                a = option_action(spec, j, o)
            except Exception:
                continue
            if a in ref_idx[m] and ref_idx[m][a] not in mp:
                mp[ref_idx[m][a]] = o
        inv.append(mp)
    return np.array([[inv[j][int(x)] for j, x in enumerate(row)] for row in tape_ref], dtype=np.int32)


def bound_curve(lines):
    """(wall s, bound $) from CP-SAT's log lines (#Bound / new-solution lines)."""
    pts = []
    for ln in lines:
        mt = LOG_RE.match(ln.strip())
        if mt:
            a, b = float(mt.group(4)), float(mt.group(5))
            pts.append((float(mt.group(2)), max(a, b) / cpsat.SCALE))
    return pts


def at_time(curve, t, default=None):
    vals = [p for (s, p, *_) in curve if s <= t]
    return max(vals) if vals else default


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ALTERNATING_92")
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--budget", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hint", choices=("best-rule", "gradient", "none"), default="best-rule")
    ap.add_argument("--grad-run", default="20261111-190128_minifab_demand_check",
                    help="run dir holding the gradient's schedules.npz (same pattern and warm-up)")
    ap.add_argument("--grad-wall", type=float, default=88.5,
                    help="wall seconds of one gradient run (300 Adam steps, batch 8), measured alone")
    ap.add_argument("--lp", default="", help="also bound by the model's LP relaxation with this LP solver "
                                             "(GLOP, PDLP); --budget 0 skips the CP-SAT solve")
    ap.add_argument("--cp-params", default="", help="extra CP-SAT parameters, e.g. "
                    "'linearization_level:2' (text-format SatParameters)")
    ap.add_argument("--lp-params", default="", help='LP solver parameters, e.g. "solver=ipm" (HiGHS)')
    args = ap.parse_args()
    with Run("minifab_demand_cpsat", params=vars(args).copy(),
             note=f"CP-SAT on the demand window ({args.pattern}, W={args.warmup}, {args.budget:.0f}s, "
                  f"hint {args.hint}) vs the cold gradient and the best of 768 rules") as run:
        run.log(device.describe())
        cfg = make_demand_config(args.pattern, warmup_shifts=args.warmup)
        pb = Problem(cfg)
        sp = pb.spec
        w, _ = cpsat.open_window(cfg)
        run.log(f"{pb.describe()}\nopen state (reference sim): buffers {w.buffers}, in flight {w.inflight}, "
                f"E configured for S{w.e_config}, FG {w.fg}")
        ceil = ceiling(pb)["ceiling"]

        # ---- every schedule scored three ways ---------------------------------
        def three_way(label, ref_policy, tensor_tape):
            p_ref, c_ref, fab = cpsat.replay(cfg, ref_policy)
            st = cpsat.starts_from_jobs(fab, w)
            ev = cpsat.evaluate(w, st)
            p_ten = float(exact_terms(pb, np.asarray(tensor_tape)[:, None, :])[-1, 0])
            ok = ev.profit is not None and abs(ev.profit - p_ref) < 1e-6 and abs(p_ten - p_ref) < 1e-2
            run.log(f"  {label:<34} reference ${p_ref:>10,.2f}  tensor ${p_ten:>10,.2f}  CP-SAT pinned "
                    f"${ev.profit:>10,.2f}  {'agree' if ok else 'DISAGREE'}")
            return p_ref, st, ev, ok

        rules = grid_eval(pb, DISPATCH_FULL)
        best = max(rules, key=lambda n: rules[n]["profit"])
        from tensorfab.minifab.policies import make_rule
        scored, agree = {}, True
        run.log("\nschedules, each scored by the reference sim, the tensor sim and the pinned CP-SAT model:")
        for label, name in (("Commander (lbfs-mb3)", "lbfs-mb3"), (f"best rule {best}", best)):
            _, tr = pb.run_rule(make_rule(sp, name), pb.open_state(1), trace=True)
            tape_t = np.asarray(tr.action)[:, 0]
            p, st, ev, ok = three_way(label, make_policy(cfg, name), tape_t)
            scored[name] = {"profit": p, "starts": st, "values": ev.values}
            agree &= ok
        gz = np.load(RUNS_DIR / args.grad_run / "schedules.npz")
        grads = {}
        for k in sorted(gz.files):
            p, st, ev, ok = three_way(f"gradient {k} ({args.grad_run[:15]})", Tape(sp, gz[k], pb.t_s), gz[k])
            grads[k] = {"profit": p, "starts": st, "values": ev.values}
            agree &= ok
        g_best = max(grads, key=lambda k: grads[k]["profit"])
        g_prof = sorted(v["profit"] for v in grads.values())
        g_med = float(np.median(g_prof))
        bp, cmd = scored[best]["profit"], scored["lbfs-mb3"]["profit"]

        # ---- the solve --------------------------------------------------------
        hint = {"best-rule": scored[best]["values"], "gradient": grads[g_best]["values"], "none": None}[args.hint]
        t0 = time.perf_counter()
        model = cpsat.WindowModel(w)
        build = time.perf_counter() - t0
        run.log(f"\nCP-SAT model: {model.stats()} (built in {build:.1f}s); {args.workers} workers, budget "
                f"{args.budget:.0f}s, hint: {args.hint}")
        lp = None
        if args.lp:
            lp = cpsat.lp_bound(model, solver=args.lp, params=args.lp_params, verbose=True)
            run.log(f"LP relaxation ({lp['solver']}): {lp['status']}, bound ${lp['bound']:,.2f} in {lp['wall']:.0f}s")
            if args.budget <= 0:
                lpb = lp["bound"] if lp["status"] == "OPTIMAL" else None
                ub = min(ceil, lpb) if lpb is not None else ceil
                run.log(f"\n  ceiling ${ceil:,.2f}; LP bound {'n/a' if lpb is None else f'${lpb:,.2f}'}; "
                        f"upper bound ${ub:,.2f}")
                rows = [("Commander", cmd), (f"best rule {best}", bp),
                        (f"gradient, median of {len(g_prof)} seeds", g_med),
                        (f"gradient, best seed ({g_best})", g_prof[-1])]
                for label, p in rows:
                    run.log(f"  {label:<36}{p:>11,.2f}{p / ub:>10.2%}{(ub - p) / ub:>14.2%}")
                run.set_metrics(pattern=args.pattern, warmup=args.warmup, lp=lp, ceiling=ceil, upper_bound=ub,
                                commander=cmd, best_rule=best, best_rule_profit=bp, gradient=g_prof,
                                all_three_sims_agree=agree)
                run.headline(f"{args.pattern} W={args.warmup}: LP bound ({args.lp}) "
                             f"{'n/a' if lpb is None else f'${lpb:,.0f}'} vs ceiling ${ceil:,.0f}; gradient best "
                             f"${g_prof[-1]:,.0f} = {g_prof[-1] / ub:.1%} of the upper bound, best rule {bp / ub:.1%}")
                return 0
        lines = []
        c0 = time.process_time()                        # CPU seconds over all CP-SAT worker threads
        with LoadMonitor() as lm:
            res = model.solve(args.budget, workers=args.workers, hint=hint, seed=args.seed, log=lines,
                              params=args.cp_params)
        load = lm.summary()
        load["cpu_s"] = round(time.process_time() - c0, 1)
        run.log(f"CPU time {load['cpu_s']:.0f}s over {res.wall:.0f}s wall")
        run.log(f"machine load during the solve: mean {load['load_mean']}, max {load['load_max']} "
                f"({load['samples']} samples, {load['cpus']} CPUs; {args.workers} workers)")
        (run.dir / "cpsat_log.txt").write_text("\n".join(lines) + "\n")
        disturbed = res.status != "OPTIMAL" and res.wall < 0.95 * args.budget
        run.log(f"status {res.status}, wall {res.wall:.0f}s of {args.budget:.0f}s"
                + ("  ** STOPPED SHORT OF THE BUDGET WITHOUT PROOF: disturbed, re-run alone **" if disturbed else ""))
        if res.profit is None:
            run.set_metrics(status=res.status, wall=res.wall)
            run.headline(f"CP-SAT found no schedule ({res.status})")
            return 1
        tape_ref = cpsat.to_tape(w, res.starts)
        p_sol, c_sol, fab = cpsat.replay(cfg, cpsat.TapePolicy(cfg, tape_ref, w.t0))
        tape_ten = to_tensor_tape(cfg, sp, tape_ref)
        p_sol_t = float(exact_terms(pb, tape_ten[:, None, :])[-1, 0])
        ok_sol = abs(p_sol - res.profit) < 1e-6 and abs(p_sol_t - res.profit) < 1e-2 and fab.invalid_total == 0
        agree &= ok_sol
        run.log(f"  CP-SAT incumbent: model ${res.profit:,.2f}, reference ${p_sol:,.2f}, tensor ${p_sol_t:,.2f}, "
                f"refused {fab.invalid_total}: {'agree' if ok_sol else 'DISAGREE'}")
        np.savez_compressed(run.dir / "cpsat_schedule.npz", tape_ref=tape_ref, tape_tensor=tape_ten,
                            **{k: v for k, v in res.starts.items()})
        curve = res.curve
        bcurve = bound_curve(lines)
        run.save_series(incumbent=np.array(curve), bound=np.array(bcurve) if bcurve else np.zeros((0, 2)))
        parsed_final = bcurve[-1][1] if bcurve else None

        # ---- the comparison ---------------------------------------------------
        B = res.bound
        first_beat = next((s for s, p, _ in curve if p > g_prof[-1] + 1e-6), None)
        first_med = next((s for s, p, _ in curve if p > g_med + 1e-6), None)
        checkpoints = sorted({30.0, args.grad_wall, 300.0, args.budget})
        run.log(f"\n  dual bound ${B:,.2f} (log's last bound line ${parsed_final:,.2f})" if parsed_final else
                f"\n  dual bound ${B:,.2f}")
        run.log(f"  ceiling (ship all, unavoidable production) ${ceil:,.2f}; the tighter of the two is the "
                f"certified upper bound: ${min(B, ceil):,.2f}")
        ub = min(B, ceil)
        if lp is not None and lp["status"] == "OPTIMAL":
            ub = min(ub, lp["bound"])
            run.log(f"  LP relaxation bound ${lp['bound']:,.2f}; upper bound used below: ${ub:,.2f}")
        run.log(f"\n  {'':<36}{'profit':>11}{'of bound':>10}{'gap to bound':>14}")
        rows = [("Commander", cmd), (f"best rule {best}", bp),
                (f"gradient, median of {len(g_prof)} seeds", g_med), (f"gradient, best seed ({g_best})", g_prof[-1])]
        rows += [(f"CP-SAT incumbent at {c:.0f}s", at_time(curve, c, float("nan"))) for c in checkpoints]
        for label, p in rows:
            run.log(f"  {label:<36}{p:>11,.2f}{p / ub:>10.2%}{(ub - p) / ub:>14.2%}")
        run.log(f"\n  CP-SAT incumbent first beats the gradient's best seed at "
                f"{'never' if first_beat is None else f'{first_beat:.0f}s'}; its median at "
                f"{'never' if first_med is None else f'{first_med:.0f}s'} (one gradient run: {args.grad_wall:.0f}s on "
                f"1 process; CP-SAT: {args.workers} workers)")
        run.log("  CP-SAT window terms: " + ", ".join(f"{k} {v:,.2f}" for k, v in res.terms.items()))
        run.log("  reference terms:     " + ", ".join(f"{k} {c_sol[k]:,.2f}" for k in
                                                   ("revenue", "production", "wip_step", "inventory", "backorder")))
        run.set_metrics(pattern=args.pattern, warmup=args.warmup, status=res.status, wall=res.wall, lp=lp, load=load,
                        disturbed=disturbed, model=model.stats(), incumbent=res.profit, bound=B,
                        parsed_final_bound=parsed_final, ceiling=ceil, upper_bound=ub, commander=cmd,
                        best_rule=best, best_rule_profit=bp, gradient=g_prof, gradient_median=g_med,
                        incumbent_at={f"{c:.0f}s": at_time(curve, c) for c in checkpoints},
                        first_beats_gradient_best_s=first_beat, first_beats_gradient_median_s=first_med,
                        all_three_sims_agree=agree, terms=res.terms)
        run.headline(f"{args.pattern} W={args.warmup}, {args.budget:.0f}s, hint {args.hint}: CP-SAT ${res.profit:,.0f} "
                     f"(bound ${B:,.0f}, gap {(B - res.profit) / B:.2%}); gradient best ${g_prof[-1]:,.0f} "
                     f"({g_prof[-1] / ub:.1%} of bound), best rule ${bp:,.0f} ({bp / ub:.1%}); "
                     f"CP-SAT beats gradient best {'never' if first_beat is None else f'at {first_beat:.0f}s'}; "
                     f"sims agree {agree}" + ("; DISTURBED" if disturbed else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
