"""
Stage A of step 2b item 5: can straight-through gradients schedule the Mini-Fab?

Pre-registered in the publication plan (§2.11.1) before any run:

  setting   fixed horizon from an empty fab (default 10 shifts), PM off, revenue
            per lot out minus holding per lot-tick in the system, constant
            release rates 3.0 / 5.0 / 6.36 lots/shift
  methods   rules       every dispatch rule: LBFS/FBFS x min batch 1-3 x E
                        campaigns {none, 2, 3, 4, 6, 8, 12}, closed loop
            grad-cold   Adam on theta[B, H, M, O] through `DiffMiniFab`, from
                        random scores whose idle score is set a priori from each
                        machine's utilisation at that rate
            hc-cold     (1+1) hill-climb on option tapes from the same starts,
                        mutation-rate ladder across the batch
            grad-warm   Adam from the best rule's decisions (scores = 2 x one-hot
                        + small noise)
            hc-warm     hill-climb from the best rule's decisions
  budget    one gradient step = 3 rollouts (forward + backward), so each
            hill-climb gets 3 x steps x batch rollouts
  scoring   every figure is the schedule replayed through the EXACT integer sim
  K1        grad-cold reaches the best rule's profit at 6.36 and at 3.0 or 5.0;
            if it fails at every rate, stop and diagnose before building CP-SAT
  K2        grad-warm beats the best rule at some rate AND beats hc-warm there

    python -m tensorfab.minifab.gradst                       # ~25 min on CPU
    python -m tensorfab.minifab.gradst --rates 6.36 --steps 50   # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from minifab.config import make_minifab_config  # noqa: E402
from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.policies import DispatchRule  # noqa: E402
from tensorfab.minifab.spec import MiniFabSpec, spec_from_config  # noqa: E402
from tensorfab.minifab.tensor_sim import TensorMiniFab, profit_breakdown  # noqa: E402


METHODS = ("grad-cold", "hc-cold", "grad-warm", "hc-warm")


def warm_lr_used(args) -> float:
    return args.lr if args.warm_lr is None else args.warm_lr


# ----------------------------------------------------------------------
# a-priori initialisation
# ----------------------------------------------------------------------
def utilisation(spec: MiniFabSpec, rate: float) -> np.ndarray:
    """[M] expected busy fraction of each machine at `rate` lots/shift, full
    batches, work shared evenly between twins, setups ignored."""
    twins = np.array([sum(np.array_equal(spec.step_of[m], spec.step_of[j]) for j in range(spec.M))
                      for m in range(spec.M)])
    work = (spec.occ / spec.max_batch[:, None]).sum(axis=1)               # ticks per lot
    return np.clip(rate * work / (twins * spec.shift_ticks), 0.05, 0.95)


def idle_bias(spec: MiniFabSpec, rate: float) -> np.ndarray:
    """[M] idle score making P(idle) = 1 - utilisation when the other scores are 0."""
    u = utilisation(spec, rate)
    return np.log((1.0 - u) * (spec.n_valid_opts - 1) / u)


# ----------------------------------------------------------------------
# exact evaluation
# ----------------------------------------------------------------------
def make_exact(spec: MiniFabSpec):
    fab = TensorMiniFab(spec)
    xs_t, rel = jnp.arange(spec.H, dtype=jnp.int32), fab.releases_for()

    @jax.jit
    def ev(opts):                                         # [H, B, M] int32 -> [B]
        final = fab._scan_tape(fab.init_state(opts.shape[1]), (xs_t, rel, opts), trace=False)
        return (spec.revenue_per_lot * final.outs.astype(jnp.float32)
                - spec.wip_holding * final.sum_wip.astype(jnp.float32))

    @jax.jit
    def final_of(opts):
        return fab._scan_tape(fab.init_state(opts.shape[1]), (xs_t, rel, opts), trace=False)

    return fab, ev, final_of


def describe(spec: MiniFabSpec, final, j: int) -> Dict[str, Any]:
    """Exact float64 profit and the schedule's anatomy for row j."""
    pb = profit_breakdown(spec, final)
    e = spec.machines.index("E")
    shifts = spec.H / spec.shift_ticks
    return {"profit": float(pb["profit"][j]), "outs": int(pb["outs"][j]),
            "avg_wip": float(pb["sum_wip"][j]) / spec.H,
            "e_setups_per_shift": float(np.asarray(final.setups)[j, e]) / shifts,
            "refused": int(np.asarray(final.n_invalid)[j])}


# ----------------------------------------------------------------------
# methods
# ----------------------------------------------------------------------
def all_rules(spec: MiniFabSpec):
    for pr in ("lbfs", "fbfs"):
        for mb in (1, 2, 3):
            for camp in (None, 2, 3, 4, 6, 8, 12):
                name = f"{pr}-mb{mb}" + (f"-camp{camp}" if camp else "")
                yield name, DispatchRule(spec, priority=pr, min_batch=mb, e_campaign=camp)


def run_rules(spec: MiniFabSpec, fab: TensorMiniFab):
    xs = (jnp.arange(spec.H, dtype=jnp.int32), fab.releases_for())
    out = []
    for name, rule in all_rules(spec):
        final, tr = fab.compile_policy_rollout(rule, trace=True)(fab.init_state(1), rule.init(fab, 1), xs)
        out.append((name, describe(spec, final, 0), np.asarray(tr.action)))   # action [H, 1, M]
    return out


def adam(dfab: DiffMiniFab, ev, theta0, steps: int, lr: float, clip: float, eval_every: int):
    b1, b2, eps = 0.9, 0.999, 1e-8

    @jax.jit
    def upd(theta, m, v, t):
        _, g = dfab.value_and_grad(theta)
        gn = jnp.sqrt((g * g).sum())
        g = g * jnp.minimum(1.0, clip / (gn + 1e-12))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        theta = theta + lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
        return theta, m, v, gn

    theta, m, v = theta0, jnp.zeros_like(theta0), jnp.zeros_like(theta0)
    sel = dfab.decode(theta)
    f = np.asarray(ev(sel))
    best, best_sel = float(f.max()), sel[:, int(f.argmax())]
    hist, norms, nonfinite = [(0, best, float(f.mean()))], [], 0
    for step in range(1, steps + 1):
        theta, m, v, gn = upd(theta, m, v, jnp.float32(step))
        gn = float(gn)
        norms.append(gn)
        nonfinite += int(not np.isfinite(gn))
        if step % eval_every == 0 or step == steps:
            sel = dfab.decode(theta)
            f = np.asarray(ev(sel))
            if f.max() > best:
                best, best_sel = float(f.max()), sel[:, int(f.argmax())]
            hist.append((step, best, float(f.mean())))
    return best_sel, np.array(hist), np.array(norms), nonfinite


def hill_climb(ev, sel0, iters: int, key, n_valid: np.ndarray):
    """(1+1) hill-climb per row on [H, B, M] option tapes; mutation-rate ladder."""
    H, B, M = sel0.shape
    ladder = np.array([1, 4, 16, 64], dtype=np.float64)
    p_mut = jnp.asarray(np.resize(ladder, B) / (H * M), dtype=jnp.float32)
    nv = jnp.asarray(n_valid, dtype=jnp.float32)

    @jax.jit
    def climb(sel, key):
        def body(i, carry):
            sel, fit, key = carry
            key, k1, k2 = jax.random.split(key, 3)
            mutate = jax.random.uniform(k1, sel.shape) < p_mut[None, :, None]
            fresh = jnp.floor(jax.random.uniform(k2, sel.shape) * nv).astype(jnp.int32)
            prop = jnp.where(mutate, fresh, sel)
            f = ev(prop)
            better = f > fit
            return jnp.where(better[None, :, None], prop, sel), jnp.where(better, f, fit), key
        return lax.fori_loop(0, iters, body, (sel, ev(sel), key))

    sel, fit, _ = climb(sel0, key)
    j = int(np.argmax(np.asarray(fit)))
    return sel[:, j]


# ----------------------------------------------------------------------
def run_rate(rate: float, args, run: Run, key) -> Dict[str, Any]:
    cfg = make_minifab_config(horizon_shifts=args.shifts, release_rate_per_shift=rate, pm=False,
                              revenue_per_lot=args.revenue, wip_holding_per_lot_tick=args.holding)
    spec = spec_from_config(cfg)
    fab, ev, final_of = make_exact(spec)
    dfab = DiffMiniFab(spec, Relax(mode="st", tau_a=args.tau_a, tau_q=args.tau_q))
    B, H, M, O = args.batch, spec.H, spec.M, spec.n_opts
    run.log(f"\n--- release {rate} lots/shift, {args.shifts} shifts ({H:,} ticks), "
            f"{int(np.sum(spec.releases))} lots released ---")

    res: Dict[str, Any] = {"rate": rate}
    t0 = time.perf_counter()
    rules = run_rules(spec, fab)
    rules.sort(key=lambda r: -r[1]["profit"])
    best_name, best_rule, best_tape = rules[0]
    res["rules"] = {n: d for n, d, _ in rules}
    res["best_rule"] = best_name
    run.log(f"    {len(rules)} rules in {time.perf_counter() - t0:.0f}s; best {best_name} "
            f"${best_rule['profit']:,.0f}; lbfs-mb3 ${res['rules']['lbfs-mb3']['profit']:,.0f}; "
            f"lbfs-mb3-camp6 ${res['rules']['lbfs-mb3-camp6']['profit']:,.0f}")

    k_init, k_hc, k_warm, k_hcw = jax.random.split(key, 4)
    bias = jnp.asarray(idle_bias(spec, rate) if args.idle_init == "util" else np.zeros(M), jnp.float32)
    theta_cold = jax.random.normal(k_init, (B, H, M, O)) * args.init_scale
    theta_cold = theta_cold.at[..., 0].add(bias[None, None, :])
    run.log(f"    idle score at init: " + ", ".join(f"{n} {b:+.2f}" for n, b in zip(spec.machines, np.asarray(bias)))
            + f"  (utilisation {', '.join(f'{u:.2f}' for u in utilisation(spec, rate))})")
    warm_tape = jnp.asarray(np.repeat(best_tape, B, axis=1), dtype=jnp.int32)    # [H, B, M]
    theta_warm = dfab.encode(warm_tape, 2.0) + 0.3 * jax.random.normal(k_warm, (B, H, M, O))

    iters = 3 * args.steps
    warm_lr = args.lr if args.warm_lr is None else args.warm_lr
    sched = {}
    for label, fn in (
        ("grad-cold", lambda: adam(dfab, ev, theta_cold, args.steps, args.lr, args.clip, args.eval_every)),
        ("hc-cold", lambda: hill_climb(ev, dfab.decode(theta_cold), iters, k_hc, spec.n_valid_opts)),
        ("grad-warm", lambda: adam(dfab, ev, theta_warm, args.steps, warm_lr, args.clip, args.eval_every)),
        ("hc-warm", lambda: hill_climb(ev, warm_tape, iters, k_hcw, spec.n_valid_opts)),
    ):
        if label not in args.methods:
            continue
        t0 = time.perf_counter()
        out = fn()
        wall = time.perf_counter() - t0
        if label.startswith("grad"):
            sel, hist, norms, nonfinite = out
            run.save_series(**{f"r{rate}_{label}_hist": hist, f"r{rate}_{label}_gnorm": norms})
            extra = (f", |g| {norms[0]:.3g} -> {norms[-1]:.3g}, non-finite {nonfinite}; best at step "
                     f"{int(hist[np.argmax(hist[:, 1]), 0])}")
        else:
            sel, extra = out, ""
        d = describe(spec, final_of(sel[:, None, :]), 0)
        d["wall_s"] = round(wall, 1)
        res[label] = d
        sched[label] = np.asarray(sel)
        run.log(f"    {label:<10} ${d['profit']:>10,.0f}  ({wall:.0f}s{extra})")
    np.savez_compressed(run.dir / f"schedules_r{rate}.npz", best_rule=best_tape[:, 0], **sched)

    run.log(f"    {'method':<16}{'profit':>11}{'vs best rule':>14}{'outs':>7}{'avg WIP':>9}"
            f"{'E setups/shift':>16}{'refused':>9}")
    for label, d in [(f"rule {best_name}", best_rule)] + [(k, res[k]) for k in
                                                        ("grad-cold", "hc-cold", "grad-warm", "hc-warm")
                                                        if k in res]:
        run.log(f"    {label:<16}{d['profit']:>11,.0f}{d['profit'] - best_rule['profit']:>+14,.0f}"
                f"{d['outs']:>7}{d['avg_wip']:>9.1f}{d['e_setups_per_shift']:>16.2f}{d['refused']:>9}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=[3.0, 5.0, 6.36])
    ap.add_argument("--shifts", type=int, default=10)
    ap.add_argument("--revenue", type=float, default=100.0)
    ap.add_argument("--holding", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--warm-lr", type=float, default=None, help="Adam rate for grad-warm (default --lr)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--clip", type=float, default=1000.0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--idle-init", choices=("util", "zero"), default="util")
    ap.add_argument("--tau-a", type=float, default=1.0)
    ap.add_argument("--tau-q", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with Run("minifab_gradst", params=vars(args).copy(),
             note="Stage A (plan 2.11.1): straight-through gradient vs every rule and "
                  "equal-budget hill-climb, cold and warm-started, exact-sim scoring") as run:
        run.log(device.describe())
        key = jax.random.PRNGKey(args.seed)
        results: List[Dict[str, Any]] = []
        for rate in args.rates:
            key, sub = jax.random.split(key)
            results.append(run_rate(rate, args, run, sub))

        run.log("\n" + "=" * 92)
        run.log("SUMMARY: exact-sim profit")
        cols = tuple(c for c in METHODS if c in args.methods)
        run.log(f"  {'rate':>5}{'best rule':>24}" + "".join(f"{c:>12}" for c in cols))
        for r in results:
            br = r["rules"][r["best_rule"]]["profit"]
            run.log(f"  {r['rate']:>5}{r['best_rule'] + f' {br:,.0f}':>24}"
                    + "".join(f"{r[c]['profit']:>12,.0f}" for c in cols))
        if set(args.methods) != set(METHODS):
            run.headline(f"post-hoc diagnostic, not pre-registered (warm lr {warm_lr_used(args)}, " + ", ".join(cols) + "): " + "; ".join(
                f"{r['rate']}: " + ", ".join(f"{c} {r[c]['profit'] - r['rules'][r['best_rule']]['profit']:+,.0f}"
                                             for c in cols) for r in results) + " vs best rule")
            run.set_metrics(results=results)
            (run.dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
            return 0

        def reached(r):
            return r["grad-cold"]["profit"] >= r["rules"][r["best_rule"]]["profit"]
        by_rate = {r["rate"]: r for r in results}
        k1 = None
        if 6.36 in by_rate and ({3.0, 5.0} & set(by_rate)):
            k1 = reached(by_rate[6.36]) and any(reached(by_rate[x]) for x in (3.0, 5.0) if x in by_rate)
        k1_any = any(reached(r) for r in results)
        k2 = any(r["grad-warm"]["profit"] > r["rules"][r["best_rule"]]["profit"]
                 and r["grad-warm"]["profit"] > r["hc-warm"]["profit"] for r in results)
        run.log(f"\n  K1 (cold gradient reaches the best rule at 6.36 and at 3.0 or 5.0): "
                f"{'n/a' if k1 is None else ('PASS' if k1 else 'FAIL')}; reached at "
                f"{[r['rate'] for r in results if reached(r)] or 'no rate'}")
        run.log(f"  K2 (warm gradient beats the best rule and warm hill-climb somewhere): "
                f"{'PASS' if k2 else 'FAIL'}")

        (run.dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
        run.set_metrics(results=results, K1=k1, K1_any_rate=k1_any, K2=k2)
        gaps = ", ".join(f"{r['rate']}: cold {r['grad-cold']['profit'] - r['rules'][r['best_rule']]['profit']:+,.0f} "
                         f"warm {r['grad-warm']['profit'] - r['rules'][r['best_rule']]['profit']:+,.0f}"
                         for r in results)
        run.headline(f"K1 {'n/a' if k1 is None else ('PASS' if k1 else 'FAIL')}, K2 {'PASS' if k2 else 'FAIL'}; "
                     f"gradient vs best rule ({gaps})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
