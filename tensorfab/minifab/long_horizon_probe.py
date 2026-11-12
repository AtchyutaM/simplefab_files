"""
Can the gradient take the whole judging horizon in one model?

CP-SAT has to plan in windows because its model grows with the horizon. The
gradient's cost per step also grows with the horizon, but only linearly, so in
principle it can optimise all 300 shifts at once. This probe measures the two
things that could stop it:

  1. cost: wall time and peak memory of one value-and-gradient at 10 / 30 / 100 /
     300 shifts, batch 8 and 64, with and without rematerialisation (each config
     in a fresh process so peak memory is its own; configs predicted to need more
     than --max-gb are skipped, not run)
  2. quality: does the gradient over 43,200 ticks still point the right way?
     D5's test (verify_diff): flip one decision, run the exact sim, and check
     whether the gradient predicted the sign of the profit change. Run at 10 and
     300 shifts, around a random score tape (stage A's start) and around the
     Commander rule's tape, with agreement split by where in the horizon the flip
     is. Also where the gradient's mass lands along the horizon.

    python -m tensorfab.minifab.long_horizon_probe
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import make_minifab_config  # noqa: E402
from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.gradst import idle_bias  # noqa: E402
from tensorfab.minifab.policies import DispatchRule  # noqa: E402
from tensorfab.minifab.spec import spec_from_config  # noqa: E402
from tensorfab.minifab.tensor_sim import TensorMiniFab, profit_breakdown  # noqa: E402

SHIFTS = (10, 30, 100, 300)


def setup(shifts, rate, holding):
    cfg = make_minifab_config(horizon_shifts=shifts, release_rate_per_shift=rate, pm=False,
                              revenue_per_lot=100.0, wip_holding_per_lot_tick=holding)
    return spec_from_config(cfg)


def random_scores(sp, B, rate, key):
    th = jax.random.normal(key, (B, sp.H, sp.M, sp.n_opts))
    return th.at[..., 0].add(jnp.asarray(idle_bias(sp, rate), jnp.float32)[None, None, :])


def child(args) -> int:
    """One cost measurement, printed as JSON on the last line."""
    sp = setup(args.child_shifts, args.rate, args.holding)
    dfab = DiffMiniFab(sp, Relax(mode="st"))
    th = random_scores(sp, args.child_batch, args.rate, jax.random.PRNGKey(0))
    remat = bool(args.child_remat)
    t0 = time.perf_counter()
    p, g = dfab.value_and_grad(th, remat=remat)
    jax.block_until_ready(g)
    first = time.perf_counter() - t0
    reps = []
    for _ in range(2):
        t0 = time.perf_counter()
        p, g = dfab.value_and_grad(th, remat=remat)
        jax.block_until_ready(g)
        reps.append(time.perf_counter() - t0)
    g = np.asarray(g)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak if sys.platform == "darwin" else peak * 1024             # bytes
    print(json.dumps({"first_s": first, "grad_s": min(reps), "peak_gb": peak / 2**30,
                      "finite": bool(np.isfinite(g).all())}))
    return 0


def flip_test(sp, dfab, fab, theta, n, rng):
    """D5 around one score tape: returns per-flip (tick, predicted, actual) and the gradient."""
    _, g = dfab.value_and_grad(theta)
    g = np.asarray(g)[0]                                                  # [H, M, O]
    base = np.asarray(dfab.decode(theta))                                 # [H, 1, M]
    flips = np.repeat(base, n, axis=1)
    ticks, pred = np.zeros(n, dtype=np.int64), np.zeros(n)
    for j in range(n):
        t, m = int(rng.integers(sp.H)), int(rng.integers(sp.M))
        old = int(base[t, 0, m])
        new = int(rng.choice([o for o in range(int(sp.n_valid_opts[m])) if o != old]))
        flips[t, j, m] = new
        ticks[j], pred[j] = t, g[t, m, new] - g[t, m, old]
    p0 = profit_breakdown(sp, fab.rollout_tape(jnp.asarray(base)))["profit"][0]
    act = np.empty(n)
    for lo in range(0, n, 256):                                            # bound memory at 300 shifts
        act[lo:lo + 256] = profit_breakdown(sp, fab.rollout_tape(jnp.asarray(flips[:, lo:lo + 256])))["profit"] - p0
    return ticks, pred, act, g, float(p0)


def rank_corr(a, b):
    """Spearman's rho, ties averaged."""
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(float)
    for r, x in ((ra, a), (rb, b)):
        for v in np.unique(x):
            idx = x == v
            r[idx] = r[idx].mean()
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=6.36)
    ap.add_argument("--holding", type=float, default=0.1)
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 64])
    ap.add_argument("--max-gb", type=float, default=36.0)
    ap.add_argument("--flips", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cost", action="store_true", help="skip part 1")
    ap.add_argument("--child-shifts", type=int)
    ap.add_argument("--child-batch", type=int)
    ap.add_argument("--child-remat", type=int)
    args = ap.parse_args()
    if args.child_shifts is not None:
        return child(args)

    params = {k: v for k, v in vars(args).items() if not k.startswith("child")}
    with Run("minifab_long_horizon_probe", params=params,
             note="Full-horizon gradient: cost to 300 shifts, and D5 sign agreement at 10 vs 300 shifts") as run:
        # ---- 1. cost -------------------------------------------------------
        run.log(f"--- cost of one value-and-gradient, release {args.rate}, fresh process per config ---")
        run.log(f"    {'shifts':>7}{'ticks':>8}{'batch':>7}{'remat':>7}{'compile+1st':>13}{'per grad':>10}"
                f"{'ns/row-tick':>13}{'peak GB':>9}{'finite':>8}")
        cost = []
        for B in ([] if args.no_cost else args.batches):
            for remat in (0, 1):
                pts = []
                for sh in SHIFTS:
                    if len(pts) >= 2:
                        (h1, m1), (h2, m2) = pts[-2], pts[-1]
                        guess = m2 + (m2 - m1) / (h2 - h1) * (sh - h2)
                        if guess > args.max_gb:
                            run.log(f"    {sh:>7}{sh * 144:>8}{B:>7}{remat:>7}   skipped: predicted {guess:.0f} GB "
                                    f"> {args.max_gb:.0f} GB")
                            cost.append({"shifts": sh, "batch": B, "remat": remat, "skipped_pred_gb": guess})
                            continue
                    cmd = [sys.executable, "-m", "tensorfab.minifab.long_horizon_probe",
                           "--rate", str(args.rate), "--holding", str(args.holding),
                           "--child-shifts", str(sh), "--child-batch", str(B), "--child-remat", str(remat)]
                    out = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
                    if out.returncode:
                        run.log(f"    {sh:>7}{sh * 144:>8}{B:>7}{remat:>7}   FAILED: {out.stderr.strip()[-200:]}")
                        cost.append({"shifts": sh, "batch": B, "remat": remat, "failed": True})
                        continue
                    r = json.loads(out.stdout.strip().splitlines()[-1])
                    pts.append((sh, r["peak_gb"]))
                    cost.append({"shifts": sh, "batch": B, "remat": remat, **r})
                    run.log(f"    {sh:>7}{sh * 144:>8}{B:>7}{remat:>7}{r['first_s']:>12.1f}s{r['grad_s']:>9.2f}s"
                            f"{r['grad_s'] / (sh * 144 * B) * 1e9:>13.0f}{r['peak_gb']:>9.1f}{str(r['finite']):>8}")

        # ---- 2. quality ----------------------------------------------------
        run.log(f"\n--- does the gradient still point the right way? D5 flips, release {args.rate} ---")
        run.log("    sign agreement = share of profit-changing flips whose sign the gradient predicted (50% = coin)")
        quality = {}
        rng = np.random.default_rng(args.seed)
        for sh in (10, 300):
            sp = setup(sh, args.rate, args.holding)
            dfab, fab = DiffMiniFab(sp, Relax(mode="st")), TensorMiniFab(sp)
            rule = DispatchRule(sp, priority="lbfs", min_batch=3, e_campaign=None)
            xs = (jnp.arange(sp.H, dtype=jnp.int32), fab.releases_for())
            _, tr = fab.compile_policy_rollout(rule, trace=True)(fab.init_state(1), rule.init(fab, 1), xs)
            bases = {"random scores": random_scores(sp, 1, args.rate, jax.random.PRNGKey(args.seed + 7)),
                     "Commander tape": dfab.encode(jnp.asarray(tr.action), 2.0)}
            for label, th in bases.items():
                t0 = time.perf_counter()
                ticks, pred, act, g, p0 = flip_test(sp, dfab, fab, th, args.flips, rng)
                moved = np.abs(act) > 1e-9
                agree = lambda mask: (float(np.mean(np.sign(pred[mask]) == np.sign(act[mask])))
                                      if mask.any() else float("nan"))
                thirds = [moved & (ticks >= i * sp.H // 3) & (ticks < (i + 1) * sp.H // 3) for i in range(3)]
                per_t = np.abs(g).sum(axis=(1, 2))
                tenths = [float(per_t[i * sp.H // 10:(i + 1) * sp.H // 10].sum() / per_t.sum()) for i in range(10)]
                quality[f"{sh}/{label}"] = {"profit": p0, "moved": int(moved.sum()), "agree": agree(moved),
                                            "agree_thirds": [agree(m) for m in thirds],
                                            "moved_thirds": [int(m.sum()) for m in thirds],
                                            "grad_tenths": tenths, "finite": bool(np.isfinite(g).all())}
                q = quality[f"{sh}/{label}"]
                worse = float(np.mean(act[moved] < 0)) if moved.any() else float("nan")
                q["majority_baseline"] = max(worse, 1 - worse)
                q["share_worse"] = worse
                q["rank_corr"] = rank_corr(pred[moved], act[moved])
                run.save_series(**{f"flips_{sh}_{label.split()[0]}_{k}": v for k, v in
                                   (("tick", ticks), ("pred", pred), ("actual", act))})
                run.log(f"    {sh:>3} shifts, {label:<15} profit {p0:>11,.0f}; {q['moved']:>4}/{args.flips} flips move it; "
                        f"agreement {q['agree']:.0%} (by third of horizon: "
                        + " / ".join(f"{a:.0%} of {k}" for a, k in zip(q["agree_thirds"], q["moved_thirds"]))
                        + f"); {time.perf_counter() - t0:.0f}s")
                run.log(f"        {worse:.0%} of the moves lower profit, so always guessing the majority sign scores "
                        f"{q['majority_baseline']:.0%}; rank correlation predicted vs actual {q['rank_corr']:+.2f}")
                run.log(f"        gradient mass by tenth of the horizon: " + " ".join(f"{x:.0%}" for x in tenths)
                        + ("" if q["finite"] else "   NON-FINITE"))
        run.set_metrics(cost=cost, quality=quality)
        c300 = [c for c in cost if c["shifts"] == 300 and "grad_s" in c]
        best = min(c300, key=lambda c: c["peak_gb"]) if c300 else None
        run.headline(("300-shift gradient: " + (f"{best['grad_s']:.1f}s, {best['peak_gb']:.1f} GB at batch "
                                                 f"{best['batch']} remat={best['remat']}" if best else "not run"))
                     + "; D5 agreement " + ", ".join(f"{k} {v['agree']:.0%}" for k, v in quality.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
