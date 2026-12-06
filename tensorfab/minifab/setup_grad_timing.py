"""
setup_grad_timing — wall and CPU time of one cold-gradient seed with the default relaxation and with
`Relax(setup_grad=True)`, run exactly as the campaign runs a seed (demand_check: batch 8, 300 Adam steps, lr 0.1,
clip 1000, every 10 steps all 8 rows decoded and scored exactly; the update re-jitted per seed, so compile time is
included as the campaign paid it).

Pre-registered 2026-11-15 (publication plan §2.11.2 item 6, P4): setup_grad takes 90-110 s per seed where the
default took 87-89 s in the campaign (0.7).

The schedules are discarded and no profit is logged: the campaign that would use setup_grad has not been
pre-registered yet, so this run must not show its outcome. Modes alternate (default, setup_grad, default, ...) so
drift in machine load hits both; run alone.

    python -m tensorfab.minifab.setup_grad_timing                      # ~6-7 min
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_probe import adam, make_exact_ev  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.gradst import idle_bias  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ALTERNATING_92")
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1000.0)
    args = ap.parse_args()
    with Run("minifab_setup_grad_timing", params=vars(args).copy(),
             note="per-seed wall/CPU of the cold gradient, default vs setup_grad relaxation; outcomes discarded") as run:
        pb = Problem(make_demand_config(args.pattern, warmup_shifts=args.warmup))
        sp = pb.spec
        B, Hw, M, O = args.batch, sp.H - pb.t_s, sp.M, sp.n_opts
        rate = float(np.sum(sp.demand)) / (Hw / sp.shift_ticks)
        bias = jnp.asarray(idle_bias(sp, rate), jnp.float32)
        ev = make_exact_ev(pb, B)
        k1, _, _, _ = jax.random.split(jax.random.PRNGKey(args.seed + 5), 4)          # as demand_check
        theta = jax.random.normal(k1, (B, Hw, M, O)).at[..., 0].add(bias[None, None, :])
        res = {"default": [], "setup_grad": []}
        for rep in range(args.reps):
            for mode in res:
                dfab = DiffMiniFab(sp, Relax(mode="st", setup_grad=(mode == "setup_grad")))
                t0, c0 = time.perf_counter(), time.process_time()
                with LoadMonitor() as lm:
                    sel, _, _ = adam(pb, dfab, ev, theta, args.steps, args.lr, args.clip, 10)
                    np.asarray(sel)
                wall, cpu = time.perf_counter() - t0, time.process_time() - c0
                del sel                                                    # outcome not looked at
                res[mode].append({"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "load": lm.summary()})
                run.log(f"rep {rep} {mode:<10} {wall:6.1f} s wall, {cpu:6.1f} s CPU ({cpu / wall:.2f} cores); load {lm.summary()}")
        med = {k: float(np.median([r["wall_s"] for r in v])) for k, v in res.items()}
        ratio = med["setup_grad"] / med["default"]
        p4 = 90.0 <= med["setup_grad"] <= 110.0
        run.set_metrics(runs=res, median_wall_s=med, ratio=ratio, P4=bool(p4))
        run.headline(f"one seed: default {med['default']:.1f} s, setup_grad {med['setup_grad']:.1f} s wall "
                     f"(x{ratio:.3f}); P4 (90-110 s) {'held' if p4 else 'WRONG'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
