"""
env_speed — how fast the agent environment runs a batch of training months, by batch size and decision timing.

The bench (`bench.py`) times the bare simulator on a fixed tape. Training runs the agent environment instead: each fab
its own month (`months.training_months`), the flexible rule, decisions at shift starts and, optionally, right after
events. A step returns to Python whenever ANY fab is due, so with events on and many fabs the batch may stop almost
every tick. This times a whole month of random decisions at level A0 for each batch size and timing:

    fab-ticks per second    B x (ticks in the month) / wall time of the month (warm: the second month)
    steps                   how many times the month returned to Python
    observe share           the share of the wall time spent building observations on the host

    python -m tensorfab.minifab.env_speed --batches 1000 4000 8000 16000      # logged; run alone
    python -m tensorfab.minifab.env_speed --batches 256 --smoke               # plumbing check
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing  # noqa: E402
from tensorfab.minifab.choices import preset  # noqa: E402
from tensorfab.minifab.months import training_months  # noqa: E402

TIMINGS = {"shift": Timing(every_shifts=1, on_events=False, latency_ticks=0),
           "shift+events": Timing(every_shifts=1, on_events=True, latency_ticks=0)}


def one_month(env, space, scens, timing, rng):
    """Run one month with random A0 decisions; (wall s, steps, observe s, decisions)."""
    B = len(scens)
    t0 = time.perf_counter()
    es = env.reset(B, space, timing, record=False, scenarios=scens)
    steps, obs_s, decisions = 0, 0.0, 0
    while not es.done:
        t1 = time.perf_counter()
        env.observe(es)
        obs_s += time.perf_counter() - t1
        decisions += int(es.due.sum())
        es, _ = env.step(es, space.sample_actions(rng, B))
        steps += 1
    env.profit(es)
    return time.perf_counter() - t0, steps, obs_s, decisions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", type=int, default=[1000, 4000, 8000, 16000])
    ap.add_argument("--timings", nargs="+", default=list(TIMINGS), choices=list(TIMINGS))
    ap.add_argument("--smoke", action="store_true", help="one small batch, plumbing only (not a result)")
    args = ap.parse_args()
    name = "minifab_env_speed_smoke" if args.smoke else "minifab_env_speed"
    with Run(name, params=vars(args).copy(),
             note="agent environment speed by batch size and decision timing (training months, level A0, random "
                  "decisions); exploratory") as run:
        env = AgentEnv("PEAK_120")
        space = preset(env.spec, "A0")
        ticks = env.H - env.t_s
        rows, mon = [], LoadMonitor()
        mon.__enter__()
        for B in args.batches:
            rng = np.random.default_rng(B)
            t0 = time.perf_counter()
            scens = [m.scenario(env) for m in training_months(rng, B)]
            env.open_states(scens)                                     # warm-ups cached before timing
            prep = time.perf_counter() - t0
            for tname in args.timings:
                tm = TIMINGS[tname]
                cold = one_month(env, space, scens, tm, rng)           # includes compilation
                warm = one_month(env, space, scens, tm, rng)
                wall, steps, obs_s, dec = warm
                r = {"B": B, "timing": tname, "prep_s": round(prep, 1), "cold_s": round(cold[0], 2),
                     "warm_s": round(wall, 2), "steps": steps, "decisions": dec,
                     "fab_ticks_per_s": round(B * ticks / wall), "observe_share": round(obs_s / wall, 3),
                     "ms_per_step": round(1000 * wall / steps, 2)}
                rows.append(r)
                run.log(f"  B={B:>6,}  {tname:<13} warm {wall:7.2f} s  cold {cold[0]:7.2f} s  steps {steps:>6,}  "
                        f"{r['fab_ticks_per_s']:>12,} fab-ticks/s  observe {100 * r['observe_share']:.0f}%  "
                        f"{r['ms_per_step']} ms/step")
        mon.__exit__(None, None, None)
        load = mon.summary()
        run.set_metrics(rows=rows, ticks_per_month=int(ticks), load=load)
        best = {t: max((r for r in rows if r["timing"] == t), key=lambda r: r["fab_ticks_per_s"]) for t in args.timings}
        run.headline("env speed: " + "; ".join(f"{t} peak {b['fab_ticks_per_s']:,} fab-ticks/s at B={b['B']:,} "
                                               f"({b['steps']:,} steps/month)" for t, b in best.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
