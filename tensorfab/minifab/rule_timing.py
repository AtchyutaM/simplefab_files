"""
rule_timing — how long the rule baseline takes: the 768-rule grid search, and one rule on its own.

Every campaign run picks its "best rule" with `demand_probe.grid_eval(pb, DISPATCH_FULL)`: 12 dispatch rules (priority
lbfs/fbfs x max batch 1/2/3 x E campaigning off/6), each run on the tensor sim with all 64 release gates (8 look-aheads x
8 WIP caps) as one batch, so 768 rules. That search was never timed. This times it per case, cold (first call in the
process, JAX compilation included, as a fresh run pays) and warm (the same call again, compiled), plus one rule replayed
in the reference simulator (pure Python, the whole run including the warm-up). Wall and CPU seconds; run alone.

    python -m tensorfab.minifab.rule_timing --cases ALTERNATING_92@14 PEAK_100@14 SHAPE_PPLL@14
"""

from __future__ import annotations

import argparse
import sys
import time

from tensorfab import device

device.configure()

from minifab import cpsat  # noqa: E402
from minifab.config import make_demand_config
from minifab.policies import make_policy
from tensorfab.logbook import LoadMonitor, Run
from tensorfab.minifab.demand import Problem
from tensorfab.minifab.demand_probe import DISPATCH_FULL, LOOK_SHIFTS, CAPS, grid_eval


def timed(fn):
    t0, c0 = time.perf_counter(), time.process_time()
    out = fn()
    return out, time.perf_counter() - t0, time.process_time() - c0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["ALTERNATING_92@14", "PEAK_100@14", "SHAPE_PPLL@14"])
    args = ap.parse_args()
    n_rules = len(DISPATCH_FULL) * len(LOOK_SHIFTS) * len(CAPS)
    with Run("minifab_rule_timing", params=vars(args).copy(),
             note="wall and CPU time of the best-rule grid search (cold and warm) and of one rule in the reference sim") as run:
        out = {}
        for case in args.cases:
            P, W = case.split("@")
            W = int(W)
            cfg = make_demand_config(P, warmup_shifts=W)
            pb, t_pb, c_pb = timed(lambda: Problem(cfg))
            with LoadMonitor() as lm:
                rules, t_cold, c_cold = timed(lambda: grid_eval(pb, DISPATCH_FULL))
                _, t_warm, c_warm = timed(lambda: grid_eval(pb, DISPATCH_FULL))
            best = max(rules, key=lambda n: rules[n]["profit"])
            (p_ref, _, _), t_one, c_one = timed(lambda: cpsat.replay(cfg, make_policy(cfg, best)))
            out[case] = {"pattern": P, "warmup": W, "n_rules": len(rules), "best_rule": best,
                         "best_profit": rules[best]["profit"], "reference_profit": p_ref,
                         "problem_setup_s": t_pb, "grid_cold_s": t_cold, "grid_cold_cpu_s": c_cold,
                         "grid_warm_s": t_warm, "grid_warm_cpu_s": c_warm, "one_rule_reference_s": t_one,
                         "one_rule_reference_cpu_s": c_one, "load": lm.summary()}
            run.log(f"{case}: {len(rules)} rules (expected {n_rules}); best {best} ${rules[best]['profit']:,.2f} "
                    f"(reference ${p_ref:,.2f}); problem set-up (warm-up, shared by every method) {t_pb:.1f} s; grid cold "
                    f"{t_cold:.1f} s wall / {c_cold:.1f} s CPU, warm {t_warm:.1f} s / {c_warm:.1f} s; one rule in the "
                    f"reference sim {t_one:.2f} s; load {lm.summary()}")
        run.set_metrics(cases=out, n_rules=n_rules)
        cold = [v["grid_cold_s"] for v in out.values()]
        warm = [v["grid_warm_s"] for v in out.values()]
        run.headline(f"{n_rules}-rule grid search: cold {min(cold):.1f}–{max(cold):.1f} s, warm {min(warm):.1f}–"
                     f"{max(warm):.1f} s wall; one rule in the reference sim "
                     f"{min(v['one_rule_reference_s'] for v in out.values()):.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
