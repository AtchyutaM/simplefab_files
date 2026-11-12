"""
demand_robust — is the cold gradient's win on the demand problem robust to the
opening state, the seed and the load?

Pre-registered in the plan (§2.7.2, R1-R6) before the first run. For each
pattern x opening state (warm-up W shifts):
  - the full 768-rule grid from that exact opening state (the rule baseline is
    re-picked per state, which is generous to the rules), Commander, the ceiling;
  - for each seed, demand_probe part 4's cold gradient (per-tick option scores,
    Adam, best of batch kept by exact evaluation), scored exactly and replayed
    through the REFERENCE simulator (`minifab/sim.py`).

    python -m tensorfab.minifab.demand_robust --patterns ALTERNATING_92 --warmups 7 10 14 --seeds 0 1
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_check import reference_window  # noqa: E402
from tensorfab.minifab.demand_probe import (DISPATCH_FULL, TERMS, adam, ceiling, exact_terms,  # noqa: E402
                                            grid_eval, make_exact_ev, open_summary)
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.gradst import idle_bias  # noqa: E402


def state_hash(pb: Problem) -> str:
    h = hashlib.sha1()
    for leaf in jax.tree_util.tree_leaves(pb.open_state(1)):
        h.update(np.asarray(leaf).tobytes())
    return h.hexdigest()[:12]


def cell(pattern: str, W: int, seeds, args, run):
    cfg = make_demand_config(pattern, warmup_shifts=W)
    pb = Problem(cfg)
    sp = pb.spec
    t0 = time.perf_counter()
    rules = grid_eval(pb, DISPATCH_FULL)
    best = max(rules, key=lambda n: rules[n]["profit"])
    bp, cmd = rules[best]["profit"], rules["lbfs-mb3"]["profit"]
    ceil = ceiling(pb)["ceiling"]
    res = {"pattern": pattern, "W": W, "open": open_summary(pb), "open_hash": state_hash(pb), "ceiling": ceil,
           "commander": cmd, "best_rule": best, "best_rule_profit": bp,
           "best_rule_terms": {k: rules[best][k] for k in TERMS},
           "grid_s": round(time.perf_counter() - t0, 1), "seeds": []}
    run.log(f"\n  {pattern} W={W} (open state {res['open_hash']}, {res['open']['started']} started lots "
            f"inherited): ceiling ${ceil:,.0f}; Commander ${cmd:,.0f} ({cmd / ceil:.1%}); best rule {best} "
            f"${bp:,.0f} ({bp / ceil:.1%})")
    dfab = DiffMiniFab(sp, Relax(mode="st"))
    ev = make_exact_ev(pb, args.batch)
    B, Hw, M, O = args.batch, sp.H - pb.t_s, sp.M, sp.n_opts
    rate = float(np.sum(sp.demand)) / (Hw / sp.shift_ticks)
    bias = jnp.asarray(idle_bias(sp, rate), jnp.float32)
    for seed in seeds:
        t1 = time.perf_counter()
        k1, _, _, _ = jax.random.split(jax.random.PRNGKey(seed + 5), 4)       # as demand_probe / demand_check
        theta = jax.random.normal(k1, (B, Hw, M, O)).at[..., 0].add(bias[None, None, :])
        sel, hist, _ = adam(pb, dfab, ev, theta, args.steps, args.lr, args.clip, 10)
        tm = exact_terms(pb, sel[:, None, :])[:, 0]
        d = {k: float(v) for k, v in zip(TERMS + ("profit",), tm)}
        wall = round(time.perf_counter() - t1, 1)
        prof_ref, _, fab = reference_window(cfg, sp, sel, pb.t_s)
        d.update(seed=seed, reference_profit=prof_ref, refused=int(fab.invalid_total), shipped=int(fab.shipped),
                 wall_s=wall, best_step=int(hist[np.argmax(hist[:, 1]), 0]), vs_best_rule=d["profit"] - bp,
                 vs_commander=d["profit"] - cmd, of_ceiling=d["profit"] / ceil)
        res["seeds"].append(d)
        run.log(f"    seed {seed}: ${d['profit']:,.0f} ({d['of_ceiling']:.1%} of ceiling; {d['vs_best_rule']:+,.0f} "
                f"vs best rule, {d['vs_commander']:+,.0f} vs Commander); reference sim ${prof_ref:,.0f}; "
                + ", ".join(f"{k} {d[k]:,.0f}" for k in TERMS) + f"; {wall:.0f}s, best at step {d['best_step']}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", default=["ALTERNATING_92", "UNIFORM", "UNIFORM_50", "ALTERNATING_50"])
    ap.add_argument("--warmups", type=int, nargs="+", default=[7, 10, 14])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1000.0)
    args = ap.parse_args()
    with Run("minifab_demand_robust", params=vars(args).copy(),
             note="Robustness of the cold gradient vs the best of 768 rules on the demand problem: opening "
                  "states x seeds x loads (pre-registered R1-R6, plan 2.7.2)") as run:
        run.log(device.describe())
        cells = [cell(p, W, args.seeds, args, run) for p in args.patterns for W in args.warmups]
        bits = []
        for p in args.patterns:
            g = [s["vs_best_rule"] for c in cells if c["pattern"] == p for s in c["seeds"]]
            wins = sum(x > 0 for x in g)
            bits.append(f"{p}: beats best rule {wins}/{len(g)}, median {np.median(g):+,.0f}")
        agree = all(abs(s["profit"] - s["reference_profit"]) <= 1e-3 * max(1.0, abs(s["profit"]))
                    for c in cells for s in c["seeds"])
        under = all(s["profit"] <= c["ceiling"] + 1e-6 for c in cells for s in c["seeds"])
        run.set_metrics(cells=cells, reference_agrees=agree, all_under_ceiling=under)
        run.headline("; ".join(bits) + f"; reference sim agrees: {agree}; all under ceiling: {under}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
