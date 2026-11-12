"""
demand_check — is the cold gradient's win on the demand problem real?

Re-runs demand_probe part 4's cold gradient with several seeds, saves each best
schedule, and replays it through the REFERENCE simulator (`minifab/sim.py`, the
Python yardstick, independent of the tensor code): Commander during the warm-up,
then the schedule tick by tick. The window profit must match the tensor score.

    python -m tensorfab.minifab.demand_check --pattern ALTERNATING_92 --seeds 0 1 2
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
from minifab.policies import Switch, make_policy  # noqa: E402
from minifab.sim import MiniFab  # noqa: E402
from tensorfab.logbook import LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_probe import (TERMS, adam, exact_terms, grid_eval,  # noqa: E402
                                            DISPATCH_FULL, make_exact_ev)
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.gradst import idle_bias  # noqa: E402
from tensorfab.minifab.spec import option_action  # noqa: E402


class Tape:
    """Reference policy that plays an option tape from tick t0 on."""

    def __init__(self, spec, tape, t0):
        self.spec, self.tape, self.t0 = spec, np.asarray(tape), int(t0)

    def decide(self, state):
        row = self.tape[state["Time"] - self.t0]
        return {m: option_action(self.spec, i, int(row[i])) for i, m in enumerate(self.spec.machines)}


def reference_window(cfg, spec, tape, t_s):
    fab = MiniFab(cfg, policy=Switch(make_policy(cfg, "lbfs-full"), Tape(spec, tape, t_s), t_s))
    fab.run(horizon=t_s)
    c0, p0 = dict(fab.costs), fab.profit_total()
    fab.run()
    c = {k: fab.costs[k] - c0[k] for k in c0}
    return fab.profit_total() - p0, c, fab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ALTERNATING_92")
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1000.0)
    args = ap.parse_args()
    with Run("minifab_demand_check", params=vars(args).copy(),
             note="Check of demand_probe's cold-gradient result: more seeds, and every best schedule "
                  "replayed through the reference simulator") as run:
        cfg = make_demand_config(args.pattern, warmup_shifts=args.warmup)
        pb = Problem(cfg)
        sp = pb.spec
        rules = grid_eval(pb, DISPATCH_FULL)
        best = max(rules, key=lambda n: rules[n]["profit"])
        bp = rules[best]["profit"]
        r_ref, _, _ = reference_window(cfg, sp, np.asarray(
            pb.run_rule(__import__("tensorfab.minifab.policies", fromlist=["make_rule"]).make_rule(sp, best),
                        pb.open_state(1), trace=True)[1].action)[:, 0], pb.t_s)
        run.log(f"{pb.describe()}\nbest of {len(rules)} rules: {best} ${bp:,.0f} (its tape in the reference sim: ${r_ref:,.0f})")
        dfab = DiffMiniFab(sp, Relax(mode="st"))
        ev = make_exact_ev(pb, args.batch)
        B, Hw, M, O = args.batch, sp.H - pb.t_s, sp.M, sp.n_opts
        rate = float(np.sum(sp.demand)) / (Hw / sp.shift_ticks)
        bias = jnp.asarray(idle_bias(sp, rate), jnp.float32)
        out, tapes = [], {}
        for seed in args.seeds:
            t0 = time.perf_counter()
            k1, _, _, _ = jax.random.split(jax.random.PRNGKey(seed + 5), 4)
            theta = jax.random.normal(k1, (B, Hw, M, O)).at[..., 0].add(bias[None, None, :])
            c0 = time.process_time()                    # CPU seconds, all threads of this process
            with LoadMonitor() as lm:
                sel, hist, norms = adam(pb, dfab, ev, theta, args.steps, args.lr, args.clip, 10)
            grad_wall = round(time.perf_counter() - t0, 1)
            grad_cpu = round(time.process_time() - c0, 1)
            tm = exact_terms(pb, sel[:, None, :])[:, 0]
            prof_ref, c, fab = reference_window(cfg, sp, sel, pb.t_s)
            d = {k: float(v) for k, v in zip(TERMS + ("profit",), tm)}
            d.update(seed=seed, reference_profit=prof_ref, invalid_requests=fab.invalid_total,
                     wall_s=round(time.perf_counter() - t0, 1), grad_wall_s=grad_wall, grad_cpu_s=grad_cpu, load=lm.summary(),
                     vs_best_rule=d["profit"] - bp)
            out.append(d)
            tapes[f"seed{seed}"] = sel
            run.log(f"  seed {seed}: tensor ${d['profit']:,.0f}, reference sim ${prof_ref:,.0f} "
                    f"({d['profit'] - bp:+,.0f} vs best rule); " + ", ".join(f"{k} {d[k]:,.0f}" for k in TERMS)
                    + f"; refused requests in the reference {fab.invalid_total:,}; shipped {fab.shipped}")
        np.savez_compressed(run.dir / "schedules.npz", **tapes)
        gains = [d["vs_best_rule"] for d in out]
        agree = all(abs(d["profit"] - d["reference_profit"]) < 1e-3 * max(1, abs(d["profit"])) for d in out)
        run.set_metrics(best_rule=best, best_rule_profit=bp, seeds=out, reference_agrees=agree)
        run.headline(f"{args.pattern}: cold gradient vs best rule {best} ${bp:,.0f}: "
                     + ", ".join(f"{g:+,.0f}" for g in gains) + f" over seeds {args.seeds}; "
                     f"reference sim agrees: {agree}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
