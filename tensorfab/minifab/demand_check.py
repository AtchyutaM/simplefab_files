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
from tensorfab.minifab.gradst import idle_bias, utilisation  # noqa: E402
from tensorfab.minifab.policies import make_rule  # noqa: E402
from tensorfab.minifab.spec import option_action  # noqa: E402


def init_profile(cfg, sp, t_s: int, Hw: int, u_max: float = 0.99):
    """[Hw, M] idle scores from the week-by-week load of the fluid production plan, instead of the window's mean.

    The plan is the latest-possible one at E's nominal capacity (campaign.pattern_stats): carry[k] lots must be in
    stock at the start of week k, and week k makes d[k] + carry[k+1] - carry[k] lots (= capacity whenever carry[k] > 0;
    a front-load that cannot be built before the window ships late). The opening WIP and stock and the cycle time are
    ignored. Each week's rate goes through gradst.utilisation's formula with its upper clip raised from 0.95 to
    `u_max`, so a week the plan runs at capacity gets an idle probability near zero rather than 5%."""
    from tensorfab.minifab.campaign import CAP_WEEK, pattern_stats
    d = cfg["demand"]
    wk = int(d["week_ticks"])
    weekly = [int(sum(d["schedule"][t_s + k * wk: t_s + (k + 1) * wk])) for k in range(Hw // wk)]
    c = pattern_stats(weekly)["carry"] + [0.0]
    lots = [weekly[k] + c[k + 1] - c[k] for k in range(len(weekly))]
    twins = np.array([sum(np.array_equal(sp.step_of[m], sp.step_of[j]) for j in range(sp.M)) for m in range(sp.M)])
    work = (sp.occ / sp.max_batch[:, None]).sum(axis=1)
    shifts_per_week = wk / sp.shift_ticks
    rows, uE = [], []
    for k in range(len(weekly)):
        u = np.clip(lots[k] / shifts_per_week * work / (twins * sp.shift_ticks), 0.05, u_max)
        uE.append(float(u[sp.machines.index("E")]))
        rows.append(np.log((1.0 - u) * (sp.n_valid_opts - 1) / u))
    tick_week = np.minimum(np.arange(Hw) // wk, len(weekly) - 1)
    return jnp.asarray(np.stack(rows)[tick_week], jnp.float32), {"weekly": weekly, "lots": lots, "u_E": uE}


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
    ap.add_argument("--init", choices=("mean", "profile", "rule"), default="mean",
                    help="initial scores: 'mean' (the campaign's: N(0,1) plus an idle score from the window's mean "
                         "load), 'profile' (N(0,1) plus an idle score per week from the fluid production plan's "
                         "load, see init_profile), 'rule' (warm start: the best rule's tape scaled by --init-margin, "
                         "plus N(0,1) on every batch row except row 0, which is the rule's tape exactly)")
    ap.add_argument("--init-margin", type=float, default=4.0, help="score on the rule's option for --init rule")
    ap.add_argument("--setup-price", type=float, default=0.0,
                    help="TRAINING-ONLY price per E setup: the gradient climbs profit - price x setups "
                         "(diffsim Relax.setup_price); every score is still the true profit. 0 = the campaign's gradient")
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
        dfab = DiffMiniFab(sp, Relax(mode="st", setup_price=args.setup_price))
        E = sp.machines.index("E")
        ev = make_exact_ev(pb, args.batch)
        B, Hw, M, O = args.batch, sp.H - pb.t_s, sp.M, sp.n_opts
        rate = float(np.sum(sp.demand)) / (Hw / sp.shift_ticks)
        bias = jnp.asarray(idle_bias(sp, rate), jnp.float32)
        if args.init == "profile":
            prof_bias, plan = init_profile(cfg, sp, pb.t_s, Hw)
            run.log(f"init 'profile': fluid plan {[round(x, 1) for x in plan['lots']]} lots/week, E utilisation "
                    f"{[round(x, 3) for x in plan['u_E']]} (mean-load init: {float(utilisation(sp, rate)[sp.machines.index('E')]):.3f})")
        if args.init == "rule":
            rule_tape = np.asarray(pb.run_rule(make_rule(sp, best), pb.open_state(1), trace=True)[1].action)[:, 0]
            run.log(f"init 'rule': warm start from {best}'s tape, margin {args.init_margin}")
        out, tapes = [], {}
        for seed in args.seeds:
            t0 = time.perf_counter()
            k1, _, _, _ = jax.random.split(jax.random.PRNGKey(seed + 5), 4)
            if args.init == "mean":
                theta = jax.random.normal(k1, (B, Hw, M, O)).at[..., 0].add(bias[None, None, :])
            elif args.init == "profile":
                theta = jax.random.normal(k1, (B, Hw, M, O)).at[..., 0].add(prof_bias[None, :, :])
            else:
                noise = jax.random.normal(k1, (B, Hw, M, O)).at[0].set(0.0)
                theta = dfab.encode(np.repeat(rule_tape[:, None, :], B, axis=1), scale=args.init_margin) + noise
            c0 = time.process_time()                    # CPU seconds, all threads of this process
            with LoadMonitor() as lm:
                sel, hist, norms = adam(pb, dfab, ev, theta, args.steps, args.lr, args.clip, 10)
            grad_wall = round(time.perf_counter() - t0, 1)
            grad_cpu = round(time.process_time() - c0, 1)
            tm = exact_terms(pb, sel[:, None, :])[:, 0]
            prof_ref, c, fab = reference_window(cfg, sp, sel, pb.t_s)
            d = {k: float(v) for k, v in zip(TERMS + ("profit",), tm)}
            s1 = pb.open_state(1)
            e_setups = float(np.asarray(pb.run_tape(s1, sel[:, None, :]).setups)[0, E] - np.asarray(s1.setups)[0, E])
            d.update(seed=seed, init=args.init, step0_best=float(hist[0][1]), reference_profit=prof_ref, invalid_requests=fab.invalid_total,
                     E_setups=e_setups, setup_price=args.setup_price,
                     wall_s=round(time.perf_counter() - t0, 1), grad_wall_s=grad_wall, grad_cpu_s=grad_cpu, load=lm.summary(),
                     vs_best_rule=d["profit"] - bp)
            out.append(d)
            tapes[f"seed{seed}"] = sel
            run.log(f"  seed {seed}: tensor ${d['profit']:,.0f}, reference sim ${prof_ref:,.0f} "
                    f"({d['profit'] - bp:+,.0f} vs best rule); " + ", ".join(f"{k} {d[k]:,.0f}" for k in TERMS)
                    + f"; refused requests in the reference {fab.invalid_total:,}; shipped {fab.shipped}; E setups {e_setups:.0f}")
        np.savez_compressed(run.dir / "schedules.npz", **tapes)
        gains = [d["vs_best_rule"] for d in out]
        agree = all(abs(d["profit"] - d["reference_profit"]) < 1e-3 * max(1, abs(d["profit"])) for d in out)
        run.set_metrics(best_rule=best, best_rule_profit=bp, seeds=out, reference_agrees=agree)
        label = "cold gradient" if args.init == "mean" else f"gradient ({args.init} init)"
        if args.setup_price:
            label += f", training price ${args.setup_price:g}/setup"
        run.headline(f"{args.pattern}: {label} vs best rule {best} ${bp:,.0f}: "
                     + ", ".join(f"{g:+,.0f}" for g in gains) + f" over seeds {args.seeds}; "
                     f"reference sim agrees: {agree}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
