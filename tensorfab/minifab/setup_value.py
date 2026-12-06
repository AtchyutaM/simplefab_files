"""
setup_value — what one E setup actually costs, in dollars, on each campaign pattern.

Mini-Fab charges no money for a setup, only time: 2 ticks (10 min) on E, the bottleneck, whenever it switches between
step 3 and step 6. That time costs money indirectly (fewer lots, later orders, longer waits). This measures how much,
to calibrate a per-setup price. For each of the 11 campaign patterns at W = 14, from the SAME warmed opening state
(only the 4-week window changes):

  rule, average    the best rule run closed-loop with setups as they are and with E's setups removed (0 ticks):
                   profit difference / the rule's setups = what one setup's 2 ticks cost it on average
  rule, marginal   the same rule with every setup 1 tick longer (3 ticks): profit lost / setups x 2 = the cost of 2
                   more ticks per setup at the rule's current setup count
  g3, average      the cold gradient's g3 tape (open-loop) replayed with setups removed: what its setups cost it as
                   scheduled (the tape does not re-time itself to use the freed ticks, so this understates them)

Back-of-envelope written down before this ran (not a registered prediction): E needs 21 ticks per lot (15 + 6), so a
setup is ~0.1 lot of litho time: ~$5 when that loses a sale ($56 margin), ~$10 when it makes a lot a week late
($100.80 backorder), ~$0 when E has slack.

    python -m tensorfab.minifab.setup_value          # ~1 min
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

import numpy as np

from tensorfab import device

device.configure()

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.policies import make_rule  # noqa: E402
from tensorfab.minifab.setup_grad_check import g3_of  # noqa: E402
from tensorfab.minifab.tensor_sim import TensorMiniFab, window_breakdown  # noqa: E402


def main() -> int:
    from tensorfab.minifab import campaign as C
    import json
    from tensorfab.logbook import RUNS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", default=["ALTERNATING_92"] + list(C.SWEEP))
    ap.add_argument("--warmup", type=int, default=14)
    args = ap.parse_args()
    with Run("minifab_setup_value", params=vars(args).copy(),
             note="dollar cost of one E setup per pattern: best rule and g3 with setups removed / lengthened") as run:
        out = {}
        for P in args.patterns:
            pb = Problem(make_demand_config(P, warmup_shifts=args.warmup))
            sp = pb.spec
            E = sp.machines.index("E")
            s_open = pb.open_state(1)
            t, rel = pb.window_xs()
            setup = np.asarray(sp.setup)
            specs = {"as is": sp,
                     "none": dataclasses.replace(sp, setup=np.zeros_like(setup)),
                     "+1 tick": dataclasses.replace(sp, setup=np.where(setup > 0, setup + 1, 0))}
            g, seed, tape, ref = g3_of(P, args.warmup)
            m = json.loads((RUNS_DIR / g / "metrics.json").read_text())
            name = m["best_rule"]
            res = {}
            for lab, spc in specs.items():
                fab = TensorMiniFab(spc)
                rule = make_rule(spc, name)
                fin = fab.compile_policy_rollout(rule)(s_open, rule.init(fab, 1, t0=pb.t_s), (t, rel))
                fg = fab._rollout(s_open, (t, rel, np.asarray(tape[:, None, :], np.int32)))
                su = lambda f: float(np.asarray(f.setups)[0, E] - np.asarray(s_open.setups)[0, E])
                inv = lambda f: float(np.asarray(f.n_invalid)[0] - np.asarray(s_open.n_invalid)[0])
                terms = lambda f: {k: float(np.asarray(v)[0]) for k, v in window_breakdown(sp, s_open, f).items()
                                   if k in ("revenue", "production", "wip_step", "inventory", "backorder", "shipped")}
                res[lab] = {"rule_profit": float(np.asarray(window_breakdown(sp, s_open, fin)["profit"])[0]),
                            "rule_setups": su(fin), "rule_terms": terms(fin),
                            "g3_profit": float(np.asarray(window_breakdown(sp, s_open, fg)["profit"])[0]),
                            "g3_setups": su(fg), "g3_terms": terms(fg), "g3_refused": inv(fg)}
            a, z, p1 = res["as is"], res["none"], res["+1 tick"]
            rec = {"best_rule": name, "g3_seed": seed, "runs": res,
                   "rule_logged": m["best_rule_profit"], "g3_logged": ref,
                   "rule_matches": abs(a["rule_profit"] - m["best_rule_profit"]) < 1e-2,
                   "g3_matches": abs(a["g3_profit"] - ref) < 1e-3 * max(1, abs(ref)),
                   "rule_avg_per_setup": (z["rule_profit"] - a["rule_profit"]) / max(a["rule_setups"], 1),
                   "rule_marginal_per_setup": 2 * (a["rule_profit"] - p1["rule_profit"]) / max(a["rule_setups"], 1),
                   "g3_avg_per_setup": (z["g3_profit"] - a["g3_profit"]) / max(a["g3_setups"], 1),
                   "rule_setup_dollars": z["rule_profit"] - a["rule_profit"],
                   "g3_setup_dollars": z["g3_profit"] - a["g3_profit"]}
            out[P] = rec
            run.log(f"{P:<16} rule {name} ({'matches' if rec['rule_matches'] else 'DIFFERS'}): {a['rule_setups']:.0f} "
                    f"setups, removing them +${rec['rule_setup_dollars']:,.0f} (${rec['rule_avg_per_setup']:.2f}/setup), "
                    f"+1 tick each −${a['rule_profit'] - p1['rule_profit']:,.0f} (${rec['rule_marginal_per_setup']:.2f} "
                    f"per 2 ticks); g3 seed {seed} ({'matches' if rec['g3_matches'] else 'DIFFERS'}): "
                    f"{a['g3_setups']:.0f} setups, removing them +${rec['g3_setup_dollars']:,.0f} "
                    f"(${rec['g3_avg_per_setup']:.2f}/setup); g3 refused requests {a['g3_refused']:.0f} -> "
                    f"{z['g3_refused']:.0f}; g3 terms as is -> no setups: " + ", ".join(
                        f"{k} {a['g3_terms'][k]:,.0f} -> {z['g3_terms'][k]:,.0f}" for k in a["g3_terms"])
                    + "; rule terms: " + ", ".join(f"{k} {a['rule_terms'][k]:,.0f} -> {z['rule_terms'][k]:,.0f}"
                                                   for k in a["rule_terms"]))
        med = {k: float(np.median([r[k] for r in out.values()]))
               for k in ("rule_avg_per_setup", "rule_marginal_per_setup", "g3_avg_per_setup")}
        bad = sum(not (r["rule_matches"] and r["g3_matches"]) for r in out.values())
        run.set_metrics(patterns=out, medians=med, replay_mismatches=bad)
        run.headline(f"one E setup costs (median over {len(out)} patterns): rule ${med['rule_avg_per_setup']:.2f} "
                     f"average, ${med['rule_marginal_per_setup']:.2f} marginal; g3 ${med['g3_avg_per_setup']:.2f} "
                     f"average; replay mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
