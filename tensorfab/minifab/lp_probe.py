"""
lp_probe — where does the LP relaxation's upper bound sit below the ship-everything ceiling?

The LP bound (`minifab.cpsat.lp_bound`, HiGHS interior point) lands a near-constant ~$120 under
the hand ceiling at every opening state. This solves the LP once and splits its optimum into the
model's cost terms — revenue, production by step, waiting cost by buffer, finished goods,
backorder — overall and week by week, with E's and A/B's busy share, releases, outs and
shipments per week. The ceiling's own terms (revenue of all demand, the production floor) are
printed beside it. Run ALONE (the interior-point solve uses several threads, ~5 min).

    python -m tensorfab.minifab.lp_probe --warmup 14
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from minifab import cpsat
from minifab.config import make_demand_config
from tensorfab.logbook import LoadMonitor, Run
from tensorfab.minifab.demand import Problem
from tensorfab.minifab.demand_probe import ceiling


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ALTERNATING_92")
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--lp-params", default="solver=ipm")
    ap.add_argument("--ticks", type=int, default=0, help="smoke test only: truncate the window (ceiling no longer comparable)")
    args = ap.parse_args()
    with Run("minifab_lp_probe", params=vars(args).copy(),
             note=f"LP relaxation decomposed into cost terms ({args.pattern}, W={args.warmup})") as run:
        cfg = make_demand_config(args.pattern, warmup_shifts=args.warmup)
        w, fab = cpsat.open_window(cfg)
        if args.ticks:
            w = cpsat.window_from_fab(cfg, fab, H=w.t0 + args.ticks)
            run.log(f"SMOKE TEST: window truncated to {args.ticks} ticks; the ceiling comparison is meaningless")
        model = cpsat.WindowModel(w)
        with LoadMonitor() as lm:
            r = cpsat.lp_bound(model, params=args.lp_params, return_values=True)
        x = r.pop("x")
        run.log(f"LP {r['status']} ${r['bound']:,.4f} in {r['wall']:.0f}s ({r['variables']:,} vars); load {lm.summary()}")
        if r["status"] != "OPTIMAL":
            run.set_metrics(lp=r)
            run.headline(f"LP not optimal ({r['status']})")
            return 1
        v, P, n, S = model.v, w.prices, w.n, cpsat.SCALE
        val = lambda name: np.array([x[var.Index()] for var in v[name]])
        V = {k: val(k) for k in v}
        wk = int(cfg["demand"]["week_ticks"])
        weeks = [slice(k * wk, min(n, (k + 1) * wk)) for k in range(-(-n // wk))]
        prod_of = {1: V["L1"], 2: V["J2"], 3: V["z30"] + V["z31"], 4: V["J4"], 5: V["L5"], 6: V["z60"] + V["z61"]}
        terms = {"revenue": P["revenue"] * V["S"][-1] / S,
                 **{f"production S{s}": P["prod"][s] * prod_of[s].sum() / S for s in range(1, 7)},
                 **{f"wip b{s}": P["wip"][s] * V[f"b{s}"].sum() / S for s in range(1, 7) if P["wip"][s]},
                 "fg": P["fg"] * (V["C"].sum() - V["S"].sum() + w.fg * n) / S,
                 "backorder": P["backorder"] * float(sum(V["late"][i] for i in range(n) if model.Dlag[i] > 0)) / S}
        profit = terms["revenue"] - sum(val_ for k, val_ in terms.items() if k != "revenue")
        pb = Problem(cfg)
        ce = ceiling(pb)
        run.log(f"\nLP profit from the terms ${profit:,.4f} (solver bound ${r['bound']:,.4f}); ceiling ${ce['ceiling']:,.4f}"
                f" = revenue ${pb.spec.revenue_per_lot * ce['demand']:,.2f} − production floor ${ce['production_floor']:,.2f}")
        run.log(f"  ceiling − LP = ${ce['ceiling'] - r['bound']:,.4f}")
        prod_lp = sum(terms[f"production S{s}"] for s in range(1, 7))
        hold = sum(terms[k] for k in terms if k.startswith("wip")) + terms["fg"]
        split = {"revenue_short": pb.spec.revenue_per_lot * ce["demand"] - terms["revenue"],
                 "production_over_floor": prod_lp - ce["production_floor"],
                 "holding_wip_plus_fg": hold, "backorder": terms["backorder"]}
        run.log("  the gap, by source: " + ", ".join(f"{k} ${v_:,.2f}" for k, v_ in split.items()))
        run.log("\n  LP terms: " + ", ".join(f"{k} ${v_:,.2f}" for k, v_ in terms.items()))
        occ = w.occupancy
        rows = []
        run.log(f"\n  {'week':<6}{'E busy':>8}{'A/B busy':>10}{'released':>10}{'outs':>8}{'shipped':>9}"
                + "".join(f"{'b' + str(s) + ' $':>9}" for s in range(2, 7)) + f"{'FG $':>8}{'mean b2..b6':>13}")
        C0 = 0.0
        S0 = 0.0
        for k, sl in enumerate(weeks, 1):
            T = sl.stop - sl.start
            e_busy = V["occE"][sl].sum() / T
            ab_busy = V["occAB"][sl].sum() / (2 * T)
            rel = V["L1"][sl].sum()
            outs = V["C"][sl.stop - 1] - C0
            shp = V["S"][sl.stop - 1] - S0
            C0, S0 = V["C"][sl.stop - 1], V["S"][sl.stop - 1]
            wb = {s: P["wip"][s] * V[f"b{s}"][sl].sum() / S for s in range(2, 7)}
            fg_level = (w.fg + V["C"] - V["S"])[sl]
            fgw = P["fg"] * fg_level.sum() / S
            mean_wip = sum(V[f"b{s}"][sl].mean() for s in range(2, 7))
            rows.append({"week": k, "E_busy": e_busy, "AB_busy": ab_busy, "released": rel, "outs": outs,
                         "shipped": shp, "wip_cost": wb, "fg_cost": fgw, "mean_waiting": mean_wip})
            run.log(f"  {k:<6}{e_busy:>8.1%}{ab_busy:>10.1%}{rel:>10.1f}{outs:>8.1f}{shp:>9.1f}"
                    + "".join(f"{wb[s]:>9.2f}" for s in range(2, 7)) + f"{fgw:>8.2f}{mean_wip:>13.1f}")
        frac = np.mean([np.mean((V[k] > 1e-6) & (np.abs(V[k] - np.round(V[k])) > 1e-6)) for k in cpsat.START_KEYS])
        run.log(f"\n  share of start variables that are fractional in the LP point: {frac:.1%}")
        run.set_metrics(lp=r, terms=terms, ceiling=ce, gap=ce["ceiling"] - r["bound"], gap_split=split, weeks=rows,
                        fractional_share=float(frac), load=lm.summary())
        run.headline(f"{args.pattern} W={args.warmup}: ceiling − LP = ${ce['ceiling'] - r['bound']:,.2f} = "
                     + ", ".join(f"{k} ${v_:,.2f}" for k, v_ in split.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
