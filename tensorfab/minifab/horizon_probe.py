"""
Cycle time and the test horizon.

How long a lot takes through the Mini-Fab under load, how long the fab takes to
settle after starting empty, and how far a run of a given length from empty is
from the settled values. Inputs to choosing the horizon we judge schedules on.

Tier 1 with PM off is deterministic, and a constant release rate r lots/shift
releases with an exact period: cumulative releases are floor((t+1) r / 144), so
the pattern repeats every b ticks, where r / 144 = a / b in lowest terms (48
ticks at 3.0, 1,200 at 6.36). Under an LBFS or FBFS rule the whole future is
fixed by a small state: buffer counts, each machine's job (step, lots, ticks
left) and last step, the rule's campaign counter, and the release phase. Lot
identities do not matter (FIFO priority would need head-lot ages, so it is left
out). The probe fingerprints that state at the end of every tick. The first
fingerprint to recur gives the exact tick t1 the fab enters its repeating cycle
and the cycle length P. Over one cycle the steady-state values are exact, with
no sampling error:

    throughput = outs in one cycle / P
    TPT        = WIP-ticks in one cycle / outs in one cycle       (Little's law)

Checked three ways: the fingerprint, the outs per tick and the WIP per tick all
repeat with period P for the rest of the run, and the Little TPT equals the mean
out - release of the lots released in one cycle.

    python -m tensorfab.minifab.horizon_probe            # ~5 min on CPU
"""

from __future__ import annotations

import argparse
import math
from fractions import Fraction

import numpy as np

from minifab.config import make_minifab_config, single_lot_schedule
from minifab.policies import DispatchPolicy
from minifab.sim import MiniFab
from tensorfab.logbook import Run

RATES = (3.0, 4.0, 5.0, 5.5, 6.0, 6.36, 6.5, 6.64)
RULES = [(pr, mb, camp) for pr in ("lbfs", "fbfs") for mb in (1, 2, 3)
         for camp in (None, 2, 3, 4, 6, 8, 12)]          # stage A's 42 rules
COMMANDER = "lbfs-mb3"
HORIZONS = (5, 10, 20, 30, 50, 100, 300)                 # shifts, from empty
WINDOWS = (1, 2, 5, 10, 20, 50, 100, 250)                # shifts, after warm-up


def rule_name(pr, mb, camp):
    return f"{pr}-mb{mb}" + (f"-camp{camp}" if camp else "")


def release_period(rate, shift_ticks):
    return (Fraction(str(rate)) / shift_ticks).denominator


def fingerprint(fab, pol, t, period):
    """Everything the future depends on, at the end of tick t."""
    tools = tuple((tool.finish_tick - t, tool.job.step, len(tool.job.lots), tool.last_step or 0)
                  if tool.busy else (0, 0, 0, tool.last_step or 0) for tool in fab.tools.values())
    camp = ((pol._e_run_step or 0, min(pol._e_run_count, pol.e_campaign))
            if pol.e_campaign is not None else ())
    return (tuple(len(fab.buffers[s][0]) for s in fab.steps), tools, camp, (t + 1) % period)


def run_rule(cfg, pr, mb, camp, period):
    pol = DispatchPolicy(cfg, priority=pr, min_batch=mb, e_campaign=camp)
    fab = MiniFab(cfg, pol)
    seen, fps, t1, P = {}, [], None, None
    for t in range(fab.H):
        fab.run_step(t)
        fp = fingerprint(fab, pol, t, period)
        fps.append(fp)
        if t1 is None:
            if fp in seen:
                t1, P = seen[fp], t - seen[fp]
            else:
                seen[fp] = t
    H = fab.H
    out_ticks = np.array([fab.lots[i].out_tick for i in fab.outs], dtype=np.int64)
    outs = np.bincount(out_ticks, minlength=H)[:H]                     # outs during tick t
    wip = np.asarray(fab.wip_total_log(), dtype=np.int64)                # end of tick t
    rel = np.array([fab.lots[i].release_tick for i in range(len(fab.lots))], dtype=np.int64)
    tpt = np.full(len(rel), -1, dtype=np.int64)
    for i in fab.outs:
        tpt[i] = fab.lots[i].out_tick - fab.lots[i].release_tick
    r = {"name": rule_name(pr, mb, camp), "fab": fab, "t1": t1, "P": P,
         "outs": outs, "wip": wip, "rel": rel, "tpt": tpt}
    if t1 is None:
        return r

    # the three checks
    lo = t1 + P
    r["fp_ok"] = all(fps[t] == fps[t - P] for t in range(lo + 1, H))
    r["obs_ok"] = (np.array_equal(outs[lo + 1:], outs[lo + 1 - P:H - P])
                   and np.array_equal(wip[lo + 1:], wip[lo + 1 - P:H - P]))
    cyc = slice(t1 + 1, t1 + P + 1)                                     # ticks t1+1 .. t1+P
    n_out, wip_ticks = int(outs[cyc].sum()), int(wip[cyc].sum())
    r["th"] = n_out / P                                                 # lots per tick
    r["tpt_ss"] = wip_ticks / n_out if n_out else math.inf              # ticks
    r["wip_ss"] = wip_ticks / P
    in_cyc = np.flatnonzero((rel > t1) & (rel <= t1 + P))
    r["lot_ok"] = bool(len(in_cyc)) and bool((tpt[in_cyc] >= 0).all()) and \
        abs(tpt[in_cyc].mean() - r["tpt_ss"]) < 1e-9
    r["tpt_lots"] = tpt[in_cyc]

    # where a steady-state lot spends its time, per step
    parts = np.zeros((len(in_cyc), len(fab.steps), 3))                  # wait, setup, process
    for j, i in enumerate(in_cyc):
        lot = fab.lots[int(i)]
        for k, s in enumerate(fab.steps):
            m, start, setup, finish = lot.runs[s]
            parts[j, k] = (start - lot.entries[s][0], setup, finish - start - setup)
    r["parts"] = parts.mean(axis=0)
    r["parts_ok"] = np.allclose(parts.sum(axis=(1, 2)), tpt[in_cyc])
    return r


def score(r, H, rev, h):
    """Stage A's objective over ticks [0, H) from empty."""
    return rev * r["outs"][:H].sum() - h * r["wip"][:H].sum()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=list(RATES))
    ap.add_argument("--shifts", type=int, default=600)
    ap.add_argument("--revenue", type=float, default=100.0)
    ap.add_argument("--holding", type=float, default=0.1)
    args = ap.parse_args()

    with Run("minifab_horizon_probe", params=vars(args) | {"pm": False, "rules": len(RULES)},
             note="Cycle time under load, exact warm-up and cycle from empty, horizon bias") as run:
        cfg0 = make_minifab_config(horizon_shifts=1, pm=False)
        S, tk = cfg0["shift_ticks"], cfg0["tick_minutes"]
        raw = 0
        for setups in (False, True):
            c = make_minifab_config(horizon_shifts=3, release_schedule=single_lot_schedule(3 * S),
                                    setups=setups, pm=False)
            f = MiniFab(c, DispatchPolicy(c, priority="lbfs", min_batch=1)).run()
            raw = raw or f.lots[0].out_tick
            run.log(f"one lot through an empty fab, setups {'on ' if setups else 'off'}: "
                    f"{f.lots[0].out_tick} ticks = {f.lots[0].out_tick * tk} min = {f.lots[0].out_tick / S:.2f} shifts")
        run.log(f"PM off; {args.shifts} shifts from empty; {len(RULES)} rules (stage A's set); "
                f"steady state = one exact repeating cycle")

        summary, checks_ok = {}, True
        for rate in args.rates:
            cfg = make_minifab_config(horizon_shifts=args.shifts, release_rate_per_shift=rate, pm=False,
                                      revenue_per_lot=args.revenue, wip_holding_per_lot_tick=args.holding)
            period = release_period(rate, S)
            res = [run_rule(cfg, pr, mb, camp, period) for pr, mb, camp in RULES]
            settled = [r for r in res if r["t1"] is not None and r["th"] * S > rate - 1e-9]
            for r in res:
                if r["t1"] is not None:
                    checks_ok &= r["fp_ok"] and r["obs_ok"] and r["lot_ok"] and r["parts_ok"]
            # steady-state ranking: stage A's objective per tick in the repeating cycle
            for r in settled:
                r["rate_ss"] = args.revenue * r["th"] - args.holding * r["wip_ss"]
            settled.sort(key=lambda r: -r["rate_ss"])

            run.log(f"\n--- release {rate} lots/shift (release pattern repeats every {period} ticks"
                    f" = {period / S:.2f} shifts) ---")
            run.log(f"    {len(settled)}/{len(res)} rules settle into a cycle that keeps up with releases; "
                    f"{sum(r['t1'] is None for r in res)} never repeat within {args.shifts} shifts")
            if not settled:
                cm = next(r for r in res if r["name"] == COMMANDER)
                half = len(cm["wip"]) // 2
                grow = (cm["wip"][-1] - cm["wip"][half]) / ((len(cm["wip"]) - half) / S)
                run.log(f"    no rule settles; {COMMANDER} WIP grows {grow:.2f} lots/shift")
                summary[str(rate)] = {"settled": 0}
                continue
            run.log(f"    {'rule':<16}{'warm-up':>9}{'cycle':>8}{'TPT':>7}{'TPT':>7}{'T97 T':>7}"
                    f"{'min-max':>10}{'WIP':>6}")
            run.log(f"    {'':<16}{'shifts':>9}{'shifts':>8}{'ticks':>7}{'shifts':>7}{'':>7}{'ticks':>10}{'lots':>6}")
            show = settled[:5] + [r for r in settled[5:] if r["name"] == COMMANDER]
            for r in show:
                tag = "  <- Commander" if r["name"] == COMMANDER else ""
                span = f"{r['tpt_lots'].min()}-{r['tpt_lots'].max()}"
                run.log(f"    {r['name']:<16}{r['t1'] / S:>9.1f}{r['P'] / S:>8.2f}{r['tpt_ss']:>7.0f}"
                        f"{r['tpt_ss'] / S:>7.2f}{r['tpt_ss'] / raw - 1:>7.2f}"
                        f"{span:>10}{r['wip_ss']:>6.1f}{tag}")
            if all(r["name"] != COMMANDER for r in settled):
                run.log(f"    {COMMANDER} does not settle at this rate")
            best = settled[0]
            p = best["parts"]
            run.log(f"    where {best['name']}'s steady-state lot spends its {best['tpt_ss']:.0f} ticks: "
                    f"process {p[:, 2].sum():.0f}, E setups {p[:, 1].sum():.1f}, waiting {p[:, 0].sum():.1f} ("
                    + ", ".join(f"S{s} {w:.1f}" for s, w in zip(best["fab"].steps, p[:, 0])) + ")")

            # from empty: what a run of H shifts measures, against the cycle's values
            run.log(f"    from empty, {best['name']} over H shifts vs its steady state "
                    f"(throughput {best['th'] * S:.3f}/shift, TPT {best['tpt_ss']:.0f} ticks):")
            run.log(f"    {'H':>6}{'outs/shift':>12}{'error':>8}{'mean TPT':>10}{'error':>8}{'unfinished':>12}"
                    f"{'best rule over [0,H)':>24}{'its steady loss':>17}")
            rows = []
            for Hs in HORIZONS:
                H = Hs * S
                if H > len(best["wip"]):
                    continue
                n_out = int(best["outs"][:H].sum())
                done = (best["tpt"] >= 0) & (best["rel"] + np.maximum(best["tpt"], 0) < H)
                mean_tpt = best["tpt"][done].mean() if done.any() else math.nan
                released = int((best["rel"] < H).sum())
                win = max(res, key=lambda r: score(r, H, args.revenue, args.holding))
                loss = (f"{(win['rate_ss'] - best['rate_ss']) * S:+,.0f} $/shift" if "rate_ss" in win
                        else "never settles")
                rows.append({"H": Hs, "outs_per_shift": n_out / Hs, "th_err": n_out / Hs / (best["th"] * S) - 1,
                             "mean_tpt": float(mean_tpt), "tpt_err": float(mean_tpt / best["tpt_ss"] - 1),
                             "unfinished": 1 - n_out / released, "winner": win["name"]})
                run.log(f"    {Hs:>6}{n_out / Hs:>12.3f}{rows[-1]['th_err']:>+8.1%}{mean_tpt:>10.0f}"
                        f"{rows[-1]['tpt_err']:>+8.1%}{rows[-1]['unfinished']:>12.1%}{win['name']:>24}{loss:>17}")

            # after warm-up: worst error of a window of M shifts, over every start in the cycle,
            # for the best rule and for the worst of all settling rules
            def window_err(r, M):
                co = np.concatenate([[0], np.cumsum(r["outs"])])
                cw = np.concatenate([[0], np.cumsum(r["wip"])])
                starts = np.arange(r["t1"] + 1, r["t1"] + r["P"] + 1)
                starts = starts[starts + M <= len(r["wip"])]
                if not len(starts):
                    return None
                o = co[starts + M] - co[starts]
                w = cw[starts + M] - cw[starts]
                return (float(np.abs(o / M / r["th"] - 1).max()),
                        float(np.abs(w / np.maximum(o, 1) / r["tpt_ss"] - 1).max()))

            run.log(f"    after warm-up, worst error of a window of M shifts over every start phase in the cycle:")
            run.log(f"    {'M':>6}{best['name'] + ' throughput':>32}{'TPT':>8}"
                    f"{'worst of ' + str(len(settled)) + ' rules: throughput':>34}{'TPT':>8}")
            werr = []
            for Ms in WINDOWS:
                b = window_err(best, Ms * S)
                if b is None:
                    continue
                every = [e for e in (window_err(r, Ms * S) for r in settled) if e is not None]
                worst = (max(e[0] for e in every), max(e[1] for e in every))
                werr.append({"M": Ms, "th_err": b[0], "tpt_err": b[1], "n_rules": len(every),
                             "worst_th_err": worst[0], "worst_tpt_err": worst[1]})
                run.log(f"    {Ms:>6}{b[0]:>32.1%}{b[1]:>8.1%}{worst[0]:>34.1%}{worst[1]:>8.1%}"
                        + (f"  ({len(every)} rules long enough)" if len(every) < len(settled) else ""))
            summary[str(rate)] = {
                "settled": len(settled), "best": best["name"], "warmup_shifts": best["t1"] / S,
                "cycle_shifts": best["P"] / S, "tpt_ticks": best["tpt_ss"], "wip": best["wip_ss"],
                "commander": next(({"warmup_shifts": r["t1"] / S, "tpt_ticks": r["tpt_ss"]}
                                   for r in settled if r["name"] == COMMANDER), None),
                "from_empty": rows, "windows": werr,
                "max_warmup_settled": max(r["t1"] for r in settled) / S}
            run.log(f"    warm-up across all {len(settled)} settling rules: "
                    f"{min(r['t1'] for r in settled) / S:.1f}-{max(r['t1'] for r in settled) / S:.1f} shifts")

        run.log(f"\nchecks (fingerprint, outs and WIP repeat; Little == per-lot mean; per-step parts sum "
                f"to TPT) on every rule that repeats: {'ALL PASS' if checks_ok else 'FAILED'}")
        run.set_metrics(raw_tpt_ticks=raw, by_rate=summary, checks_ok=bool(checks_ok))
        run.headline(f"raw flow {raw} ticks; steady TPT (best rule) "
                     + ", ".join(f"{k}: {v['tpt_ticks']:.0f}" for k, v in summary.items() if v.get("settled"))
                     + " ticks; warm-up (best rule) "
                     + ", ".join(f"{k}: {v['warmup_shifts']:.1f}" for k, v in summary.items() if v.get("settled"))
                     + f" shifts; checks {'pass' if checks_ok else 'FAIL'}")
    return 0 if checks_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
