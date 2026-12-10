"""
go_nogo — the computed sections of the agent go/no-go document (2026-12-06), from logged runs only.

Every number below is read from a run directory; the judgment sections (verdict, risks, recommendation) are written
by hand around these. Prints one markdown block per section to --out-dir (evidence.md, step0.md, step0b.md,
appendix.md) and a JSON of the key figures (figures.json) for charts.

    python -m tensorfab.minifab.go_nogo --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from tensorfab.logbook import RUNS_DIR

RO_RUN = "20261115-121225_minifab_release_opt"
TIMING_RUN = "20261113-215012_minifab_rule_timing"
SPEED_RUN = "20261107-123155_minifab_speed_study"
WINDOW_TICKS = 8064
COND_NAMES = {"D1": "Implant breakdowns", "D2": "Litho outages", "Q1": "Order quantity change", "Q2": "Orders pulled in"}


def latest(name: str) -> Optional[str]:
    runs = sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir() and p.name.endswith("_" + name)
                  and (p / "metrics.json").exists())
    return runs[-1] if runs else None


def M(run: str) -> Dict[str, Any]:
    return json.loads((RUNS_DIR / run / "metrics.json").read_text())


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def money(x: float) -> str:
    return f"${x:,.0f}"


def signed(x: float) -> str:
    return f"{'+' if x >= 0 else '−'}${abs(x):,.0f}"


def evidence() -> str:
    R = M(RO_RUN)["patterns"]
    P = list(R)
    lp = {p: R[p]["lp"] for p in P}
    rule = [R[p]["rule_profit"] / lp[p] for p in P]
    best = {p: max(R[p]["RA"], R[p]["LS"]) for p in P}
    plan = [best[p] / lp[p] for p in P]
    beat_cp = sum(best[p] > R[p]["cp"] for p in P)
    g3_wins = [p for p in P if R[p]["g3"] > R[p]["rule_profit"]]
    distinct = len({R[p]["rule"] for p in P})
    gain = float(np.median([best[p] - R[p]["rule_profit"] for p in P]))
    t = M(TIMING_RUN)["cases"]
    cold = [c["grid_cold_s"] for c in t.values()]
    sp = M(SPEED_RUN)["peak"]
    runs_s = sp["baseline"] / WINDOW_TICKS
    return f"""## Evidence already in hand

With demand known in advance, simple rules are already close to the bound, and a rule plus an optimised release plan beat a 30-minute solver on {beat_cp} of {len(P)} patterns, on one seed.

- **Rules:** the best of 768 rules reaches {pct(min(rule))}–{pct(max(rule))} of the LP bound across the {len(P)} demand patterns, and the best rule differs by pattern ({distinct} different rules for {len(P)} patterns). Scoring all 768 takes {min(cold):.1f}–{max(cold):.1f} s.
- **Rule plus optimised release plan** (gradient and exact local search, 120 s each): {pct(min(plan))}–{pct(max(plan))} of the bound; median gain over the best rule {signed(gain)}; it beats CP-SAT started from the rule and run for 30 minutes on {beat_cp} of {len(P)}. One seed and one opening state.
- **A fixed timetable optimised by gradient** beats the best rule on only {len(g3_wins)} of {len(P)} patterns ({', '.join(g3_wins)}): it switches litho too often and breaks when timing shifts. Two attempts to repair it failed their own checks.
- **The simulator** is exact against an independent reference and runs about {runs_s:,.0f} four-week fab-months a second on one laptop CPU (peak of the {SPEED_RUN.split('_')[0]} speed study, whose later numbers a low battery spoiled; a clean re-run is pending).

Sources: runs `{RO_RUN}`, `{TIMING_RUN}`, `{SPEED_RUN}`."""


def step0(run: Optional[str]) -> str:
    if not run:
        return "## Step 0: the value of choosing a rule on known demand\n\nPending."
    m = M(run)
    if m.get("status") != "complete":
        return f"## Step 0: the value of choosing a rule on known demand\n\nRun `{run}`: {m.get('status')}."
    R, T, v, d, c = m["results"], m["table"], m["predictions"], m["decisions"], m["controls"]
    P = list(R)
    med = lambda k: float(np.median([T[p][k] for p in P]))  # noqa: E731
    rows = "\n".join(
        f"| {p} | {T[p]['fixed_in_loss_pct']:.2f}% | {T[p]['fixed_loo_loss_pct']:.2f}% | "
        f"{T[p]['week_gain_pct']:.2f}% | {T[p]['shift_gain_pct']:.2f}% |" for p in P)

    def val(k):
        x = v[k]["value"]
        if isinstance(x, dict):
            return ", ".join(f"{q} {100 * y:.2f}%" for q, y in x.items())
        return f"{100 * x:.2f}%" if isinstance(x, float) else f"{x} of 11"
    preds = "\n".join(f"| {k} | {v[k]['text']} | {v[k]['p']:.2f} | {'held' if v[k]['held'] else '**wrong**'}: {val(k)} |"
                      for k in v)
    r1, r2, r3 = d["VC-R1"], d["VC-R2"], d["VC-R3"]
    c0 = sum(x["ok"] for x in c["c0"].values())
    c2 = max(max(x["abs_diff"].values()) for x in c["c2"].values())
    fixed = R[P[0]]["m2_in"]
    return f"""## Step 0: the value of choosing a rule on known demand

Choosing the rule per shift with hindsight gains a median {r1['median_shift_gain_pct']:.2f}% of the LP bound over the best single rule, and one fixed rule for every pattern loses a median {r1['median_fixed_loss_pct']:.2f}% ({r3['median_loo_loss_pct']:.2f}% when chosen without the pattern it is scored on). The known-demand case is therefore {'**negligible** by the pre-registered rule (VC-R1)' if r1['negligible'] else '**not negligible** by the pre-registered rule (VC-R1)'}.

| Pattern | Fixed-rule loss | Fixed-rule loss, chosen without the pattern | Gain, one rule per week | Gain, one rule per shift |
| --- | --- | --- | --- | --- |
{rows}

Losses and gains are % of the LP bound, against the per-pattern best rule. The in-sample fixed rule is `{fixed}`. Switching was searched by coordinate ascent (all 768 rules per segment, others fixed), so the gains are lower bounds; on {sum(R[p]['m4_history'][-1]['changed'] > 0 for p in P)} of {len(P)} patterns the third and last shift sweep was still improving.

| ID | Prediction | p | Result |
| --- | --- | --- | --- |
{preds}

**Decisions applied.** VC-R2: shift switching beats the optimised release plan on {r2['beats_ro']} of 11 patterns, so Step 2 tries {r2['outcome']}. Controls: the best rule reproduces phase RO's on {c0} of 11; segment-chained runs equal straight runs exactly; every switched schedule replays in the reference simulator to {c2:.0e} $. Run `{run}`."""


def beyond_undisrupted(d: Dict[str, Any], rows: List[Dict[str, Any]], top_k: int = 10) -> Dict[str, Any]:
    """Step 0b room minus the pattern's undisrupted per-shift switching gain (Step 0 M4 - M1), % of LP. Exploratory."""
    T, R = d["table"], d["results"]
    u = {p: (R[p]["m4_profit"] - R[p]["m1_profit"]) / T[p]["lp"] for p in T}
    out: Dict[str, Any] = {"undisrupted": list(u.values())}
    for c in ("D1", "D2", "Q1", "Q2", "all"):
        xs = [x["room"] - u[x["P"]] for x in rows if c == "all" or x["cond"] == c]
        if xs:
            out[c] = {"mean": float(np.mean(xs)), "median": float(np.median(xs)), "neg": sum(v < 0 for v in xs),
                      "n": len(xs)}
    pos = sorted((max(x["room"] - u[x["P"]], 0.0) for x in rows), reverse=True)
    out["top_k"], out["top_share"] = top_k, (sum(pos[:top_k]) / sum(pos)) if sum(pos) > 0 else 0.0
    out["by_key"] = {x["key"]: x["room"] - u[x["P"]] for x in rows}
    return out


def step0b(run: Optional[str], s0: Optional[str], chart: bool = False) -> str:
    """chart=True: the doc version, a chart token after the lead and no columns that repeat the chart's values."""
    head = "## Step 0b: room to react under disruptions (gate G0)"
    if not run:
        return head + "\n\nPending."
    m = M(run)
    if m.get("partial", False) or m.get("status") != "complete":
        return head + f"\n\nRun `{run}`: {m.get('status', 'incomplete')}."
    rows, pred = m["rows"], m["predictions"]
    res = m["results"]
    conds = ["D1", "D2", "Q1", "Q2"]
    names = {"D1": "Implant breakdowns (Kempf)", "D2": "Litho outages, ~1 a week, 4–12 h", "Q1": "Order quantity ±20–40%",
             "Q2": "Orders pulled in a week"}
    tab = []
    for c in conds:
        xs = [x for x in rows if x["cond"] == c]
        if not xs:
            continue
        room = [x["room"] for x in xs]
        hb = [x["hb_gain"] for x in xs]
        cost = [x["cost"] for x in xs]
        react = [x["react"] for x in xs if x["react"] is not None]
        reps = [res[x["key"]]["repairs"] for x in xs]
        tab.append(f"| {names[c]} | {len(xs)} | {pct(float(np.mean(cost)), 2)} | {pct(float(np.mean(hb)), 2)} | "
                   + ("" if chart else f"{pct(float(np.mean(room)), 2)} | ") + f"{pct(float(np.max(room)), 2)} | "
                   f"{pct(float(np.mean(react)), 2) if react else '—'} | {np.mean(reps):.0f} |")
    s0line, beyond = "", ""
    if s0:
        d = M(s0)
        if d.get("status") == "complete":
            inc = beyond_undisrupted(d, rows)
            u = inc["undisrupted"]
            s0line = (f" **But the bar was too low:** without any disruption, per-shift switching already gains a mean "
                      f"{pct(float(np.mean(u)), 2)} of LP (median {pct(float(np.median(u)), 2)}; Step 0), which clears "
                      f"1% on its own. G0 did not isolate the room that disruptions create.")
            btab = "\n".join(
                f"| {names[c]} | " + ("" if chart else f"{pct(inc[c]['mean'], 2)} | ") +
                f"{pct(inc[c]['median'], 2)} | {inc[c]['neg']} of {inc[c]['n']} |"
                for c in conds if c in inc)
            bhead = ("| Disruption | Median added room | Scenarios with less room than undisrupted |\n| --- | --- | --- |"
                     if chart else "| Disruption | Mean added room | Median added room | Scenarios with less room than "
                     "undisrupted |\n| --- | --- | --- | --- |")
            beyond = f"""

**Room the disruptions add (exploratory, not pre-registered).** Subtracting each pattern's undisrupted switching gain (Step 0, three sweeps, so this errs low) from each scenario's room:

{bhead}
{btab}
| All | {'' if chart else pct(inc['all']['mean'], 2) + ' | '}{pct(inc['all']['median'], 2)} | {inc['all']['neg']} of {inc['all']['n']} |

The added room is skewed: a few scenarios carry most of it ({inc['top_share']:.0%} of the total positive added room sits in the top {inc['top_k']} of {inc['all']['n']} scenarios), and pull-ins dominate. The two searches differ (Step 0 started from week switching and ran three sweeps; Step 0b one sweep from the hindsight best rule), so per-scenario differences near zero are search noise, not evidence."""

    def val(k):
        x = pred[k]["value"]
        if isinstance(x, dict):
            return ", ".join(f"{q} {100 * y:.2f}%" for q, y in x.items())
        if x is None:
            return "n/a"
        return f"{100 * x:.2f}%" if abs(x) < 5 else f"{x:.2f}"
    preds = "\n".join(f"| {k} | {pred[k]['text']} | {pred[k]['p']:.2f} | {'held' if pred[k]['held'] else '**wrong**'}: "
                      f"{val(k)} |" for k in pred)
    room = m["room_mean"]
    cols = ["Disruption", "Scenarios", "Fixed rule's profit change vs undisrupted", "Gain of one re-chosen rule"] + \
        ([] if chart else ["Gain of per-shift re-choice (room)"]) + ["Largest room", "Reaction-only gain", "Repairs per month"]
    thead = "| " + " | ".join(cols) + " |\n" + "| --- " * len(cols) + "|"
    tok = "\n\n<?claude block chart?>" if chart else ""
    return f"""{head}

Re-choosing the rule with hindsight beats keeping the best fixed rule by a mean {pct(room, 2)} of the LP bound over {len(rows)} disrupted scenarios, so gate G0 (at least 1%) **{'passes' if m['g0_pass'] else 'fails'}**.{s0line}{tok}

{thead}
{chr(10).join(tab)}

All columns are % of each pattern's LP bound, means over scenarios. "Room" re-chooses the rule every shift with hindsight (one search sweep), so for machine failures it includes knowing the failure times in advance; "reaction-only" changes nothing before a demand change is announced. The fixed rule's profit change compares its profit under the disruption with its undisrupted profit (negative = it lost); for demand changes that also reflects the changed orders.

| ID | Prediction | p | Result |
| --- | --- | --- | --- |
{preds}

Controls: every schedule replays in the reference simulator to {m['c3_worst']:.0e} $; demand-change scenarios start from the same opening state: {m['same_open']}. Run `{run}`.{beyond}"""


def step0c(run: Optional[str]) -> str:
    head = "## Step 0c: what a fast rule re-selection captures without foresight"
    if not run:
        return head + "\n\nPending."
    m = M(run)
    if m.get("status") != "complete":
        return head + f"\n\nRun `{run}`: {m.get('status', 'incomplete')}."
    rows, pred = m["rows"], m["predictions"]
    g = [x["mpc_gain"] for x in rows]
    sh = [x["share"] for x in rows if x["share"] is not None]
    tab = []
    names = {"D1": "Implant breakdowns (Kempf)", "D2": "Litho outages, ~1 a week, 4–12 h"}
    for c in ("D1", "D2"):
        xs = [x for x in rows if x["cond"] == c]
        if xs:
            s_ = [x["share"] for x in xs if x["share"] is not None]
            tab.append(f"| {names[c]} | {len(xs)} | {pct(float(np.mean([x['mpc_gain'] for x in xs])), 2)} | "
                       f"{pct(float(np.mean([x['room'] for x in xs])), 2)} | "
                       f"{(f'{np.median(s_):.2f}') if s_ else '—'} | {sum(x['mpc_gain'] < 0 for x in xs)} of {len(xs)} |")

    def val(k):
        x = pred[k]["value"]
        return "n/a" if x is None else (pct(x, 2) if k == "MR1" else f"{x:.2f}")
    preds = "\n".join(f"| {k} | {pred[k]['text']} | {pred[k]['p']:.2f} | {'held' if pred[k]['held'] else '**wrong**'}: "
                      f"{val(k)} |" for k in pred)
    res = m["results"].values()
    per_dec = [r["wall_s"] / len(r["seq"]) for r in res]
    n_dec = sorted({len(r["seq"]) for r in res})
    sw = [r["switches"] for r in res]
    return f"""{head}

Re-scoring all 768 rules at the start of every shift from the current state, assuming no further failures, gains a mean {pct(float(np.mean(g)), 2)} of the LP bound over keeping the fixed rule, and captures a median {(f'{np.median(sh):.2f}') if sh else 'n/a'} of the hindsight room. It decides at shift starts only ({'/'.join(map(str, n_dec))} decisions per month, median {np.median(sw):.0f} switches), not also at each failure, so it is a conservative version of the rival the agent faces.

| Disruption | Scenarios | Rolling re-selection − fixed rule | Hindsight room (Step 0b) | Median share of room captured | Worse than the fixed rule |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(tab)}

% of each pattern's LP bound, means over scenarios. A decision took a mean {np.mean(per_dec):.1f} s of simulation on one laptop CPU (less late in the month, when less remains to score); an agent's forward pass would take milliseconds (not yet measured).

| ID | Prediction | p | Result |
| --- | --- | --- | --- |
{preds}

Controls: the fixed rule's profit {'matches Step 0b on every scenario' if m['f_matches_step0b'] else '**does not match** Step 0b on some scenario'}; every realised schedule replays in the reference simulator to {m['c_ref_worst']:.0e} $. Run `{run}`."""


def _preds(pred: Dict[str, Any], fmt) -> str:
    return "\n".join(f"| {k} | {pred[k]['text']} | {pred[k]['p']:.2f} | {'held' if pred[k]['held'] else '**wrong**'}: "
                     f"{fmt(k, pred[k]['value'])} |" for k in pred)


def step0d(run: Optional[str]) -> str:
    head = "## Step 0d: rolling re-selection on known demand"
    if not run:
        return head + "\n\nPending."
    m = M(run)
    if m.get("status") != "complete":
        return head + f"\n\nRun `{run}`: {m.get('status', 'incomplete')}."
    rows, pred, res, c = m["rows"], m["predictions"], m["results"], m["controls"]
    sh = [x["share"] for x in rows if x["share"] is not None]
    tab = "\n".join(f"| {x['P']} | {pct(x['hs_gain'], 2)} | {pct(x['mpc_gain'], 2)} | {pct(x['mpc_pct_lp'], 1)} | "
                    f"{res[x['P']]['switches']} |" for x in rows)
    beats = sum(x["mpc_minus_ro"] > 0 for x in rows)
    above = sum(x["mpc_gain"] > x["hs_gain"] for x in rows)
    fmt = lambda k, v: f"{v:.2f}" if k == "MN1" else f"{v} of 11"  # noqa: E731
    return f"""{head}

Without disruptions, re-scoring all 768 rules at every shift and running the best for that shift reaches a median {np.median(sh):.2f} of the gain that hindsight per-shift switching found (Step 0), with no hindsight; it beats the optimised release plan on {beats} of 11 patterns and the hindsight search itself on {above}.

| Pattern | Hindsight per-shift gain (Step 0) | Rolling re-selection gain | Rolling re-selection, % of LP | Switches |
| --- | --- | --- | --- | --- |
{tab}

Gains are % of the LP bound over the per-pattern best rule. Without disruptions the simulator is exact, so rolling re-selection is a rollout and cannot end below the rule it starts from. In money: {money(min(r['MPC'] - r['F'] for r in res.values()))} to {money(max(r['MPC'] - r['F'] for r in res.values()))} a month, on monthly profits of {money(min(r['F'] for r in res.values()))} to {money(max(r['F'] for r in res.values()))}.

**Why it falls short.** Rolling re-selection scores each rule as if it ran unchanged to the end of the month, so it cannot value a switch planned for later; the hindsight search plans the whole sequence. The part it leaves (a median {float(np.median([1 - s for s in sh])):.2f} of the hindsight gain, mean rolling gain {pct(float(np.mean([x['mpc_gain'] for x in rows])), 2)} of LP against {pct(float(np.mean([x['hs_gain'] for x in rows])), 2)} for hindsight) is room on known demand for a policy that learns the value of later switches. The pre-registered decision rule (MN1 failed) makes it a measured target for the agent at G1.

| ID | Prediction | p | Result |
| --- | --- | --- | --- |
{_preds(pred, fmt)}

Controls: the best rule's profit equals Step 0's to {c['c1_f_equals_step0']:.0e} $; rolling re-selection ends at least {money(c['c2_min_mpc_minus_f'])} above it on every pattern; every schedule replays in the reference simulator to {c['c3_ref']:.0e} $. Run `{run}`."""


def step0e(run: Optional[str]) -> str:
    head = "## Step 0e: does anticipating failures beat the rolling baseline?"
    if not run:
        return head + "\n\nPending."
    m = M(run)
    if "rows" not in m or m.get("status") == "CONTROL FAILED":
        return head + f"\n\nRun `{run}`: {m.get('status', 'incomplete')}."
    rows, pred = m["rows"], m["predictions"]
    names = {"D1": "Implant breakdowns (Kempf)", "D2": "Litho outages, ~1 a week, 4–12 h"}
    tab = []
    for cnd in ("D1", "D2"):
        xs = [x for x in rows if x["cond"] == cnd]
        if xs:
            tab.append(f"| {names[cnd]} | {len(xs)} | {pct(float(np.mean([x['mpc_minus_f'] for x in xs])), 2)} | "
                       f"{pct(float(np.mean([x['ms_minus_f'] for x in xs])), 2)} | "
                       f"{pct(float(np.mean([x['ms_minus_mpc'] for x in xs])), 2)} | "
                       f"{sum(x['ms_minus_mpc'] > 0 for x in xs)} of {len(xs)} | "
                       f"{pct(float(np.mean([x['hs_minus_mpc'] for x in xs])), 2)} |")
    fmt = lambda k, v: "n/a" if v is None else (pct(v, 2) if k == "MS1" else (f"{v} of {m['n']}" if k == "MS2" else f"{v:.2f}"))  # noqa: E731
    K = json.loads((RUNS_DIR / run / 'params.json').read_text()).get('K')
    part = "" if m["status"] == "complete" else f" **{m['status']}** (stopped by the pre-registered stop rule; scored on the scenarios completed, in the fixed order)."
    st = _e_stats(m)
    C = M(m["step0c_run"])["results"]
    c_dec = float(np.mean([r["wall_s"] / len(r["seq"]) for r in C.values()]))
    verb = "adds" if st["mean"] > 0 else "changes profit by"
    held = m["predictions"]["MS1"]["held"]
    kcav = (f"{K} futures per score is few: more futures might gain more or less, and cost proportionally more per decision; not tested."
            if held else f"{K} futures per score is few: noisy scores can pick worse rules than more futures would, so a null result here does not rule anticipation out.")
    return f"""{head}

Scoring each rule over {K} sampled failure futures, instead of assuming no further failures, {verb} a mean {pct(m['mean_ms_minus_mpc'], 2)} of the LP bound against the nominal rolling re-selection, better on {m['wins']} of {m['n']} scenarios.{part} The median is {pct(st['median'], 2)}: {st['n_big']} scenarios gain more than 1% of LP and carry the mean. It is worse on {st['n_worse']} scenarios, by up to {pct(-st['worst'], 2)} ({st['worst_key']}, {'implant breakdowns' if st['worst_cond'] == 'D1' else 'litho outages'}), and below the fixed rule on {st['n_f_worse']}. Against the fixed rule it captures a median {st['share_med']:.2f} of Step 0b's hindsight room (rolling re-selection: {M(m['step0c_run'])['predictions']['MR2']['value']:.2f}). A decision took a mean {st['dec_s']:.1f} s against {c_dec:.1f} s for nominal rolling re-selection (same laptop CPU, other work running).

| Disruption | Scenarios | Nominal rolling − fixed rule | Sampled-future rolling − fixed rule | Sampled − nominal | Sampled better | Gap from nominal to hindsight |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(tab)}

% of each pattern's LP bound, means over scenarios (seed 0 of each condition). Futures are sampled from what is observable at each decision (the failure model's distributions, conditioned on the machine clocks and on any machine already down); the month then runs under the true failures. {kcav}{f" On {st['over_hs']} scenarios it beats Step 0b's hindsight switching, which is therefore a yardstick found by coordinate ascent, not a ceiling." if st['over_hs'] else ""}

| ID | Prediction | p | Result |
| --- | --- | --- | --- |
{_preds(pred, fmt)}

Controls: the fixed rule {'matches Step 0c on every scenario' if m['f_matches'] else '**does not match** Step 0c on some scenario'}; every schedule replays in the reference simulator to {m['c_ref_worst']:.0e} $. Run `{run}`."""


def risks(s0: Optional[str], s0b: Optional[str], s0c: Optional[str]) -> str:
    """Risks, shown vs not shown. Judgment text; every number in it is read from a run."""
    R = M(RO_RUN)["patterns"]
    P = list(R)
    beat_cp = sum(max(R[p]["RA"], R[p]["LS"]) > R[p]["cp"] for p in P)
    t = M(TIMING_RUN)["cases"]
    cold = [c["grid_cold_s"] for c in t.values()]
    T = M(s0)["table"]
    loo_max = max(T[p]["fixed_loo_loss_pct"] for p in T)
    loo_arg = max(T, key=lambda p: T[p]["fixed_loo_loss_pct"])
    inc = beyond_undisrupted(M(s0), M(s0b)["rows"])
    u = inc["undisrupted"]
    dec, r1 = "", " Steps 0c–0e measure this."
    if s0c and M(s0c).get("status") == "complete":
        C = M(s0c)
        w = [r["wall_s"] / len(r["seq"]) for r in C["results"].values()]
        dec = f" (a mean {np.mean(w):.1f} s per shift decision in Step 0c, on one laptop CPU)"
        r1 = (f" **Measured (Step 0c):** it gains a mean {pct(C['predictions']['MR1']['value'], 2)} of LP over the fixed rule"
              f" under machine disruptions and takes a median {C['predictions']['MR2']['value']:.2f} of the hindsight room.")
        s0d, s0e = latest("minifab_step0d"), latest("minifab_step0e")
        if s0d and M(s0d).get("status") == "complete":
            d = M(s0d)["predictions"]
            r1 += f" On known demand (Step 0d) it reaches a median {d['MN1']['value']:.2f} of the hindsight per-shift gain."
        if s0e and "rows" in M(s0e):
            e = M(s0e)
            es = _e_stats(e)
            r1 += (f" Scoring over sampled failure futures (Step 0e) {'adds' if es['mean'] > 0 else 'changes it by'} a mean {pct(e['mean_ms_minus_mpc'], 2)}"
                   f" of LP (median {pct(es['median'], 2)}; better on {e['wins']} of {e['n']}) at {es['dec_s']:.1f} s a decision, still negligible"
                   f" against a 12-hour shift.")
    sp = M(SPEED_RUN)["peak"]
    s0e_ = latest("minifab_step0e")
    hs_note = ""
    if s0e_ and "rows" in M(s0e_):
        o = _e_stats(M(s0e_))["over_hs"]
        hs_note = f": sampled-future re-selection beat it on {o} of {M(s0e_)['n']} scenarios" if o else ""
    return f"""## Risks: what could still sink the journal claim

**Shown so far** (one opening state, one or two seeds per scenario, 11 demand patterns):
- No single rule is safe: a fixed rule chosen without seeing the pattern loses up to {loo_max:.1f}% of the LP bound ({loo_arg}).
- Re-choosing the rule each shift has room with known demand and more under disruptions, most of all for orders pulled in.
- Every schedule behind these numbers replays exactly in an independent reference simulator, and every run is logged and pre-registered.

**Not shown, and what each could do to the claim:**
1. **A fast rival that needs no learning.** Scoring all 768 rules takes {min(cold):.1f}–{max(cold):.1f} s on Mini-Fab, so re-scoring them every shift is cheap{dec}. Whatever it captures, the agent cannot count as its own: only what the agent adds beyond it counts, and on a five-machine fab the agent's speed edge (seconds against milliseconds) is not decisive.{r1}
2. **The scale argument is untested.** A learned policy pays off where re-scoring by simulation is too slow: a real fab with hundreds of tools, many more candidate rules, or decisions every few minutes. Mini-Fab has five machines; nothing here measures that yet.
3. **Hindsight room includes foresight, and is not a ceiling.** For machine failures, Step 0b's room knows the failure times in advance; only the rolling baselines (Steps 0c and 0e) measure what is reachable without it. It is found by coordinate ascent, so it understates what hindsight switching can reach{hs_note}.
4. **G0 was a weak gate.** It passed, but per-shift switching without any disruption already clears it (mean {pct(float(np.mean(u)), 2)} of LP). The disruption-added room has median {pct(inc['all']['median'], 2)} and is concentrated in a few scenarios.
5. **Training is unproven here.** In the SimpleFab era PPO drifted under reward shaping. Here the reward is the exact shift profit and imitation of the rolling baseline gives a warm start, but no agent has been trained on Mini-Fab. Imitating rolling re-selection can at best equal it; going beyond needs RL, or hindsight switching sequences as teachers on known demand (under failures they contain foresight). Gate G1 (end of week 4) tests it.
6. **The optimisation side is thin.** Rolling CP-SAT under disruptions with its solve time charged is not built; the CP-SAT model has no downtime; and a rule plus a release plan already beat 30 minutes of CP-SAT on {beat_cp} of {len(P)} patterns, so beating CP-SAT says more about the formulation than about the agent. The LP bound and the hindsight yardsticks carry the comparison.
7. **Statistics.** One opening state, one or two seeds per scenario, conditions one at a time. A journal needs at least five seeds, held-out patterns, other opening states and combined disruptions (plan §3.5.3).
8. **Speed claims rest on one study.** The simulator peaked at about {sp['baseline'] / WINDOW_TICKS:,.0f} fab-months a second; later numbers in that study were spoiled by a low battery and a clean re-run is pending."""


VERDICT_WRITTEN = "2026-12-06 04:40 MST, after Step 0c's results and before any Step 0d or Step 0e result"


def _e_stats(E: dict) -> dict:
    """Step 0e summary beyond the pre-registered statistics: median, losses, share of hindsight room, decision time."""
    rows = E["rows"]
    d = [x["ms_minus_mpc"] for x in rows]
    room = [(x["ms_minus_f"], x["hs_minus_mpc"] + x["mpc_minus_f"]) for x in rows]
    sh = [a / b for a, b in room if b > 0.001]
    worst = min(rows, key=lambda x: x["ms_minus_mpc"])
    w = [r["wall_s"] / len(r["seq"]) for r in E["results"].values()]
    return {"mean": float(np.mean(d)), "median": float(np.median(d)), "n_worse": sum(v <= 0 for v in d),
            "worst": worst["ms_minus_mpc"], "worst_key": worst["key"].split("|")[0], "worst_cond": worst["cond"],
            "share_med": float(np.median(sh)) if sh else float("nan"), "dec_s": float(np.mean(w)),
            "over_hs": sum(x["ms_minus_mpc"] > x["hs_minus_mpc"] for x in rows), "n_big": sum(v > 0.01 for v in d), "n_f_worse": sum(x["ms_minus_f"] < 0 for x in rows)}


def _done(run: Optional[str], need: str = "status") -> bool:
    if not run:
        return False
    m = M(run)
    return ("rows" in m) if need == "rows" else m.get("status") == "complete"


def verdict(s0: str, s0b: str, s0c: Optional[str], s0d: Optional[str], s0e: Optional[str]) -> str:
    """The go/no-go verdict. Judgment text, one branch per pre-registered outcome of Steps 0d (MN1) and 0e (MS1), written
    before either result existed (VERDICT_WRITTEN); every number is read from a run."""
    T = M(s0)["table"]
    loo = [T[p]["fixed_loo_loss_pct"] for p in T]
    loo_arg = max(T, key=lambda p: T[p]["fixed_loo_loss_pct"])
    inc = beyond_undisrupted(M(s0), M(s0b)["rows"])
    facts = [f"- **Choosing the rule per pattern matters.** One fixed rule chosen without seeing the pattern loses a median "
             f"{np.median(loo):.2f}% of the LP bound and up to {max(loo):.1f}% ({loo_arg}) against the pattern's own best rule (Step 0)."]
    rb = M(s0b)["rows"]
    room = {c: float(np.mean([x["room"] for x in rb if x["cond"] == c])) for c in ("D1", "D2")}
    facts.append(f"- **Re-choosing it every shift matters too.** With hindsight, per-shift switching gains a mean "
                 f"{pct(float(np.mean(inc['undisrupted'])), 2)} of LP with no disruption at all (Step 0), and "
                 f"{pct(room['D1'], 2)} / {pct(room['D2'], 2)} under implant breakdowns / litho outages (Step 0b). "
                 f"Orders pulled in add the most room (a mean {pct(inc['Q2']['mean'], 2)} beyond the undisrupted gain).")
    s0c_ok, s0d_ok, s0e_ok = _done(s0c), _done(s0d), _done(s0e, "rows")
    if s0c_ok:
        C = M(s0c)
        w = [r["wall_s"] / len(r["seq"]) for r in C["results"].values()]
        sh2 = C['predictions']['MR2']['value']
        half = "about half" if 0.4 <= sh2 <= 0.6 else ("most" if sh2 > 0.6 else "a minority")
        facts.append(f"- **A learning-free rival takes {half} of it.** Re-scoring all 768 rules every shift (rolling re-selection, "
                     f"a mean {np.mean(w):.1f} s a decision) gains a mean {pct(C['predictions']['MR1']['value'], 2)} of LP under machine "
                     f"disruptions and captures a median {C['predictions']['MR2']['value']:.2f} of the hindsight room (Step 0c).")
    mn1 = ms1 = None
    if s0d_ok:
        D = M(s0d)
        mn1 = D["predictions"]["MN1"]["held"]
        facts.append(f"- **On known demand,** rolling re-selection reaches a median {D['predictions']['MN1']['value']:.2f} of the hindsight "
                     f"per-shift gain and beats the hindsight search itself on {D['predictions']['MN3']['value']} of 11 patterns (Step 0d).")
    if s0e_ok:
        E = M(s0e)
        ms1 = E["predictions"]["MS1"]["held"]
        es = _e_stats(E)
        facts.append(f"- **Anticipating failures** (scoring each rule over sampled failure futures) {'adds' if es['mean'] > 0 else 'changes profit by'} a mean "
                     f"{pct(E['mean_ms_minus_mpc'], 2)} of LP to rolling re-selection (median {pct(es['median'], 2)}), better on {E['wins']} of {E['n']} scenarios"
                     f"{'' if E['status'] == 'complete' else ' (' + E['status'] + ', stop rule)'} and worse by up to {pct(-es['worst'], 2)} on one; "
                     f"it captures a median {es['share_med']:.2f} of the hindsight room, at {es['dec_s']:.1f} s a decision (Step 0e).")
    if ms1 is None:
        call, why = ("**Pending Step 0e.**", "The verdict turns on whether anticipating failures beats rolling re-selection (Step 0e, MS1).")
    elif ms1:
        call = "**Go, with the claim reframed.**"
        why = ("Anticipation has measurable value over the fast baseline, as pre-registered (MS1 held). The agent's profit case is "
               "that value: sampled-future re-selection costs a multiple of rolling re-selection per decision, while an agent trained "
               "on sampled disruptions can learn to anticipate them and decide in one forward pass. The claim becomes: the agent "
               "matches or beats sampled-future re-selection on unseen patterns and disruptions, at a fraction of its decision cost.")
    else:
        call = "**Conditional go, with the claim reframed and narrowed.**"
        why = ("Anticipating failures in expectation added too little to clear the pre-registered bar (MS1 failed), so under these "
               "machine disruptions the agent cannot claim profit over rolling re-selection. The decision rule then says reframe. "
               "What remains distinct for an agent: choosing well on unseen patterns (the fixed-rule losses above), demand changes "
               "(the largest room, where rolling re-selection is not yet measured), and decision cost where re-scoring every option "
               "is impossible: a combinatorial action, such as a rule per machine group, that cannot be enumerated in seconds. "
               "Go only if one of those is made the core claim and tested by gate G1; otherwise the fallback is the measurement "
               "paper below.")
    known = ""
    if mn1 is not None:
        known = (" On known demand rolling re-selection already reaches most of the hindsight gain (MN1 held), so there the agent's "
                 "edge is decision cost and needing no simulator, not profit." if mn1 else
                 " On known demand rolling re-selection misses much of the hindsight gain (MN1 failed), so beating rollout on known "
                 "demand is a measured target for the agent at G1.")
    post = ""
    if s0e_ok:
        es = _e_stats(M(s0e))
        post = (f"\n\n**Added after Step 0e's result** (not pre-registered): {es['n_big']} scenarios gaining more than 1% of LP carry the mean (median "
                f"{pct(es['median'], 2)} against a mean {pct(es['mean'], 2)}; worse than rolling re-selection on {es['n_worse']} of "
                f"{M(s0e)['n']}), and at {es['dec_s']:.1f} s a decision against a 12-hour shift, decision cost does not bind on "
                f"Mini-Fab. So on Mini-Fab the agent has to match sampled-future re-selection on profit; \"a fraction of its decision "
                f"cost\" becomes a result only where re-scoring is too slow (weeks 5–6) or when deciding at every event. One seed "
                f"per condition so far.")
    return f"""## Verdict

{call} {why}{known}{post}

**The original framing does not survive as a profit claim.** The agent was to win because re-optimising takes 20–30 minutes per change. On Mini-Fab a rollout that needs no learning re-decides in seconds and, under machine disruptions, takes {_half(s0c)} the room, so "faster than CP-SAT" is not the journal claim. Whatever the agent claims must beat rolling re-selection, not only CP-SAT.

**What the runs say** (one opening state; one or two seeds per scenario; 11 demand patterns):
{chr(10).join(facts)}

**Fallback if gate G1 fails** (agent not trained to the bar by early January): a measurement paper on the exact tensor fab, with the ladder of methods (fixed rule, rolling re-selection, sampled-future re-selection, hindsight switching, LP bound) and phase RO's rule-plus-release-plan result. That is publishable without the agent, at a workshop or simulation conference rather than a journal.

*The verdict's text for each outcome of Steps 0d and 0e was written into the generator before those results existed ({VERDICT_WRITTEN}); the numbers are filled in from the runs.*"""


def recommendation(s0c: Optional[str], s0d: Optional[str], s0e: Optional[str]) -> str:
    """Week-by-week next steps and the decisions waiting on the user. Judgment; branches on MS1 (Step 0e), written
    before the result (VERDICT_WRITTEN)."""
    ms1 = M(s0e)["predictions"]["MS1"]["held"] if _done(s0e, "rows") else None
    n_dec = ""
    if _done(s0c):
        C = M(s0c)["results"]
        n_dec = (f" Step 0c computed {sum(len(r['seq']) for r in C.values()):,} such decisions in "
                 f"{sum(r['wall_s'] for r in C.values()) / 3600:.1f} h but kept only the chosen rule; keeping all the scores is a small change.")
    kd = ""
    if _done(s0d):
        kd = " (the target Step 0d's decision rule set)" if not M(s0d)["predictions"]["MN1"]["held"] else " (or matches it: Step 0d found it near hindsight)"
    target = {True: "sampled-future re-selection", False: "rolling re-selection",
              None: "rolling re-selection (sampled-future re-selection instead if Step 0e shows anticipation pays)"}[ms1]
    core = {True: "Train with disruptions pre-sampled per batch row, so the policy can learn to anticipate failures; compare with sampled-future re-selection at equal decision budgets.",
            False: "Make the core claim one the rollout cannot reach: a combinatorial action (for example a dispatch rule per machine group plus the gate, far too many to re-score each shift) or demand changes, where the room is largest. Test the chosen one at G1.",
            None: "Choose between anticipation (if Step 0e pays) and a combinatorial action or demand changes (if it does not) as the core claim."}[ms1]
    k_ = _k() if _done(s0e, "rows") else 4
    item4 = {True: f"**How strong a rival to register.** Step 0e scored each rule over {k_} failure futures. More futures may gain more and cost proportionally more per decision. Suggested: measure a larger number in week 2 and register G1 (b) against the stronger of the two.",
             False: "**The core claim, since anticipation did not pay:** combinatorial action, demand changes, or both.",
             None: "**The core claim if anticipation does not pay:** combinatorial action, demand changes, or both."}[ms1]
    return f"""## Recommendation and next steps

**Proceed to the agent for four weeks, against a re-registered gate G1, with the fallback paper kept warm.** Steps 0 to 0e already did most of plan Step 1: switching rules mid-month with the fab state carried over, and failures and outages in both simulators, are built and tested to the cent. The environment itself is still to build. The schedule below keeps the February date.

| When | Work | Done when |
| --- | --- | --- |
| Week 1 (Dec 7–13) | Confirm the reframe and register G1 (your decisions below). Shift-level environment on the tested segment runner: state = work in progress by step, machine status and clocks, orders left by week, time; action = one of 768 rules; reward = the shift's exact profit. Log rolling re-selection's scores for all 768 rules at every decision as teacher labels.{n_dec} | Environment reproduces Step 0c's runs to the cent |
| Week 2 (Dec 14–20) | Distil the teacher: a policy trained to rank the 768 rules from the state, leave-one-pattern-out; on known demand, add Step 0's hindsight switching sequences as a second teacher, since the rollout leaves most of that gain (Step 0d). Add two comparators: rolling re-selection triggered at every event (stronger than per shift), and rolling re-selection after demand announcements. Measure the policy's decision time. | Distilled policy within reach of the teacher on held-out patterns |
| Weeks 3–4 (Dec 21–Jan 3, holidays) | Fine-tune with RL in the tensor fab; runs can go unattended. {core} | **G1, about Jan 3** |
| Weeks 5–6 (Jan 4–17) | The decision-cost result at a scale where re-scoring is impossible (combinatorial action or a larger fab). Rolling CP-SAT with its solve time charged, if time allows. | Speed-versus-profit curve |
| Week 7 (Jan 18–24) | At least five seeds, held-out patterns, other opening states, combined disruptions, ablations. | Final tables |
| Week 8 (Jan 25–Feb 5) | Deck and draft. | Dry run |

**Proposed gate G1** (to register before any training; thresholds are yours to set): on held-out patterns and fresh disruption seeds, the agent (a) beats the fixed rule on mean profit; (b) under disruptions, recovers at least 80% of the gain over the fixed rule that {target} makes; (c) on known demand, beats rolling re-selection on mean profit{kd}; (d) decides in under 50 ms; and (e) holds over at least 3 training seeds. If G1 fails, write the fallback paper and treat the agent as future work.

**Decisions waiting on you:**
1. **The reframe.** The journal claim is no longer "faster than CP-SAT" but beating or matching rolling re-selection, with the ladder of methods as the measurement frame. Confirm or redirect.
2. **G1's thresholds** (above), before week 3.
3. **Commit tonight's work.** New code (`step0.py`, `disrupt.py`, `step0b.py` to `step0e.py`, `go_nogo.py`) and register edits are uncommitted.
4. {item4}
5. **The INFORMS abstract.** Its agent sentence names only constraint programming re-solved after every change as the rival. Suggested wording (no numbers): “We test it against two ways of re-planning after every change: re-solving with constraint programming, and re-scoring every dispatching rule in the simulator, a fast baseline that already captures much of the available gain.”"""


def _half(s0c: Optional[str]) -> str:
    if not _done(s0c):
        return "an unmeasured share of"
    v = M(s0c)["predictions"]["MR2"]["value"]
    return "about half" if 0.4 <= v <= 0.6 else ("most of" if v > 0.6 else "a minority of")


def _k() -> str:
    for name in ("minifab_step0e", "minifab_step0e_gate"):
        r = latest(name)
        if r and (RUNS_DIR / r / "params.json").exists():
            return str(json.loads((RUNS_DIR / r / "params.json").read_text()).get("K"))
    return "K"


def appendix(s0: Optional[str], s0b: Optional[str]) -> str:
    gate = latest("minifab_step0b_gate")
    return f"""## Appendix: methods, controls and runs

- **Pre-registrations:** publication plan §3.5.7 (Step 0, 00:35 MST), §3.5.8 (Step 0b, 01:00 MST), §3.5.9 (Step 0c, 01:10 MST), §3.5.10 (Step 0d) and §3.5.11 (Step 0e, both 03:20 MST, after Step 0b's results and before Step 0c's), each written before its runs; predictions and decision rules are scored in the run's own code exactly as worded. The G0 correction and the "room the disruptions add" table are exploratory, found after Step 0b ran.
- **Rolling re-selection (Steps 0c, 0d):** at each shift start, all 768 rules are scored for the rest of the month from the current state, assuming no further failures (a machine already down is assumed repaired after the expected time); the best runs for the shift if it beats the current rule by more than $0.01. **Sampled-future version (Step 0e):** the same, with each rule scored as the mean over {_k()} failure futures drawn from what is observable at the decision.
- **Step 0e gate:** with one nominal future, the sampled-future code reproduces Step 0c's choices and profit exactly; the failure sampler's moments match the failure model over 2,000 draws; one sampled-future scenario replays exactly in the reference simulator.
- **Rule switching:** a month is run in segments with the fab state and litho's campaign state carried over; tested equal to a straight run to the cent.
- **Disruptions:** a policy wrapper presents a failed machine as busy; failures are non-preemptive (the job in process finishes, then the repair starts). Gate run `{gate}`: identical to the plain rule with no disruptions, tensor equal to reference under random breakdowns, outages, switching and order-book changes, and a broken reference is caught.
- **Runs:** Step 0 `{s0}`, Step 0b `{s0b}`, Step 0c `{latest("minifab_step0c")}`, Step 0d `{latest("minifab_step0d")}`, Step 0e gate `{latest("minifab_step0e_gate")}`, Step 0e {('`' + latest("minifab_step0e") + '`') if latest("minifab_step0e") else '(running)'}, release-plan test `{RO_RUN}`, rule timing `{TIMING_RUN}`, speed `{SPEED_RUN}`. All under `tensorfab/runs/`, catalogued in the experiment register.
- **Documents:** the publication plan and the experiment register (vault, `RL project/MiniFab/`), the study page https://claude.ai/artifact/3iXmCSnX59od4KhdanDX3T and the agent slides https://claude.ai/artifact/R7tmbrCGqWZL9GAjMbTuoV."""


def ladder(s0, s0b, s0c, s0d, s0e) -> List[Dict[str, Any]]:
    """Gain over the fixed rule (% of LP, mean over patterns) of each method, by condition, on a common scenario set:
    no disruption (11 patterns) and seed 0 of D1 and D2 (11 each), the scenarios Step 0e ran."""
    R = M(RO_RUN)["patterns"]
    lp = {p: float(R[p]["lp"]) for p in R}
    out: List[Dict[str, Any]] = []
    if s0 and s0d and M(s0d).get("status") == "complete":
        A, D = M(s0)["results"], M(s0d)["results"]
        P = list(D)
        out += [{"cond": "none", "method": "rolling", "gain": 100 * float(np.mean([(D[p]["MPC"] - D[p]["F"]) / lp[p] for p in P])), "n": len(P)},
                {"cond": "none", "method": "hindsight", "gain": 100 * float(np.mean([(A[p]["m4_profit"] - A[p]["m1_profit"]) / lp[p] for p in P])), "n": len(P)}]
    if s0b and s0c and M(s0c).get("status") == "complete":
        B, C = M(s0b)["results"], M(s0c)["results"]
        E = M(s0e)["results"] if (s0e and "rows" in M(s0e)) else {}
        for cnd in ("D1", "D2"):
            keys = [k for k in C if k.endswith(f"|{cnd}|0")]
            if E:
                keys = [k for k in keys if k in E]
            out.append({"cond": cnd, "method": "rolling",
                        "gain": 100 * float(np.mean([(C[k]["MPC"] - C[k]["F"]) / lp[k.split("|")[0]] for k in keys]))})
            if E:
                out.append({"cond": cnd, "method": "sampled",
                            "gain": 100 * float(np.mean([(E[k]["MS"] - E[k]["F"]) / lp[k.split("|")[0]] for k in keys]))})
            out.append({"cond": cnd, "method": "hindsight",
                        "gain": 100 * float(np.mean([(B[k]["HS"] - B[k]["F"]) / lp[k.split("|")[0]] for k in keys]))})
            for x in out[-(3 if E else 2):]:
                x["n"] = len(keys)
    return out


def figures(s0: Optional[str], s0b: Optional[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if s0 and M(s0).get("status") == "complete":
        T = M(s0)["table"]
        out["step0"] = [{"pattern": p, "rule": T[p]["m1_pct_lp"], "plan": T[p]["ro_pct_lp"], "switch": T[p]["m4_pct_lp"]}
                        for p in T]
    if s0b and M(s0b).get("status") == "complete":
        rows = M(s0b)["rows"]
        out["step0b"] = [{"key": x["key"], "cond": x["cond"], "room": 100 * x["room"], "hb": 100 * x["hb_gain"]}
                         for x in rows]
        if s0 and M(s0).get("status") == "complete":
            inc = beyond_undisrupted(M(s0), rows)
            out["step0b_split"] = []
            for c in ("D1", "D2", "Q1", "Q2"):
                xs = [x for x in rows if x["cond"] == c]
                room = float(np.mean([x["room"] for x in xs]))
                out["step0b_split"].append({"cond": c, "label": COND_NAMES[c], "n": len(xs),
                                            "already": round(100 * (room - inc[c]["mean"]), 5),
                                            "added": round(100 * inc[c]["mean"], 5), "room": round(100 * room, 5),
                                            "added_median": round(100 * inc[c]["median"], 3)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    o = Path(a.out_dir)
    o.mkdir(parents=True, exist_ok=True)
    s0, s0b = latest("minifab_step0"), latest("minifab_step0b")
    (o / "evidence.md").write_text(evidence())
    (o / "step0.md").write_text(step0(s0))
    (o / "step0b.md").write_text(step0b(s0b, s0))
    (o / "step0b_doc.md").write_text(step0b(s0b, s0, chart=True))
    (o / "step0c.md").write_text(step0c(latest("minifab_step0c")))
    (o / "step0d.md").write_text(step0d(latest("minifab_step0d")))
    (o / "step0e.md").write_text(step0e(latest("minifab_step0e")))
    (o / "appendix.md").write_text(appendix(s0, s0b))
    if s0 and s0b:
        (o / "risks.md").write_text(risks(s0, s0b, latest("minifab_step0c")))
        (o / "verdict.md").write_text(verdict(s0, s0b, latest("minifab_step0c"), latest("minifab_step0d"), latest("minifab_step0e")))
    (o / "recommendation.md").write_text(recommendation(latest("minifab_step0c"), latest("minifab_step0d"), latest("minifab_step0e")))
    fig = figures(s0, s0b)
    fig["ladder"] = ladder(s0, s0b, latest("minifab_step0c"), latest("minifab_step0d"), latest("minifab_step0e"))
    (o / "figures.json").write_text(json.dumps(fig, indent=1))
    print(f"wrote {o} (step0 {s0}, step0b {s0b})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
