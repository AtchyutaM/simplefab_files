"""
baselines_report — stage 1's numbers and verdicts, from the logged runs only (publication plan §3.5.15).

Reads a `minifab_baselines` run (or its partial.json) and the LP bounds (phase RO's for the 11 test patterns, a
`minifab_lp_bounds` run for the rest), and computes per month: the teacher's gain over F and the hindsight rule's gain
over F, in dollars and as % of the month's LP bound. Then the registered predictions:

  BL1  on T1, the teacher's mean profit exceeds F's                                       (dollars; no LP needed)
  BL2  on T2, the teacher's mean gain over F (% of LP) at loads 35-55% exceeds that at 85-105%
  BL3  over all test months, HF - F (% of LP) is larger on Q1/Q2 than on D1/D2

    python -m tensorfab.minifab.baselines_report <baselines run> [<lp run>]
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from tensorfab.logbook import RUNS_DIR

RO_RUN = "20261115-121225_minifab_release_opt"
LOW, HIGH = (35.0, 45.0, 55.0), (85.0, 95.0, 105.0)


def _load(run: str) -> Dict[str, Any]:
    d = RUNS_DIR / run
    m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
    if not m.get("rows") and (d / "partial.json").exists():
        m = {**json.loads((d / "partial.json").read_text()), "partial": True}
    return m


def lp_table(lp_run: Optional[str]) -> Dict[Any, float]:
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    t = {P: float(v["lp"]) for P, v in ro.items()}
    if lp_run:
        for r in _load(lp_run).get("rows", []):
            if r["status"] == "OPTIMAL":
                t[tuple(r["weekly"])] = float(r["bound"])
    return t


def analyze(bl_run: str, lp_run: Optional[str] = None) -> Dict[str, Any]:
    m = _load(bl_run)
    lp = lp_table(lp_run)
    rows = []
    for r in m.get("rows", []):
        key = r["pattern"] or tuple(r["weekly"])
        L = lp.get(key)
        g_t, g_h = r["T_profit"] - r["F_actual"], r["HF_profit"] - r["F_actual"]
        rows.append({**{k: r[k] for k in ("set", "pattern", "u", "family", "setting", "cond", "seed")},
                     "weekly": tuple(r["weekly"]), "F": r["F_actual"], "HF": r["HF_profit"], "T": r["T_profit"],
                     "gain_T": g_t, "gain_HF": g_h, "lp": L,
                     "gain_T_pct": None if L is None else 100 * g_t / L,
                     "gain_HF_pct": None if L is None else 100 * g_h / L,
                     "switches": r["T_switches"], "decisions": r["T_decisions"]})
    mean = lambda xs: float(np.mean(xs)) if xs else None
    by_set = {}
    for s in dict.fromkeys(r["set"] for r in rows):
        rs = [r for r in rows if r["set"] == s]
        pct = [r for r in rs if r["gain_T_pct"] is not None]
        by_set[s] = {"n": len(rs), "F": mean([r["F"] for r in rs]), "HF": mean([r["HF"] for r in rs]),
                     "T": mean([r["T"] for r in rs]), "gain_T": mean([r["gain_T"] for r in rs]),
                     "gain_HF": mean([r["gain_HF"] for r in rs]),
                     "T_beats_F": sum(r["gain_T"] > 0 for r in rs), "T_loses_to_F": sum(r["gain_T"] < 0 for r in rs),
                     "n_lp": len(pct), "gain_T_pct": mean([r["gain_T_pct"] for r in pct]),
                     "gain_HF_pct": mean([r["gain_HF_pct"] for r in pct])}
    by_load = {}
    for s in ("T2", "T3"):
        for u in sorted({r["u"] for r in rows if r["set"] == s}):
            rs = [r for r in rows if r["set"] == s and r["u"] == u and r["gain_T_pct"] is not None]
            if rs:
                by_load[f"{s}@{u:g}"] = {"n": len(rs), "gain_T_pct": mean([r["gain_T_pct"] for r in rs]),
                                         "gain_HF_pct": mean([r["gain_HF_pct"] for r in rs])}
    by_cond = {}
    for c in ("none", "D1", "D2", "Q1", "Q2"):
        rs = [r for r in rows if r["cond"] == c and r["gain_T_pct"] is not None]
        if rs:
            by_cond[c] = {"n": len(rs), "gain_T_pct": mean([r["gain_T_pct"] for r in rs]),
                          "gain_HF_pct": mean([r["gain_HF_pct"] for r in rs])}
    # predictions
    pred = {}
    t1 = by_set.get("T1")
    if t1:
        pred["BL1"] = {"teacher": t1["T"], "F": t1["F"], "held": t1["T"] > t1["F"], "n": t1["n"]}
    # a verdict only when every month the prediction covers has its LP bound (otherwise: pending, with counts)
    t2all = [r for r in rows if r["set"] == "T2" and (r["u"] in LOW or r["u"] in HIGH)]
    t2 = [r for r in t2all if r["gain_T_pct"] is not None]
    lo, hi = [r["gain_T_pct"] for r in t2 if r["u"] in LOW], [r["gain_T_pct"] for r in t2 if r["u"] in HIGH]
    if t2all:
        done = len(t2) == len(t2all)
        pred["BL2"] = {"low": mean(lo), "high": mean(hi), "n_low": len(lo), "n_high": len(hi), "n_have": len(t2),
                       "n_need": len(t2all), "complete": done,
                       "held": (mean(lo) > mean(hi)) if (done and lo and hi) else None}
    qd = [r for r in rows if r["cond"] in ("Q1", "Q2", "D1", "D2")]
    q = [r["gain_HF_pct"] for r in qd if r["cond"] in ("Q1", "Q2") and r["gain_HF_pct"] is not None]
    dd = [r["gain_HF_pct"] for r in qd if r["cond"] in ("D1", "D2") and r["gain_HF_pct"] is not None]
    n_all = len(rows)
    if qd:
        done = len(q) + len(dd) == len(qd)
        pred["BL3"] = {"Q": mean(q), "D": mean(dd), "n_Q": len(q), "n_D": len(dd), "n_have": len(q) + len(dd),
                       "n_need": len(qd), "complete": done, "held": (mean(q) > mean(dd)) if (done and q and dd) else None}
    return {"bl_run": bl_run, "lp_run": lp_run, "status": m.get("status", "partial" if m.get("partial") else "?"),
            "controls": m.get("controls"), "n": n_all, "by_set": by_set, "by_load": by_load, "by_cond": by_cond,
            "predictions": pred, "missing_lp": sum(r["lp"] is None for r in rows)}


def verdict(v: Dict[str, Any]) -> str:
    return "pending" if v.get("held") is None else ("held" if v["held"] else "WRONG")


def markdown(a: Dict[str, Any]) -> str:
    f = lambda x, d=2: "–" if x is None else f"{x:,.{d}f}"
    lines = [f"Baselines run `{a['bl_run']}` ({a['status']}), LP bounds "
             f"{('`' + a['lp_run'] + '`') if a['lp_run'] else 'phase RO only'}; {a['n']} months, "
             f"{a['missing_lp']} still without an LP bound.", ""]
    c = a.get("controls") or {}
    if c:
        lines += [f"Controls: C1 F == phase RO's rule ({c['C1']['n']} patterns, names "
                  f"{'match' if c['C1']['names_match'] else 'DIFFER'}, largest difference ${c['C1']['worst']:.1e}); "
                  f"C2 shift-only teacher == Step 0c ({c.get('C2', {}).get('n', 0)} months, "
                  f"${c.get('C2', {}).get('worst', 0):.1e}); C3 reference replays ({c['C3']['n']} months, "
                  f"${(c['C3']['worst'] or 0):.1e}) — {'all pass' if c.get('pass') else 'FAIL'}.", ""]
    lines += ["| Set | Months | F, $ | Hindsight F, $ | Teacher, $ | Teacher − F, % of LP | Hindsight − F, % of LP | "
              "Teacher beats F | Teacher loses to F |", "|---|---|---|---|---|---|---|---|---|"]
    for s, v in a["by_set"].items():
        part = "" if v["n_lp"] == v["n"] else f" ({v['n_lp']} of {v['n']} months so far)"
        pct = lambda x: "–" if (x is None or v["n_lp"] == 0) else f"{x:,.2f}{part}"
        lines.append(f"| {s} | {v['n']} | {f(v['F'], 0)} | {f(v['HF'], 0)} | {f(v['T'], 0)} | {pct(v['gain_T_pct'])} | "
                     f"{pct(v['gain_HF_pct'])} | {v['T_beats_F']} | {v['T_loses_to_F']} |")
    p = a["predictions"]
    lines += ["", "| Prediction | Measured | Verdict |", "|---|---|---|"]
    if "BL1" in p:
        lines.append(f"| BL1 teacher beats F on T1 (mean) | teacher ${f(p['BL1']['teacher'])} vs F "
                     f"${f(p['BL1']['F'])} | {'held' if p['BL1']['held'] else 'WRONG'} |")
    for k, text, a_, b_ in (("BL2", "BL2 T2 gain larger at 35–55% than at 85–105%", "low", "high"),
                            ("BL3", "BL3 hindsight gain larger on Q1/Q2 than D1/D2", "Q", "D")):
        if k in p:
            v = p[k]
            lines.append(f"| {text} | " + (f"{f(v[a_], 3)}% vs {f(v[b_], 3)}% of LP" if v["complete"] else
                                           f"LP bounds for {v['n_have']} of {v['n_need']} months") +
                         f" | {verdict(v)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    a = analyze(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(markdown(a))
