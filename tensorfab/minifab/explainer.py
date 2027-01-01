"""
explainer — the Mini-Fab study as one illustrated page: the problem, the publication plan, every experiment, the
results, what we learned, and the next step. Every number on the page is computed here from logged runs (through
experiment_register and demand_writeup); the prose around them is fixed text. Re-run after any new result.

    python -m tensorfab.minifab.explainer --out /path/to/minifab_study.html
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from minifab.config import make_demand_config
from tensorfab.minifab import campaign as C
from tensorfab.minifab import demand_writeup as WU
from tensorfab.minifab import experiment_register as ER
from tensorfab.minifab.demand_writeup import metrics
from tensorfab.minifab.spec import spec_from_config

E = html.escape


# --------------------------------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------------------------------
def money(x: float, dp: int = 0) -> str:
    s = f"{abs(x):,.{dp}f}"
    return ("−$" if x < 0 else "$") + s


def signed(x: float) -> str:
    return ("+" if x >= 0 else "−") + f"${abs(x):,.0f}"


def pct(x: float, dp: int = 1) -> str:
    return f"{100 * x:.{dp}f}%"


def rng(xs: Sequence[float], f) -> str:
    return f"{f(min(xs))}–{f(max(xs))}" if min(xs) != max(xs) else f(min(xs))


def md_inline(s: str) -> str:
    """The register's one-liners carry **bold** and `code`; render those, escape the rest."""
    s = E(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def short(P: str) -> str:
    return P.replace("ALTERNATING_92", "ALT_92")


# --------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------
def gather() -> Dict[str, Any]:
    D = WU.load_all()
    F, S = ER.firmup_data(), ER.sweep_data()
    rows = ER.glance_data(S)
    r14 = [r for r in rows if r["W"] == C.SWEEP_W]
    for r in r14:
        st = S[r["P"]]["stats"]
        r["build_ahead"], r["front_load"], r["peak_load"] = st["build_ahead"], st["front_load"], st["peak_load"]
    cfg = make_demand_config("ALTERNATING_92", warmup_shifts=C.SWEEP_W)
    sp = spec_from_config(cfg)
    gates = metrics(WU.RUNS["gates"])
    out = {"D": D, "F": F, "S": S, "rows": rows, "r14": r14, "cfg": cfg, "sp": sp, "gates_run": WU.RUNS["gates"],
           "gates": gates, "index": ER.index_rows(D, F, S), "timing": metrics(ER.TIMING_RUN),
           "sg": metrics(ER.SG_CHECK_RUN), "sg_time": metrics(ER.SG_TIMING_RUN), "sv": metrics(ER.SG_VALUE_RUN),
           "sp_gate": None, "sp_post": metrics(ER.SP_POSTHOC_RUN), "rq": None, "rq_gates": None,
           "full_gates": None}
    # computed facts the prose quotes
    ea = ER.phase_ea(S)["arms"]
    if all("prof" in ea[P] for P in C.EA_FRONT):
        out["ea_closed"] = float(np.median([(ea[P]["prof"]["g3"] - ea[P]["cold"]) / (ea[P]["rule"] - ea[P]["cold"])
                                           for P in C.EA_FRONT]))
    sgm = metrics(ER.SG_CHECK_RUN)
    dsu = np.concatenate([ER.series(ER.SG_CHECK_RUN, f"{P}_dsetups")[:r["n_flips"]["E"]]
                          for P, r in sgm["patterns"].items()])
    dsu = dsu[dsu != 0]
    out["dsu_median"], out["dsu_direct"] = float(np.median(np.abs(dsu))), float(np.mean(np.abs(dsu) == 2))
    out["cores"] = ER.cores(D)
    out["n_scores"] = int((sp.H - sp.demand_start) * sp.M * sp.n_opts)
    out["n_shifts"] = int((sp.H - sp.demand_start) // sp.shift_ticks)
    out["shift_h"] = sp.shift_ticks * 5 / 60
    out["setup_min"] = int(cfg["setup_times"]["E"][3][6] * 5)
    L = C.load_ledger()["steps"]
    if L.get("SP-sig", {}).get("run"):
        out["sp_gate"] = metrics(L["SP-sig"]["run"])
        out["sp_gate_run"] = L["SP-sig"]["run"]
    for k, attr in (("rq", "RQ_CHECK_RUN"), ("rq_gates", "RQ_GATES_RUN"), ("full_gates", "RQ_FULL_GATES_RUN"),
                    ("full_gates", "ROWDEM_GATES_RUN"),       # the latest full re-run wins
                    ("rt", "RQ_RETEST_RUN"), ("ro", "RO_TEST_RUN"), ("ro_cal", "RO_CAL_RUN")):
        run = getattr(ER, attr, None)
        if run and metrics(run):
            out[k], out[k + "_run"] = metrics(run), run
    mf = getattr(ER, "MONTHS_FULL_RUNS", {}).get("gates")
    if mf and metrics(mf):
        out["full_gates"], out["full_gates_run"] = metrics(mf), mf
    if out.get("ro"):
        out["ro"]["budget"] = float(ER.params(out["ro_run"]).get("budget", 0))
    # the reactive agent (section 9): the rule library's shape and the simulator's measured speed
    from tensorfab.minifab.demand_probe import CAPS, DISPATCH_FULL, LOOK_SHIFTS
    out["n_dispatch"], out["n_gates"] = len(DISPATCH_FULL), len(LOOK_SHIFTS) * len(CAPS)
    sp_run = ER.XRUNS["speed"][-1]
    pk = metrics(sp_run)["peak"]
    out["speed"] = {"run": sp_run, "main": float(pk["baseline"]), "fast": float(max(pk.values())),
                    "fast_name": max(pk, key=pk.get), "window": int(out["n_shifts"] * sp.shift_ticks)}
    # the GPU machine's first run (RTX 4080): simulator throughput and one agent decision, GPU vs the same box's CPU
    pc = getattr(ER, "PC1_RUNS", {})
    if pc and metrics(pc.get("bench_gpu", "")) and metrics(pc.get("bench_cpu", "")):
        bg, bc = metrics(pc["bench_gpu"])["rows"], {x["B"]: x["ticks_per_s"] for x in metrics(pc["bench_cpu"])["rows"]}
        top = max(bg, key=lambda x: x["ticks_per_s"])
        dec = lambda run: float(np.median([r["RD"]["decision_s"] for r in metrics(run)["results"].values()]))
        out["gpu"] = {"peak": float(top["ticks_per_s"]), "B": int(top["B"]),
                      "x_cpu": float(top["ticks_per_s"] / bc[top["B"]]) if top["B"] in bc else None,
                      "dec_gpu": dec(pc["env_gpu"]), "dec_cpu": dec(pc["env_cpu"]),
                      "runs": (pc["bench_gpu"], pc["bench_cpu"], pc["env_gpu"], pc["env_cpu"])}
    # the agent's first measurements (Steps 0-0e, 2026-12-06), read through the go/no-go generator
    from tensorfab.minifab import go_nogo as GN
    runs = {k: GN.latest(f"minifab_{k}") for k in ("step0", "step0b", "step0c", "step0d", "step0e")}
    if all(runs.values()) and "rows" in GN.M(runs["step0e"]):
        Mc, Md, Me, T = GN.M(runs["step0c"]), GN.M(runs["step0d"]), GN.M(runs["step0e"]), GN.M(runs["step0"])["table"]
        out["agent0"] = {
            "runs": runs, "ladder": GN.ladder(*runs.values()), "e": GN._e_stats(Me), "e_wins": Me["wins"],
            "e_n": Me["n"], "K": json.loads((GN.RUNS_DIR / runs["step0e"] / "params.json").read_text())["K"],
            "c_dec": float(np.mean([r["wall_s"] / len(r["seq"]) for r in Mc["results"].values()])),
            "c_share": Mc["predictions"]["MR2"]["value"], "d_share": Md["predictions"]["MN1"]["value"],
            "loo_max": max(T[q]["fixed_loo_loss_pct"] for q in T),
            "loo_arg": max(T, key=lambda q: T[q]["fixed_loo_loss_pct"])}
    # the agent's environment (2026-12-09): choices, presets, gates, Step 0f — from the code and the runs
    from tensorfab.minifab import env_doc
    out["env"] = env_doc.facts()
    out["baselines"] = None
    from tensorfab.logbook import RUNS_DIR as _RD
    if getattr(ER, "BASELINES_RUN", None) and (_RD / ER.BASELINES_RUN).exists():
        from tensorfab.minifab.baselines_report import analyze
        out["baselines"] = analyze(ER.BASELINES_RUN, getattr(ER, "LP_BOUNDS_RUN", None))
    if out["rq"]:                              # the test's design error, from its series
        both = both_lose = moved = lower = 0
        for P in out["rq"]["patterns"]:
            k, dd, act = (ER.series(out["rq_run"], f"{P}_{x}") for x in ("k", "d", "act"))
            mv = np.abs(act) > 1e-6
            moved, lower = moved + int(mv.sum()), lower + int((act[mv] < 0).sum())
            for kk in np.unique(k):
                sel = k == kk
                if sel.sum() == 2:
                    both += 1
                    both_lose += int(np.all(act[sel] < -1e-6))
        out["rq_err"] = {"lower": lower / max(moved, 1), "both": both, "both_lose": both_lose,
                         "full": sum(r["A"]["bar"] >= 1 - 1e-12 for r in out["rq"]["patterns"].values()),
                         "n": len(out["rq"]["patterns"])}
    return out


# --------------------------------------------------------------------------------------------------
# svg helpers (every chart drawn to one scale; colours from the page tokens via classes)
# --------------------------------------------------------------------------------------------------
def svg_open(w: int, h: int, label: str) -> str:
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(label)}" class="chart" '
            f'preserveAspectRatio="xMinYMin meet">')


def tip(s: str) -> str:
    return f' data-tip="{E(s)}" tabindex="0"'


def figure(svg: str, caption: str, table_html: str = "", wide: bool = False) -> str:
    tbl = (f'<details class="tbl"><summary>Show the numbers as a table</summary><div class="scroll">{table_html}'
           f'</div></details>') if table_html else ""
    return (f'<figure class="{"wide" if wide else ""}"><div class="scroll">{svg}</div><figcaption>{caption}'
            f'</figcaption>{tbl}</figure>')


def html_table(head: List[str], rows: List[List[Any]], num_cols: Sequence[int] = ()) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>'
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


# --------------------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------------------
def fig_route(sp, cfg) -> str:
    """The re-entrant route: 6 steps over 3 machine groups, with each step's occupancy in minutes."""
    tick = 5
    occ = {s: cfg["steps"][s]["occupancy"] * tick for s in cfg["steps"]}
    group = {1: "diff", 2: "imp", 3: "litho", 4: "imp", 5: "diff", 6: "litho"}
    gname = {"diff": "Diffusion A/B", "imp": "Implant C/D", "litho": "Litho E"}
    W, H = 920, 230
    x0, gap, bw = 92, 118, 92
    s = [svg_open(W, H, "The six-step re-entrant route over three machine groups")]
    s.append('<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ink"/></marker></defs>')
    s.append(f'<rect x="8" y="78" width="62" height="54" rx="6" class="box-n"/><text x="39" y="101" class="t-c t-s">Raw</text>'
             f'<text x="39" y="117" class="t-c t-xs">{cfg["demand"]["raw_per_week"]}/week</text>')
    s.append(f'<line x1="70" y1="105" x2="{x0 - 4}" y2="105" class="ln" marker-end="url(#ar)"/>')
    for i, st in enumerate(range(1, 7)):
        x = x0 + i * gap
        g = group[st]
        s.append(f'<g{tip(f"Step {st} on {gname[g]}: {occ[st]} min per run")}>'
                 f'<rect x="{x}" y="78" width="{bw}" height="54" rx="6" class="box-{g}"/>'
                 f'<text x="{x + bw / 2}" y="100" class="t-c t-b">Step {st}</text>'
                 f'<text x="{x + bw / 2}" y="118" class="t-c t-xs">{occ[st]} min</text></g>')
        if st < 6:
            s.append(f'<line x1="{x + bw}" y1="105" x2="{x + gap - 4}" y2="105" class="ln" marker-end="url(#ar)"/>')
    xe = x0 + 5 * gap + bw
    s.append(f'<line x1="{xe}" y1="105" x2="{xe + 22}" y2="105" class="ln" marker-end="url(#ar)"/>')
    s.append(f'<rect x="{xe + 26}" y="78" width="74" height="54" rx="6" class="box-n"/>'
             f'<text x="{xe + 63}" y="101" class="t-c t-s">Shipped</text><text x="{xe + 63}" y="117" class="t-c t-xs">to orders</text>')
    # machine-group legend with batch and setup facts
    setup_min = cfg["setup_times"]["E"][3][6] * tick
    legend = [("diff", f"Diffusion A, B: batches of up to {int(sp.max_batch[0])} lots"),
              ("imp", "Implant C, D: one lot at a time"),
              ("litho", f"Litho E (bottleneck): one lot; {setup_min}-min setup when it switches step")]
    for i, (g, txt) in enumerate(legend):
        y = 168 + i * 20
        s.append(f'<rect x="92" y="{y - 11}" width="14" height="14" rx="3" class="box-{g}"/>'
                 f'<text x="114" y="{y}" class="t-s">{E(txt)}</text>')
    s.append('<text x="92" y="40" class="t-s t-mut">One product. Every lot visits diffusion, implant and litho twice; '
             'the machines are shared between a lot\'s early and late steps.</text>')
    s.append("</svg>")
    return figure("".join(s), "The Mini-Fab line (Kempf's benchmark, Tier 1): one product, five machines, six steps. "
                  "Times are per run, in minutes; the simulator ticks every 5 minutes.", wide=True)


def fig_demand(r14) -> str:
    cap = C.CAP_WEEK
    rows = sorted(r14, key=lambda r: (-r["build_ahead"], r["front_load"]))
    vmax = max(max(r["weekly"]) for r in rows)
    ymax = int(np.ceil(vmax / 25) * 25)
    cw, chh, cols = 168, 128, 4
    n = len(rows)
    nr = int(np.ceil(n / cols))
    W, H = cols * cw + 10, nr * (chh + 42) + 10
    s = [svg_open(W, H, "Weekly demand of each pattern against E's weekly capacity")]
    for i, r in enumerate(rows):
        cx, cy = 10 + (i % cols) * cw, 10 + (i // cols) * (chh + 42)
        top, bot, left, right = cy + 30, cy + 30 + chh - 34, cx + 26, cx + cw - 14
        sy = lambda v: bot - (v / ymax) * (bot - top)
        s.append(f'<text x="{cx + 4}" y="{cy + 14}" class="t-b">{E(short(r["P"]))}</text>')
        sub = f'build-ahead {r["build_ahead"]:.0f} lot-wk' + (f', early {r["front_load"]:.0f}' if r["front_load"] > 0 else "")
        s.append(f'<text x="{cx + 4}" y="{cy + 27}" class="t-xs t-mut">{E(sub)}</text>')
        s.append(f'<line x1="{left}" y1="{bot}" x2="{right}" y2="{bot}" class="axis"/>')
        bw = (right - left) / 4
        for k, v in enumerate(r["weekly"]):
            x = left + k * bw + 4
            s.append(f'<rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw - 8:.1f}" height="{bot - sy(v):.1f}" rx="2" '
                     f'class="bar-d"{tip(f"{short(r["P"])} week {k + 1}: {v} lots ordered")}/>')
            s.append(f'<text x="{x + (bw - 8) / 2:.1f}" y="{bot + 12}" class="t-c t-xs t-mut">W{k + 1}</text>')
        s.append(f'<line x1="{left}" y1="{sy(cap):.1f}" x2="{right}" y2="{sy(cap):.1f}" class="cap"/>')
        if i == 0:
            s.append(f'<text x="{right}" y="{sy(cap) - 4:.1f}" class="t-r t-xs t-cap">capacity {cap:.0f}</text>')
        for v in (0, ymax):
            s.append(f'<text x="{left - 4}" y="{sy(v) + 3:.1f}" class="t-r t-xs t-mut">{v}</text>')
    s.append("</svg>")
    tbl = html_table(["Pattern", "Week 1", "Week 2", "Week 3", "Week 4", "Total", "Build-ahead (lot-weeks)",
                      "Due early (lots)"],
                     [[short(r["P"]), *r["weekly"], sum(r["weekly"]), f'{r["build_ahead"]:.0f}', f'{r["front_load"]:.0f}']
                      for r in rows], num_cols=range(1, 8))
    return figure("".join(s), f"Lots ordered each week (bars) against litho's capacity of about {cap:.0f} lots a week "
                  f"(dashed). Every pattern totals the same {sum(rows[0]['weekly'])} lots. Weeks above the line must be built ahead; "
                  "\"early\" lots are due before the window could build them.", tbl, wide=True)


def fig_results(r14) -> str:
    rows = sorted(r14, key=lambda r: -r["build_ahead"])
    series = [("rule", "Best rule", "s1"), ("g3", "Gradient, best of 3 seeds", "s2"),
              ("cp_final", "CP-SAT from the rule, 30 min", "s3")]
    vals = [r[k] / r["lp"] for r in rows for k, _, _ in series]
    lo = np.floor(min(vals) * 100 / 5) * 5 / 100
    W, rowh, left, right, top = 900, 34, 150, 880, 56
    H = top + rowh * len(rows) + 46
    sx = lambda v: left + (v - lo) / (1.0 - lo) * (right - left)
    s = [svg_open(W, H, "Each method's profit as a share of the LP upper bound, per pattern")]
    # legend
    lx = left
    for k, lab, cls in series:
        s.append(f'<circle cx="{lx + 6}" cy="20" r="6" class="dot {cls}"/><text x="{lx + 18}" y="24" class="t-s">{E(lab)}</text>')
        lx += 18 + 8 * len(lab) + 26
    for t in np.arange(lo, 1.0001, 0.05):
        x = sx(t)
        s.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{top + rowh * len(rows)}" class="grid"/>'
                 f'<text x="{x:.1f}" y="{top + rowh * len(rows) + 16}" class="t-c t-xs t-mut">{t * 100:.0f}%</text>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 6}" class="t-c t-xs t-mut">share of the LP upper bound '
             f'(100% = no schedule can do better)</text>')
    for i, r in enumerate(rows):
        y = top + i * rowh + rowh / 2
        win = r["g3"] > r["rule"]
        s.append(f'<text x="{left - 10}" y="{y + 4}" class="t-r t-s{" t-b" if win else ""}">{E(short(r["P"]))}</text>')
        xs = [sx(r[k] / r["lp"]) for k, _, _ in series]
        s.append(f'<line x1="{min(xs):.1f}" y1="{y}" x2="{max(xs):.1f}" y2="{y}" class="span"/>')
        for (k, lab, cls), x in zip(series, xs):
            s.append(f'<circle cx="{x:.1f}" cy="{y}" r="6.5" class="dot {cls}"'
                     f'{tip(f"{short(r["P"])} · {lab}: {money(r[k])} = {pct(r[k] / r["lp"])} of the bound")}/>')
    s.append("</svg>")
    tbl = html_table(["Pattern", "Build-ahead", "Best rule", "Gradient g3", "Gradient g10", "CP-SAT 30 min",
                      "Gradient → CP-SAT", "LP bound", "Best found"],
                     [[short(r["P"]), f'{r["build_ahead"]:.0f}', money(r["rule"]), money(r["g3"]), money(r["g10"]),
                       money(r["cp_final"]), money(r["hyb"]), money(r["lp"]) + ("‡" if r.get("lp_src") == "B" else ""),
                       {"rule": "rule", "g10": "gradient", "cp": "CP-SAT", "hyb": "gradient → CP-SAT"}[r["best"]]]
                      for r in rows], num_cols=range(1, 8))
    return figure("".join(s), "Profit as a share of the LP bound, patterns ordered from the most stock to build ahead "
                  "(top) to the least. Bold names: the gradient beats the best rule there. ‡ in the table: the bound "
                  "from phase B's re-run.", tbl, wide=True)


def fig_times(d) -> str:
    tm, r14 = d["timing"], d["r14"]
    rule_s = float(np.median([v["grid_cold_s"] for v in tm["cases"].values()]))
    seed_s = float(np.median([r["g_wall"] for r in r14]))
    items = [(f"Search {tm['n_rules']} rules", rule_s, "s1"), ("One gradient seed", seed_s, "s2"),
             ("Gradient, best of 3", 3 * seed_s, "s2"), ("Gradient, best of 10", 10 * seed_s, "s2"),
             ("CP-SAT from the rule", float(C.CPSAT["rule_budget"]), "s3")]
    W, left, right, rowh, top = 900, 190, 860, 30, 18
    H = top + rowh * len(items) + 40
    lx = lambda v: left + (np.log10(v) - 0) / (4 - 0) * (right - left)
    s = [svg_open(W, H, "Wall time of each method, log scale")]
    for t in (1, 10, 100, 1000, 10000):
        s.append(f'<line x1="{lx(t):.1f}" y1="{top - 6}" x2="{lx(t):.1f}" y2="{top + rowh * len(items)}" class="grid"/>'
                 f'<text x="{lx(t):.1f}" y="{top + rowh * len(items) + 16}" class="t-c t-xs t-mut">{t:,} s</text>')
    for i, (lab, v, cls) in enumerate(items):
        y = top + i * rowh
        s.append(f'<text x="{left - 10}" y="{y + 19}" class="t-r t-s">{E(lab)}</text>'
                 f'<rect x="{left}" y="{y + 6}" width="{lx(v) - left:.1f}" height="18" rx="3" class="bar {cls}"'
                 f'{tip(f"{lab}: {v:,.0f} s")}/>'
                 f'<text x="{lx(v) + 6:.1f}" y="{y + 19}" class="t-s t-num">{v:,.0f} s</text>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">seconds of wall time on one Mac '
             f'(log scale)</text></svg>')
    k = d["cores"]
    rt = [v["grid_cold_cpu_s"] / v["grid_cold_s"] for v in tm["cases"].values()]
    return figure("".join(s), f"Time each method takes on one pattern. Cores kept busy: CP-SAT about "
                  f"{k['cpsat8']:.1f}, the gradient about {k['gradient']:.1f}, the rule search about "
                  f"{float(np.median(rt)):.1f}. CP-SAT's run starts from the rule's schedule.")


def fig_setups(d) -> str:
    sv = d["sv"]["patterns"]
    rows = sorted(sv.items(), key=lambda kv: -kv[1]["runs"]["as is"]["g3_setups"])
    vmax = max(v["runs"]["as is"]["g3_setups"] for _, v in rows)
    xmax = int(np.ceil(vmax / 50) * 50)
    W, left, right, rowh, top = 900, 150, 860, 26, 40
    H = top + rowh * len(rows) + 40
    sx = lambda v: left + v / xmax * (right - left)
    s = [svg_open(W, H, "Litho setups in four weeks: best rule versus the gradient")]
    s.append(f'<circle cx="{left + 6}" cy="16" r="6" class="dot s1"/><text x="{left + 18}" y="20" class="t-s">Best rule</text>'
             f'<circle cx="{left + 130}" cy="16" r="6" class="dot s2"/><text x="{left + 142}" y="20" class="t-s">Gradient (best of 3)</text>')
    for t in range(0, xmax + 1, 50):
        s.append(f'<line x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{top + rowh * len(rows)}" class="grid"/>'
                 f'<text x="{sx(t):.1f}" y="{top + rowh * len(rows) + 16}" class="t-c t-xs t-mut">{t}</text>')
    for i, (P, v) in enumerate(rows):
        a = v["runs"]["as is"]
        y = top + i * rowh + rowh / 2
        s.append(f'<text x="{left - 10}" y="{y + 4}" class="t-r t-s">{E(short(P))}</text>'
                 f'<line x1="{sx(a["rule_setups"]):.1f}" y1="{y}" x2="{sx(a["g3_setups"]):.1f}" y2="{y}" class="span"/>'
                 f'<circle cx="{sx(a["rule_setups"]):.1f}" cy="{y}" r="6" class="dot s1"{tip(f"{short(P)} best rule: {a["rule_setups"]:.0f} setups")}/>'
                 f'<circle cx="{sx(a["g3_setups"]):.1f}" cy="{y}" r="6" class="dot s2"{tip(f"{short(P)} gradient: {a["g3_setups"]:.0f} setups")}/>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">litho setups over the 4-week window '
             f'(10 minutes each)</text></svg>')
    rs = [v["runs"]["as is"]["rule_setups"] for _, v in rows]
    gs = [v["runs"]["as is"]["g3_setups"] for _, v in rows]
    tbl = html_table(["Pattern", "Best rule", "Gradient g3"],
                     [[short(P), f'{v["runs"]["as is"]["rule_setups"]:.0f}', f'{v["runs"]["as is"]["g3_setups"]:.0f}']
                      for P, v in rows], num_cols=(1, 2))
    return figure("".join(s), f"The gradient switches litho between its two steps {min(gs):.0f}–{max(gs):.0f} times in "
                  f"four weeks; the best rule {min(rs):.0f}–{max(rs):.0f} times (run "
                  f"<code>{ER.SG_VALUE_RUN}</code>).", tbl)


def fig_signal(d) -> str:
    """Sign tests: how often each slope called the direction of a one-decision change right, against guessing."""
    items: List[Tuple[str, float, float, str]] = []
    sg = d["sg"]["pooled"]
    items.append(("Gradient, litho changes that alter setups", sg["default"]["E_setup"]["agree"],
                  sg["default"]["E_setup"]["bar"], "SG"))
    items.append(("Setup-aware gradient, same changes", sg["setup_grad"]["E_setup"]["agree"],
                  sg["setup_grad"]["E_setup"]["bar"], "SG"))
    items.append(("Gradient, litho changes that alter no setups", sg["default"]["E_nosetup"]["agree"],
                  sg["default"]["E_nosetup"]["bar"], "SG"))
    if d["sp_gate"]:
        p = d["sp_gate"]["pooled"]["full"]
        items.append(("Setup price's signal, setup count", p["agree"], p["bar"], "SP"))
    if d["rq"]:
        for k, lab in (("A", "Release plan ±1 lot, slope A (flawed test)"), ("B", "Release plan ±1 lot, slope B (flawed test)")):
            p = d["rq"]["pooled"][k]
            items.append((lab, p["agree"], p["bar"], "RQ"))
    if d.get("rt"):
        for k, lab in (("M2A", "Release timing moves, slope A (re-test)"), ("M2B", "Release timing moves, slope B (re-test)")):
            p = d["rt"]["pooled"][k]
            items.append((lab, p["agree"], p["bar"], "RQ re-test"))
    W, left, right, rowh, top = 900, 330, 860, 32, 40
    H = top + rowh * len(items) + 40
    lo, hi = 0.4, 1.0
    sx = lambda v: left + (v - lo) / (hi - lo) * (right - left)
    s = [svg_open(W, H, "Share of single changes whose direction each slope predicted, against always guessing")]
    s.append(f'<rect x="{left}" y="10" width="14" height="12" rx="2" class="bar s1"/><text x="{left + 20}" y="20" class="t-s">'
             f'predicted right</text><line x1="{left + 150}" y1="9" x2="{left + 150}" y2="23" class="tick"/>'
             f'<text x="{left + 158}" y="20" class="t-s">always guessing the more common direction</text>')
    for t in np.arange(lo, hi + 1e-9, 0.1):
        s.append(f'<line x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{top + rowh * len(items)}" class="grid"/>'
                 f'<text x="{sx(t):.1f}" y="{top + rowh * len(items) + 16}" class="t-c t-xs t-mut">{t * 100:.0f}%</text>')
    for i, (lab, a, b, ph) in enumerate(items):
        y = top + i * rowh
        good = a >= b + 0.05
        s.append(f'<text x="{left - 10}" y="{y + 19}" class="t-r t-s">{E(lab)}</text>'
                 f'<rect x="{left}" y="{y + 7}" width="{sx(a) - left:.1f}" height="16" rx="3" class="bar {"s3" if good else "s1"}"'
                 f'{tip(f"{lab} (phase {ph}): {pct(a)} right; guessing scores {pct(b)}")}/>'
                 f'<line x1="{sx(b):.1f}" y1="{y + 3}" x2="{sx(b):.1f}" y2="{y + 27}" class="tick"/>'
                 f'<text x="{max(sx(a), sx(b)) + 8:.1f}" y="{y + 19}" class="t-s t-num">{pct(a, 1)}</text>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">share of single changes whose direction '
             f'was predicted right</text></svg>')
    tbl = html_table(["Test", "Phase", "Predicted right", "Guessing bar"],
                     [[E(l), ph, pct(a), pct(b)] for l, a, b, ph in items], num_cols=(2, 3))
    note = (" The two \"±1 lot\" rows come from a flawed test: its nudges changed how many lots enter, not when, so "
            "almost every nudge lowered profit and no slope could pass. The re-test rows move a lot between shifts at a "
            "fixed total (see Next step).") if d["rq"] else ""
    return figure("".join(s), "Before an optimiser can use a slope, the slope must at least tell which way profit moves "
                  "when one decision changes. A bar beyond its tick by 5 points or more passes (aqua); short of that it "
                  "fails (blue)." + note, tbl)


def diagram_knockon() -> str:
    """Why a fixed timetable breaks: a 2-tick setup shifts litho's jobs, so later requests land on a busy machine."""
    W, H = 900, 285
    s = [svg_open(W, H, "A setup shifts litho's later jobs; a fixed timetable's later requests then land on a busy machine")]
    s.append('<text x="20" y="22" class="t-b">Fixed timetable (the gradient)</text>'
             '<text x="470" y="22" class="t-b">Rule (reacts each tick)</text>')
    base = 60
    for col, x0 in ((0, 20), (1, 470)):
        # planned
        s.append(f'<text x="{x0}" y="{base - 6}" class="t-xs t-mut">as planned</text>')
        jobs = [(0, 60, "3"), (64, 30, "6"), (98, 60, "3"), (162, 30, "6")]
        for a, w, st in jobs:
            s.append(f'<rect x="{x0 + a}" y="{base}" width="{w}" height="24" rx="3" class="job{st}"/>'
                     f'<text x="{x0 + a + w / 2}" y="{base + 16}" class="t-c t-xs t-on">S{st}</text>')
        y2 = base + 78
        s.append(f'<text x="{x0}" y="{y2 - 6}" class="t-xs t-mut">after one extra setup</text>')
        jobs2 = [(0, 60, "3"), (60, 10, "su"), (70, 30, "6")]
        if col == 0:
            jobs2 += [(104, 60, "3")]
            for a, w, st in jobs2:
                s.append(f'<rect x="{x0 + a}" y="{y2}" width="{w}" height="24" rx="3" class="job{st}"/>' +
                         (f'<text x="{x0 + a + w / 2}" y="{y2 + 16}" class="t-c t-xs t-on">S{st}</text>' if st != "su" else ""))
            for a, lab in ((98, "request refused: busy"), (162, "next request out of step")):
                s.append(f'<line x1="{x0 + a}" y1="{y2 - 2}" x2="{x0 + a}" y2="{y2 + 34}" class="req"/>'
                         f'<text x="{x0 + a + 4}" y="{y2 + 46 + (14 if a > 100 else 0)}" class="t-xs t-warn">{lab}</text>')
            s.append(f'<text x="{x0}" y="{y2 + 96}" class="t-s">One change re-aligns every later request.</text>'
                     f'<text x="{x0}" y="{y2 + 112}" class="t-s">A slope only sees the first 2 ticks of it.</text>')
        else:
            jobs2 += [(104, 60, "3"), (168, 30, "6")]
            for a, w, st in jobs2:
                s.append(f'<rect x="{x0 + a}" y="{y2}" width="{w}" height="24" rx="3" class="job{st}"/>' +
                         (f'<text x="{x0 + a + w / 2}" y="{y2 + 16}" class="t-c t-xs t-on">S{st}</text>' if st != "su" else ""))
            s.append(f'<text x="{x0}" y="{y2 + 96}" class="t-s">The rule starts the next job when litho is free:</text>'
                     f'<text x="{x0}" y="{y2 + 112}" class="t-s">the setup costs 2 ticks and nothing else breaks.</text>')
        s.append(f'<rect x="{x0 + 250}" y="{y2 + 2}" width="10" height="10" rx="2" class="jobsu"/>'
                 f'<text x="{x0 + 264}" y="{y2 + 11}" class="t-xs t-mut">setup (10 min)</text>')
    s.append("</svg>")
    return figure("".join(s), "The mechanism behind the gradient's losses, as three separate measurements found it. "
                  "Schematic: job lengths are illustrative, not to scale.", wide=True)


def diagram_rq() -> str:
    W, H = 900, 270
    s = [svg_open(W, H, "The rule dispatches; a release plan of 56 numbers sets how many lots may enter each shift")]
    s.append('<defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ink"/></marker></defs>')
    # plan bars
    q = [7, 5, 8, 4, 9, 6, 7, 3, 8, 6, 5, 9, 4, 7]
    s.append('<text x="20" y="30" class="t-b">Release plan</text><text x="20" y="46" class="t-xs t-mut">lots per '
             '12-hour shift, 56 numbers</text>')
    for i, v in enumerate(q):
        s.append(f'<rect x="{20 + i * 12}" y="{130 - v * 8}" width="9" height="{v * 8}" rx="1.5" class="bar s2"/>')
    s.append('<text x="20" y="146" class="t-xs t-mut">(first 14 shifts shown)</text>')
    s.append('<line x1="196" y1="100" x2="262" y2="100" class="ln" marker-end="url(#ar2)"/>'
             '<text x="229" y="92" class="t-c t-xs">allowance</text>')
    s.append('<rect x="266" y="64" width="300" height="76" rx="8" class="box-n"/>'
             '<text x="416" y="88" class="t-c t-b">The line, run by the rule</text>'
             '<text x="416" y="106" class="t-c t-xs">priority, batching, litho campaigns:</text>'
             '<text x="416" y="121" class="t-c t-xs">every machine decides each 5 minutes</text>')
    s.append('<line x1="566" y1="100" x2="640" y2="100" class="ln" marker-end="url(#ar2)"/>'
             '<rect x="644" y="72" width="120" height="56" rx="8" class="box-n"/>'
             '<text x="704" y="96" class="t-c t-b">Profit</text><text x="704" y="113" class="t-c t-xs">scored exactly</text>')
    s.append('<path d="M704,128 C704,220 120,230 110,150" class="ln dash" marker-end="url(#ar2)"/>')
    s.append('<text x="420" y="214" class="t-c t-s">slope of profit per shift, two ways:</text>'
             '<text x="420" y="232" class="t-c t-xs">A: through the differentiable simulator, with the rule\'s lots tests relaxed</text>'
             '<text x="420" y="248" class="t-c t-xs">B: nudge the plan a few hundred times, run each exactly, average</text>')
    s.append("</svg>")
    return figure("".join(s), "Phase RQ. The gradient no longer decides when each machine starts what; it only decides "
                  "how many lots may enter the line in each shift. The plan bars are illustrative.", wide=True)


# --------------------------------------------------------------------------------------------------
# the reactive agent (proposed, section 9)
# --------------------------------------------------------------------------------------------------
def diagram_agent(d) -> str:
    sp = d["sp"]
    W, H = 900, 350
    s = [svg_open(W, H, "The agent: at every shift and every disruption it reads the demand and the fab's state and "
                        "picks a rule; the tensorised fab runs it and returns the profit"), ARROW("ar9")]
    box = lambda x, y, w, h, extra="": f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="box-n"{extra}/>'
    # inputs
    s.append(box(20, 36, 200, 62) + '<text x="120" y="61" class="t-c t-b">Demand signal</text>'
             '<text x="120" y="80" class="t-c t-xs">orders for the coming weeks</text>')
    s.append(box(20, 118, 200, 84) + '<text x="120" y="143" class="t-c t-b">Fab state</text>'
             '<text x="120" y="161" class="t-c t-xs">lots at each step, machines up or</text>'
             '<text x="120" y="176" class="t-c t-xs">down and their running clocks,</text>'
             '<text x="120" y="191" class="t-c t-xs">litho\'s set-up, stock, backlog</text>')
    s.append('<line x1="220" y1="67" x2="266" y2="100" class="ln" marker-end="url(#ar9)"/>'
             '<line x1="220" y1="160" x2="266" y2="140" class="ln" marker-end="url(#ar9)"/>')
    # the agent
    s.append(box(270, 60, 250, 120, ' style="stroke:var(--accent);stroke-width:2"') +
             '<text x="395" y="92" class="t-c t-b">Agent</text>'
             '<text x="395" y="112" class="t-c t-xs">a small neural network</text>'
             f'<text x="395" y="130" class="t-c t-xs">decides every {d["shift_h"]:.0f}-hour shift</text>'
             '<text x="395" y="148" class="t-c t-xs">and at once after any disruption</text>')
    # outputs
    s.append(box(580, 40, 300, 54) + '<text x="730" y="63" class="t-c t-b">Which rule runs the machines</text>'
             f'<text x="730" y="81" class="t-c t-xs">{d["n_dispatch"]} dispatch settings × {d["n_gates"]} release gates '
             f'= {d["n_dispatch"] * d["n_gates"]} rules</text>')
    s.append(box(580, 118, 300, 66) + '<text x="730" y="141" class="t-c t-b">Larger choice sets (dial A)</text>'
             '<text x="730" y="159" class="t-c t-xs">settings per tool group or per machine,</text>'
             '<text x="730" y="174" class="t-c t-xs">too many to score one by one</text>')
    s.append('<line x1="520" y1="96" x2="576" y2="70" class="ln" marker-end="url(#ar9)"/>'
             '<line x1="520" y1="140" x2="576" y2="150" class="ln dash" marker-end="url(#ar9)"/>')
    # the tensorised fab
    s.append(box(270, 236, 610, 70, ' style="stroke:var(--s4);stroke-width:2"') +
             '<text x="575" y="260" class="t-c t-b">Tensorised Mini-Fab</text>'
             f'<text x="575" y="279" class="t-c t-xs">thousands of fabs in lockstep · {sp.shift_ticks} five-minute ticks '
             'per shift · the chosen rule</text>'
             '<text x="575" y="294" class="t-c t-xs">dispatches every tick · breakdowns and order changes drawn per fab</text>')
    s.append('<line x1="730" y1="184" x2="730" y2="232" class="ln" marker-end="url(#ar9)"/>')
    s.append('<line x1="395" y1="236" x2="395" y2="184" class="ln" marker-end="url(#ar9)"/>'
             '<text x="403" y="214" class="t-xs">reward: the profit earned, exact</text>')
    s.append('<path d="M270,271 L120,271 L120,206" class="ln dash" marker-end="url(#ar9)"/>'
             '<text x="128" y="262" class="t-xs t-mut">the next state</text>')
    s.append('<text x="20" y="336" class="t-xs t-mut">Training, offline: imitate enumeration\'s scores where they are cheap '
             '(warm start), then improve by trial and error (PPO) inside the tensorised fab.</text>')
    s.append("</svg>")
    return figure("".join(s), "The architecture (built and trained; the agent failed its gate). The agent never schedules a machine directly: a rule "
                  "does, every 5 minutes, so a wrong choice costs profit but cannot leave the line in an impossible "
                  "state. All the weighing of options happens in training; in the factory a decision is one network "
                  "evaluation.", wide=True)


def diagram_response(d) -> str:
    cp_min = C.CPSAT["rule_budget"] / 60
    W, H = 900, 300
    s = [svg_open(W, H, "What happens after a disruption: the agent reacts at once, enumeration and rolling CP-SAT "
                        "keep the old decision running while they compute, a fixed rule never re-plans")]
    x0, ev, x1 = 190, 330, 880
    ax = 268
    s.append(f'<line x1="{x0}" y1="{ax}" x2="{x1}" y2="{ax}" class="axis"/>'
             f'<text x="{x1}" y="{ax + 18}" class="t-r t-xs t-mut">time →</text>'
             f'<line x1="{ev}" y1="22" x2="{ev}" y2="{ax}" class="req"/>'
             f'<text x="{ev + 6}" y="30" class="t-xs t-warn">disruption: a machine fails, or an order changes</text>')
    lanes = [("Agent", 62, "s4"), ("Enumeration", 120, "s1"), ("Rolling CP-SAT", 178, "s3"), ("Fixed rule", 236, "s1")]
    for lab, y, cls in lanes:
        s.append(f'<text x="{x0 - 12}" y="{y + 5}" class="t-r t-b">{lab}</text>'
                 f'<line x1="{x0}" y1="{y}" x2="{ev}" y2="{y}" class="span"/>')
    nd = ev + 4
    s.append(f'<rect x="{nd}" y="54" width="{x1 - nd}" height="16" rx="3" class="bar s4"/>'
             f'<text x="{nd + 8}" y="88" class="t-xs">one network evaluation: the new choice takes effect at once</text>')
    en = ev + 60
    s.append(f'<rect x="{ev}" y="112" width="{en - ev}" height="16" rx="3" class="jobsu"/>'
             f'<rect x="{en}" y="112" width="{x1 - en}" height="16" rx="3" class="bar s1"/>'
             f'<text x="{ev + 8}" y="146" class="t-xs">scores every option first: seconds on the Mini-Fab, minutes to '
             'hours as the choices grow</text>')
    rs = ev + 190
    s.append(f'<rect x="{ev}" y="170" width="{rs - ev}" height="16" rx="3" class="jobsu"/>'
             f'<text x="{ev + 8}" y="204" class="t-xs">re-solving for up to {cp_min:.0f} min; the old schedule keeps running</text>'
             f'<rect x="{rs}" y="170" width="{x1 - rs}" height="16" rx="3" class="bar s3"/>'
             f'<text x="{rs + 8}" y="182" class="t-xs t-on">new schedule</text>')
    s.append(f'<line x1="{ev}" y1="236" x2="{x1}" y2="236" class="span"/>'
             f'<text x="{ev + 8}" y="256" class="t-xs">the rule still reacts tick by tick, but nobody re-chooses it</text>')
    s.append("</svg>")
    return figure("".join(s), "The core comparison, schematic (not to scale). Every method decides at each shift and "
                  "at each disruption, and its thinking time is charged as fab time: the old decision keeps running "
                  "until the new one is ready. Red marks that wait. Every profit is replayed through the exact "
                  "simulator.", wide=True)


def fig_ladder(d) -> str:
    a = d["agent0"]
    rows = a["ladder"]
    conds = [c for c in (("none", "No disruption (known demand)"), ("D1", "Implant breakdowns"),
                         ("D2", "Litho outages")) if any(r["cond"] == c[0] for r in rows)]
    meths = [("rolling", "Enumeration (re-score every rule each shift)", "bar s1", ""),
             ("sampled", "Enumeration over sampled failure futures", "bar s2", ""),
             ("hindsight", "Hindsight switching (yardstick)", "bar", ' style="fill:var(--ink-2);opacity:.45"')]
    hi = max(r["gain"] for r in rows)
    W, left, right, bh, gap, gg, top = 900, 230, 820, 18, 4, 20, 64
    sx = lambda v: left + v / hi * (right - left)
    y, parts = top, []
    for c, lab in conds:
        rs = [(m, r) for m in meths for r in rows if r["cond"] == c and r["method"] == m[0]]
        parts.append(f'<text x="{left - 12}" y="{y + 13}" class="t-r t-b">{E(lab)}</text>'
                     f'<text x="{left - 12}" y="{y + 29}" class="t-r t-xs t-mut">{rs[0][1]["n"]} scenarios</text>')
        for i, ((m, ml, cls, sty), r) in enumerate(rs):
            yy = y + i * (bh + gap)
            v = r["gain"]
            parts.append(f'<rect x="{left}" y="{yy}" width="{max(sx(v) - left, 1):.1f}" height="{bh}" rx="3" '
                         f'class="{cls}"{sty}{tip(f"{lab}, {ml}: {v:.2f}% of the LP bound over the fixed rule")}/>'
                         f'<text x="{sx(v) + 6:.1f}" y="{yy + 13}" class="t-s t-num">{v:.2f}%</text>')
        y += len(rs) * (bh + gap) + gg
    H = y + 6
    s = [svg_open(W, H, "Gain over the fixed rule of enumeration, enumeration over sampled futures and hindsight "
                        "switching, by disruption")]
    for i, (m, ml, cls, sty) in enumerate(meths):
        x = 20 + i * 300
        s.append(f'<rect x="{x}" y="18" width="12" height="12" rx="2" class="{cls}"{sty}/>'
                 f'<text x="{x + 18}" y="28" class="t-xs">{E(ml)}</text>')
    s.append(f'<line x1="{left}" y1="{top - 8}" x2="{left}" y2="{H - 8}" class="zero"/>')
    s += parts
    s.append("</svg>")
    tbl = html_table(["Condition", "Method", "Gain over fixed rule, % of LP", "Scenarios"],
                     [[dict(conds)[r["cond"]], dict((m[0], m[1]) for m in meths)[r["method"]], f'{r["gain"]:.2f}%', r["n"]]
                      for r in rows], num_cols=(2, 3))
    run_list = ", ".join(f"<code>{v}</code>" for v in a["runs"].values())
    return figure("".join(s), "Mean gain over each pattern's best fixed rule, as a share of the LP bound; seed 0 of each "
                  "disruption, one scenario per demand pattern. Hindsight switching knows the failures in advance, so "
                  "under disruptions it is a yardstick nobody can reach; with known demand and no disruption it is an "
                  f"attainable plan. Runs {run_list}.", tbl, wide=True)


def _fmt_t(v: float) -> str:
    if v < 0.01:
        return f"{v * 1000:.2g} ms"
    if v < 1:
        return f"{v * 1000:.0f} ms"
    if v < 120:
        return f"{v:.0f} s"
    if v < 7200:
        return f"{v / 60:.0f} min"
    return f"{v / 3600:.1f} h"


def fig_dial_time(d) -> str:
    a, tm = d["agent0"], d["timing"]
    t768 = float(np.median([v["grid_cold_s"] for v in tm["cases"].values()]))
    n768 = tm["n_rules"]
    ratio = a["e"]["dec_s"] / a["c_dec"]
    agent_t = 0.05
    from tensorfab.minifab import progress as PG
    fast = PG.fast()
    items = [("Agent, measured on the faster simulator", fast["agent_s"], "bar s4", "", "measured")] if fast else \
        [("Agent (target, not yet measured)", agent_t, "bar s4", ' style="opacity:.55"', "target")]
    for lev, n in dial_levels(d):
        t = t768 * n / n768
        items.append((f"{lev}: enumeration, {n:,} choices", t, "bar s1", "", "measured" if n == n768 else "scaled"))
        items.append((f"{lev}: over sampled futures", t * ratio, "bar s2", "", "scaled"))
        if fast and lev in ("A0", "A2"):
            items.append((f"{lev}: enumeration, faster simulator", fast[f"{lev}_s"], "bar s3", "", "measured"))
    cp = float(C.CPSAT["rule_budget"])
    shift = d["shift_h"] * 3600
    W, left, right, rowh, top = 900, 260, 860, 28, 44
    lo, hi = (-4 if fast else -2), 5
    lx = lambda v: left + (np.log10(v) - lo) / (hi - lo) * (right - left)
    H = top + rowh * len(items) + 44
    s = [svg_open(W, H, "Time to make one decision as the choices grow, log scale")]
    for t, lab in (((0.001, "1 ms"),) if fast else ()) + ((0.01, "10 ms"), (0.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (100, "100 s"), (1000, "1,000 s"),
                   (10000, "10,000 s"), (100000, "100,000 s")):
        s.append(f'<line x1="{lx(t):.1f}" y1="{top - 6}" x2="{lx(t):.1f}" y2="{top + rowh * len(items)}" class="grid"/>'
                 f'<text x="{lx(t):.1f}" y="{top + rowh * len(items) + 16}" class="t-c t-xs t-mut">{lab}</text>')
    for t, lab in ((cp, f"CP-SAT budget, {cp / 60:.0f} min"), (shift, f"one shift, {d['shift_h']:.0f} h")):
        s.append(f'<line x1="{lx(t):.1f}" y1="{top - 14}" x2="{lx(t):.1f}" y2="{top + rowh * len(items)}" class="cap"/>'
                 f'<text x="{lx(t) - 4:.1f}" y="{top - 16}" class="t-r t-xs t-mut">{E(lab)}</text>')
    for i, (lab, v, cls, sty, kind) in enumerate(items):
        y = top + i * rowh
        x0 = lx(10 ** lo)
        s.append(f'<text x="{left - 10}" y="{y + 18}" class="t-r t-s">{E(lab)}</text>'
                 f'<rect x="{x0:.1f}" y="{y + 5}" width="{lx(v) - x0:.1f}" height="18" rx="3" class="{cls}"{sty}'
                 f'{tip(f"{lab}: {_fmt_t(v)} ({kind})")}/>'
                 f'<text x="{lx(v) + 6:.1f}" y="{y + 18}" class="t-s t-num">{_fmt_t(v)}</text>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">time for one decision at the start of the '
             f'month, on one laptop (log scale)</text></svg>')
    tail = ("<strong>The green bars are measurements of 2026-12-27</strong> with a faster version of the simulator on the same "
            f"laptop's GPU (run <code>{fast['run']}</code>): they are why more choices alone no longer make enumeration slow on "
            "this fab. The agent's bar comes from the same run." if fast else
            "The agent's bar is the target in gate G1, not a measurement.")
    return figure("".join(s), f"Time for one decision as the choices grow. Blue and orange are the plan's estimates of 2026-12-06 "
                  f"for the older simulator on the laptop's processor. The A0 bar is the measured time to score all {n768} rules over a "
                  f"month ({_fmt_t(t768)}); the others scale it by the number of choices and by the measured cost of "
                  f"sampled futures ({ratio:.1f}× per decision in Step 0e against Step 0c). "
                  "Later in the month less remains to simulate, so decisions get cheaper. " + tail, wide=True)


def diagram_parts(d) -> str:
    W, H = 900, 300
    s = [svg_open(W, H, "The paper in three parts: validate on the Mini-Fab, then grow the choices (dial A), then grow "
                        "the fab (dial B)"), ARROW("ar10")]
    cols = [("Part 1 · Validate", "Mini-Fab · 768 rules", "G1 · failed Dec 31",
             [("Enumeration", "seconds: the answer key"), ("CP-SAT", f"up to {C.CPSAT['rule_budget'] / 60:.0f} min a re-solve"),
              ("Agent", "milliseconds")]),
            ("Part 2 · Dial A", f"same fab · up to {dict(dial_levels(d))['A2']:,} choices", "G2 · in question",
             [("Enumeration", "planned: hours; now under 1 s"), ("CP-SAT", "unchanged"), ("Agent", "still milliseconds")]),
            ("Part 3 · Dial B", "coupled copies · 2×, 4× the fab", "G3 · date open",
             [("Enumeration", "slower with the fab"), ("CP-SAT", "harder to build and solve"),
              ("Agent", "milliseconds; judged on the LP bound")])]
    bw, gx = 262, 42
    for i, (t, sub, gate, rows) in enumerate(cols):
        x = 20 + i * (bw + gx)
        s.append(f'<rect x="{x}" y="20" width="{bw}" height="232" rx="10" class="box-n"/>'
                 f'<text x="{x + 16}" y="48" class="t-b">{E(t)}</text>'
                 f'<text x="{x + 16}" y="68" class="t-xs t-mut">{E(sub)}</text>')
        for j, (who, what) in enumerate(rows):
            yy = 96 + j * 48
            cls = "s4" if who == "Agent" else ("s1" if who == "Enumeration" else "s3")
            s.append(f'<rect x="{x + 16}" y="{yy - 11}" width="10" height="10" rx="2" class="{cls}"/>'
                     f'<text x="{x + 34}" y="{yy - 2}" class="t-s" style="font-weight:600">{E(who)}</text>'
                     f'<text x="{x + 34}" y="{yy + 15}" class="t-xs">{E(what)}</text>')
        s.append(f'<text x="{x + 16}" y="238" class="t-xs t-mono" style="fill:var(--accent)">{E(gate)}</text>')
        if i < 2:
            s.append(f'<line x1="{x + bw + 4}" y1="136" x2="{x + bw + gx - 6}" y2="136" class="ln" marker-end="url(#ar10)"/>')
    s.append('<text x="20" y="284" class="t-xs t-mut">Part 1 is done: the agent failed its gate. Part 2 is in question: more choices alone do not '
             'make enumeration slow on this fab. Part 3 is not started.</text>')
    s.append("</svg>")
    return figure("".join(s), "The paper in three parts, as planned on 2026-12-06, with the status of 2026-12-31. Each part ends "
                  "at a gate with thresholds set before it runs.", wide=True)


def dial_levels(d) -> List[Tuple[str, int]]:
    """Dial A's levels and their sizes, computed by choices.py (via env_doc)."""
    return [(p["name"], p["combinations"]) for p in d["env"]["presets"] if p["name"] in ("A0", "A1", "A2")]


def diagram_config(F) -> str:
    """What the agent chooses, where each choice applies, when it decides: all three are configuration."""
    W, H = 900, 318
    s = [svg_open(W, H, "Three things about the agent are settings: what it chooses, where each choice applies, and "
                        "when it decides")]
    a2 = next(p for p in F["presets"] if p["name"] == "A2")
    cols = [("What it chooses", "a dispatching rule's six settings",
             [("Dispatch", "priority, min batch, campaign"), ("Release", "look-ahead, WIP cap, quantity"),
              ("Not chosen", "fixed at a base rule")]),
            ("Where each choice applies", "the scope of each setting",
             [("Whole fab", "one value for all machines"), ("Each tool group", ", ".join(F["groups"])),
              ("Each machine", ", ".join(F["machines"]))]),
            ("When it decides", "and how long it may think",
             [("Every n-th shift", f"{F['shifts']} shift starts a month at n = 1"),
              ("After events", "breakdown, repair, order change"),
              ("Thinking time", "old settings run meanwhile")])]
    bw, gx = 262, 42
    for i, (t, sub, rows) in enumerate(cols):
        x = 20 + i * (bw + gx)
        s.append(f'<rect x="{x}" y="20" width="{bw}" height="232" rx="10" class="box-n"/>'
                 f'<text x="{x + 16}" y="48" class="t-b">{E(t)}</text>'
                 f'<text x="{x + 16}" y="68" class="t-xs t-mut">{E(sub)}</text>')
        for j, (name, what) in enumerate(rows):
            yy = 104 + j * 50
            s.append(f'<rect x="{x + 16}" y="{yy - 11}" width="10" height="10" rx="2" class="s{4 if i == 0 else 1 if i == 1 else 3}"/>'
                     f'<text x="{x + 34}" y="{yy - 2}" class="t-s" style="font-weight:600">{E(name)}</text>'
                     f'<text x="{x + 34}" y="{yy + 15}" class="t-xs">{E(what)}</text>')
    s.append(f'<text x="20" y="282" class="t-s">One output per setting and scope: at A2 the agent gives '
             f'{a2["outputs"]} numbers where enumeration scores {a2["combinations"]:,} combinations.</text>'
             f'<text x="20" y="304" class="t-xs t-mut">The agent\'s output grows with the sum of the options; '
             f'enumeration grows with their product.</text></svg>')
    return figure("".join(s), "The environment the agent acts in. Each column is configuration in the code, not a "
                  "rebuild: the levels of dial A and design B are presets of the same environment.", wide=True)


def env_section(d) -> str:
    """Study page §9: what the agent decides, where, when; the 768 rules; heads; every level; Step 0f. The definitions
    and the catalogue come from env_doc, so the page and the environment document say the same thing."""
    from tensorfab.minifab.choices import SETTINGS
    from tensorfab.minifab.env_doc import SETTING_TEXT, and_list, rule_words
    F = d["env"]
    P = {p["name"]: p for p in F["presets"]}
    a0, a2 = P["A0"], P["A2"]
    tick = F["tick_minutes"]
    kinds = {"diffusion": "the diffusion furnaces", "implant": "the implanters", "litho": "the litho stepper"}
    by_type: Dict[str, List[str]] = {}
    for m in F["fab"]["machines"]:
        by_type.setdefault(m["type"], []).append(m["name"])
    who = "; ".join(f"{and_list(v)}: {kinds.get(k, k)}" for k, v in by_type.items())
    st_rows = [[f"<strong>{E(SETTING_TEXT[s][0])}</strong>", E(F["applies"][s]),
                md_inline(SETTING_TEXT[s][1] + (f". Off: {SETTING_TEXT[s][2]}" if SETTING_TEXT[s][2] else ""))]
               for s in SETTINGS]
    settings_tbl = html_table(["Setting", "Acts on", "What it does"], st_rows)
    r768 = html_table(["Setting", "Options", "Count"],
                      [[E(h["setting"]), E(h["options"]), h["count"]] for h in a0["head_list"]], num_cols=(2,))
    ex = F["patterns"][0]
    exw = rule_words(ex["rule"])
    rows = [[f"<strong>{E(p['title'])}</strong>", E(p["what"]), p["heads"], p["outputs"], f"{p['combinations']:,}"]
            for p in F["presets"]]
    presets = html_table(["Level", "The agent chooses", "Heads", "Agent outputs (sum)", "Combinations (product)"],
                         rows, num_cols=(2, 3, 4))
    cat = []
    for p in F["presets"]:
        t = html_table(["Head (setting)", "For", "Options", "Count"],
                       [[E(h["setting"]), E(h["where"]), E(h["options"]), h["count"]] for h in p["head_list"]],
                       num_cols=(3,))
        name = ("Level " + p["title"]) if len(p["title"]) <= 2 else p["title"]
        cat.append(f'<details class="tbl"><summary>{E(name)}: {E(p["what"])} ({p["heads"]} heads, '
                   f'{p["combinations"]:,} combinations)</summary><div class="scroll">{t}</div>'
                   f'<p class="t-mut">Outputs {E(p["sum_expr"])} = {p["outputs"]}; combinations '
                   f'{E(p["prod_expr"])} = {p["combinations"]:,}. Fixed: {E("; ".join(p["fixed"]) or "nothing")}.</p></details>')
    fr = html_table(["Pattern", "Lots ordered, weeks 1–4", "Best fixed rule F", "Priority", "Min batch", "Campaign",
                     "Look-ahead", "WIP cap"],
                    [[E(q["name"]), " / ".join(map(str, q["weekly"])), f"<code>{E(q['rule'])}</code>", q["priority"],
                      q["min_batch"], E(q["campaign"]), E(q["lookahead"]), E(q["wip_cap"])] for q in F["patterns"]])
    cat.append(f'<details class="tbl"><summary>The base rule: each test pattern\'s best fixed rule F</summary>'
               f'<div class="scroll">{fr}</div></details>')
    m = F["step0f"]
    if m and "rows" in m:
        sf = m["SF-R1"]
        share = sf["overall_median_share_R"]
        from tensorfab.minifab.step0f import overlap
        ov = overlap(m)
        mo = ov["machine"]
        held = sum(p["held"] for p in m["predictions"].values())
        s0f = (f"It finished (run <code>{E(F['step0f_run'])}</code>, {E(m['status'])}; {held} of "
               f"{len(m['predictions'])} predictions held): switching only the release gate captured a median "
               f"{'n/a' if share is None else f'{share:.2f}'} of the gain of switching both, so {E(sf['outcome'])}. "
               f"Two things it was not designed to test showed up. The halves overlap rather than split the gain "
               f"(the two shares add to a median {mo['share_sum_median']:.2f} on machine disruptions): either half "
               f"alone recovers much of the same gain. And the no-foresight teacher did not get better with more "
               f"choices: over the 12 dispatch rules alone it beat itself over all 768 in {mo['D_beats_RD']} of "
               f"{mo['n']} machine-disruption scenarios. That is a caution for dial A: the agent will also be measured "
               f"against a teacher that plans for failures, not only against rolling enumeration.")
    else:
        s0f = f"It is running (run <code>{E(F['step0f_run'] or 'pending')}</code>)."
    t = F["timing"]
    return f"""<h3>What the agent decides</h3>
<p>At each decision the agent sets a <em>dispatching rule</em>, and the rule runs the fab every {tick}-minute tick
until the next decision; the agent never schedules individual lots. The rule has six settings: three for
<em>dispatch</em> (what a free machine does next) and three for <em>release</em> (when a new lot of raw material
starts at step 1). The machines are those of section 1 ({E(who)}).</p>
<div class="scroll">{settings_tbl}</div>
<p>The release settings combine: a lot may start only when every release setting that is on allows it. Any setting
the agent is not given stays at a <em>base rule</em>, normally the pattern's best fixed rule F (the one rule that earns
most when kept all month).</p>
<h3>The {a0['combinations']} rules, and how the agent answers</h3>
<p>Steps 0–0f, and the first level of the agent (A0), use one rule for the whole fab with these options:</p>
<div class="scroll">{r768}</div>
<p>Every combination is one rule: {E(a0['prod_expr'])} = <strong>{a0['combinations']}</strong>; the first three
settings make the {P['dispatch_only']['combinations']} dispatch rules, the last two the
{P['release_only']['combinations']} release gates. Rule names read setting by setting: <code>{E(ex['rule'])}</code>
is priority {E(exw['priority'])}, minimum batch {E(exw['min_batch'])} (<code>mb</code>), litho campaign
{E(exw['campaign'])} (<code>camp</code>), look-ahead {E(exw['lookahead'])} (<code>L</code>), WIP cap
{E(exw['wip_cap'])} (<code>N</code>); a missing part is off. It is {E(ex['name'])}'s best fixed rule.</p>
<p>The agent does not pick one of {a0['combinations']} rules from a list. Each setting it chooses is a separate
drop-down menu, called a <strong>head</strong>, and it picks one option on each: {a0['heads']} heads at A0, so its
output is {E(a0['sum_expr'])} = {a0['outputs']} numbers. Enumeration has to score every combination,
{E(a0['prod_expr'])} = {a0['combinations']}. The agent's work grows with the <em>sum</em> of the menu sizes,
enumeration's with their <em>product</em>: at level A2, {a2['outputs']} outputs against {a2['combinations']:,}
combinations. That gap is dial A. (On this fab the faster simulator closes it: see the correction at the top of this
section.)</p>
<h3>Where each choice applies, and the ready-made levels</h3>
<p>A dispatch setting can be chosen once for the whole fab, once per tool group ({E(', '.join(F['groups']))}), or
once per machine; each value is one head. Priority per tool group is {len(F['groups'])} heads, per machine
{len(F['machines'])}. Release settings always have one value, since the line has one release point. By default a
decision comes at {'every shift start' if t['every_shifts'] == 1 else f"every {t['every_shifts']}th shift start"}
and right after a breakdown, a repair or an order change; a slow decider's thinking time can be charged as fab time,
with the old settings running meanwhile.</p>
{diagram_config(F)}
<div class="scroll">{presets}</div>
<p>A0, A1 and A2 are dial A's steps; B is design B, release quantities instead of the gate; release only and dispatch
only are A0's two halves, used by Step 0f. Open a level to see every head and its options:</p>
{''.join(cat)}
<h3>Checked, and the first measurement</h3>
<p>All {F['gates_total']} checks of the environment pass (run <code>{E(F['gate_run'])}</code>): each of the 768
rules given as data runs exactly like the compiled rule, Step 0c's results replay to the same profit, and random
per-machine choices with events and thinking time give the same profit in the independent reference simulator.
Each fab in a batch can also run its own demand month (its own orders, order book, breakdowns and warm-up), so one
batch can hold many different months; a mixed batch gives every fab exactly the result of its month run alone.</p>
<p><strong>Step 0f</strong> asks which half of the decision carries the gain: switching only the release settings, only
the dispatch settings, or both. If releases carry at least half, they grow with dial A and design B (release
quantities) becomes a level of the paper; below a quarter they stay as they are. {s0f}</p>"""

PLAN_TASKS = [  # (lane, label, start, end inclusive); as of 2026-12-27; done items at actual dates
    ("Build", "Environment, demand per fab, training months (done)", "2026-12-07", "2026-12-19"),
    ("Build", "Teacher logging code and checks (done)", "2026-12-20", "2026-12-20"),
    ("Build", "Planner, learner and evaluation code (done)", "2026-12-21", "2026-12-21"),
    ("Build", "The faster simulator and its checks (done)", "2026-12-26", "2026-12-27"),
    ("Agent", "Baselines on the 855 test months (GPU, done)", "2026-12-19", "2026-12-19"),
    ("Agent", "Teacher logging, 3,120 months (GPU, done)", "2026-12-20", "2026-12-20"),
    ("Agent", "Sampled-futures planner on T1; imitation (GPU, done)", "2026-12-21", "2026-12-21"),
    ("Agent", "PPO: seed 0 cut off twice by a machine fault", "2026-12-21", "2026-12-26"),
    ("Agent", "PPO, 3 seeds (GPU, done)", "2026-12-26", "2026-12-27"),
    ("Agent", "Evaluation on the test months: gate G1 failed", "2026-12-31", "2026-12-31"),
    ("Agent", "The runs the chosen main line needs", "2027-01-08", "2027-01-24"),
    ("Runs alone", "LP bounds, CP-SAT sample (Mac, done)", "2026-12-19", "2026-12-21"),
    ("Paper", "Deck and draft, generated from the logged runs", "2027-01-25", "2027-02-05"),
]
PLAN_MILESTONES = [("Main line chosen", "2027-01-07"), ("Dry run", "2027-02-05")]


def fig_gantt(d) -> str:
    from datetime import date as _d, timedelta
    P = lambda x: _d.fromisoformat(x)
    t0, t1 = P("2026-12-07"), P("2027-02-07")
    W, left, right, rowh, top = 900, 350, 860, 26, 52
    span = (t1 - t0).days
    X = lambda dt: left + (dt - t0).days / span * (right - left)
    lanes = list(dict.fromkeys(t[0] for t in PLAN_TASKS))
    cls = {"Build": "bar s1", "Agent": "bar s4", "Runs alone": "bar s3", "Paper": "bar s2"}
    nrows = len(PLAN_TASKS) + len(lanes)
    H = top + nrows * rowh + 30
    s = [svg_open(W, H, "Schedule from December 7 to February 5: build, agent, runs that must run alone, and the "
                        "paper, with gate G1")]
    yb = top + nrows * rowh
    hol0, hol1 = P("2026-12-24"), P("2027-01-02")
    s.append(f'<rect x="{X(hol0):.1f}" y="{top - 6}" width="{X(hol1) - X(hol0):.1f}" height="{yb - top + 6}" '
             f'style="fill:var(--g-n)"/>'
             f'<text x="{(X(hol0) + X(hol1)) / 2:.1f}" y="{yb + 24}" class="t-c t-xs t-mut">holidays</text>')
    wk = t0
    n = 1
    while wk < t1:
        s.append(f'<line x1="{X(wk):.1f}" y1="{top - 6}" x2="{X(wk):.1f}" y2="{yb}" class="grid"/>'
                 f'<text x="{X(wk) + 3:.1f}" y="{top - 26}" class="t-xs t-mut">{wk.strftime("%b")} {wk.day}</text>'
                 + (f'<text x="{X(wk) + 3:.1f}" y="{top - 12}" class="t-xs t-mono">wk {n}</text>' if n <= 8 else ""))
        wk += timedelta(days=7)
        n += 1
    y = top
    for lane in lanes:
        s.append(f'<text x="20" y="{y + 17}" class="t-b">{E(lane)}</text>')
        y += rowh
        for ln, lab, a, b in PLAN_TASKS:
            if ln != lane:
                continue
            xa, xb = X(P(a)), X(P(b) + timedelta(days=1))
            s.append(f'<text x="{left - 10}" y="{y + 17}" class="t-r t-s">{E(lab)}</text>'
                     f'<rect x="{xa:.1f}" y="{y + 5}" width="{xb - xa - 2:.1f}" height="16" rx="3" class="{cls[lane]}"'
                     f'{tip(f"{lab}: {P(a):%b %d} to {P(b):%b %d}")}/>')
            y += rowh
    for lab, dt in PLAN_MILESTONES:
        x = X(P(dt) + timedelta(days=1)) - 1
        s.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{yb}" class="req"/>'
                 f'<path d="M{x:.1f},{yb + 2} l6,7 l-6,7 l-6,-7 z" class="warnf"{tip(f"{lab}: {P(dt):%b %d}")}/>'
                 f'<text x="{x + 8 if x < right - 40 else x - 8:.1f}" y="{yb + 14}" class="t-xs t-warn{"" if x < right - 40 else " t-r"}" '
                 f'style="font-weight:600">{E(lab)}</text>')
    s.append("</svg>")
    tbl = html_table(["Lane", "Work", "From", "To"], [[a, b, P(c).strftime("%b %d"), P(e).strftime("%b %d")]
                                                       for a, b, c, e in PLAN_TASKS])
    return figure("".join(s), "The eight weeks to the presentation. Runs that time a method or solve with CP-SAT must "
                  "run alone on the laptop. What runs next depends on the main line, to be chosen by about January 7; dial A and dial B had "
                  "dates here before and get new ones after that decision. If a gate slips, the dates after it move; its "
                  "thresholds do not.", tbl, wide=True)


def months_html(d) -> str:
    """The training, validation and test months (months.py, via env_doc facts)."""
    m = d["env"]["months"]
    from tensorfab.minifab import months as MO
    pct = lambda v: "/".join(f"{x:g}" for x in v)
    rows = []
    for f, s in MO.FAMILIES.items():
        if f == MO.HELD_OUT:
            cells = ["40 in one week, 20 in the others", "55 / 15", "70 / 10"]
        elif f == "F1":
            cells = [pct(s["only"]), "–", "–"]
        else:
            cells = [pct(s["mild"]), pct(s["strong"]), pct(s["extreme"])]
        rows.append([E(f), E(m["family_names"][f])] + cells + [", ".join(map(str, m["example_92"][f]))])
    rows.append(["F11", E(m["family_names"]["F11"]), "Dirichlet, alpha " + ", ".join(f"{a:g}" for a in m["alphas"]),
                 "", "", "drawn"])
    fam = html_table(["Family", "Shape", "Mild, %", "Strong, %", "Extreme, %", "Lots per week at 92%"], rows)
    sz, lt = m["sizes"], m["loads_train"]
    sets = html_table(["Set", "Months", "What is in it", "Used for"], [
        ["Training", "a fresh stream", f"loads {lt[0]}–{lt[-1]}% in steps of 2 × families F1–F9 and F11 × 5 disruption "
                                       "types", "learning"],
        ["Validation", str(sz["val"]), "10 loads × 12 shapes, disruptions in turn", "choosing which agent to keep"],
        ["T1", str(sz["T1"]), "the 11 test patterns × 6 disruptions, fresh seeds", "the main test (gate G1)"],
        ["T1-old", str(sz["T1-old"]), "the same with the seeds of Steps 0b–0f", "continuity, reported apart"],
        ["T2", str(sz["T2"]), f"loads {', '.join(map(str, m['loads_t2']))}% × F1–F9 strong × 5 disruptions",
         "loads between the training levels"],
        ["T3", str(sz["T3"]), "the single spike × 5 loads × 5 disruptions", "a shape never trained on"],
        ["T4", str(sz["T4"]), f"loads {' and '.join(map(str, m['loads_t4']))}% × F1–F9 strong", "outside the training range"]])
    return f"""
<h3>The months it trains and is tested on</h3>
<p>Every month has a <strong>load</strong>, its orders as a share of what the fab can make ({m['cap_week']} lots a week,
{m['cap_month']} a month), and a <strong>shape</strong>, how those orders split over the four weeks. The eleven test
patterns all sit at 342 lots, about 92%; the agent trains across {len(lt)} loads from {lt[0]}% to {lt[-1]}%, so it
learns to run a half-empty fab, a full one and an overloaded one. Each month also gets one disruption (none,
implant breakdowns, litho outages, an order change, orders pulled in) and a one-week warm-up at its own load, capped at
capacity.</p>
<div class="scroll">{fam}</div>
<p>The single spike (F10) is never trained on, and random training shapes near it are drawn again; no training month
equals one of the eleven test patterns. Seeds never overlap between sets. Checked by gates M1–M9, including ten new
months from 25% to 125% load replayed exactly in the reference simulator.</p>
<div class="scroll">{sets}</div>"""


def baselines_html(d) -> str:
    """Stage 1: the yardsticks on the test months (baselines_report, from the logged runs)."""
    a = d.get("baselines")
    if not a:
        return """
<h3>Baselines: what the agent has to beat</h3>
<p>Running on the GPU (pre-registered, plan §3.5.15): for every test month, the best fixed rule chosen in advance,
the best fixed rule chosen with hindsight, and the rolling teacher.</p>"""
    f = lambda x, n=2: "–" if x is None else f"{x:,.{n}f}"
    def pct(v, key):
        if v["n_lp"] == 0 or v[key] is None:
            return "pending"
        return f(v[key]) + ("" if v["n_lp"] == v["n"] else f" ({v['n_lp']} of {v['n']} months so far)")
    rows = [[k, str(v["n"]), f(v["F"], 0), f(v["HF"], 0), f(v["T"], 0), pct(v, "gain_T_pct"), pct(v, "gain_HF_pct"),
             f"{v['T_beats_F']} / {v['n']}"] for k, v in a["by_set"].items()]
    tbl = html_table(["Set", "Months", "Fixed rule F, $", "Hindsight rule, $", "Teacher, $", "Teacher − F, % of LP",
                      "Hindsight − F, % of LP", "Teacher beats F"], rows, num_cols=(1, 2, 3, 4, 5, 6))
    p = a["predictions"]
    prow = []
    if "BL1" in p:
        prow.append(["BL1: on T1 the teacher beats F on average", f"${f(p['BL1']['teacher'])} against ${f(p['BL1']['F'])}",
                     "held" if p["BL1"]["held"] else "wrong"])
    for k, text, a_, b_ in (("BL2", "BL2: on T2 the teacher gains more at 35–55% load than at 85–105%", "low", "high"),
                            ("BL3", "BL3: the hindsight rule gains more on order changes than on breakdowns", "Q", "D")):
        if k in p:
            v = p[k]
            prow.append([text, (f"{f(v[a_], 3)}% against {f(v[b_], 3)}% of LP" if v["complete"] else
                                f"waiting for LP bounds ({v['n_have']} of {v['n_need']} months)"),
                         "pending" if v["held"] is None else ("held" if v["held"] else "wrong")])
    c = a.get("controls") or {}
    ctl = ("all three controls passed" if c.get("pass") else "a control FAILED") if c else "controls pending"
    reading = ""
    t2 = {float(k.split("@")[1]): v for k, v in a["by_load"].items() if k.startswith("T2@")}
    cnd = a["by_cond"]
    if a["missing_lp"] == 0 and t2 and "none" in cnd:
        names = {"none": "months without a disruption", "D1": "implant breakdowns", "D2": "litho outages",
                 "Q1": "an order change", "Q2": "orders pulled in a week"}
        lo_u, hi_u = min(t2), max(t2, key=lambda u: t2[u]["gain_T_pct"])
        top = max(cnd, key=lambda k: cnd[k]["gain_T_pct"])
        wins = sum(v["T_beats_F"] for v in a["by_set"].values())
        # sets whose months all lack a disruption have hindsight == F by construction (T4): left out of the comparison
        cmp_ = {k: v for k, v in a["by_set"].items() if v["gain_HF_pct"] != 0}
        above = [k for k, v in cmp_.items() if v["gain_T_pct"] > v["gain_HF_pct"]]
        below = [k for k, v in cmp_.items() if v["gain_T_pct"] < v["gain_HF_pct"]]
        bl2 = p.get("BL2", {}).get("held")
        and_ = lambda xs: (", ".join(xs[:-1]) + " and " + xs[-1]) if len(xs) > 1 else "".join(xs)
        seq =[t2[u]["gain_T_pct"] for u in sorted(t2) if u <= hi_u]
        steady = all(x <= y for x, y in zip(seq, seq[1:]))
        dips = [f"{u:g}%" for u, x, y in zip(sorted(t2)[1:], seq, seq[1:]) if y < x]
        reading = f"""
<p><strong>What it shows.</strong> The teacher beats F in {wins} of {a['n']} test months. On T2 its gain rises with
load, from {f(t2[lo_u]['gain_T_pct'])}% of the LP bound at {lo_u:g}% load to {f(t2[hi_u]['gain_T_pct'])}% at
{hi_u:g}%{'' if steady else ' (not steadily: it dips at ' + ' and '.join(dips) + ')'}: re-planning pays most when the
fab is busy{', the opposite of what BL2 expected' if bl2 is False else ''}.
It gains most with {names[top]} ({f(cnd[top]['gain_T_pct'])}%) and least in {names['none']}
({f(cnd['none']['gain_T_pct'])}%). On average it beats even the hindsight rule on {and_(above)} and trails it on
{and_(below)}. The agent learns from this teacher; gate G1 asks it to beat F while deciding in under 50 ms,
where the teacher scores all 768 choices at every decision.</p>"""
    return f"""
<h3>Baselines: what the agent has to beat</h3>
<p>Pre-registered (plan §3.5.15) and run on the GPU: for every test month, <strong>F</strong>, the best of the 768
fixed rules chosen on the month's known orders; the <strong>hindsight rule</strong>, the best single rule for the whole
month, chosen after the month is known (the most any fixed rule could earn; a method that switches rules can beat
it); and the <strong>teacher</strong>, which re-scores all 768 choices
at every shift and after every event, without foresight. Run <code>{E(a['bl_run'])}</code> ({E(a['status'])}; {ctl});
LP bounds {('run <code>' + E(a['lp_run']) + '</code>') if a['lp_run'] else 'still being computed'}.</p>
<div class="scroll">{tbl}</div>
<p>Profits are dollars earned over the four scored weeks, averaged over the set's months. Gains are each month's gain
as a percentage of that month's LP bound, averaged. T4 has no disruptions, so its hindsight rule is F itself and its
gain is zero by construction.</p>
<div class="scroll">{html_table(["Prediction", "Measured", "Verdict"], prow)}</div>{reading}"""


def where_it_stands() -> str:
    """The study's state in one paragraph, for the top of the page (numbers from the runs)."""
    from tensorfab.minifab import progress as PG
    from tensorfab.minifab.baselines_report import analyze
    a = analyze(ER.BASELINES_RUN, ER.LP_BOUNDS_RUN)
    wins = sum(v["T_beats_F"] for v in a["by_set"].values())
    gain = sum(v["gain_T"] * v["n"] for v in a["by_set"].values()) / a["n"]
    return f"""
<p class="callout"><strong>Where the study stands ({PG.AS_OF}).</strong> The figures above are from November, with every order known
in advance and no breakdowns. Since December the question is how to run the fab when machines fail and orders change. Choosing the
dispatching rule again at every shift and after every event beats the best fixed rule in {wins} of {a['n']} test months, by
${gain:,.0f} a month on average (section 9). {agent_line()} A faster simulator, written on 2026-12-26, has overturned one assumption
of the plan (section 9, correction).</p>"""


def agent_line() -> str:
    g = ER.g1_result()
    if g["G1"]:
        raise RuntimeError("this page says that gate G1 failed")
    return (f"An agent trained to make that choice at once <strong>failed its test on 2026-12-31</strong>: {sum(r['real']['b'] for r in g['seeds'])} of its "
            f"{len(g['seeds'])} training seeds reached the bar set before training, and all had to (section 9).")


def g1_html() -> str:
    """Gate G1's verdict, worked out from the evaluation run's months (register section 5.35)."""
    g = ER.g1_result()
    sg = lambda x: f"{'−' if x < 0 else '+'}${abs(x):,.0f}"
    S = g["seeds"]
    t = html_table(["Agent", "Over F, all 66 months of T1", f"Over F, the {g['n_brk']} breakdown months", "Share of the planner's gain", f"Bar: {sg(g['bar'])}"],
                   [[f"Seed {r['seed']}", sg(r["real"]["all"]["gain"]), sg(r["real"]["brk"]["gain"]), f"{100 * r['real']['brk']['gain'] / g['planner']:.0f}%",
                     "reached" if r["real"]["b"] else "missed"] for r in S], num_cols=(1, 2, 3))
    t2 = html_table(["Test set (months)", "Seed 0", "Seed 1", "Seed 2", "Teacher"],
                    [[f"{k} ({S[0]['sets'][k]['n']})"] + [f"{sg(r['sets'][k]['gain'])}, above F in {r['sets'][k]['above']}" for r in S]
                     + [f"{sg(float(np.mean(g['teacher_sets'][k])))}, above F in {sum(x > 0.01 for x in g['teacher_sets'][k])}"] for k in ("T2", "T3", "T4")])
    ms = max(r["ms"] for r in S)
    return f"""
<h3>The verdict: gate G1 failed</h3>
<p>The three trained agents ran once on the test months, on 2026-12-31 (run <code>{g['run']}</code>). Under machine breakdowns each had to keep at least
80% of the gain of the planner with 32 sampled futures. One did, and the rule, set before training, was that every one must.</p>
<div class="scroll">{t}</div>
<p><strong>What held.</strong> On T1 all three agents earn more than F on average, and each decides in about {ms:.1f} ms. Their regret per decision is below that of
keeping the rule in force, but only by {min(100 * (1 - r['regret'] / r['keep']) for r in S):.0f}–{max(100 * (1 - r['regret'] / r['keep']) for r in S):.0f}%.</p>
<p><strong>What did not.</strong> The result depends on the training seed: the three had the same start and settings and differ only in the random numbers of their training, yet their gains under breakdowns run from
{sg(min(r['real']['brk']['gain'] for r in S))} to {sg(max(r['real']['brk']['gain'] for r in S))}. On the two larger sets each agent earns less than F in more than half the months, and a minority of large wins carries the average. At loads
outside its training range (T4) every agent is below F. The teacher it learned from is above F nearly everywhere.</p>
<div class="scroll">{t2}</div>
<p><strong>An error in the agent's inputs</strong>, found before the evaluation: when a machine is down the agent was told when the repair really ends, which the protocol does not
allow. Run again with only the expected repair time, the same two agents miss the bar, so the error did not decide the verdict.</p>"""


def correction_html() -> str:
    """What the faster simulator changed about the plan's claim (numbers from its logged benchmark, if on this machine)."""
    from tensorfab.minifab import progress as PG
    x = PG.fast()
    m = (f"It scores all 768 rules for one fab with a full month ahead in {_fmt_t(x['A0_s'])} and all {x['A2_n']:,} choices of "
         f"level A2 in {_fmt_t(x['A2_s'])}; one evaluation of the agent's network takes {x['agent_s'] * 1e3:.1f} ms (run <code>{x['run']}</code>, "
         "the laptop's GPU)." if x else "It scores even the largest set of choices here in well under a shift.")
    return f"""
<p class="callout"><strong>Correction, 2026-12-27.</strong> The second half of that claim does not hold on this fab.
A faster version of the simulator, checked to give the same results, was written on 2026-12-26. {m} So with more choices on
the Mini-Fab, checking every one of them does <em>not</em> become too slow, and the part of the paper built on that (dial A,
below) is in question. Whether it holds on a much bigger fab, where every simulation costs more, is open. What the paper will
lead with is to be decided by about January 7. The sections below keep the plan as it was written, with a note
wherever this changes it.</p>"""


def progress_html() -> str:
    """Where the training stands: every step, done or to do (tensorfab/minifab/progress.py, the same list as the
    summary and master documents' charts)."""
    from tensorfab.minifab import progress as PG
    rs = PG.rows()
    c = PG.counts(rs)
    return f"""
<h3>Where the training stands</h3>
{figure(PG.svg(rs), f"<strong>{c['done']} of {c['total']} steps done</strong> (as of {PG.AS_OF}). In progress: "
        f"{E(', '.join(r['name'] for r in c['active']) or 'nothing')}. Next: "
        f"{E(', '.join(r['name'] for r in c['next']) or 'nothing')}. Finished steps show their result, read from the "
        "logged run; filled markers are done, the outlined blue one is in progress, grey ones are still to do, the "
        "square is a decision for the project lead and the diamonds are gates. Drawn from "
        "<code>tensorfab/minifab/progress.py</code>, the same list as the progress charts in the training documents.",
        wide=True)}"""


def stage34_html(d) -> str:
    """Stages 4 and 3: the teacher's logged scores (their spread) and CP-SAT on a sample of clean test months, read
    from the logged runs (the register's sections 5.29 and 5.30 hold the full tables)."""
    tl = (metrics(ER.TEACHER_LOG_RUN) if getattr(ER, "TEACHER_LOG_RUN", None) else None) or {}
    cp = (metrics(ER.CPSAT_SAMPLE_RUN) if getattr(ER, "CPSAT_SAMPLE_RUN", None) else None) or {}
    out = []
    if tl.get("summary"):
        a, v = tl["summary"]["all"], tl["validation"]
        lab = [("regret_keep", "keep the rule in force"), ("regret_F", "F, the month's best fixed rule"),
               ("regret_factored_10", "each setting picked on its own (temperature $10)"),
               ("regret_random", "a random rule"), ("gap_second", "best minus second-best rule")]
        rows = [[t, money(a[k]["mean"], 2), money(a[k]["median"], 2), money(a[k]["p90"], 2)] for k, t in lab]
        k, fk = a["regret_keep"], a["regret_factored_10"]
        out.append(f"""
<h3>The teacher's scores, logged</h3>
<p>Stage 4 (design approved 2026-12-20, run <code>{E(ER.TEACHER_LOG_RUN)}</code> on the GPU): the teacher ran on
{len(tl['months']):,} months ({v['n']} validation months and the rest training months, one in three driven by a
deliberately perturbed teacher) and recorded, at each of {tl['decisions']:,} decisions, what the agent sees and its score
for every choice. On the validation months it beats F in {v['teacher_beats_F']} of {v['n']}. The scores show how
much a choice matters, over the {a['n']:,} decisions of months that followed the teacher exactly (regret = the best
rule's score minus the choice's, in dollars over the rest of the month):</p>
<div class="scroll">{html_table(["Per decision, regret of …", "Mean", "Median", "90th percentile"], rows, num_cols=(1, 2, 3))}</div>
<p><strong>What it shows.</strong> Most decisions are near-ties: at the median decision keeping the rule in force
loses {'nothing' if k['median'] < 0.005 else money(k['median'], 2)}, and {a['within_1']['median']:.0f} rules lie within
$1 of the best. The averages come from the few decisions that matter: keeping the rule loses at most
{money(k['p90'], 2)} at nine decisions in ten, yet {money(k['mean'], 2)} on average. Picking each setting on its own
(its most likely option when the teacher's scores are turned into probabilities at a temperature of $10), as a
network with one output per setting would, loses {money(fk['mean'], 2)} a decision on average,
{'more' if fk['mean'] > k['mean'] else 'less'} than keeping the rule. So the learner should pick the settings together,
or one after another with each pick seeing the earlier ones. A single per-machine (A2) change beats every A0 rule by more than $1 at
{pct(a['a2_share_gain_over_1'])} of decisions.</p>""")
    if cp.get("rows"):
        R, vv = cp["rows"], cp["verdicts"]
        mean = lambda key: float(np.mean([r[key] for r in R]))
        share = lambda key: float(np.median([(r[key] - r["F_ref"]) / (r["lp"] - r["F_ref"]) for r in R]))
        rows = [["F, the best fixed rule", money(mean("F_ref")), "0"],
                ["CP-SAT, 30 minutes, started from F's schedule", money(mean("cp")), f"{share('cp'):.2f}"],
                ["Teacher (no foresight)", money(mean("teacher")), f"{share('teacher'):.2f}"],
                ["LP bound", money(mean("lp")), "1"]]
        lrow = []
        for u in sorted({r["u"] for r in R}):
            rs = [r for r in R if r["u"] == u]
            dd = [r["teacher"] - r["cp"] for r in rs]
            lrow.append([f"{u:g}%", str(len(rs)), str(sum(x > 1e-6 for x in dd)), signed(float(np.mean(dd)))])
        held = sum(bool(vv[x]) for x in ("C0", "C1", "S1", "S2", "S3", "S4", "S5"))
        lo = [r for r in R if r["u"] <= 55]
        hi = [r for r in R if r["u"] >= 75]
        out.append(f"""
<h3>CP-SAT on a sample of test months</h3>
<p>Stage 3 (pre-registered 2026-12-20, run <code>{E(ER.CPSAT_SAMPLE_RUN)}</code> on the Mac, alone): CP-SAT, given 30
minutes and F's schedule as its start, on {len(R)} test months without disruptions at loads 35–115%, against F, the
teacher and the LP bound; two control months re-solved phase RO's results. {held} of 7 pre-registered predictions held,
both controls included.</p>
<div class="scroll">{html_table(["Over the " + str(len(R)) + " months", "Mean profit", "Median share of F's gap to the LP bound closed"], rows, num_cols=(1, 2))}</div>
<div class="scroll">{html_table(["Load", "Months", "Teacher ahead of CP-SAT", "Teacher − CP-SAT, mean"], lrow, num_cols=(1, 2, 3))}</div>
<p><strong>What it shows.</strong> Who wins depends on load: at 35–55% CP-SAT ends ahead in
{sum(r['cp'] > r['teacher'] + 1e-6 for r in lo)} of {len(lo)} months, by small amounts; at 75–115% the teacher ends
ahead in {sum(r['teacher'] > r['cp'] + 1e-6 for r in hi)} of {len(hi)}. On these months, 30 minutes of CP-SAT is not a
stronger yardstick than the teacher where the stakes are high. Both close only a small share of F's gap to the LP
bound, and this run cannot say how much of what remains is the bound's own looseness. One CP-SAT draw per month,
default parameters, started from F only.</p>""")
    return "".join(out)


def training_html(d) -> str:
    s2 = metrics(getattr(ER, "STAGE2_RUN", None)) or {}
    im = metrics(getattr(ER, "IMITATION_RUN", None)) or {}
    if s2.get("g1b_comparator"):
        mean, cb = s2["mean"], s2["g1b_comparator"]
        planner = (f"On T1's {s2['n']} breakdown months the planner with {cb['K']} futures earns "
                   f"${cb['mean_gain_over_F']:,.0f} a month more than F, the teacher ${mean['teacher'] - mean['F']:,.0f}; "
                   f"gate G1 asks the agent for at least 80% of the planner's gain there.")
    else:
        planner = "It runs on T1's breakdown months."
    if im.get("chosen"):
        c = im["chosen"]
        imit = (f"Its mean regret on the validation months' decisions is ${c['regret_mean']:.2f} a decision, above "
                f"keeping the rule in force on the same decisions (${c['keep_mean']:.2f}), so the pre-registered "
                f"prediction that it would beat keeping was wrong; at most decisions both lose nothing.")
    else:
        imit = ""
    P = ER.ppo_seeds()
    never = [str(r["seed"]) for r in P if r["best_round"] == 0]
    ppo = (f"On the validation months the agent starts with {100 * P[0]['share']['start']:.0f}% of the teacher's gain over F; the best versions of the three seeds have "
           f"{', '.join(f'{100 * r_s:.0f}%' for r_s in (r['share']['best'] for r in P))}." + (f" Seed {' and '.join(never)} never beat its start, so its agent is the imitated one." if never else ""))
    return f"""
<h3>How the training went</h3>
<ol>
 <li><strong>Teacher logging</strong> (done, above). The teacher ran on 3,120 months and recorded, at every
 decision, what the agent sees and its score for every choice.</li>
 <li><strong>A planner that plans for breakdowns</strong> (done 2026-12-21). It re-selects the rule like the teacher,
 but scores each rule over sampled futures of breakdowns instead of one future without them. {planner}</li>
 <li><strong>Imitation (warm start, done 2026-12-21).</strong> A network learns to rank the choices as the teacher
 scores them. It picks level A2's eleven settings one after another, each pick seeing the earlier ones, with A0's
 five settings tied for gate G1, so later parts continue the same network. {imit}</li>
 <li><strong>Reinforcement learning (PPO, done 2026-12-27).</strong> Thousands of training months at once on the GPU,
 with the policy inside the compiled simulation loop, a decision at every shift and after every event, paid the exact
 profit each decision earns; checked on the validation months as it goes; three training seeds. The first run of
 seed 0 was cut off by a fault on the GPU machine (its Linux kernel stopped), and so was its restart on
 2026-12-26; neither is a result. Training then saved its state every round, and all three seeds ran to the end without a cut-off. {ppo}</li>
 <li><strong>Evaluation (done 2026-12-31).</strong> Once, on the test months: T1 decides gate G1; T2 to T4 show other loads, a new shape
 and loads outside training.</li>
</ol>
{g1_html()}
<h3>How fast the training runs</h3>
<p>The simulator, the observations, the network and the rewards run inside one compiled GPU loop: the speed test below
showed that stopping in Python at every breakdown makes the environment many times slower (46 times in one run;
the environment's speed varies between runs, while the bare simulator's is steady).</p>"""


def speed_html(d) -> str:
    """Simulator speed by batch size on the GPU, the PC's CPU and the Mac (register 5.25), drawn from the runs."""
    s = d["env"]["speed"]
    g, pc, mac = s["gpu"], s["pc"], s["mac"]
    W, left, right, top, bot = 900, 110, 700, 40, 330
    lx = lambda b: left + np.log10(b) / 5 * (right - left)
    ly = lambda v: bot - (np.log10(v) + 2) / 4 * (bot - top)
    out = [svg_open(W, bot + 50, "Simulator speed, in million fab-ticks per second, by the number of fabs simulated at "
                                 "once, on the GPU, the PC's processor and the Mac; log scales")]
    for v, lab in ((0.01, "0.01"), (0.1, "0.1"), (1, "1"), (10, "10"), (100, "100")):
        out.append(f'<line x1="{left}" y1="{ly(v):.1f}" x2="{right}" y2="{ly(v):.1f}" class="grid"/>'
                   f'<text x="{left - 8}" y="{ly(v) + 4:.1f}" class="t-r t-xs t-mut">{lab}</text>')
    for b in (1, 10, 100, 1000, 10000, 100000):
        out.append(f'<text x="{lx(b):.1f}" y="{bot + 18}" class="t-c t-xs t-mut">{b:,}</text>')
    series = [("GPU (RTX 4080)", g, "var(--s1)", 1), ("Mac (M5 Pro CPU)", mac, "var(--ink-2)", 1),
              ("PC processor", pc, "var(--ink-2)", 0.45)]
    for name, ser, col, op in series:
        bs = sorted(ser)
        pts = " ".join(f"{lx(b):.1f},{ly(ser[b] / 1e6):.1f}" for b in bs)
        out.append(f'<polyline points="{pts}" style="stroke:{col};stroke-width:2.2;fill:none;opacity:{op}"/>')
        for b in bs:
            out.append(f'<circle cx="{lx(b):.1f}" cy="{ly(ser[b] / 1e6):.1f}" r="4" style="fill:{col};opacity:{op}"'
                       f'{tip(f"{name}, {b:,} fabs at once: {ser[b] / 1e6:.2f} million fab-ticks per second")}/>')
        out.append(f'<text x="{lx(bs[-1]) + 10:.1f}" y="{ly(ser[bs[-1]] / 1e6) + 4:.1f}" class="t-s">{E(name)}</text>')
    gb, mb = max(g, key=g.get), max(mac, key=mac.get)
    out.append(f'<text x="{lx(gb) - 8:.1f}" y="{ly(g[gb] / 1e6) - 10:.1f}" class="t-r t-xs">{g[gb] / 1e6:.1f} million at '
               f'{gb:,} fabs: {g[gb] / mac[gb]:.0f}× the Mac at {gb:,}, {g[gb] / mac[mb]:.0f}× the Mac\'s best</text>')
    ymid = (top + bot) / 2
    out.append(f'<text x="22" y="{ymid:.1f}" class="t-c t-xs t-mut" transform="rotate(-90 22 {ymid:.1f})">'
               f'million fab-ticks per second (log scale)</text>')
    out.append(f'<text x="{(left + right) / 2}" y="{bot + 40}" class="t-c t-xs t-mut">fabs simulated at once '
               f'(log scale)</text></svg>')
    win = s["window_ticks"]
    per_fab = g[gb] / gb                                       # ticks a second for each fab at the GPU's best
    days = per_fab * 5 / 60 / 24
    above = sorted(b for b in g if b > gb)
    drop = (f"; at {above[0]:,} fabs its speed falls to {g[above[0]] / g[gb]:.0%} of that, and to "
            f"{g[above[-1]] / g[gb]:.0%} at {above[-1]:,}") if above else ""
    dec = s["dec"]
    dtab = html_table(["Choices scored at each decision", "GPU", "PC processor", "Mac"], [
        [n, f"{dec[k]['gpu']:.2f} s", f"{dec[k]['pc']:.2f} s", f"{dec[k]['mac']:.2f} s"]
        for k, n in (("RD", "all 768"), ("R", "release settings, 64"), ("D", "dispatch settings, 12"))], num_cols=(1, 2, 3))
    R = s["runs"]
    return f"""
<h3>Compute: the Mac and the GPU</h3>
{figure("".join(out), f"<strong>What the axis counts.</strong> A <em>fab-tick</em> is one copy of the Mini-Fab advanced "
        f"by one 5-minute tick. {g[gb] / 1e6:.1f} million fab-ticks a second, the GPU's best, means {gb:,} fabs each "
        f"advancing {per_fab:,.0f} ticks ({days:.0f} days of fab time) every second; a four-week month is {win:,} ticks, "
        f"so that is about {round(g[gb] / win, -2):,.0f} fab-months a second, {g[gb] / win * 3600 / 1e6:.0f} million an hour. "
        "<strong>What it runs.</strong> The bare simulator: every fab runs one dispatching rule (last step first, full "
        "batches) at a constant release rate for 300 shifts, with no demand months, breakdowns or agent decisions. It is "
        "the simulator's ceiling, not the speed of training (below). The same commands on each machine, run alone (runs "
        f"<code>{R['bench_gpu']}</code>, <code>{R['bench_cpu']}</code>, <code>{R['sweep']}</code>, "
        f"<code>{R['mac_bench']}</code>). At {gb:,} fabs the GPU runs {g[gb] / mac[gb]:.0f} times the Mac; each at its "
        f"best, {g[gb] / mac[mb]:.0f} times ({g[gb] / 1e6:.1f} against {mac[mb] / 1e6:.2f} million, at {gb:,} and {mb:,} "
        f"fabs). With few fabs at once the GPU is slower than either processor{drop}.")}
<div class="scroll">{dtab}</div>
<p>Average time per decision of rolling enumeration over one month (one month of uniform orders with
implant breakdowns, a decision every shift; runs <code>{R['env_gpu']}</code>, <code>{R['env_cpu']}</code>,
<code>{R['mac_env']}</code>). Decisions late in the month simulate less of it, so they are quicker than early ones.</p>
<p>Training is where the GPU wins; one decision over 768 choices is too few fabs for it to pull far ahead, and small
one-off jobs stay on the Mac. The agent's own environment (observations and decisions at every shift and breakdown)
runs far below the ceiling above, and its speed varies between runs.</p>
<p><strong>Since then (2026-12-26 and 27).</strong> The next gain did come from software, not from a bigger card. The same fab was
written again in C, for a GPU thread to run one whole fab to its own next decision instead of all fabs stepping together. It gives
the same results as the two older simulators in every check and is far faster on the same jobs; most of that gain is the way
the program is written, not the chip. The comparison above is therefore one of machines running the <em>older</em> program,
and says nothing about how they compare with the new one: the RTX 4080 has not run it yet.</p>"""


def agent_section(d) -> str:
    tm, spd = d["timing"], d["speed"]
    dl = dict(dial_levels(d))
    n_rules = tm["n_rules"]
    cp_min = C.CPSAT["rule_budget"] / 60
    a = d.get("agent0")
    per_s = lambda x: x / spd["window"]
    cards = [
        ("Speed", f"Thousands of fabs run in lockstep. The bare simulator manages about {spd['main'] / 1e6:.1f} million "
                  f"fab-ticks a second on the laptop's CPU (a fab-tick is one fab advanced by one 5-minute tick), "
                  f"about {per_s(spd['main']):,.0f} four-week months a second. "
                  + (f"On the RTX 4080 it reaches about {d['gpu']['peak'] / 1e6:.0f} million at "
                     f"{d['gpu']['B']:,} fabs at once"
                     + (f", {d['gpu']['x_cpu']:.0f}× the same PC's processor at the same number of fabs"
                        if d['gpu']['x_cpu'] else "")
                     + f"; scoring all 768 choices takes {d['gpu']['dec_gpu']:.2f} s a decision there against "
                       f"{d['gpu']['dec_cpu']:.2f} s on its processor (averaged over a month of decisions). With "
                       f"only a few fabs at once the GPU gains nothing."
                     if d.get("gpu") else "GPU numbers are still to be measured.")),
        ("Exact rewards", "Profit adds up tick by tick, so each decision's reward is exactly what it earned, and the "
                          "rewards sum to the run's profit. No shaped or proxy rewards (they misled the earlier SimpleFab "
                          "agent)."),
        ("Any starting state", "The simulator can start from any fab state, so enumeration can score every option from "
                               "the state the agent reached: the answer key the agent is checked against."),
        ("Disruptions on the batch axis", "Breakdowns and order changes are per-fab inputs. One batch is many possible "
                                          "futures, all run at once and exactly."),
    ]
    card_html = "".join(f'<div class="card"><h3>{E(x)}</h3><p>{E(y)}</p></div>' for x, y in cards)
    measured, comp = "", ""
    from tensorfab.minifab import progress as PG
    fast = PG.fast()
    fast_txt = f" ({_fmt_t(fast['A0_s'])} with the faster simulator)" if fast else ""
    if a:
        e, K = a["e"], a["K"]
        measured = f"""
<h3>What the first measurements showed</h3>
<p>Five pre-registered steps ran on 2026-12-06 (register §5.18–5.22), each replayed exactly in the independent reference
simulator. Their question: is there room for an agent, and what must it be checked against?</p>
<ul>
 <li><strong>Choosing matters.</strong> One rule chosen without seeing the demand pattern loses up to
 {a['loo_max']:.1f}% of the LP bound ({short(a['loo_arg'])}) against that pattern's own best rule.</li>
 <li><strong>Re-scoring every rule each shift</strong> (enumeration, {a['c_dec']:.1f} s a decision here) captures a
 median {a['c_share']:.2f} of the room that hindsight switching finds under machine failures.</li>
 <li><strong>On known demand it captures only a median {a['d_share']:.2f}</strong>: it scores each rule as if kept to
 month-end, so it cannot value a switch planned for later. A learned policy could.</li>
 <li><strong>Anticipating failures pays.</strong> Scoring each rule over {K} sampled failure futures adds a mean
 {100 * e['mean']:.2f}% of the LP bound (median {100 * e['median']:.2f}%), better on {a['e_wins']} of {a['e_n']}
 scenarios, at {e['dec_s']:.1f} s a decision. An agent trained on random failures can learn the same anticipation
 without simulating futures when it decides.</li>
</ul>
{fig_ladder(d)}
<p><strong>What this means for the claim.</strong> On the Mini-Fab, enumeration takes seconds, well within a
{d['shift_h']:.0f}-hour shift, so here it is the answer key rather than the rival: it confirms whether the agent decides
well. The agent's case is reacting at once where enumeration and CP-SAT cannot recompute in time. More choices on this
fab no longer get enumeration there (correction above); a bigger fab may.</p>"""
        comp = html_table(["Method", "What it knows", "Time to decide", "Role"], [
            ["Best fixed rule", "the demand pattern", "none at run time", "the simple practice"],
            ["Enumeration (rolling re-selection)", "the current state; assumes nothing else breaks",
             f"{a['c_dec']:.1f} s a decision here" + fast_txt, "the answer key on the Mini-Fab"],
            ["Enumeration over sampled futures", f"the current state and the failure odds ({K} sampled futures)",
             f"{e['dec_s']:.1f} s a decision here", "the profit bar for gate G1"],
            ["Rolling CP-SAT", "the current state at each event", f"up to {cp_min:.0f} min per re-solve, charged",
             "the optimisation baseline"],
            ["The agent", "the current state and the demand signal", "one network evaluation (target under 50 ms)",
             "the method"],
            ["Hindsight switching", "the realised future, after the fact", "offline",
             "yardstick; attainable only on known demand"],
            ["LP bound", "the whole future, relaxed", "offline", "the ceiling"]])
    settings = html_table(["Setting", "Value"], [
        ["Fab", "Mini-Fab Tier 1: diffusion furnaces A and B (batching), implant C and D, litho E with "
                f"{d['setup_min']}-minute step set-ups; six-step re-entrant route; 5-minute ticks; four weeks = "
                f"{d['n_shifts']} shifts of {d['shift_h']:.0f} hours"],
        ["Demand", "load × shape months: 30–120% of capacity, 10 shape families at three strengths, the single "
                   "spike held out of training; the 11 named patterns are never trained on (below)"],
        ["Disruptions", "implant breakdowns (Kempf: failure after 24–76 h of running, repair 6–8 h); litho outages "
                        "(about one a week, 4–12 h); an order quantity change; orders pulled in. One at a time, then "
                        "combined. Test seeds never used in training"],
        ["When decisions happen", "at every shift start and at once after every event (a failure, a repair, a demand "
                                  "change)"],
        ["Thinking time", "charged as fab time: the old decision runs until the new one is ready; the break-even "
                          "latency of each method is reported too"],
        ["Agent", "input: lots per step, machine status and running clocks, litho set-up, orders left per week, time "
                  "of month; output: one choice from the dial's set; reward: exact profit; warm start by imitating "
                  "enumeration where it is cheap, then PPO"],
        ["Metrics", "profit as a share of the LP bound; gain over the fixed rule; regret per decision against "
                    "enumeration's best choice; decision time; profit lost while computing; training cost, once"],
        ["Seeds", "at least 3 training seeds at G1, 5 for the final tables, 2 disruption seeds per test scenario"]])
    dial_a = html_table(["Level", "What can differ", "Choices per decision"], [
        ["A0", f"one rule: priority × diffusion minimum batch × litho campaign × release gate", f"{dl['A0']:,}"],
        ["A1", "priority per tool group; A2's release point", f"{dl['A1']:,}"],
        ["A2", "priority per machine, minimum batch per furnace, litho campaign length; look-ahead 4 and 10 shifts "
               "added, and a release quantity per shift", f"{dl['A2']:,}"]],
        num_cols=(2,))
    dial_b = html_table(["Level", "Diffusion / implant / litho tools", "Demand"], [
        ["B1", "2 / 2 / 1 (the Mini-Fab)", "as now"], ["B2", "4 / 4 / 2", "×2"], ["B4", "8 / 8 / 4", "×4"],
        ["B8 (stretch)", "16 / 16 / 8", "×8"]])
    gates = html_table(["Gate", "When", "Passes if", "If it fails"], [
        ["G1, proof of concept", "failed, 2026-12-31", "on held-out patterns with fresh disruptions the agent beats the fixed "
         "rule; reaches at least 80% of the sampled-future gain under machine failures; its regret per decision is below "
         "that of keeping the rule in force; decides in under 50 ms; every one of 3 training seeds passes (bars set "
         "2026-12-21, before training)",
         "a measurement paper without the agent (the ladder of methods and the release-plan result)"],
        ["G2, dial A", "in question (2026-12-27)", "at A2 the agent keeps a set share of enumeration's gain while enumeration's "
         f"reaction time passes CP-SAT's {cp_min:.0f} minutes", "with the faster simulator there is no such crossover on this "
         "fab, so this gate cannot be met as written"],
        ["G3, dial B build", "not started; to be re-dated", "the 2× fab is exact against the reference simulator and the generalised "
         "CP-SAT model passes its checks", "the paper is parts 1 and 2; dial B is future work"]])
    them = html_table(["", "Jang et al. 2024", "This study"], [
        ["Factory", "Intel packaging and test, 115–159 machines, confidential data",
         "Intel's Mini-Fab, a public wafer-fab benchmark, then coupled copies of it"],
        ["Decides", "set-up switches on each machine, one agent per operation plus a leader",
         "the rule (and, along dial A, its settings per tool group or machine), one agent"],
        ["Objective", "number of late lots", "profit: revenue less production, waiting, stock and backorder costs"],
        ["Optimality", "no bound, no optimisation baseline; results only as relative %",
         "LP bound, CP-SAT, enumeration and hindsight yardsticks, in dollars"],
        ["Baselines", "two RL methods choosing among 3 rules", f"enumeration of all {n_rules} rules every shift, with "
         "and without sampled futures"],
        ["Re-optimisation", "not compared", "rolling CP-SAT and enumeration, thinking time charged as fab time"],
        ["Scale", "one factory size", "two dials: more choices, then a bigger fab"],
        ["Safety layer", "a hand-written override rule, which did most of the work", "every action runs through a rule; "
         "rule-only runs are baselines"]])
    return f"""
<section id="agent"><h2><span class="num">9</span>The reactive agent: plan for the journal paper</h2>
<p class="eyebrow">Direction set 2026-11-30 · framing set 2026-12-06 · environment built 2026-12-09 · demand per fab,
training and test months and the GPU machine 2026-12-19 · baselines, teacher scores and a CP-SAT sample measured
2026-12-19 to 21 · planner and imitation 2026-12-21 · a faster simulator 2026-12-26 · agent trained 2026-12-27, failed its gate 2026-12-31</p>
<p>The claim as planned on 2026-12-06: <strong>an agent trained offline in the exact tensorised fab reacts to every change in the factory at
once</strong>, because the work of weighing the options was done in training. Enumeration (scoring every rule in the
simulator) and CP-SAT have to recompute after every change. On the Mini-Fab, where both can be run, they are the
answer key that confirms the agent decides well. As the choices and the fab grow, they can no longer react in time,
and the agent still can. Training is paid once, offline.</p>
{correction_html()}
{progress_html()}
{measured}
<h3>The paper in three parts</h3>
{diagram_parts(d)}
{fig_dial_time(d) if a else ""}
<h3>The architecture</h3>
{diagram_agent(d)}
{env_section(d)}
{months_html(d)}
{baselines_html(d)}
{stage34_html(d)}
{training_html(d)}
{speed_html(d)}
<h3>What the tensorised simulator makes possible</h3>
<div class="card-row">{card_html}</div>
<h3>The experiment: disruption and response</h3>
{diagram_response(d)}
<div class="scroll">{comp}</div>
<h3>Settings</h3>
<div class="scroll">{settings}</div>
<div class="card-row">
 <div class="card"><span class="tag">Dial A · in question</span><h3>More choices, same fab</h3><div class="scroll">{dial_a}</div>
 <p>Enumeration's time grows with the number of choices; CP-SAT's does not change, since it does not pick rules. In question
 since 2026-12-27: with the faster simulator even A2's choices are scored in under a second.</p></div>
 <div class="card"><span class="tag">Dial B · not started</span><h3>A bigger fab</h3><div class="scroll">{dial_b}</div>
 <p>The copies share tool groups and one stream of orders. Separate copies would let every method solve each copy
 alone, and nothing would get harder.</p></div>
</div>
<h3>Timeline</h3>
{fig_gantt(d)}
<div class="scroll">{gates}</div>
<h3>Closest published work</h3>
<p>Jang, Klabjan and colleagues at Northwestern and Intel (2024) schedule Intel packaging-and-test factories with
multi-agent reinforcement learning: one agent per operation decides set-up switches, a leader agent coordinates them
once per shift, and a hand-written rule overrides risky switches. It beats two RL rule-selection methods on 10 of 12
measures, and its own ablation shows the override rule does most of the work. It is the nearest thing to this plan:</p>
<div class="scroll">{them}</div>
<p class="callout">The agent missed gate G1. The fallback set in the plan for this case is a measurement paper without it: the ladder of
methods above (fixed rule, enumeration, sampled futures, hindsight, LP bound) and the release-plan result of section 7. What the paper leads
with is still to be decided.</p>
</section>"""


# --------------------------------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------
# the line itself: machine view, process view, a lot's journey, capacity, the tick, decisions, economics
# (all values from the config; layouts follow the earlier "Tensorising the Mini-Fab" page)
# --------------------------------------------------------------------------------------------------
TICK_MIN = 5
GROUP_OF_STEP = {1: "diff", 2: "imp", 3: "litho", 4: "imp", 5: "diff", 6: "litho"}
GROUP_NAME = {"diff": "A & B", "imp": "C & D", "litho": "E"}
GROUP_KIND = {"diff": "diffusion", "imp": "implant", "litho": "lithography"}


def ARROW(mid: str) -> str:
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ink"/></marker></defs>')


def fig_machine_view(cfg, sp) -> str:
    """Three stations, each fed by two buffers (one per step), with the return trips of the re-entrant route."""
    batch = int(sp.max_batch[0])
    su = cfg["setup_times"]["E"][3][6] * TICK_MIN
    s = [svg_open(840, 340, "Machine view: three stations, each fed by two buffers; lots return to earlier stations"), ARROW("mv")]
    buf = lambda x, y, lab: (f'<rect x="{x}" y="{y}" width="34" height="20" rx="2" class="buf"/>'
                             f'<text x="{x + 17}" y="{y + 14}" class="t-xs t-c t-mono">{lab}</text>')
    st = lambda x, g, l1, l2, l3: (f'<g{tip(f"{GROUP_NAME[g]}: {GROUP_KIND[g]}")}><rect x="{x}" y="160" width="120" height="80" rx="6" class="box-{g} stroke-{g}"/>'
                                   f'<text x="{x + 60}" y="190" class="t-b t-c">{l1}</text>'
                                   f'<text x="{x + 60}" y="207" class="t-xs t-c t-mut">{l2}</text>'
                                   f'<text x="{x + 60}" y="222" class="t-xs t-c t-mut">{l3}</text></g>')
    s.append('<text x="18" y="204" class="t-s">starts</text>'
             '<line x1="62" y1="200" x2="120" y2="200" class="ln" marker-end="url(#mv)"/>')
    s.append(buf(122, 190, "b1") + '<line x1="156" y1="200" x2="168" y2="200" class="ln" marker-end="url(#mv)"/>')
    s.append(buf(352, 190, "b2") + '<line x1="386" y1="200" x2="398" y2="200" class="ln" marker-end="url(#mv)"/>')
    s.append(buf(582, 190, "b3") + '<line x1="616" y1="200" x2="628" y2="200" class="ln" marker-end="url(#mv)"/>')
    s.append(st(170, "diff", "A &amp; B", "diffusion", f"batch ≤ {batch} lots"))
    s.append(st(400, "imp", "C &amp; D", "implant", "1 lot at a time"))
    s.append(st(630, "litho", "E", "lithography", "setups · bottleneck"))
    s.append('<line x1="290" y1="200" x2="350" y2="200" class="ln" marker-end="url(#mv)"/>'
             '<text x="321" y="192" class="t-xs t-c t-mut">after S1</text>'
             '<line x1="520" y1="200" x2="580" y2="200" class="ln" marker-end="url(#mv)"/>'
             '<text x="551" y="192" class="t-xs t-c t-mut">after S2</text>'
             '<line x1="750" y1="200" x2="800" y2="200" class="ln" marker-end="url(#mv)"/>'
             '<text x="775" y="192" class="t-xs t-c t-mut">after S6</text><text x="804" y="204" class="t-s">outs</text>')
    s.append(buf(443, 112, "b4") + '<line x1="460" y1="132" x2="460" y2="158" class="ln" marker-end="url(#mv)"/>')
    s.append(buf(703, 112, "b6") + '<line x1="720" y1="132" x2="720" y2="158" class="ln" marker-end="url(#mv)"/>')
    s.append(buf(213, 268, "b5") + '<line x1="230" y1="268" x2="230" y2="242" class="ln" marker-end="url(#mv)"/>')
    s.append('<path d="M655 160 V92 H460 V110" class="ln" marker-end="url(#mv)"/>'
             '<text x="558" y="85" class="t-xs t-c">after S3: back to C &amp; D</text>'
             '<path d="M230 160 V60 H720 V110" class="ln" marker-end="url(#mv)"/>'
             '<text x="475" y="53" class="t-xs t-c">after S5: forward to E</text>'
             '<path d="M460 240 V312 H230 V290" class="ln" marker-end="url(#mv)"/>'
             '<text x="345" y="328" class="t-xs t-c">after S4: back to A &amp; B</text></svg>')
    return figure("".join(s), "<strong>Machine view.</strong> The physical layout: three stations, each fed by two "
                  "buffers, one per step it serves. A lot leaves litho (E) after step 3 and goes <em>back</em> to "
                  "implant, then back to diffusion, then forward to litho again, so every station must keep choosing "
                  "which of its two buffers to serve.", wide=True)


def fig_process_view(cfg) -> str:
    """Six steps in a line, one buffer each; lines show which station performs each step. Process minutes inside."""
    s = [svg_open(840, 280, "Process view: six steps in a line, each with its own buffer, served by three stations"), ARROW("pv")]
    s.append('<text x="14" y="154" class="t-s">starts</text><line x1="54" y1="150" x2="73" y2="150" class="ln" marker-end="url(#pv)"/>')
    xs = {k: 150 + (k - 1) * 120 for k in range(1, 7)}
    for k in range(1, 7):
        bx = xs[k] - 75
        s.append(f'<rect x="{bx}" y="141" width="30" height="18" rx="2" class="buf"/>'
                 f'<text x="{bx + 15}" y="154" class="t-xs t-c t-mono">b{k}</text>'
                 f'<line x1="{bx + 30}" y1="150" x2="{xs[k] - 29}" y2="150" class="ln" marker-end="url(#pv)"/>')
        if k < 6:
            s.append(f'<line x1="{xs[k] + 26}" y1="150" x2="{xs[k + 1] - 77}" y2="150" class="ln" marker-end="url(#pv)"/>')
        g = GROUP_OF_STEP[k]
        p = cfg["steps"][k]["process"] * TICK_MIN
        s.append(f'<g{tip(f"Step {k} on {GROUP_NAME[g]}: {p} min processing, {cfg["steps"][k]["occupancy"] * TICK_MIN} min machine busy")}>'
                 f'<circle cx="{xs[k]}" cy="150" r="26" class="box-{g} stroke-{g}"/>'
                 f'<text x="{xs[k]}" y="148" class="t-b t-c">S{k}</text>'
                 f'<text x="{xs[k]}" y="163" class="t-xs t-c t-mono">{p}</text></g>')
    s.append(f'<line x1="{xs[6] + 26}" y1="150" x2="800" y2="150" class="ln" marker-end="url(#pv)"/><text x="804" y="154" class="t-s">outs</text>')
    s.append(f'<rect x="330" y="24" width="120" height="30" rx="4" class="box-diff stroke-diff"/>'
             f'<text x="390" y="44" class="t-s t-c t-b">A &amp; B</text>'
             f'<path d="M330 39 H{xs[1]} V122" class="ln-diff" marker-end="url(#pv)"/>'
             f'<path d="M450 39 H{xs[5]} V122" class="ln-diff" marker-end="url(#pv)"/>'
             f'<rect x="330" y="70" width="120" height="30" rx="4" class="box-imp stroke-imp"/>'
             f'<text x="390" y="90" class="t-s t-c t-b">C &amp; D</text>'
             f'<path d="M330 85 H{xs[2]} V122" class="ln-imp" marker-end="url(#pv)"/>'
             f'<path d="M450 85 H{xs[4]} V122" class="ln-imp" marker-end="url(#pv)"/>'
             f'<rect x="520" y="226" width="120" height="30" rx="4" class="box-litho stroke-litho"/>'
             f'<text x="580" y="246" class="t-s t-c t-b">E</text>'
             f'<path d="M520 241 H{xs[3]} V178" class="ln-litho" marker-end="url(#pv)"/>'
             f'<path d="M640 241 H{xs[6]} V178" class="ln-litho" marker-end="url(#pv)"/></svg>')
    return figure("".join(s), "<strong>Process view.</strong> What one lot experiences: six steps in a straight line, "
                  "each with its own buffer (b1–b6). The coloured lines show which station performs each step. Numbers "
                  "in the circles are processing minutes, before loading and unloading.", wide=True)


def step_table(cfg) -> str:
    rows = []
    for k in range(1, 7):
        st = cfg["steps"][k]
        g = GROUP_OF_STEP[k]
        rows.append([f"S{k}", f'<span class="pill p-{g}">{GROUP_NAME[g]}</span>', st["load"] * TICK_MIN,
                     st["process"] * TICK_MIN, st["unload"] * TICK_MIN, st["occupancy"] * TICK_MIN,
                     f"{st['load']} + {st['process']} + {st['unload']} = {st['occupancy']}"])
    return html_table(["Step", "Station", "Load (min)", "Process (min)", "Unload (min)", "Machine busy (min)",
                       "In 5-min ticks"], rows, num_cols=(2, 3, 4, 5, 6))


def fig_journey(cfg) -> str:
    """One lot through an empty fab: each step's load / process / unload, end to end."""
    segs, t = [], 0
    for k in range(1, 7):
        st = cfg["steps"][k]
        for part in ("load", "process", "unload"):
            d = st[part] * TICK_MIN
            segs.append((k, part, t, d))
            t += d
    total = t
    W, left, right = 900, 20, 880
    sx = lambda m: left + m / total * (right - left)
    s = [svg_open(W, 150, f"One lot through an empty fab takes {total} minutes")]
    for k, part, a, d in segs:
        g = GROUP_OF_STEP[k]
        cls = f"box-{g} stroke-{g}" if part == "process" else "box-n"
        s.append(f'<rect x="{sx(a):.1f}" y="40" width="{max(sx(a + d) - sx(a) - 1, 1):.1f}" height="34" class="{cls}"'
                 f'{tip(f"Step {k} {part}: {d} min (minute {a} to {a + d})")}/>')
    for k in range(1, 7):
        a = sum(d for kk, _, _, d in segs if kk < k)
        b = a + cfg["steps"][k]["occupancy"] * TICK_MIN
        s.append(f'<text x="{(sx(a) + sx(b)) / 2:.1f}" y="62" class="t-xs t-c t-b">S{k}</text>')
    for m in range(0, total + 1, 100):
        s.append(f'<line x1="{sx(m):.1f}" y1="78" x2="{sx(m):.1f}" y2="84" class="axis"/>'
                 f'<text x="{sx(m):.1f}" y="97" class="t-xs t-c t-mut">{m}</text>')
    s.append(f'<text x="{left}" y="26" class="t-s">minutes from release →</text>'
             f'<text x="{right}" y="26" class="t-s t-r t-b">{total} min = {total / 60:.1f} h</text>'
             f'<rect x="{left}" y="116" width="14" height="12" class="box-n"/><text x="{left + 20}" y="126" class="t-xs">'
             f'load / unload</text><rect x="{left + 120}" y="116" width="14" height="12" class="box-diff stroke-diff"/>'
             f'<text x="{left + 140}" y="126" class="t-xs">processing (colour = station)</text></svg>')
    return figure("".join(s), f"The fastest any lot can go: through an empty fab, with no waiting, one lot takes "
                  f"{total} minutes. That is the benchmark's published anchor, and our simulators reproduce it. "
                  f"Diffusion dominates the time; litho dominates the <em>capacity</em> (next figure).", wide=True)


def fig_capacity(cfg, sp, r14) -> str:
    """What each station can process per week (PM off), against the demand."""
    from minifab.config import SHIFTS_PER_WEEK, SHIFT_MINUTES
    wk = SHIFTS_PER_WEEK * SHIFT_MINUTES
    occ = {k: cfg["steps"][k]["occupancy"] * TICK_MIN for k in range(1, 7)}
    ab = occ[1] + occ[5]
    items = [(f"A & B, full batches of 3", 2 * wk * 3 / ab, "diff"),
             (f"A & B, batches of 2", 2 * wk * 2 / ab, "diff"),
             (f"A & B, single lots", 2 * wk / ab, "diff"),
             ("C & D", 2 * wk / (occ[2] + occ[4]), "imp"),
             ("E, no setups", wk / (occ[3] + occ[6]), "litho"),
             ("E, ~2 setups a shift", C.CAP_WEEK, "litho")]
    mean_d = float(np.mean([sum(r["weekly"]) / 4 for r in r14]))
    peak_d = max(max(r["weekly"]) for r in r14)
    xmax = np.ceil(max(max(v for _, v, _ in items), peak_d) / 25) * 25
    W, left, right, rowh, top = 900, 200, 860, 30, 30
    H = top + rowh * len(items) + 50
    sx = lambda v: left + v / xmax * (right - left)
    s = [svg_open(W, H, "Lots per week each station can process, against average and peak demand")]
    for t in np.arange(0, xmax + 1, 25):
        s.append(f'<line x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{top + rowh * len(items)}" class="grid"/>'
                 f'<text x="{sx(t):.1f}" y="{top + rowh * len(items) + 16}" class="t-c t-xs t-mut">{t:.0f}</text>')
    for i, (lab, v, g) in enumerate(items):
        y = top + i * rowh
        s.append(f'<text x="{left - 10}" y="{y + 19}" class="t-r t-s">{E(lab)}</text>'
                 f'<rect x="{left}" y="{y + 6}" width="{sx(v) - left:.1f}" height="18" rx="3" class="box-{g} stroke-{g}"'
                 f'{tip(f"{lab}: {v:.1f} lots a week")}/>'
                 f'<text x="{sx(v) + 6:.1f}" y="{y + 19}" class="t-s t-num">{v:.1f}</text>')
    for v, lab in ((mean_d, "average demand"), (peak_d, "peak week")):
        s.append(f'<line x1="{sx(v):.1f}" y1="{top - 10}" x2="{sx(v):.1f}" y2="{top + rowh * len(items)}" class="cap"/>'
                 f'<text x="{sx(v) + 4:.1f}" y="{top - 12}" class="t-xs t-cap">{lab} {v:.0f}</text>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">lots per week (two machines where a '
             f'station has two; preventive maintenance off)</text></svg>')
    return figure("".join(s), "Litho (E) caps the line at about its weekly capacity, because every lot needs it twice. "
                  "Diffusion only keeps up if it runs full batches: with batches of 2 it drops below litho and becomes "
                  "the bottleneck. Weeks that order more than litho can make must be built in earlier weeks. Derived "
                  "from the step times above.", wide=True)


def fig_compare_line() -> str:
    """Our earlier 4-machine line (every step on its own machine) against the Mini-Fab (shared stations)."""
    s = [svg_open(840, 340, "Our earlier line gives every step its own machine; the Mini-Fab shares three stations across six steps"), ARROW("cl")]
    s.append('<text x="16" y="30" class="t-b">SimpleFab, our earlier line · 4 steps, 4 dedicated machines</text>'
             '<text x="16" y="84" class="t-xs">raw</text><line x1="40" y1="80" x2="53" y2="80" class="ln" marker-end="url(#cl)"/>')
    for i, (lab, g, sub) in enumerate((("M0", "diff", "diffusion ×4"), ("M1", "litho", "litho"), ("M2", "diff", "diffusion ×4"),
                                       ("M3", "litho", "litho"))):
        qx, mx = 55 + i * 180, 110 + i * 180
        s.append(f'<rect x="{qx}" y="71" width="30" height="18" rx="2" class="buf"/><text x="{qx + 15}" y="84" '
                 f'class="t-xs t-c t-mono">q{i}</text><line x1="{qx + 30}" y1="80" x2="{mx - 2}" y2="80" class="ln" '
                 f'marker-end="url(#cl)"/><rect x="{mx}" y="56" width="96" height="48" rx="4" class="box-{g} stroke-{g}"/>'
                 f'<text x="{mx + 48}" y="77" class="t-s t-c t-b">{lab}</text><text x="{mx + 48}" y="94" '
                 f'class="t-xs t-c t-mut">{sub}</text>'
                 f'<line x1="{mx + 96}" y1="80" x2="{mx + 96 + (27 if i < 3 else 32)}" y2="80" class="ln" marker-end="url(#cl)"/>')
    s.append('<text x="784" y="84" class="t-xs">shipped</text>'
             '<text x="16" y="150" class="t-b">Mini-Fab · 6 steps, 3 shared stations</text>'
             '<text x="16" y="234" class="t-xs">starts</text><line x1="52" y1="230" x2="86" y2="230" class="ln" marker-end="url(#cl)"/>')
    for k in range(1, 7):
        x = 110 + (k - 1) * 120
        g = GROUP_OF_STEP[k]
        s.append(f'<circle cx="{x}" cy="230" r="22" class="box-{g} stroke-{g}"/><text x="{x}" y="234" class="t-s t-c t-b">S{k}</text>')
        if k < 6:
            s.append(f'<line x1="{x + 22}" y1="230" x2="{x + 96}" y2="230" class="ln" marker-end="url(#cl)"/>')
    s.append('<line x1="732" y1="230" x2="778" y2="230" class="ln" marker-end="url(#cl)"/><text x="784" y="234" class="t-xs">outs</text>'
             '<path d="M350 208 V182 H710 V208" class="ln-litho"/><text x="530" y="176" class="t-xs t-c t-b">same machine E</text>'
             '<path d="M230 252 V272 H470 V252" class="ln-imp"/><text x="350" y="289" class="t-xs t-c t-b">same machines C &amp; D</text>'
             '<path d="M110 252 V304 H590 V252" class="ln-diff"/><text x="350" y="321" class="t-xs t-c t-b">same machines A &amp; B</text></svg>')
    return figure("".join(s), "<strong>Why Mini-Fab is harder than our first line.</strong> Our first line gave each "
                  "step its own machine, so nothing competed for a machine. In the Mini-Fab each station serves two "
                  "steps, so it must choose between two queues, and every choice delays the other.", wide=True)


def fig_tick() -> str:
    steps = [("1", "Release", "raw material enters b1"), ("2", "Completions", "finished jobs move their lots on"),
             ("3", "Decide", "free machines choose, in order A, B, C, D, E"), ("4", "Start", "lots leave the buffer; litho adds a setup if it switches"),
             ("5", "Account", "waiting, stock and late orders cost money"), ("6", "Advance", "every job moves 5 minutes closer to done")]
    W, bw, gap = 900, 132, 15
    s = [svg_open(W, 130, "One 5-minute tick, in order"), ARROW("tk")]
    for i, (n, t, d) in enumerate(steps):
        x = 10 + i * (bw + gap)
        s.append(f'<rect x="{x}" y="20" width="{bw}" height="92" rx="8" class="box-n"/>'
                 f'<text x="{x + 12}" y="42" class="t-b">{n} · {t}</text>')
        words, line, yy = d.split(), "", 62
        for w in words:
            if len(line) + len(w) > 20:
                s.append(f'<text x="{x + 12}" y="{yy}" class="t-xs t-mut">{E(line.strip())}</text>')
                line, yy = "", yy + 14
            line += w + " "
        s.append(f'<text x="{x + 12}" y="{yy}" class="t-xs t-mut">{E(line.strip())}</text>')
        if i < len(steps) - 1:
            s.append(f'<line x1="{x + bw}" y1="66" x2="{x + bw + gap - 2}" y2="66" class="ln" marker-end="url(#tk)"/>')
    s.append("</svg>")
    return figure("".join(s), "Every simulator in the study (the Python reference, the batched tensor version, the "
                  "differentiable version and the CP-SAT model) runs exactly this sequence, and the checks confirm they "
                  "agree tick for tick.", wide=True)


def fig_twins(sp) -> str:
    batch = int(sp.max_batch[0])
    s = [svg_open(640, 220, "Twin machines share a buffer and decide in a fixed order"), ARROW("tw")]
    s.append('<text x="16" y="22" class="t-b">One tick at station A &amp; B</text>'
             '<text x="96" y="52" class="t-xs t-c">b1 before: 4 lots</text><rect x="36" y="60" width="120" height="34" rx="3" class="buf"/>')
    for i in range(4):
        s.append(f'<rect x="{44 + 26 * i}" y="67" width="20" height="20" rx="2" class="lot"/>')
    s.append(f'<rect x="250" y="56" width="170" height="42" rx="4" class="box-diff stroke-diff"/>'
             f'<text x="335" y="74" class="t-s t-c t-b">1 · A decides first</text>'
             f'<text x="335" y="90" class="t-xs t-c">starts a batch of {batch}</text>'
             f'<line x1="156" y1="77" x2="248" y2="77" class="ln" marker-end="url(#tw)"/>'
             f'<text x="202" y="70" class="t-xs t-c">takes {batch}</text>'
             f'<text x="96" y="146" class="t-xs t-c">b1 after A: {4 - batch} lot</text><rect x="36" y="154" width="120" height="34" rx="3" class="buf"/>'
             f'<rect x="44" y="161" width="20" height="20" rx="2" class="lot"/>'
             f'<rect x="250" y="150" width="170" height="42" rx="4" class="box-diff stroke-diff"/>'
             f'<text x="335" y="168" class="t-s t-c t-b">2 · B decides next</text>'
             f'<text x="335" y="184" class="t-xs t-c">sees {4 - batch} lot, not 4</text>'
             f'<line x1="156" y1="171" x2="248" y2="171" class="ln" marker-end="url(#tw)"/>'
             f'<line x1="96" y1="96" x2="96" y2="130" class="ln" marker-end="url(#tw)"/>'
             f'<text x="440" y="164" class="t-xs">run a 1-lot batch now,</text><text x="440" y="180" class="t-xs">or wait for more?</text></svg>')
    return figure("".join(s), "<strong>Twins share buffers.</strong> A and B both draw from b1 and b5; C and D from b2 "
                  "and b4. Within a tick they decide in a fixed order, each seeing what the previous one left.")


def fig_options(sp) -> str:
    """Each machine's choices in a tick (from the spec's option table)."""
    rows = []
    for m in range(sp.M):
        opts = []
        for o in range(int(sp.n_valid_opts[m])):
            k = int(sp.opt_slot[m, o])
            opts.append("idle" if k < 0 else f"S{int(sp.step_of[m, k]) + 1}" + (f" × {int(sp.opt_lots[m, o])}" if sp.max_batch[m] > 1 else ""))
        rows.append((sp.machines[m], opts))
    g = {"A": "diff", "B": "diff", "C": "imp", "D": "imp", "E": "litho"}
    W, rowh = 900, 34
    s = [svg_open(W, 20 + rowh * len(rows), "The options each machine chooses between every tick")]
    for i, (m, opts) in enumerate(rows):
        y = 10 + i * rowh
        s.append(f'<text x="30" y="{y + 20}" class="t-b t-c">{m}</text>')
        for j, o in enumerate(opts):
            x = 60 + j * 118
            cls = "box-n" if o == "idle" else f"box-{g[m]} stroke-{g[m]}"
            s.append(f'<rect x="{x}" y="{y + 2}" width="110" height="26" rx="13" class="{cls}"/>'
                     f'<text x="{x + 55}" y="{y + 19}" class="t-xs t-c">{E(o)}</text>')
    s.append("</svg>")
    n = sum(len(o) for _, o in rows)
    return figure("".join(s), f"Every 5 minutes each free machine picks one option: idle, or a step and (on diffusion) "
                  f"how many lots. {n} options across the five machines; over four weeks that is the space every "
                  f"method searches.")


def fig_economics(cfg) -> str:
    """What one lot is worth, and what a week of delay costs, by where the lot waits."""
    econ = cfg["econ"]
    wk = int(cfg["demand"]["week_ticks"])
    prod = econ["production_cost_per_step"]
    wipc = econ["wip_cost_per_step"]
    margin = econ["revenue_per_lot"] - sum(prod.values())
    fg_wk, bo_wk = econ["fg_holding_per_lot_tick"] * wk, econ["backorder_per_lot_tick"] * wk
    items = [(f"waiting before step {k}", wipc[k] * wk, "s1") for k in sorted(wipc)] + \
            [("finished, waiting for its order", econ["fg_holding_per_lot_tick"] * wk, "s2"),
             ("order late (backorder)", econ["backorder_per_lot_tick"] * wk, "warnf")]
    xmax = np.ceil(max(v for _, v, _ in items) / 20) * 20
    W, left, right, rowh, top = 900, 250, 860, 26, 26
    H = top + rowh * len(items) + 40
    sx = lambda v: left + v / xmax * (right - left)
    s = [svg_open(W, H, "Cost of one lot for one week, by where it is")]
    for t in np.arange(0, xmax + 1, 20):
        s.append(f'<line x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{top + rowh * len(items)}" class="grid"/>'
                 f'<text x="{sx(t):.1f}" y="{top + rowh * len(items) + 16}" class="t-c t-xs t-mut">${t:.0f}</text>')
    for i, (lab, v, cls) in enumerate(items):
        y = top + i * rowh
        s.append(f'<text x="{left - 10}" y="{y + 17}" class="t-r t-s">{E(lab)}</text>'
                 f'<rect x="{left}" y="{y + 5}" width="{max(sx(v) - left, 1):.1f}" height="16" rx="3" class="bar {cls}"'
                 f'{tip(f"{lab}: {money(v, 2)} per lot per week")}/>'
                 f'<text x="{sx(v) + 6:.1f}" y="{y + 17}" class="t-s t-num">{money(v, 2)}</text>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">dollars per lot per week</text></svg>')
    return figure("".join(s), f"Each lot earns {money(econ['revenue_per_lot'])} when shipped and costs "
                  f"{money(sum(prod.values()))} to make, a margin of {money(margin)}. Waiting in the line is cheap; "
                  f"finished stock costs {fg_wk / margin:.0%} of that margin per week, and a late order "
                  f"{money(bo_wk, 2)} a week, more than the whole margin. So the schedule should finish lots just in "
                  f"time.", wide=True)


def fig_decision_space(d) -> str:
    items = [("Dispatching rule: settings", 4, "s1"), ("Release plan: lots per shift", d["n_shifts"], "s4"),
             ("Original gradient: scores", d["n_scores"], "s2")]
    W, left, right, rowh, top = 900, 260, 860, 32, 20
    H = top + rowh * len(items) + 40
    lx = lambda v: left + np.log10(v) / 6 * (right - left)
    s = [svg_open(W, H, "How many numbers each method decides, log scale")]
    for t in (1, 10, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6):
        s.append(f'<line x1="{lx(t):.1f}" y1="{top - 6}" x2="{lx(t):.1f}" y2="{top + rowh * len(items)}" class="grid"/>'
                 f'<text x="{lx(t):.1f}" y="{top + rowh * len(items) + 16}" class="t-c t-xs t-mut">{t:,}</text>')
    for i, (lab, v, cls) in enumerate(items):
        y = top + i * rowh
        s.append(f'<text x="{left - 10}" y="{y + 20}" class="t-r t-s">{E(lab)}</text>'
                 f'<rect x="{left}" y="{y + 7}" width="{max(lx(v) - left, 3):.1f}" height="18" rx="3" class="bar {cls}"/>'
                 f'<text x="{max(lx(v), left + 3) + 6:.1f}" y="{y + 20}" class="t-s t-num">{v:,}</text>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">numbers chosen by the method (log '
             f'scale)</text></svg>')
    return figure("".join(s), "The original gradient chose a score for every machine, option and tick; the release-plan "
                  "gradient chooses one number per shift and lets the rule do the rest.")


def fig_timeline(index) -> str:
    """Every experiment on a time line, coloured by how it came out."""
    def cat(status: str) -> str:
        s = status.lower()
        if "stopped" in s or "fail" in s:
            return "warnf"
        if "correction" in s or "superseded" in s:
            return "box-n"
        if not s.startswith(("done", "decided", "step")) and ("running" in s or "planned" in s):
            return "box-n"
        return "s5"
    same_day = {"SG": 0, "SP": 1, "RQ": 2, "RO": 3}          # 2026-11-15, in the order they ran
    order = sorted(range(len(index)), key=lambda j: (index[j][1], same_day.get(index[j][0], -1), j))
    rows = [(index[j][0], index[j][1], index[j][2], index[j][3]) for j in order]
    W, rowh, top = 900, 26, 20
    H = top + rowh * len(rows) + 10
    s = [svg_open(W, H, "Every experiment in order, coloured by outcome")]
    s.append(f'<line x1="120" y1="{top}" x2="120" y2="{top + rowh * len(rows) - 10}" class="axis"/>')
    for i, (eid, dt, q, stt) in enumerate(rows):
        y = top + i * rowh
        s.append(f'<text x="10" y="{y + 9}" class="t-xs t-mut t-mono">{E(dt)}</text>'
                 f'<circle cx="120" cy="{y + 5}" r="6" class="{cat(stt)}"{tip(f"{eid}: {stt}")}/>'
                 f'<text x="134" y="{y + 9}" class="t-xs t-b">{E(eid)}</text>'
                 f'<text x="176" y="{y + 9}" class="t-xs">{E(q[:88])}</text>'
                 f'<text x="890" y="{y + 9}" class="t-xs t-r t-mut">{E(stt[:28])}</text>')
    s.append("</svg>")
    return figure("".join(s), "Each experiment's date, question and status, oldest first. Green: done. Red: stopped by "
                  "its own pre-registered check. Grey: superseded, corrected or still running. Details in the table below.", wide=True)


def fig_ro_curves(ro, run) -> str:
    """Best-so-far gain over the rule, over the 120 s budget, per pattern: release-plan gradient vs local search."""
    pats = list(ro["patterns"])
    cols, cw, ch = 4, 220, 120
    nr = int(np.ceil(len(pats) / cols))
    W, H = cols * cw + 10, nr * (ch + 30) + 30
    budget = ro["budget"]
    s = [svg_open(W, H, "Best profit found over time: release-plan gradient versus local search, per pattern")]
    s.append(f'<path d="M14,8 l6,6 l-6,6 l-6,-6 z" class="s4"/><text x="26" y="18" class="t-xs">release-plan gradient</text>'
             f'<rect x="170" y="8" width="10" height="10" class="s5"/><text x="186" y="18" class="t-xs">local search</text>'
             f'<line x1="290" y1="13" x2="310" y2="13" class="cap"/><text x="316" y="18" class="t-xs">best rule</text>')
    for i, P in enumerate(pats):
        r = ro["patterns"][P]
        cx, cy = 10 + (i % cols) * cw, 30 + (i // cols) * (ch + 30)
        ra = ER.series(run, f"{P}_RA_hist")
        ls = ER.series(run, f"{P}_LS_hist")
        g = lambda arr: [(float(t), float(f) - r["rule_profit"]) for t, f in arr]
        A, L = g(ra), g(ls)
        L = L + [(budget, L[-1][1])]
        A = A + [(budget, A[-1][1])]
        vals = [v for _, v in A + L] + [0.0]
        lo, hi = min(vals), max(vals)
        pad = max(10.0, 0.1 * (hi - lo))
        lo, hi = lo - pad, hi + pad
        left, right, top, bot = cx + 34, cx + cw - 10, cy + 18, cy + ch
        sx = lambda t: left + t / budget * (right - left)
        sy = lambda v: bot - (v - lo) / (hi - lo) * (bot - top)
        s.append(f'<text x="{cx + 4}" y="{cy + 10}" class="t-xs t-b">{E(short(P))}</text>'
                 f'<line x1="{left}" y1="{sy(0):.1f}" x2="{right}" y2="{sy(0):.1f}" class="cap"/>'
                 f'<line x1="{left}" y1="{bot}" x2="{right}" y2="{bot}" class="axis"/>')
        for pts, cls in ((L, "line-s5"), (A, "line-s4")):
            d = ""
            for j, (t, v) in enumerate(pts):
                if j == 0:
                    d = f"M{sx(t):.1f},{sy(v):.1f}"
                else:
                    d += f" H{sx(t):.1f} V{sy(v):.1f}"
            s.append(f'<path d="{d}" class="{cls}"/>')
        ea, el = A[-1][1], L[-1][1]
        s.append(f'<path d="M{right:.1f},{sy(ea) - 5:.1f} l5,5 l-5,5 l-5,-5 z" class="s4"{tip(f"{short(P)} gradient: {signed(ea)} vs the rule")}/>'
                 f'<rect x="{right - 4:.1f}" y="{sy(el) - 4:.1f}" width="8" height="8" class="s5"{tip(f"{short(P)} local search: {signed(el)} vs the rule")}/>')
        for v in (lo + pad, hi - pad):
            s.append(f'<text x="{left - 4}" y="{sy(v) + 3:.1f}" class="t-xs t-r t-mut">{signed(v)}</text>')
        s.append(f'<text x="{left}" y="{bot + 12}" class="t-xs t-mut">0 s</text><text x="{right}" y="{bot + 12}" '
                 f'class="t-xs t-r t-mut">{budget:.0f} s</text>')
    s.append("</svg>")
    return figure("".join(s), "Best profit found so far, minus the best rule's, over each method's budget. The local "
                  "search climbs fast and then stops at a plan no single move improves; the gradient keeps finding "
                  "gains on the patterns that need stock built ahead.", wide=True)


def readiness(d) -> str:
    """Paper readiness against the plan's structure (§4.2): what we have, what is partial, what is missing."""
    ro, rt = d.get("ro"), d.get("rt")
    fg = d["full_gates"] or d["gates"]
    nck = sum(v["passed"] for v in fg["suites"].values())
    rows = [
        ("Problem class and benchmark", "have", f"Mini-Fab Tier 1 on SimpleFab's demand problem; {len(d['r14'])} demand "
                                                "patterns; machine, process and economics fully specified"),
        ("Tensor formulation and exactness", "have", f"reference, tensor, differentiable and CP-SAT implementations agree; "
                                                     f"{nck} checks pass"),
        ("Straight-through gradients and their limits", "have", "sign tests show where slopes point right (timing) and "
                                                                "where they cannot (a fixed timetable's knock-on effects)"),
        ("Deterministic results against certified bounds", "have", "every method scored against the LP bound on all "
                                                                    "patterns; CP-SAT given 30 minutes on 8 cores"),
        ("A positive method result", "partial", (f"the release-plan gradient beat the rule on {ro['verdict']['O3_count']} of "
                                                 f"{len(ro['patterns'])} and, with local search, 30-min CP-SAT on "
                                                 f"{ro['verdict']['O5_count']}; one seed and one opening state")
                                                if ro else "pending"),
        ("Statistics: seeds and confidence intervals (Phase 1)", "partial", f"the campaign has {len(C.GRAD['seeds'])} "
                                                                              "gradient seeds per case; the release-plan "
                                                                              "result has one"),
        ("Negative results and corrections", "have", "setup-aware gradient and setup price failed their gates; a "
                                                     "mis-designed test disclosed and redone; earlier depth and τ claims "
                                                     "retracted"),
        ("Robustness: other opening states, PM on", "missing", "the release-plan result is at W = 14 with PM off"),
        ("A fair exact-solver comparison on the new formulation", "missing", "CP-SAT has not been given the release-plan "
                                                                             "model or the new methods' plans as a start"),
        ("The stochastic study (Phase 3)", "partial", "breakdowns and order changes on 855 test months: fixed rule, hindsight "
                                                      "rule, teacher and sampled-futures planner measured; the trained agent "
                                                      "failed its gate (section 9)"),
    ]
    chip = {"have": "have", "partial": "partial", "missing": "missing"}
    body = "".join(f'<tr><td>{E(a)}</td><td><span class="status st-{b}">{chip[b]}</span></td><td>{E(c)}</td></tr>'
                   for a, b, c in rows)
    have = sum(b == "have" for _, b, _ in rows)
    part = sum(b == "partial" for _, b, _ in rows)
    miss = sum(b == "missing" for _, b, _ in rows)
    W, left, right = 900, 10, 890
    tot = len(rows)
    sx = lambda v: left + v / tot * (right - left)
    bar = (f'<svg viewBox="0 0 {W} 50" role="img" aria-label="{have} parts done, {part} partial, {miss} missing" class="chart">'
           f'<rect x="{sx(0)}" y="8" width="{sx(have) - sx(0):.1f}" height="22" class="s5"/>'
           f'<rect x="{sx(have):.1f}" y="8" width="{sx(have + part) - sx(have):.1f}" height="22" class="box-diff"/>'
           f'<rect x="{sx(have + part):.1f}" y="8" width="{sx(tot) - sx(have + part):.1f}" height="22" class="box-n"/>'
           f'<text x="{(sx(0) + sx(have)) / 2:.1f}" y="24" class="t-s t-c t-inv">{have} have</text>'
           f'<text x="{(sx(have) + sx(have + part)) / 2:.1f}" y="24" class="t-s t-c t-on">{part} partial</text>'
           f'<text x="{(sx(have + part) + sx(tot)) / 2:.1f}" y="24" class="t-s t-c">{miss} missing</text></svg>')
    return (f'<figure class="wide"><div class="scroll">{bar}</div><div class="scroll"><table><thead><tr><th>Paper '
            f'element</th><th>Status</th><th>Evidence</th></tr></thead><tbody>{body}</tbody></table></div>'
            f'<figcaption>The paper elements follow the plan\'s outline (§4.2), plus what a reviewer of a method paper '
            f'would ask for.</figcaption></figure>')


CSS = r"""
/* Layout: one reading column (~68ch) with wide figures; a section rail of anchors at the top; numbered parts. */
:root {
  --bg: #f7f8f9; --surface: #ffffff; --ink: #14181d; --ink-2: #4a525c; --line: #d9dee4; --grid: #e7ebef;
  --accent: #1d5fa8; --warn: #b4441f;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #6250d6; --s5: #008300;
  --g-diff: #F7EEDF; --g-imp: #DDF1ED; --g-litho: #E6EBF7; --g-n: #eef1f4;
  --c-diff: #A8650B; --c-imp: #0F7A6E; --c-litho: #2B4A9B; --warn-soft: #F8E6EA;
  --font-head: "Space Grotesk", "Helvetica Neue", Arial, sans-serif;
  --font-body: "Inter", "Helvetica Neue", Arial, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #121417; --surface: #1a1d21; --ink: #eceef1; --ink-2: #a9b1bb; --line: #2e333a; --grid: #262a30;
  --accent: #7fb0ec; --warn: #f08a62;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #9085e9; --s5: #008300;
  --g-diff: #2B2214; --g-imp: #11302C; --g-litho: #1B2439; --g-n: #24282e;
  --c-diff: #DDA24B; --c-imp: #4FC4B3; --c-litho: #86A4EA; --warn-soft: #33181F; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #121417; --surface: #1a1d21; --ink: #eceef1; --ink-2: #a9b1bb; --line: #2e333a; --grid: #262a30;
  --accent: #7fb0ec; --warn: #f08a62;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #9085e9; --s5: #008300;
  --g-diff: #2B2214; --g-imp: #11302C; --g-litho: #1B2439; --g-n: #24282e;
  --c-diff: #DDA24B; --c-imp: #4FC4B3; --c-litho: #86A4EA; --warn-soft: #33181F; color-scheme: dark }
* { box-sizing: border-box }
body { background: var(--bg); color: var(--ink); font: 16px/1.6 var(--font-body); margin: 0;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
main { max-width: 960px; margin: 0 auto; padding-block: 32px 64px; display: grid; gap: 60px }
h1, h2, h3 { font-family: var(--font-head); text-wrap: balance; line-height: 1.2; margin: 0 }
h1 { font-size: clamp(30px, 5vw, 44px); letter-spacing: -0.01em }
h2 { font-size: 27px } h3 { font-size: 18px; margin-top: 10px }
h2 .num { color: var(--accent); margin-right: 10px; font-variant-numeric: tabular-nums }
p, li { max-width: 70ch } p { margin: 0 } ul, ol { margin: 0; padding-left: 22px; display: grid; gap: 6px }
section { display: grid; gap: 16px; scroll-margin-top: 16px }
.eyebrow { font: 600 12px/1 var(--font-mono); letter-spacing: .08em; text-transform: uppercase; color: var(--accent) }
.lede { font-size: 19px; color: var(--ink-2) }
nav.rail { display: flex; flex-wrap: wrap; gap: 8px }
nav.rail a { font: 500 13px/1 var(--font-body); color: var(--ink); text-decoration: none; padding: 8px 12px;
  border: 1px solid var(--line); border-radius: 999px; background: var(--surface) }
nav.rail a:hover, nav.rail a:focus-visible { border-color: var(--accent); color: var(--accent); outline: none }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px }
.fact { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px; display: grid; gap: 6px; min-width: 0 }
.fact .n { font: 600 28px/1.1 var(--font-head); font-variant-numeric: tabular-nums }
.fact .l { color: var(--ink-2); font-size: 14px }
figure { margin: 0; display: grid; gap: 8px; background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
  padding: 16px; min-width: 0 }
figcaption { color: var(--ink-2); font-size: 14px; max-width: 80ch }
.scroll { overflow-x: auto; min-width: 0 }
svg.chart { display: block; width: 100%; min-width: 560px; height: auto; font-family: var(--font-body) }
.t-s { font-size: 13px; fill: var(--ink) } .t-xs { font-size: 11px; fill: var(--ink) } .t-b { font-size: 14px; font-weight: 600; fill: var(--ink) }
.t-mut { fill: var(--ink-2) } .t-c { text-anchor: middle } .t-r { text-anchor: end } .t-num { font-variant-numeric: tabular-nums }
.t-warn { fill: var(--warn) } .t-cap { fill: var(--ink-2) } .t-on { fill: #14181d }
.grid { stroke: var(--grid); stroke-width: 1 } .axis { stroke: var(--line); stroke-width: 1 } .zero { stroke: var(--ink-2); stroke-width: 1.5 }
.cap { stroke: var(--ink-2); stroke-width: 1.5; stroke-dasharray: 4 3 } .span { stroke: var(--line); stroke-width: 2 }
.tick { stroke: var(--ink); stroke-width: 2 } .ln { stroke: var(--ink-2); stroke-width: 1.5; fill: none } .dash { stroke-dasharray: 5 4 }
.ink { fill: var(--ink-2) } .req { stroke: var(--warn); stroke-width: 2; stroke-dasharray: 3 3 }
.dot { stroke: var(--surface); stroke-width: 2 } .s1 { fill: var(--s1) } .s2 { fill: var(--s2) } .s3 { fill: var(--s3) }
.s4 { fill: var(--s4) } .s5 { fill: var(--s5) }
.bar-d { fill: var(--s1) } .bar { stroke: none }
.box-diff { fill: var(--g-diff) } .box-imp { fill: var(--g-imp) } .box-litho { fill: var(--g-litho) } .box-n { fill: var(--g-n); stroke: var(--line) }
.stroke-diff { stroke: var(--c-diff); stroke-width: 1.6 } .stroke-imp { stroke: var(--c-imp); stroke-width: 1.6 }
.stroke-litho { stroke: var(--c-litho); stroke-width: 1.6 }
.ln-diff { stroke: var(--c-diff); stroke-width: 2; fill: none } .ln-imp { stroke: var(--c-imp); stroke-width: 2; fill: none }
.ln-litho { stroke: var(--c-litho); stroke-width: 2; fill: none }
.buf { fill: var(--surface); stroke: var(--ink-2); stroke-width: 1.2 } .lot { fill: var(--c-diff); stroke: var(--surface) }
.t-mono { font-family: var(--font-mono) } .t-inv { fill: #ffffff }
.warnf { fill: var(--warn) } .warnsoft { fill: var(--warn-soft) }
.line-s4 { stroke: var(--s4); stroke-width: 2; fill: none } .line-s5 { stroke: var(--s5); stroke-width: 2; fill: none }
.pill { font: 600 11px/1 var(--font-mono); padding: 3px 7px; border-radius: 4px; white-space: nowrap }
.p-diff { background: var(--g-diff); color: var(--c-diff) } .p-imp { background: var(--g-imp); color: var(--c-imp) }
.p-litho { background: var(--g-litho); color: var(--c-litho) }
.st-have { color: var(--s5); border-color: var(--s5) } .st-partial { color: var(--c-diff); border-color: var(--c-diff) }
.st-missing { color: var(--warn); border-color: var(--warn) }
.job3 { fill: #9ec5f4 } .job6 { fill: #f4b693 } .jobsu { fill: var(--warn) }
[data-tip] { cursor: default } [data-tip]:focus-visible { outline: 2px solid var(--accent) }
#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--ink); color: var(--bg); font-size: 13px;
  padding: 6px 9px; border-radius: 6px; max-width: 320px; line-height: 1.35 }
table { border-collapse: collapse; width: 100%; font-size: 14px }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); vertical-align: top }
th { font-weight: 600; color: var(--ink-2); font-size: 12px; letter-spacing: .03em; text-transform: uppercase }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap }
code { font: 12.5px var(--font-mono); background: var(--g-n); padding: 1px 5px; border-radius: 4px; word-break: break-all }
details.tbl summary { cursor: pointer; color: var(--accent); font-size: 14px }
.card-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px; display: grid; gap: 8px; align-content: start; min-width: 0 }
.card h3 { font-size: 16px; margin: 0 } .card p { font-size: 14px; color: var(--ink-2) }
.tag { font: 600 11px/1 var(--font-mono); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2) }
.tag.pass { color: var(--s5) } .tag.fail { color: var(--warn) }
ol.learn { display: grid; gap: 14px } ol.learn li::marker { font-weight: 600; color: var(--accent) }
.status { font: 600 11px/1 var(--font-mono); padding: 4px 7px; border-radius: 999px; border: 1px solid var(--line); white-space: nowrap }
.phase { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px }
.callout { border-left: 3px solid var(--accent); padding: 4px 0 4px 14px; color: var(--ink) }
.formula { font: 600 15px/1.5 var(--font-mono); background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 16px; overflow-x: auto }
dl.gloss { display: grid; grid-template-columns: minmax(140px, 220px) 1fr; gap: 8px 18px; margin: 0 }
dl.gloss dt { font-weight: 600 } dl.gloss dd { margin: 0; color: var(--ink-2); min-width: 0 }
@media (max-width: 560px) { dl.gloss { grid-template-columns: 1fr } dl.gloss dd { margin-bottom: 8px } }
footer { color: var(--ink-2); font-size: 13px }
@media (prefers-reduced-motion: no-preference) { nav.rail a { transition: border-color .15s, color .15s } }
"""

JS = r"""
(() => {
  const tip = document.createElement('div'); tip.id = 'tip'; tip.hidden = true; document.body.appendChild(tip);
  const show = (el, x, y) => { tip.textContent = el.getAttribute('data-tip'); tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(window.innerWidth - w - 8, Math.max(8, x + 12)) + 'px';
    tip.style.top = Math.max(8, y - h - 10) + 'px'; };
  document.addEventListener('pointerover', e => { const el = e.target.closest('[data-tip]'); if (el) show(el, e.clientX, e.clientY); });
  document.addEventListener('pointermove', e => { const el = e.target.closest('[data-tip]'); if (el) show(el, e.clientX, e.clientY); else tip.hidden = true; });
  document.addEventListener('focusin', e => { const el = e.target.closest('[data-tip]'); if (el) { const r = el.getBoundingClientRect(); show(el, r.right, r.top); } });
  document.addEventListener('focusout', () => { tip.hidden = true; });
})();
"""


def machine_table(cfg, sp) -> str:
    """Machines from the config: group, the steps each serves, batch size, minutes per run per step, setups."""
    from minifab.config import MACHINE_SPEC
    tick = 5
    rows = []
    for i, m in enumerate(sp.machines):
        kind, batch = MACHINE_SPEC[m]
        steps = [int(s) + 1 for s in sp.step_of[i]]
        times = ", ".join(f"step {s}: {cfg['steps'][s]['occupancy'] * tick} min" for s in steps)
        su = cfg["setup_times"][m]
        setup = (f"{su[steps[0]][steps[1]] * tick} min when it switches between steps {steps[0]} and {steps[1]}"
                 if su[steps[0]][steps[1]] else "none")
        rows.append([f"<strong>{m}</strong>", kind, " and ".join(str(s) for s in steps),
                     f"up to {batch} lots" if batch > 1 else "1 lot", times, setup])
    return html_table(["Machine", "Type", "Serves steps", "Batch", "Time per run", "Setup"], rows)


def gates_table(m: Dict[str, Any], what: Dict[str, str]) -> str:
    rows = [[E(k), f"{v['passed']}/{v['total']}", E(what.get(k, ""))] for k, v in m["suites"].items()]
    return html_table(["Suite", "Checks passed", "What it checks"], rows, num_cols=(1,))


def fig_ro(ro: Dict[str, Any]) -> str:
    """Phase RO: each method's gain over the best rule, per pattern (release-plan gradient, local search; CP-SAT tick)."""
    pats = ro["patterns"]
    rows = sorted(pats.items(), key=lambda kv: -max(kv[1]["RA"], kv[1]["LS"]) + kv[1]["rule_profit"])
    gains = [(r["RA"] - r["rule_profit"], r["LS"] - r["rule_profit"], r["cp"] - r["rule_profit"]) for _, r in rows]
    lo = min(0.0, min(min(g) for g in gains))
    hi = max(max(g) for g in gains)
    step = 100 if hi - lo > 400 else 50
    lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
    W, left, right, rowh, top = 900, 150, 870, 30, 48
    H = top + rowh * len(rows) + 44
    sx = lambda v: left + (v - lo) / (hi - lo) * (right - left)
    s = [svg_open(W, H, "Gain over the best rule per pattern: release-plan gradient, exact local search, CP-SAT")]
    s.append(f'<path d="M{left + 6},10 l6,6 l-6,6 l-6,-6 z" class="s4"/><text x="{left + 18}" y="20" class="t-s">'
             f'Release-plan gradient (slope A)</text>'
             f'<rect x="{left + 250}" y="10" width="11" height="11" class="s5"/><text x="{left + 268}" y="20" class="t-s">'
             f'Exact local search</text>'
             f'<line x1="{left + 420}" y1="8" x2="{left + 420}" y2="24" class="tick"/><text x="{left + 428}" y="20" '
             f'class="t-s">CP-SAT from the rule, 30 min</text>')
    for t in np.arange(lo, hi + 1e-9, step):
        s.append(f'<line x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{top + rowh * len(rows)}" '
                 f'class="{"zero" if abs(t) < 1e-9 else "grid"}"/>'
                 f'<text x="{sx(t):.1f}" y="{top + rowh * len(rows) + 16}" class="t-c t-xs t-mut">{signed(t)}</text>')
    for i, ((P, r), (ga, gl, gc)) in enumerate(zip(rows, gains)):
        y = top + i * rowh + rowh / 2
        s.append(f'<text x="{left - 10}" y="{y + 4}" class="t-r t-s">{E(short(P))}</text>'
                 f'<line x1="{sx(gc):.1f}" y1="{y - 9}" x2="{sx(gc):.1f}" y2="{y + 9}" class="tick"'
                 f'{tip(f"{short(P)} · CP-SAT from the rule: {money(r["cp"])} ({signed(gc)} vs the rule)")}/>'
                 f'<rect x="{sx(gl) - 6:.1f}" y="{y - 6}" width="12" height="12" class="s5"'
                 f'{tip(f"{short(P)} · local search: {money(r["LS"])} ({signed(gl)} vs the rule)")}/>'
                 f'<path d="M{sx(ga):.1f},{y - 8} l7,8 l-7,8 l-7,-8 z" class="s4"'
                 f'{tip(f"{short(P)} · release-plan gradient: {money(r["RA"])} ({signed(ga)} vs the rule)")}/>')
    s.append(f'<text x="{(left + right) / 2}" y="{H - 4}" class="t-c t-xs t-mut">profit gained over the best dispatching '
             f'rule, 4 weeks, same {ro["budget"]:.0f} s budget for both new methods</text></svg>')
    tbl = html_table(["Pattern", "Best rule", "Rule's plan", "Release-plan gradient", "Local search", "Old gradient g3",
                      "CP-SAT 30 min", "LP bound"],
                     [[short(P), money(r["rule_profit"]), money(r["plan_profit"]), money(r["RA"]), money(r["LS"]),
                       money(r["g3"]), money(r["cp"]), money(r["lp"])] for P, r in rows], num_cols=range(1, 8))
    return figure("".join(s), "Phase RO. Each method's profit minus the best rule's, per pattern. The tick marks CP-SAT "
                  "started from the rule (30 minutes, 8 cores); the two new methods had the budget shown each.", tbl,
                  wide=True)


def build(d: Dict[str, Any]) -> str:
    r14, rows, cfg, sp = d["r14"], d["rows"], d["cfg"], d["sp"]
    econ = cfg["econ"]
    dem = cfg["demand"]
    n = len(r14)
    g_win = [r for r in r14 if r["g3"] > r["rule"]]
    g_beats_cp = [r for r in rows if r["g3"] > r["cp_final"]]
    cp_best = [r for r in r14 if r["best"] == "cp"]
    losers = [r for r in r14 if r["g3"] <= r["rule"]]
    rule_share_l = [r["rule"] / r["lp"] for r in losers]
    rule_share_w = [r["rule"] / r["lp"] for r in g_win]
    cp_gain = [r["cp_final"] - r["rule"] for r in r14]
    sv = d["sv"]["patterns"]
    g_down = sum(v["g3_setup_dollars"] < 0 for v in sv.values())
    sg = d["sg"]["pooled"]
    tm = d["timing"]
    rule_s = rng([v["grid_cold_s"] for v in tm["cases"].values()], lambda x: f"{x:.1f}")
    seed_s = float(np.median([r["g_wall"] for r in r14]))
    fg = d["full_gates"] or d["gates"]
    fg_run = d.get("full_gates_run", d["gates_run"])
    n_checks = sum(v["passed"] for v in fg["suites"].values())
    n_total = sum(v["total"] for v in fg["suites"].values())
    wk_ticks = int(dem["week_ticks"])
    pp = lambda k: econ[k] * wk_ticks
    prod = econ["production_cost_per_step"]
    wipc = econ["wip_cost_per_step"]
    today = date.today().isoformat()
    cap = C.CAP_WEEK
    attempts = [bool(d["sg"].get("verdict", {}).get("K1"))]
    if d["sp_gate"]:
        attempts.append(bool(d["sp_gate"]["SP1"]))
    ro, roc = d.get("ro"), d.get("ro_cal")
    alt14 = next(r for r in r14 if r["P"] == "ALTERNATING_92")
    ex_terms = alt14["terms"]["rule"]

    # ---------------- at a glance
    facts = [
        (f"{len(g_win)} of {n}", f"demand patterns where the original gradient beats the best dispatching rule"),
        (f"{sum(not ok for ok in attempts)} of {len(attempts)}", "fixes for its litho over-switching that failed their "
                                                                  "pre-registered checks"),
    ]
    if ro:
        v = ro["verdict"]
        facts.append((f"{v['O3_count']} of {len(ro['patterns'])}", "patterns where the new release-plan gradient beats "
                                                                     "the best rule"))
        facts.append((f"{v['O5_count']} of {len(ro['patterns'])}",
                      f"patterns where the better of two new methods beats 30 minutes of CP-SAT, each method given "
                      f"{ro['budget']:.0f} s"))
    fact_html = "".join(f'<div class="fact"><div class="n">{E(a)}</div><div class="l">{E(b)}</div></div>' for a, b in facts)

    # ---------------- problem
    price_rows = [
        ["Revenue", f"+{money(econ['revenue_per_lot'])} per lot shipped against an order", "when a lot ships"],
        ["Production", f"{money(sum(prod.values()))} per lot: steps 1–6 cost "
                       + ", ".join(money(prod[k]) for k in sorted(prod)), "when a lot starts each step"],
        ["Waiting (WIP)", "per lot per week in front of steps 1–6: "
         + ", ".join(money(wipc[k] * wk_ticks, 2) for k in sorted(wipc)), "while a lot waits for a machine"],
        ["Finished-goods holding", f"{money(pp('fg_holding_per_lot_tick'), 2)} per lot per week",
         "while a finished lot waits for its order"],
        ["Backorder", f"{money(pp('backorder_per_lot_tick'), 2)} per late lot per week",
         "for every week an order goes unshipped past its due date"],
    ]
    price_tbl = html_table(["Term", "Price", "Charged"], price_rows)
    ex = ex_terms
    example = (f"For example, the best rule on ALTERNATING_92 earns {money(ex['revenue'])} revenue, pays "
               f"{money(ex['production'])} production, {money(ex['wip'])} waiting, {money(ex['fg'])} finished-goods "
               f"holding and {money(ex['backorder'])} backorder: profit {money(alt14['rule'])}.") if ex else ""

    # ---------------- experiments: index
    status_rows = [[f"<strong>{E(i[0])}</strong>", E(i[1]), E(i[2]), f'<span class="status">{E(i[3])}</span>',
                    md_inline(i[4])] for i in d["index"]]
    exp_tbl = html_table(["ID", "Date", "Question", "Status", "In one line"], status_rows)

    # ---------------- tests of the gradient's weakness (SG, SP, RQ, re-test)
    sp_gate = d["sp_gate"]["pooled"]["full"] if d["sp_gate"] else None
    rq, rt = d.get("rq"), d.get("rt")
    test_cards = []
    test_cards.append(("SG", "A setup-aware gradient", bool(d["sg"]["verdict"]["K1"]),
                       f"Made litho's last step differentiable, so a choice is blamed for the setups it causes later. "
                       f"On {sg['default']['E_setup']['moved']:,} single litho changes that alter setups, it called the "
                       f"direction right {pct(sg['setup_grad']['E_setup']['agree'])} of the time (old gradient "
                       f"{pct(sg['default']['E_setup']['agree'])}; always guessing {pct(sg['default']['E_setup']['bar'])})."))
    if sp_gate:
        test_cards.append(("SP", "A training-only price per setup", bool(d["sp_gate"]["SP1"]),
                           f"The gradient climbs profit minus a price per setup; scores stay true profit. Its signal "
                           f"predicted whether a change adds or removes setups {pct(sp_gate['agree'])} of the time against "
                           f"a {pct(sp_gate['bar'])} bar, so no price was tried."))
    if rq:
        er = d["rq_err"]
        test_cards.append(("RQ step 2", "Release plan, ±1 lot per shift", False,
                           f"Flawed by design (ours): each nudge changed the total released, which is already right, so "
                           f"{pct(er['lower'])} of nudges lost money and no slope could pass. Slope A "
                           f"{pct(rq['pooled']['A']['agree'])}, B {pct(rq['pooled']['B']['agree'])}, bar "
                           f"{pct(rq['pooled']['A']['bar'])}."))
    if rt:
        po = rt["pooled"]
        test_cards.append(("RQ re-test", "Release plan, moving lots between shifts", bool(rt["verdict"]["TA"]),
                           f"Slope A called the direction of a timing move right {pct(po['M2A']['agree'])} of the time "
                           f"against a {pct(po['M2A']['bar'])} bar (passes, weakly); slope B {pct(po['M2B']['agree'])} "
                           f"(fails). {rt['verdict']['R3_improving']} of {rt['verdict']['R3_moves']} single moves improve "
                           f"the rule's own plan."))
    test_html = "".join(
        f'<div class="card"><span class="tag {"pass" if ok else "fail"}">{E(ph)} · {"passed" if ok else "failed"}</span>'
        f'<h3>{E(t)}</h3><p>{body}</p></div>' for ph, t, ok, body in test_cards)

    # ---------------- phase RO
    if ro:
        v = ro["verdict"]
        R = list(ro["patterns"].values())
        best = lambda r: max(r["RA"], r["LS"])
        ra_gain = [r["RA"] - r["rule_profit"] for r in R]
        ls_gain = [r["LS"] - r["rule_profit"] for r in R]
        conv = sum(r["LS_converged"] for r in R)
        chk = list(R[0]["RA_at"].keys())
        anytime = [[c, sum(r["RA_at"][c] >= r["LS_at"][c] for r in R),
                    signed(float(np.median([r["RA_at"][c] - r["rule_profit"] for r in R]))),
                    signed(float(np.median([r["LS_at"][c] - r["rule_profit"] for r in R])))] for c in chk]
        any_tbl = html_table(["After", "Patterns where the gradient is ahead", "Gradient: median gain over the rule",
                              "Local search: median gain"], anytime, num_cols=(1, 2, 3))
        verdict_rows = [
            ["O0", "every final plan replays exactly in the reference simulator", "gate", "held" if v["O0"] else "FAILED"],
            ["O1", "local search beats the best rule on ≥ 10 of 11", "0.6", f"{'held' if v['O1'] else 'wrong'} ({v['O1_count']} of 11)"],
            ["O2", "the gradient does at least as well as local search on ≥ 6 of 11 (the main question)", "0.3",
             f"{'held' if v['O2'] else 'wrong'} ({v['O2_count']} of 11)"],
            ["O3", "the gradient beats the best rule on ≥ 9 of 11", "0.4", f"{'held' if v['O3'] else 'wrong'} ({v['O3_count']} of 11)"],
            ["O4", "the better new method beats the old gradient's best of 3 on ≥ 9 of 11", "0.75",
             f"{'held' if v['O4'] else 'wrong'} ({v['O4_count']} of 11)"],
            ["O5", "the better new method beats 30-min CP-SAT from the rule on ≥ 4 of 11", "0.25",
             f"{'held' if v['O5'] else 'wrong'} ({v['O5_count']} of 11)"],
            ["O6", "the better new method's median gain over the rule is ≤ $150", "0.7",
             f"{'held' if v['O6'] else 'wrong'} ({signed(v['O6_median_gain'])})"]]
        ro_verdicts = html_table(["ID", "Prediction, written before the run", "Probability", "Result"], verdict_rows)
        cal = (f"The gradient's step size was chosen on a different opening state (warm-up 10 shifts): "
               + ", ".join(f"{float(k):g} {'lot' if float(k) == 1 else 'lots'} → {money(t)}" for k, t in roc["totals"].items())
               + f" in total over three patterns, so {roc['chosen_lr']:g} "
                 f"{'lot' if float(roc['chosen_lr']) == 1 else 'lots'}.") if roc else ""
        ro_html = f"""
<p>Both new methods start from the rule's own release plan, keep the total number of lots fixed, keep the best plan
they have seen, and get the same {ro['budget']:.0f} seconds per pattern. The gradient (slope A) took a median of
{np.median([r['RA_steps'] for r in R]):.0f} steps in that time; the local search a median of
{np.median([r['LS_moves'] for r in R]):.0f} moves, and it stopped at a plan no single move improves on {conv} of
{len(R)} patterns. {cal}</p>
{fig_ro(ro)}
<p>Gain over the best rule: the release-plan gradient {rng(ra_gain, signed)} (median {signed(float(np.median(ra_gain)))}),
the local search {rng(ls_gain, signed)} (median {signed(float(np.median(ls_gain)))}). The gradient did at least as
well as the local search on {v['O2_count']} of {len(R)} patterns; the better of the two beat CP-SAT from the rule on
{v['O5_count']} and the old gradient's best of 3 on {v['O4_count']}.</p>
<h3>How the two compare over time</h3>
{fig_ro_curves(ro, d['ro_run'])}
<div class="scroll">{any_tbl}</div>
<h3>Predictions and results</h3>
<div class="scroll">{ro_verdicts}</div>"""
    else:
        ro_html = "<p>Running.</p>"

    # ---------------- learnings
    learn = [
        f"<strong>The simulators agree exactly.</strong> The Python reference, the batched tensor simulator, the "
        f"differentiable simulator's forward pass and the CP-SAT model give the same schedule the same profit "
        f"({n_checks} of {n_total} checks pass, run <code>{fg_run}</code>). Every result rests on that.",
        f"<strong>The original gradient's win is real but narrow.</strong> It beats the best rule on {len(g_win)} of {n} "
        f"patterns ({', '.join(short(r['P']) for r in g_win)}): those that need the most stock built ahead of a late peak, "
        f"where the rule's single release look-ahead builds too early. Its best of 3 seeds beat 30 minutes of CP-SAT from "
        f"the rule in {len(g_beats_cp)} of {len(rows)} cases, all on those two patterns.",
        f"<strong>Where it loses, there was little room.</strong> On the {len(losers)} patterns it loses, the rule already "
        f"reaches {rng(rule_share_l, lambda x: pct(x, 1))} of the LP bound; on the two it wins, "
        f"{rng(rule_share_w, lambda x: pct(x, 1))}.",
        f"<strong>The rule is the strongest cheap baseline.</strong> Searching all {tm['n_rules']} rules takes {rule_s} s; "
        f"one gradient seed {seed_s:.0f} s. CP-SAT started from the rule improves it by only {signed(min(cp_gain))} to "
        f"{signed(max(cp_gain))} in 30 minutes on 8 cores.",
        f"<strong>The original gradient over-switches litho, because it plans a fixed timetable.</strong> Its schedules "
        f"switch litho {rng([v['runs']['as is']['g3_setups'] for v in sv.values()], lambda x: f'{x:.0f}')} times in four "
        f"weeks, the rule's {rng([v['runs']['as is']['rule_setups'] for v in sv.values()], lambda x: f'{x:.0f}')}. One "
        f"changed litho decision moves the setup count by a median of {d['dsu_median']:.0f} (only "
        f"{pct(d['dsu_direct'], 0)} are the direct ±2), and making litho faster made its schedule worse on {g_down} of "
        f"{len(sv)} patterns: a timetable breaks when timing shifts.",
        f"<strong>Teaching it about setups did not help.</strong> A differentiable last step left its prediction "
        f"unchanged ({pct(sg['setup_grad']['E_setup']['agree'])} vs {pct(sg['default']['E_setup']['agree'])}); a "
        f"training-only setup price failed its gate" + (f" ({pct(sp_gate['agree'])} vs a {pct(sp_gate['bar'])} bar)" if sp_gate else "")
        + ". The starting point explains only part of the early-demand losses"
        + (f" (a load-shaped start closed a median {pct(d['ea_closed'], 0)} of the gap)." if d.get("ea_closed") is not None else "."),
    ]
    if rt:
        po = rt["pooled"]
        learn.append(f"<strong>Off the timetable, the gradient's signal is real but weak.</strong> With a rule dispatching "
                     f"and the gradient planning only releases, its slope calls the direction of a timing move right "
                     f"{pct(po['M2A']['agree'])} of the time against a {pct(po['M2A']['bar'])} bar. Our first version of "
                     f"that test was mis-designed and said nothing.")
    if ro:
        v = ro["verdict"]
        learn.append(f"<strong>Release-plan optimisation.</strong> In {ro['budget']:.0f} s per pattern the gradient beat "
                     f"the best rule on {v['O3_count']} of {len(ro['patterns'])} patterns and matched or beat an exact "
                     f"local search over the same moves on {v['O2_count']}; "
                     + ("so the gradient earns its place on this decision." if v["O2"] else
                        "so on this decision the exact local search is at least as good, and the gradient's contribution "
                        "is not established.")
                     + f" The better of the two beat CP-SAT from the rule on {v['O5_count']} patterns.")
    learn_html = "".join(f"<li>{x}</li>" for x in learn)

    from minifab.config import MIN_TPT_MINUTES
    fab_facts = "".join(f'<div class="fact"><div class="n">{E(a)}</div><div class="l">{E(b)}</div></div>' for a, b in [
        (f"{sp.M}", "machines in 3 stations"), (f"{sp.n_steps}", "process steps; every station visited twice"),
        (f"≤ {int(sp.max_batch[0])} lots", "batch size on diffusion A and B"),
        (f"{d['setup_min']} min", "litho setup when it switches step"),
        (f"≈ {cap:.0f} lots/wk", "litho's capacity: the bottleneck"),
        (f"{MIN_TPT_MINUTES} min", "fastest trip through an empty fab")])
    if ro:
        ro_cp_txt = (f"beat 30 minutes of CP-SAT on {ro['verdict']['O5_count']} of {len(ro['patterns'])} patterns in "
                     f"{ro['budget']:.0f} seconds each (one seed so far)")
    else:
        ro_cp_txt = "are being tested"
    # next steps, with compute estimated from the logged runs
    nP = len(r14)
    if ro:
        b = ro["budget"]
        ls_med = float(np.median([r["LS_wall_s"] for r in ro["patterns"].values()]))
        firm_h = nP * 3 * (5 * b + ls_med) / 3600
        combo_h = nP * 3 * 5 * ls_med / 3600
    else:
        firm_h = combo_h = float("nan")
    cp_h = nP * C.CPSAT["grad_budget"] / 3600
    nxt = [
        ["1", "Firm up the release-plan result", f"5 seeds × 3 opening states × {nP} patterns, both methods",
         f"≈ {firm_h:.1f} h", "every paper"],
        ["2", "Gradient, then local search from its plan", "the two methods are complementary; chain them",
         f"≈ {combo_h:.1f} h", "every paper"],
        ["3", "A fair exact-solver comparison", f"CP-SAT started from the best release-plan schedule, "
         f"{C.CPSAT['grad_budget'] / 60:.0f} min per pattern, run alone", f"≈ {cp_h:.1f} h", "every paper"],
        ["4", "Robustness", "preventive maintenance on; other opening states for the main campaign", "about a day",
         "journal"],
        ["5", "Write the workshop or conference paper", "claim, method, certified-bound results, failure diagnosis, "
         "corrections", "1–2 weeks", "workshop / conference; the fallback now that the agent missed gate G1"],
        ["6", "Phase 3: the reactive agent (section 9)", "measurements, environment, baselines and training are done; "
         "the agent failed gate G1 on Dec 31; the main line is chosen by about Jan 7", "to early February", "journal"]]
    next_tbl = html_table(["#", "Step", "What", "Compute or effort (estimate)", "Needed for"], nxt)

    gloss = [("Lot", "A batch of wafers that moves through the line together; the unit everything is counted in."),
             ("Tick", f"5 minutes, the simulator's time step. A shift is {sp.shift_ticks} ticks ({d['shift_h']:.0f} hours), "
                      f"a week {wk_ticks:,}."),
             ("Re-entrant route", "A lot visits the same machines more than once (here each machine group twice), so "
                                  "every machine serves both new and nearly finished lots."),
             ("Setup", f"Litho's {d['setup_min']}-minute changeover when it switches between steps 3 and 6. It costs time, "
                       "not money directly."),
             ("Build-ahead", "Lot-weeks of stock the plan must make before it is ordered, because a later week asks for "
                             "more than litho can make in that week."),
             ("Early demand (front-load)", "Lots due in week 1 beyond what the line can make by then; they ship late "
                                           "unless the opening stock covers them."),
             ("Opening state (W)", "The fab after W shifts of a fixed warm-up rule; every method starts from the same one. "
                                   "W = 14 unless stated."),
             ("Dispatching rule", "A fixed habit that decides each free machine's next job from the current state."),
             ("Gradient (original)", "A timetable of scores for every machine, option and tick, improved by the slope of "
                                     "profit through a differentiable simulator."),
             ("Straight-through", "Running the exact simulator forward but using smooth stand-ins for its yes/no gates "
                                  "when computing slopes."),
             ("Release plan", "How many lots may enter the line in each 12-hour shift; the new decision variable."),
             ("CP-SAT", "Google's exact constraint solver, run on a model of every tick, started from the rule."),
             ("LP bound", "The same model with whole-lot and setup decisions relaxed: no schedule can beat it."),
             ("Best of 3 / best of 10", "Run the gradient from 3 (or 10) random starts and keep the most profitable."),
             ("Sign test", "Change one decision, replay it exactly, and check whether a slope predicted which way profit "
                           "moved. The bar to beat is always guessing the more common direction."),
             ("Pre-registration", "Predictions, probabilities and stop rules written down before a run."),
             ("Agent", "A small neural network that, at every shift and after every disruption, maps the fab's state "
                       "and the demand signal to a decision: here, the rule to run (section 9)."),
             ("Enumeration", "Scoring every option in the simulator from the current state and taking the best; here "
                             "all 768 rules, redone every shift (also called rolling re-selection)."),
             ("Hindsight switching", "The best rule for each shift, searched after the fact with the realised future "
                                     "known. A yardstick under disruptions; an attainable plan when demand is known and "
                                     "nothing breaks."),
             ("Scalability dial", "A setting that grows the problem in one direction: dial A the choices per decision, "
                                  "dial B the fab itself (section 9; dial A is in question since 2026-12-27)."),
             ("PPO", "Proximal policy optimisation: a standard way to improve an agent by trial and error, in small, "
                     "safe steps."),
             ("Rolling re-optimisation", "Re-solving the schedule from the current state whenever something changes; "
                                         "the fab runs the old schedule until the new one is ready."),
             ("Perfect information", "A schedule computed knowing the whole future, disruptions included. Nobody can "
                                     "do this in practice; it is the yardstick.")]
    from tensorfab.minifab.env_doc import terms as env_terms
    have = {a.lower() for a, _ in gloss}
    skip = {"lot", "tick, shift, month", "step (s1–s6), buffer", "dispatching rule", "set-up", "lp bound", "cp-sat",
            "enumeration (rolling re-selection)", "dial a, dial b", "demand pattern"}
    gloss += [(a, b) for a, b in env_terms(d["env"]) if a.lower() not in have and a.lower() not in skip]
    gloss_html = "".join(f"<dt>{E(a)}</dt><dd>{E(b)}</dd>" for a, b in gloss)

    rq_repro = ""
    if rq:
        dif = [r["plan_profit"] - r["rule_profit"] for r in rq["patterns"].values()]
        rq_repro = f", and with that the rule's own plan comes within {signed(min(dif))} to {signed(max(dif))} of the rule"
    rq_gates = (", ".join(f"{k} {x['passed']}/{x['total']}" for k, x in d["rq_gates"]["suites"].items())
                if d.get("rq_gates") else "")

    head = ('<title>Mini-Fab Scheduling Study</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
            '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&'
            'family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;600&display=swap">\n'
            f"<style>{CSS}</style>\n")
    now_html = where_it_stands()
    body = f"""
<main>
<header style="display:grid;gap:14px">
  <div class="eyebrow">Research record · generated {today} from logged runs</div>
  <h1>Can a differentiable simulator schedule a wafer fab?</h1>
  <p class="lede">The whole study in one place: the Mini-Fab problem, how the line is set up, what we planned to show,
  the methods, every experiment and test, the results, what we learned, and the plan for the journal paper: a reactive
  scheduling agent, what it had to beat, how it failed its test, and what has changed since the plan was written.</p>
  <nav class="rail" aria-label="Sections">
    <a href="#glance">At a glance</a><a href="#problem">1 · The problem</a><a href="#methods">2 · Methods</a>
    <a href="#plan">3 · Plan &amp; paper</a><a href="#experiments">4 · Experiments</a><a href="#results">5 · Results</a>
    <a href="#why">6 · Why the gradient lost</a><a href="#release">7 · Release-plan gradient</a>
    <a href="#learned">8 · What we learned</a><a href="#agent">9 · The agent: plan</a><a href="#open">10 · Open decisions</a>
    <a href="#glossary">Glossary</a>
  </nav>
</header>

<section id="glance"><h2>At a glance</h2><div class="facts">{fact_html}</div>
<p class="callout">The original gradient was good at deciding <em>when to build</em> and poor at <em>moment-to-moment
sequencing</em>, because it planned a fixed timetable. The later method lets a dispatching rule do the sequencing and
gives the gradient only the release plan (section 7), and it works best exactly where the original did: patterns that
need stock built ahead.</p>
{now_html}</section>

<section id="problem"><h2><span class="num">1</span>The problem: Intel's Mini-Fab</h2>
<h3>A wafer fab in miniature</h3>
<p>A semiconductor fab moves <em>lots</em> of wafers through a long sequence of process steps on shared machines. Two
things make it hard to schedule. The route is <em>re-entrant</em>: a lot comes back to the same machines several times,
so every machine must choose between new lots and lots that are nearly done. And machines differ: some process several
lots at once, others one at a time, and some lose time switching between jobs. Intel built the Mini-Fab with Arizona
State in 1994 as the smallest factory that still has all of that. We use its single-product version (Tier 1), the one
with published results to check against.</p>
<div class="facts">{fab_facts}</div>
<h3>Two ways to draw it</h3>
<p>The benchmark's own slides draw the Mini-Fab twice. The machine view shows the physical layout; the process view
shows what one lot experiences. Both describe the same factory, with one buffer per step, b1 to b6.</p>
{fig_machine_view(cfg, sp)}
{fig_process_view(cfg)}
<h3>Step by step</h3>
<div class="scroll">{step_table(cfg)}</div>
{fig_journey(cfg)}
<h3>Where the capacity is</h3>
{fig_capacity(cfg, sp, r14)}
<h3>The machines</h3>
<div class="scroll">{machine_table(cfg, sp)}</div>
{fig_compare_line()}
<h3>How the simulator advances</h3>
<p>Time moves in 5-minute ticks. A shift is {d['shift_h']:.0f} hours ({sp.shift_ticks} ticks); a week is
{wk_ticks // sp.shift_ticks} shifts. Each tick runs the same six phases:</p>
{fig_tick()}
{fig_twins(sp)}
{fig_options(sp)}
<h3>The planning problem we give it</h3>
<p>We give the line SimpleFab's planning problem. A fixed warm-up rule (last step first, full diffusion batches) runs the
fab for W shifts, so every method inherits the same half-full line; then four weeks are scored. Raw material arrives at
{dem['raw_per_week']} lots a week. Each week's orders arrive at the start of the week and are due one week later; the line
starts with {dem['initial_fg']} finished lots in stock. Every method decides every machine's starts for all
{d['n_shifts'] * sp.shift_ticks:,} ticks of the four weeks, knowing all the orders in advance.</p>
<div class="formula">Profit = revenue − production − waiting − finished-goods holding − backorder</div>
{fig_economics(cfg)}
{price_tbl}
<p>{example} A litho setup has no price of its own: its {d['setup_min']} minutes show up as fewer lots, later orders and
longer waits.</p>
<h3>Eleven demand patterns</h3>
<p>Every pattern totals the same {sum(r14[0]['weekly'])} lots over four weeks but times them differently. Some peak late
and need stock built ahead; some want lots in week 1 that the line cannot make in time; some are flat.</p>
{fig_demand(r14)}
</section>

<section id="methods"><h2><span class="num">2</span>The methods</h2>
<div class="card-row">
 <div class="card"><span class="tag" style="color:var(--s1)">● Dispatching rule</span><h3>Simple habits, reacting each tick</h3>
 <p>Four settings: which of a machine's two steps comes first, the smallest diffusion batch, how many same-step lots litho
 runs before switching, and a release gate (look-ahead and work-in-progress cap). We try all {tm['n_rules']}
 combinations and keep the best per pattern.</p></div>
 <div class="card"><span class="tag" style="color:var(--s2)">● Original gradient</span><h3>A timetable improved by slopes</h3>
 <p>A score for every machine, option and tick ({d['n_scores']:,} numbers). The differentiable simulator gives the slope
 of profit for each score; {C.GRAD['steps']} optimiser steps from random scores, {C.GRAD['batch']} timetables per seed.</p></div>
 <div class="card"><span class="tag" style="color:var(--s3)">● CP-SAT</span><h3>An exact model, searched</h3>
 <p>Google's constraint solver on a model of every tick, started from the best rule's schedule,
 {C.CPSAT['rule_budget'] / 60:.0f} minutes on {C.CPSAT['workers']} cores. It models setups and timing exactly.</p></div>
 <div class="card"><span class="tag">LP bound</span><h3>The ceiling</h3><p>The same model with whole-lot and setup
 decisions relaxed. No schedule can beat it, so it measures the room left.</p></div>
 <div class="card"><span class="tag" style="color:var(--s4)">◆ Release-plan gradient</span><h3>New: the rule dispatches</h3>
 <p>The rule makes every machine decision; the gradient sets only how many lots may enter in each of the
 {d['n_shifts']} shifts (section 7).</p></div>
 <div class="card"><span class="tag" style="color:var(--s5)">■ Exact local search</span><h3>New baseline</h3><p>On the
 same release plan, repeatedly take the best single move of one lot to a neighbouring shift, scored exactly.</p></div>
</div>
{fig_decision_space(d)}
{fig_times(d)}
<h3>Checking the simulators agree</h3>
<p>Each simulator is checked against the others by fixed test suites: replaying identical schedules, hand-worked cases
and deliberately planted bugs, which every suite must catch.</p>
<div class="scroll">{gates_table(fg, ER.SUITE_WHAT)}</div>
</section>

<section id="plan"><h2><span class="num">3</span>The plan, where we stand, and what a paper needs</h2>
<p>The publication plan asks what it would take for this work to stand up as a paper, in three phases:</p>
<div class="phase">
 <div class="card"><span class="tag">Phase 1 · partial</span><h3>Statistical rigour</h3><p>Seeds and confidence
 intervals for every result. The Mini-Fab campaign ran {len(C.GRAD['seeds'])} gradient seeds per case and
 {max(r['n_draws'] for r in rows)} CP-SAT draws at each ALTERNATING_92 opening state; the newest result has one seed.</p></div>
 <div class="card"><span class="tag">Phase 2 · active</span><h3>A recognised benchmark</h3><p>Move from our own
 4-machine line to Mini-Fab: exact reference simulator, tensor port, differentiable version, all verified, compared
 against rules, CP-SAT and an LP bound. Built; the demand campaign, its follow-ups and the release-plan work are done.</p></div>
 <div class="card"><span class="tag">Phase 3 · active</span><h3>Where learning should win</h3><p>Random breakdowns
 and order changes, where a fixed schedule cannot cope and a reacting method might. The plan: a reactive scheduling
 agent trained on the tensorised fab, checked against enumeration and CP-SAT, then scaled (section 9).</p></div>
</div>
<p>The earlier work on the simpler SimpleFab line ended with a calibration result: the differentiable simulator beat
search wherever the schedule had slack, and CP-SAT won in every configuration tested there. On Mini-Fab that changed:
the original gradient beat CP-SAT from the rule in {len(g_beats_cp)} of {len(rows)} cases, and the release-plan methods
{ro_cp_txt}.</p>
<h3>Do we have enough for a paper?</h3>
{readiness(d)}
<p><strong>For a workshop or conference paper, nearly.</strong> The plan names the Winter Simulation Conference and an
ML-for-operations-research workshop as strong fits. The story is complete in outline: a verified simulator stack, an
evaluation against a certified bound, a diagnosed failure (a gradient-planned timetable breaks when timing shifts), and
a fix that works where it should (let a rule dispatch and optimise the release plan). What it lacks is firmness: the
release-plan result rests on one seed and one opening state, and CP-SAT has not been given the same, smaller
formulation. <strong>For a journal, not yet.</strong> That needs Phase 1's statistics across everything, robustness
(preventive maintenance on, other opening states) and Phase 3, under way in section 9. A main-track machine-learning venue is not
a fit (no new estimator, no theory), as the plan already says.</p>
<h3>What the paper would claim</h3>
<div class="card-row">
 <div class="card"><span class="tag">Option 1</span><h3>Narrow positive</h3><p>Gradient-planned timing beats tuned
 rules and CP-SAT started from them where much stock must be built ahead, and loses elsewhere.</p></div>
 <div class="card"><span class="tag">Option 2</span><h3>Diagnostic</h3><p>Why open-loop gradient timetables fail on
 re-entrant fabs with setups, shown by pre-registered tests, with the corrections kept in.</p></div>
 <div class="card"><span class="tag pass">Option 3 · recommended if it holds</span><h3>Rule plus gradient release plan</h3>
 <p>Let a dispatching rule sequence and optimise only the release plan: it keeps the gradient's strength and removes
 its failure mode. Options 1 and 2 become supporting sections.</p></div>
</div>
<h3>How to proceed from here</h3>
<div class="scroll">{next_tbl}</div>
<p class="callout">Working rules: every experiment is pre-registered (predictions, probabilities and stop rules written
before it runs), logged, and catalogued in the experiment register; solver and timing runs run alone; every number in
a write-up, this page included, is generated from the logged runs.</p>
</section>

<section id="experiments"><h2><span class="num">4</span>Every experiment so far</h2>
{fig_timeline(d['index'])}
<div class="scroll">{exp_tbl}</div>
</section>

<section id="results"><h2><span class="num">5</span>Results of the main campaign</h2>
{fig_results(r14)}
<p>The original gradient's two wins are the patterns that need the most stock built ahead of a late peak. Where orders
come early (the SHAPE and RANDOM patterns) it loses most, mostly to backorders; where little must be built ahead it
loses a few hundred dollars, mostly to lots waiting. CP-SAT from the rule found the best schedule on {len(cp_best)} of
{n} patterns.</p>
</section>

<section id="why"><h2><span class="num">6</span>Why the original gradient lost</h2>
<p>It switches litho far more often than the rule, and every switch costs the bottleneck {d['setup_min']} minutes:</p>
{fig_setups(d)}
<p>We then tested, one at a time, whether the gradient could be repaired. Each test first asked whether its slope even
points the right way when a single decision changes, by replaying that change exactly:</p>
<div class="card-row">{test_html}</div>
{fig_signal(d)}
<p>The two setup repairs failed for the same reason, which a third measurement confirmed (making litho faster made the
gradient's schedule worse): the gradient plans a <strong>fixed timetable</strong>. Change one litho decision and litho's
later jobs shift, so the timetable's later requests land on a busy machine, are refused, and the sequence re-aligns far
downstream. A slope sees the first two ticks of that and none of the rest.</p>
{diagram_knockon()}
</section>

<section id="release"><h2><span class="num">7</span>The release-plan gradient</h2>
<p>Keep what the gradient is good at and give it nothing else. A rule makes every machine decision as the fab runs; the
gradient chooses only how many lots may enter the line in each of the {d['n_shifts']} shifts of
{d['shift_h']:.0f} hours. A timing shift no longer breaks anything, because the rule reacts.</p>
{diagram_rq()}
<h3>Built and verified</h3>
<p>The release-plan rule exists in the reference and tensor simulators, reading one shared table so they agree exactly,
and inside the differentiable simulator with its yes/no lot tests smoothed for the slope. {('Checks: ' + E(rq_gates) + '.') if rq_gates else ''}
Spreading each shift's allowance evenly made diffusion start single lots; lots are allowed from each shift's first tick
instead{rq_repro}.</p>
<h3>Does the slope point the right way?</h3>
<p>The first check was mis-designed (it changed how many lots enter, not when). The fair re-test moved one lot between
neighbouring shifts at a fixed total: the differentiable rule's slope passed, weakly, and the perturbation slope did
not. It also showed the rule's own release timing leaves room.</p>
<h3>Optimisation against an exact local search</h3>
{ro_html}
</section>

<section id="learned"><h2><span class="num">8</span>What we learned</h2><ol class="learn">{learn_html}</ol></section>
{agent_section(d)}

<section id="open"><h2><span class="num">10</span>Open decisions</h2>
<ul>
 <li><strong>The paper's headline claim</strong> is open again. The claim set on 2026-12-06 (section 9) rests partly on checking
 every rule being too slow, which is not true of this fab with the faster simulator, and partly on the agent, which failed gate G1
 on 2026-12-31 (section 9). It is to be decided by about January 7.
 For the fallback paper (section 3): option 3 if the release-plan result holds up across seeds and opening states, otherwise
 option 1 with option 2 as its second half.</li>
 <li><strong>Venue and deadline</strong>: a journal-worthy presentation by early February 2027 and the 2027 INFORMS
 talk; the journal itself is still to choose.</li>
 <li><strong>The parts of the plan after gate G1</strong>: whether dial A stays in the paper at all, and when a bigger fab (dial B) is built.</li>
</ul>
</section>

<section id="glossary"><h2>Glossary</h2><dl class="gloss">{gloss_html}</dl></section>

<section id="sources"><h2>Sources</h2>
<p>Generated by <code>tensorfab/minifab/explainer.py</code> from the logged runs in <code>tensorfab/runs/</code>. The
experiment register (every experiment's design, predictions, verdicts and runs) and the publication plan live in the
research vault (<em>Research/RL project/MiniFab</em>). Code: <code>minifab/</code> and <code>tensorfab/minifab/</code>.
Closest published work to section 9: J. Jang, D. Klabjan et al., <em>Scalable Multi-agent Reinforcement Learning for
Factory-wide Dynamic Scheduling</em>, 2024,
<a href="https://arxiv.org/abs/2409.13571">arXiv:2409.13571</a>.</p>
<footer>Generated {today}. Profit figures are for the four scored weeks only.</footer>
</section>
</main>
<script>{JS}</script>
"""
    return head + body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = gather()
    page = build(d)
    leaked = [r[2] for r in ER.other_repository()["index"] if E(r[2]) in page or E(r[4]) in page]
    if leaked:                                    # the page is public; the other repository's cards are not
        raise SystemExit(f"not written: private cards on the public page: {leaked}")
    Path(args.out).write_text(page)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
