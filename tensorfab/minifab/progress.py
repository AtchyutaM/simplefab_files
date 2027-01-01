"""
progress — where the agent's training stands: every step from the foundations to gate G1 and beyond, each done, in
progress or to do. One list (STEPS) feeds the progress chart in all three documents: the study page (explainer.py
draws it), and the summary and master documents (Claude Docs widgets drawn from the rows this module prints).

Results of finished steps are read from their logged runs (never typed); names, dates and plans are typed here.

To update after a step moves: edit STEPS (status, dates) and AS_OF, then
    python -m tensorfab.minifab.progress                 # print the steps as a table (check them)
    python -m tensorfab.minifab.progress --widget        # the Claude Docs widget module, rows included
regenerate and republish the study page (explainer.py), and redraw the two documents' widgets with the printed module.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Dict, List, Optional, Union

AS_OF = "2026-12-31"

FAST_BENCH_RUN = "20261227-081528_bench"

# status: done | active (in progress) | next | todo;  kind: step | decision | gate
GROUPS = ("Foundations", "Training, to gate G1", "After G1")


def _er():
    from tensorfab.minifab import experiment_register as ER
    return ER


def _m(run: Optional[str]) -> Dict[str, Any]:
    from tensorfab.minifab.demand_writeup import metrics
    return (metrics(run) if run else None) or {}


def fast() -> Dict[str, Any]:
    """The faster simulator's logged benchmark (another repository, next to this one): what one decision costs there.
    Empty where that repository is not on the machine."""
    from tensorfab.logbook import RUNS_DIR
    f = RUNS_DIR.resolve().parents[2] / "minifab_metal" / "runs" / FAST_BENCH_RUN / "metrics.json"
    if not f.exists():
        return {}
    b = json.loads(f.read_text())["results"]["B4"]
    return {"run": FAST_BENCH_RUN, "A0_s": b["A0_768_ms"] / 1e3, "A2_s": b["A2_all_s"], "A2_n": b["A2_rules"],
            "agent_s": b["agent_ms"] / 1e3}


def r_fast() -> str:
    x = fast()
    return ("the same fab in C, the same results in every check" +
            (f"; scoring all {x['A2_n']:,} A2 choices takes {x['A2_s']:.1f} s on the Mac's GPU" if x else ""))


def r_env() -> str:
    m = _m(_er().LATEST_ENV_GATE_RUN)
    return f"what it chooses, when, and its exact reward; {m['passed']} of {m['total']} checks pass" if m else "checks: pending"


def r_step0f() -> str:
    m = _m(_er().STEP0F_RUN).get("SF-R1", {})
    return f"{m['outcome'].split(';')[0]} (release settings alone reach a median {m['overall_median_share_R']:.2f} of the gain)" \
        if m else "pending"


def r_gpu() -> str:
    ER = _er()
    g = {x["B"]: x["ticks_per_s"] for x in _m(ER.PC1_RUNS["bench_gpu"]).get("rows", [])}
    mac = {x["B"]: x["ticks_per_s"] for x in _m(ER.MAC_CMP_RUNS["bench"]).get("rows", [])}
    if not g or not mac:
        return "pending"
    return (f"checks pass on the GPU; bare simulator {max(g.values()) / 1e6:.1f} million fab-ticks a second, "
            f"{max(g.values()) / max(mac.values()):.0f}× the Mac's best")


def r_months() -> str:
    m = _m(_er().MONTHS_GATE_RUN)
    if not m:
        return "pending"
    s = m["sizes"]
    n_test = sum(v for k, v in s.items() if k != "val")
    return f"loads 30–120% × 10 shape families; {s['val']} validation and {n_test} test months; {m['passed']} of {m['total']} checks"


def r_baselines() -> str:
    ER = _er()
    from tensorfab.minifab.baselines_report import analyze
    a = analyze(ER.BASELINES_RUN, ER.LP_BOUNDS_RUN)
    wins = sum(v["T_beats_F"] for v in a["by_set"].values())
    gain = sum(v["gain_T"] * v["n"] for v in a["by_set"].values()) / a["n"]
    held = [k for k, v in a["predictions"].items() if v.get("held")]
    wrong = [k for k, v in a["predictions"].items() if v.get("held") is False]
    return (f"the teacher beats F in {wins} of {a['n']} test months (+${gain:,.0f} a month); "
            f"{', '.join(held)} held; {', '.join(wrong)} wrong")


def r_a2() -> str:
    ER = _er()
    m = _m(ER.A2_PROBE_RUN)
    from tensorfab.minifab.agent_env import AgentEnv
    from tensorfab.minifab.choices import CAPS, LOOK_SHIFTS, preset
    sp = preset(AgentEnv("PEAK_120").spec, "A2")
    added = [v for v in m.get("selection", {}).get("lookahead", []) if v not in LOOK_SHIFTS]
    added += [v for v in m.get("selection", {}).get("wip_cap", []) if v not in CAPS]
    return (f"per-machine choices, a release quantity, look-ahead {' and '.join(str(v) for v in added)} added: "
            f"{sp.n_heads} heads, {sp.n_choices:,} combinations")


def r_teacher_log() -> str:
    ER = _er()
    g, m = _m(getattr(ER, "TEACHER_LOG_GATE_RUN", None)), _m(getattr(ER, "TEACHER_LOG_RUN", None))
    if m.get("shards"):
        a = m["summary"]["all"]
        return (f"{len(m['months']):,} months, {m['decisions']:,} decisions; mean regret of keeping the rule "
                f"${a['regret_keep']['mean']:.2f}, of F ${a['regret_F']['mean']:.0f}")
    chk = f"{g['passed']} of {g['total']} checks pass on the Mac" if g else "checks to run"
    return f"approved and built; {chk}; next, 3,120 months on the PC (about 8 hours)"


def r_cpsat() -> str:
    ER = _er()
    m = _m(getattr(ER, "CPSAT_SAMPLE_RUN", None))
    v = m.get("verdicts") or {}
    if not v:
        return "CP-SAT from F on 20 test months without disruptions, 30 minutes each, on the Mac overnight"
    R = m["rows"]
    hi = [r for r in R if r["u"] >= 75]
    held = sum(bool(v[k]) for k in ("C0", "C1", "S1", "S2", "S3", "S4", "S5"))
    return (f"teacher beats 30-min CP-SAT in {v['S3_teacher_beats_cp']} of {v['n']} months "
            f"({sum(r['teacher'] > r['cp'] + 1e-6 for r in hi)} of {len(hi)} at 75–115% load); "
            f"{held} of 7 predictions held")


def _gates(runs: Dict[str, str]) -> str:
    """The latest check run on each machine (keys containing 'gpu' are the PC's): 'n of N checks pass on the Mac'."""
    latest = {}
    for where, run in runs.items():
        latest["PC" if "gpu" in where else "Mac"] = run
    parts = []
    for machine, run in latest.items():
        g = _m(run)
        if g.get("total"):
            parts.append(f"{g['passed']} of {g['total']} checks pass on the {machine}")
    return "; ".join(parts)


def r_planner() -> str:
    m = _m(getattr(_er(), "STAGE2_RUN", None))
    if m.get("status") == "complete":
        mean, held = m["mean"], sum(v["held"] for v in m["predictions"].values())
        return (f"32 futures gain ${m['g1b_comparator']['mean_gain_over_F']:,.0f} a month over F, the teacher "
                f"${mean['teacher'] - mean['F']:,.0f}; controls pass; {held} of 3 predictions held")
    chk = _gates(getattr(_er(), "PLANNER_GATE_RUNS", {}))
    return "design approved; code built" + (f", {chk}" if chk else "") + "; next, about 4 h on the PC"


def r_learner() -> str:
    m = _m(getattr(_er(), "IMITATION_RUN", None))
    if m.get("chosen"):
        c = m["chosen"]
        return (f"τ ${m['chosen_tau']:g}; validation regret ${c['regret_mean']:.2f} a decision, keeping the rule "
                f"${c['keep_mean']:.2f}: IM1 wrong")
    chk = _gates(getattr(_er(), "LEARNER_GATE_RUNS", {}))
    return "network, in-loop rollout, imitation, PPO built" + (f"; {chk}" if chk else "") + "; design approved"


def r_g1() -> str:
    g = _er().g1_result()
    if g is None:
        return "not run"
    sh = ", ".join(f"{100 * r['real']['brk']['gain'] / g['planner']:.0f}%" for r in g["seeds"])
    if g["G1"]:
        raise RuntimeError("the step's name says G1 failed")
    return (f"{sum(r['real']['b'] for r in g['seeds'])} of {len(g['seeds'])} seeds reached 80% of the planner's gain under breakdowns ({sh}); all had to")


def r_ppo() -> str:
    S = _er().ppo_seeds()
    if len(S) < 3:
        return "three seeds on the PC; not all run files are in"
    sh = ", ".join(f"{100 * r['share']['best']:.0f}%" for r in S)
    return f"share of the teacher's gain: {100 * S[0]['share']['start']:.0f}% at the start, best version per seed {sh} (validation)"


STEPS: List[Dict[str, Any]] = [
    # ---- foundations
    {"group": 0, "name": "Agent environment", "when": "Dec 9", "status": "done", "kind": "step", "detail": r_env},
    {"group": 0, "name": "Step 0f: release or dispatch?", "when": "Dec 10", "status": "done", "kind": "step",
     "detail": r_step0f},
    {"group": 0, "name": "Demand per fab", "when": "Dec 19", "status": "done", "kind": "step",
     "detail": "each fab in a batch runs its own month (checks E10–E14)"},
    {"group": 0, "name": "GPU machine (RTX 4080)", "when": "Dec 19", "status": "done", "kind": "step", "detail": r_gpu},
    {"group": 0, "name": "Training and test months", "when": "Dec 19", "status": "done", "kind": "step",
     "detail": r_months},
    {"group": 0, "name": "A faster simulator", "when": "Dec 26–27", "status": "done", "kind": "step", "detail": r_fast},
    # ---- training, to G1
    {"group": 1, "name": "Stage 1 · Baselines", "when": "Dec 19–20", "status": "done", "kind": "step",
     "detail": r_baselines},
    {"group": 1, "name": "A2's choices fixed", "when": "Dec 20", "status": "done", "kind": "step", "detail": r_a2},
    {"group": 1, "name": "Stage 4 · Teacher logging", "when": "Dec 20", "status": "done", "kind": "step",
     "detail": r_teacher_log},
    {"group": 1, "name": "Stage 3 · CP-SAT sample", "when": "Dec 20–21", "status": "done", "kind": "step",
     "detail": r_cpsat},
    {"group": 1, "name": "Stage 2 · Sampled-futures planner", "when": "Dec 21", "status": "done", "kind": "step",
     "detail": r_planner},
    {"group": 1, "name": "Learner and imitation (stage 5)", "when": "Dec 21", "status": "done", "kind": "step",
     "detail": r_learner},
    {"group": 1, "name": "Your decisions: G1 bars, training plan", "when": "Dec 21", "status": "done",
     "kind": "decision", "detail": "G1 registered (regret below keeping the rule; every seed must pass); training plan approved"},
    {"group": 1, "name": "Stage 6 · PPO training, 3 seeds", "when": "Dec 26–27", "status": "done", "kind": "step",
     "detail": r_ppo},
    {"group": 1, "name": "Stage 7 · Evaluation: gate G1 failed", "when": "Dec 31", "status": "done", "kind": "gate",
     "detail": r_g1},
    # ---- after G1
    {"group": 2, "name": "Your decision: the main line of the paper", "when": "by Jan 7", "status": "next",
     "kind": "decision", "detail": "gate G1's verdict is in, so it can be taken now"},
    {"group": 2, "name": "Part 2 · Dial A: more choices", "when": "in question", "status": "todo", "kind": "gate",
     "detail": "checking every choice is no longer slow on this fab, so the reason for this part is gone"},
    {"group": 2, "name": "Part 3 · Dial B: a bigger fab", "when": "after Jan 7", "status": "todo", "kind": "gate",
     "detail": "where simulating is expensive again; not started; gate G3 to be re-dated"},
    {"group": 2, "name": "Deck and draft", "when": "by Feb 5", "status": "todo", "kind": "step",
     "detail": "generated from the logged runs"},
]

STATUS_WORDS = {"done": "done", "active": "in progress", "next": "next", "todo": "to do"}


def rows() -> List[Dict[str, Any]]:
    """The steps with their details resolved (results read from the runs)."""
    out = []
    for i, s in enumerate(STEPS):
        d = s["detail"]
        out.append({"i": i, "group": GROUPS[s["group"]], "name": s["name"], "when": s["when"], "status": s["status"],
                    "kind": s["kind"], "detail": d() if callable(d) else d})
    return out


def counts(rs) -> Dict[str, Any]:
    done = sum(r["status"] == "done" for r in rs)
    act = [r for r in rs if r["status"] == "active"]
    nxt = [r for r in rs if r["status"] == "next"]
    return {"done": done, "total": len(rs), "active": act, "next": nxt}


# ---------------------------------------------------------------------------------------------------------------------
# the Claude Docs widget (summary and master documents): one module, rows inline
# ---------------------------------------------------------------------------------------------------------------------
WIDGET = (
    "export default () => <claude.Visualize data-claude-component='training-progress' sources={{rows:{kind:'data', "
    "data:__ROWS__}}}>{({rows, datum}) => { "
    "const x0 = 24, xl = 150, xt = 170, y0 = 108, rh = 42, gh = 34; "
    "const done = rows.filter(r => r.status === 'done').length; "
    "const act = rows.filter(r => r.status === 'active'); const nxt = rows.filter(r => r.status === 'next'); "
    "const groups = [...new Set(rows.map(r => r.group))]; "
    "let y = y0; const pos = []; "
    "groups.forEach(g => { y += gh; rows.filter(r => r.group === g).forEach(r => { pos.push({r, g, y}); y += rh; }); }); "
    "const H = y + 16; "
    "const segs = pos.slice(1).map((b, k) => ({a: pos.at(k), b})); "
    "const col = s => s === 'done' || s === 'active' ? 'var(--cds-chart-categorical-1)' : 'var(--cds-chart-muted)'; "
    "const mark = p => { const c = col(p.r.status); const y = p.y; "
    "const fill = p.r.status === 'done' ? c : 'none'; const sw = p.r.status === 'active' ? 3 : 2; "
    "if (p.r.kind === 'gate') return <path d={`M ${xl} ${y - 9} L ${xl + 9} ${y} L ${xl} ${y + 9} L ${xl - 9} ${y} Z`} "
    "fill={fill} stroke={c} strokeWidth={sw} {...datum(p.r, 'status')}><title>{`${p.r.name}: ${p.r.status}`}</title></path>; "
    "if (p.r.kind === 'decision') return <rect x={xl - 7} y={y - 7} width='14' height='14' fill={fill} stroke={c} "
    "strokeWidth={sw} {...datum(p.r, 'status')}><title>{`${p.r.name}: ${p.r.status}`}</title></rect>; "
    "return <circle cx={xl} cy={y} r='8' fill={fill} stroke={c} strokeWidth={sw} {...datum(p.r, 'status')}>"
    "<title>{`${p.r.name}: ${p.r.status}`}</title></circle>; }; "
    "const word = s => s === 'done' ? 'done' : s === 'active' ? 'in progress' : s === 'next' ? 'next' : 'to do'; "
    "return <svg viewBox={`0 0 760 ${H}`} role='img' aria-label='Agent training: what is done and what comes next' "
    "fontSize='12'>"
    "<text x='20' y='28' fontSize='16' fill='var(--cds-text-primary)'>{`Agent training: ${done} of ${rows.length} "
    "steps done`}</text>"
    "<text x='20' y='50' fill='var(--cds-text-secondary)'>{`In progress: ${act.map(r => r.name).join(', ') || "
    "'nothing'}. Next: ${nxt.map(r => r.name).join(', ') || 'nothing'}.`}</text>"
    "<g data-claude-anchor='legend'>"
    "<circle cx='26' cy='76' r='6' fill='var(--cds-chart-categorical-1)'/>"
    "<text data-claude-text-id='legend-done' x='38' y='80' fill='var(--cds-text-secondary)'>done</text>"
    "<circle cx='96' cy='76' r='6' fill='none' stroke='var(--cds-chart-categorical-1)' strokeWidth='3'/>"
    "<text data-claude-text-id='legend-active' x='108' y='80' fill='var(--cds-text-secondary)'>in progress</text>"
    "<circle cx='200' cy='76' r='6' fill='none' stroke='var(--cds-chart-muted)' strokeWidth='2'/>"
    "<text data-claude-text-id='legend-todo' x='212' y='80' fill='var(--cds-text-secondary)'>next or to do</text>"
    "<rect x='311' y='70' width='12' height='12' fill='none' stroke='var(--cds-chart-muted)' strokeWidth='2'/>"
    "<text data-claude-text-id='legend-decision' x='330' y='80' fill='var(--cds-text-secondary)'>your decision</text>"
    "<path d='M 431 68 L 439 76 L 431 84 L 423 76 Z' fill='none' stroke='var(--cds-chart-muted)' strokeWidth='2'/>"
    "<text data-claude-text-id='legend-gate' x='446' y='80' fill='var(--cds-text-secondary)'>gate</text></g>"
    "<g data-claude-anchor='track'>{segs.map(q => <line key={q.b.r.i} x1={xl} x2={xl} y1={q.a.y + 11} y2={q.b.y - 11} "
    "stroke={q.b.r.status === 'done' || q.b.r.status === 'active' ? 'var(--cds-chart-categorical-1)' : "
    "'var(--cds-chart-grid)'} strokeWidth='3'/>)}</g>"
    "{groups.map(g => { const p0 = pos.find(p => p.g === g); return <g key={g} data-claude-anchor={`group-${groups.indexOf(g)}`}>"
    "<text x={x0 - 4} y={p0.y - 24} fontSize='13' fill='var(--cds-text-primary)' fontWeight='600'>{g}</text></g>; })}"
    "<g data-claude-anchor='steps'>{pos.map(p => <g key={p.r.i}>"
    "<text x={x0} y={p.y + 4} fill='var(--cds-text-secondary)'>{p.r.when}</text>"
    "{mark(p)}"
    "<text x={xt} y={p.y - 2} fontSize='13' fill={p.r.status === 'todo' || p.r.status === 'next' ? "
    "'var(--cds-text-secondary)' : 'var(--cds-text-primary)'} fontWeight={p.r.status === 'active' ? 600 : 400} "
    "{...datum(p.r, 'name')}>{`${p.r.name}`}<tspan fill='var(--cds-text-secondary)' fontWeight='400'>"
    "{p.r.status === 'done' ? '' : `  · ${word(p.r.status)}`}</tspan></text>"
    "<text x={xt} y={p.y + 14} fontSize='11' fill='var(--cds-text-secondary)' {...datum(p.r, 'detail')}>{p.r.detail}</text>"
    "</g>)}</g></svg>; }}</claude.Visualize>;"
)


def widget_code(rs=None) -> str:
    rs = rows() if rs is None else rs
    def js(v):          # numbers as they are, text as backtick strings (no quotes to escape in a tool call)
        if isinstance(v, (int, float)):
            return str(v)
        v = str(v)
        assert "`" not in v and "${" not in v and "\\" not in v, v
        return f"`{v}`"
    keys = ("i", "group", "name", "when", "status", "kind", "detail")
    lit = "[" + ", ".join("{" + ", ".join(f"{k}: {js(r[k])}" for k in keys) + "}" for r in rs) + "]"
    return WIDGET.replace("__ROWS__", lit)


# ---------------------------------------------------------------------------------------------------------------------
# the study page's SVG (explainer.py)
# ---------------------------------------------------------------------------------------------------------------------
def svg(rs=None) -> str:
    from html import escape as E
    rs = rows() if rs is None else rs
    c = counts(rs)
    x0, xl, xt, y0, rh, gh, W = 24, 160, 182, 70, 44, 36, 900
    pos, y, groups = [], y0, list(dict.fromkeys(r["group"] for r in rs))
    for g in groups:
        y += gh
        for r in rs:
            if r["group"] == g:
                pos.append((r, g, y))
                y += rh
    H = y + 10
    on = [p for p in pos if p[0]["status"] in ("done", "active")]
    acc, mut = "var(--s1)", "var(--ink-2)"
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Agent training: {c["done"]} of {c["total"]} steps done" '
           'class="chart" preserveAspectRatio="xMinYMin meet">']
    # legend
    lg = [("done", f'<circle cx="0" cy="0" r="6" style="fill:{acc}"/>'),
          ("in progress", f'<circle cx="0" cy="0" r="6" style="fill:var(--surface);stroke:{acc};stroke-width:3"/>'),
          ("next or to do", f'<circle cx="0" cy="0" r="6" style="fill:none;stroke:{mut};stroke-width:2"/>'),
          ("your decision", f'<rect x="-6" y="-6" width="12" height="12" style="fill:none;stroke:{mut};stroke-width:2"/>'),
          ("gate", f'<path d="M 0 -8 L 8 0 L 0 8 L -8 0 Z" style="fill:none;stroke:{mut};stroke-width:2"/>')]
    lx = x0 + 6
    for word, shape in lg:
        out.append(f'<g transform="translate({lx},24)">{shape}</g><text x="{lx + 12}" y="28" class="t-xs t-mut">{word}</text>')
        lx += 30 + 7 * len(word)
    out.append(f'<line x1="{xl}" y1="{pos[0][2]}" x2="{xl}" y2="{pos[-1][2]}" style="stroke:var(--line);stroke-width:3"/>')
    if on:
        out.append(f'<line x1="{xl}" y1="{pos[0][2]}" x2="{xl}" y2="{on[-1][2]}" style="stroke:{acc};stroke-width:3"/>')
    for g in groups:
        gy = next(p[2] for p in pos if p[1] == g)
        out.append(f'<text x="{x0 - 4}" y="{gy - 24}" class="t-b">{E(g)}</text>')
    for r, g, yy in pos:
        st = r["status"]
        col = acc if st in ("done", "active") else mut
        fill = acc if st == "done" else "var(--surface)"
        sw = 3 if st == "active" else 2
        style = f"fill:{fill};stroke:{col};stroke-width:{sw}"
        tipw = f' data-tip="{E(r["name"] + ": " + STATUS_WORDS[st])}" tabindex="0"'
        if r["kind"] == "gate":
            shape = f'<path d="M {xl} {yy - 9} L {xl + 9} {yy} L {xl} {yy + 9} L {xl - 9} {yy} Z" style="{style}"{tipw}/>'
        elif r["kind"] == "decision":
            shape = f'<rect x="{xl - 7}" y="{yy - 7}" width="14" height="14" style="{style}"{tipw}/>'
        else:
            shape = f'<circle cx="{xl}" cy="{yy}" r="8" style="{style}"{tipw}/>'
        name_cls = "t-s" if st in ("done", "active") else "t-s t-mut"
        weight = ' style="font-weight:600"' if st == "active" else ""
        tag = "" if st == "done" else f'<tspan class="t-mut" style="font-weight:400">  · {STATUS_WORDS[st]}</tspan>'
        out.append(f'<text x="{x0}" y="{yy + 4}" class="t-xs t-mut">{E(r["when"])}</text>{shape}'
                   f'<text x="{xt}" y="{yy - 2}" class="{name_cls}"{weight}>{E(r["name"])}{tag}</text>'
                   f'<text x="{xt}" y="{yy + 15}" class="t-xs t-mut">{E(r["detail"])}</text>')
    out.append("</svg>")
    return "".join(out)


def main() -> int:
    rs = rows()
    if "--widget" in sys.argv:
        print(widget_code(rs))
        return 0
    c = counts(rs)
    print(f"as of {AS_OF}: {c['done']} of {c['total']} done; in progress: "
          f"{', '.join(r['name'] for r in c['active']) or '-'}; next: {', '.join(r['name'] for r in c['next']) or '-'}")
    for r in rs:
        print(f"  [{STATUS_WORDS[r['status']]:>11}] {r['when']:>15}  {r['name']}: {r['detail']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
