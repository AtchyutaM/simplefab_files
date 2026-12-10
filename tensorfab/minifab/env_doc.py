"""
env_doc — the facts and the text of the agent-environment document (plan §3.5.13), generated from the code and the
logged runs so no number is typed by hand. Used for the Claude Doc and by `explainer.py` (study page §9).

    python -m tensorfab.minifab.env_doc --out-dir <dir>       # writes env_doc.md (+ facts.json)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from tensorfab import device

device.configure()

from tensorfab.logbook import RUNS_DIR  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing  # noqa: E402
from tensorfab.minifab.choices import PRESETS, SETTINGS, applies_to, preset, tool_groups  # noqa: E402
from tensorfab.minifab.experiment_register import ENV_GATE_RUN, STEP0F_RUN  # noqa: E402

SETTING_TEXT = {
    "priority": ("Priority", "each machine", "Which of its two steps a free machine serves first: the later one (lbfs, "
                 "pushes lots towards shipping) or the earlier one (fbfs, keeps the front of the line busy)"),
    "min_batch": ("Minimum batch", "batch tools", "A diffusion furnace starts only when at least this many lots wait "
                  "(it takes up to 3)"),
    "campaign": ("Litho campaign", "tools with set-ups", "Stay on the current step for up to n runs while it has work, "
                 "saving 10-minute step changes; off = reconsider every run"),
    "lookahead": ("Look-ahead", "release point", "Release only enough to cover orders due within this many shifts, net "
                  "of stock and lots already in the line (base stock); off = no limit"),
    "wip_cap": ("WIP cap", "release point", "Never more than this many lots in the line (CONWIP); off = no limit"),
    "release_qty": ("Release quantity", "release point", "At most this many lots this shift (phase RO's release-plan "
                    "rule; unused allowance carries over); off = no limit"),
}
PRESET_TEXT = {
    "A0": "one rule of the 768 used in Steps 0–0e",
    "A1": "as A0, but priority per tool group",
    "A2": "priority per machine, minimum batch per furnace, finer campaigns",
    "B": "design B: lots to release per shift, plus one of 12 dispatch rules (gate off)",
    "release_only": "only the release gate (dispatch fixed)",
    "dispatch_only": "only dispatch (release gate fixed)",
}


def fmt_opts(opts) -> str:
    return ", ".join("off" if o is None else str(o) for o in opts)


def facts() -> Dict[str, Any]:
    env = AgentEnv("PEAK_120")
    sp = env.spec
    groups = ["/".join(sp.machines[m] for m in g) for g in tool_groups(sp)]
    applies = {s: ", ".join(sp.machines[m] for m in applies_to(sp, s)) or "release point" for s in SETTINGS}
    presets = []
    for n in PRESETS:
        c = preset(sp, n, base="fbfs-mb2-camp6-L14")
        presets.append({"name": n, "what": PRESET_TEXT[n], "heads": c.n_heads, "outputs": c.n_outputs,
                        "combinations": c.n_choices, "chooses": [h["head"] for h in c.describe()],
                        "options": {h["head"]: fmt_opts(h["options"]) for h in c.describe()}})
    t = Timing()
    gate = json.loads((RUNS_DIR / ENV_GATE_RUN / "metrics.json").read_text())
    s0f = None
    if STEP0F_RUN and (RUNS_DIR / STEP0F_RUN / "metrics.json").exists():
        s0f = json.loads((RUNS_DIR / STEP0F_RUN / "metrics.json").read_text())
    return {"machines": list(sp.machines), "groups": groups, "applies": applies, "presets": presets,
            "timing": {"every_shifts": t.every_shifts, "on_events": t.on_events, "latency_ticks": t.latency_ticks},
            "tick_minutes": int(env.cfg["tick_minutes"]), "shift_ticks": int(sp.shift_ticks),
            "shifts": (env.H - env.t_s) // sp.shift_ticks, "obs_names": env.obs_names,
            "gate_run": ENV_GATE_RUN, "gates": gate["gates"], "gates_passed": gate["passed"],
            "gates_total": gate["total"], "step0f_run": STEP0F_RUN, "step0f": s0f}


def table(head: List[str], rows: List[List[Any]]) -> str:
    cell = lambda c: str(c).replace("|", "\\|")
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


GATE_TEXT = {
    "E1": "The choice levels have the intended sizes, and A0 lists the rules in Steps 0–0e's order",
    "E2": "Each of the 768 rules, given as data, runs exactly like the compiled rule",
    "E3": "... and under implant breakdowns and litho outages",
    "E4": "A decision with thinking time equals switching rules that many ticks later (and the delay does change "
          "outcomes, so this check can fail)",
    "E5": "Release quantities per shift reproduce phase RO's release-plan rule",
    "E6": "Step 0c's 44 rolling rule sequences, and the fixed rule, replay to the same profit",
    "E7": "Random per-machine choices with events and thinking time: same profit as the reference simulator",
    "E8": "Decisions fire right after every failure, every repair end and every order change",
    "E9": "A deliberately wrong reference simulator policy is caught",
}


def gate_summary(gates: List[Dict[str, Any]]) -> List[List[Any]]:
    """One plain row per gate: what it checks, checks passed, the evidence."""
    rows = []
    for gid, text in GATE_TEXT.items():
        g = [x for x in gates if x["gate"].startswith(gid + " ")]
        if not g:
            continue
        ok = sum(x["pass"] for x in g)
        if gid in ("E2", "E3"):
            ev = f"{len(g)} scenarios × 768 rules: every integer of the fab state equal"
        elif gid == "E4":
            import re
            lat = sorted({int(m.group(1)) for x in g for m in [re.search(r"latency (\d+) ticks", x["gate"])] if m})
            ev = f"{len(g) - 1} switches with delays of {', '.join(map(str, lat))} ticks: fab state equal"
        elif gid == "E5":
            ev = f"{len(g)} month-long plans, both ways of spreading a shift's lots: fab state equal"
        elif gid == "E6":
            ev = "; ".join(x["detail"].replace("max |env - MPC|", "largest difference rolling")
                           .replace("max |env - F|", "fixed rule") for x in g)
        elif gid == "E7":
            ev = g[0]["gate"].split("(", 1)[1].rstrip(")") + "; " + g[0]["detail"].replace(
                "max |tensor - reference|", "largest difference")
        elif gid == "E8":
            ev = g[0]["gate"].split("(", 1)[1].rstrip(")") + " checked"
        elif gid == "E1":
            ev = g[0]["detail"].replace('"', "").replace("{", "").replace("}", "")
        else:
            ev = "caught" if ok == len(g) else "not caught"
        rows.append([gid, text, f"{ok} of {len(g)}", ev])
    return rows


def sections(F: Dict[str, Any]) -> Dict[str, str]:
    """The document, one markdown string per section (keys in order)."""
    P = {p["name"]: p for p in F["presets"]}
    a0, a2 = P["A0"], P["A2"]
    S, tick = F["shift_ticks"], F["tick_minutes"]
    out: Dict[str, str] = {}

    out["summary"] = f"""## Summary

The agent's environment is built and verified. Three things about the agent are now settings, not code:
**what** it chooses (which of a dispatching rule's six settings, from which options), **where** each choice applies
(the whole fab, each tool group, or each machine), and **when** it chooses (every shift and/or right after a
breakdown, a repair or an order change, with its thinking time charged as fab time). The levels the paper needs —
the 768 rules of Steps 0–0e (A0), dial A's {P['A1']['combinations']:,} and {a2['combinations']:,}, and design B's
release quantities — are presets of the same code. All {F['gates_total']} gates pass, including an exact replay of
Step 0c and a match with the reference simulator under random per-machine choices. Step 0f, which asks whether the
release half or the dispatch half of the decision carries the gain, is pre-registered and
{('done: ' + F['step0f']['SF-R1']['outcome'] + ' (below)') if F['step0f'] and 'rows' in F['step0f'] else 'running'}."""

    rows = [[SETTING_TEXT[s][0], F["applies"][s] if s in ("priority", "min_batch", "campaign") else "release point",
             SETTING_TEXT[s][2]] for s in SETTINGS]
    out["what"] = f"""## What the agent decides

At each decision the agent sets a dispatching rule; the rule then runs the fab every {tick}-minute tick until the
next decision. It never schedules individual lots. A rule has six settings, three for dispatch and three for release:

{table(['Setting', 'Acts on', 'What it does'], rows)}

The release settings combine: a lot may start only when every one that is on allows it. Any setting the agent is not
given stays fixed at a base rule (usually the pattern's best fixed rule)."""

    out["where"] = f"""## Where each choice applies

Each chosen setting has a **scope**:

- **fab** — one value for every machine it acts on;
- **group** — one value per tool group (machines that serve the same steps: {', '.join(F['groups'])});
- **machine** — one value per machine ({', '.join(F['machines'])}).

Release settings are always fab-wide: the line has one release point. Each (setting, group or machine) the agent
sets is one **head**, an independent small choice. A0 has {a0['heads']} heads; A2 has {a2['heads']}:
{', '.join(a2['chooses'])}.

**The agent outputs one option per head.** Its output grows with the *sum* of the options; enumeration has to score
their *product*. That is dial A's argument in two numbers: A0 is {a0['outputs']} outputs against
{a0['combinations']:,} combinations, A2 is {a2['outputs']} against {a2['combinations']:,}."""

    t = F["timing"]
    out["when"] = f"""## When it decides, and how long it may think

- **Every n-th shift** (`every_shifts`, default {t['every_shifts']}): a decision at the start of every
  {S * tick // 60}-hour shift, {F['shifts']} a month.
- **Right after an event** (`on_events`, default {'on' if t['on_events'] else 'off'}): a machine goes down, a machine
  comes back up, or the order book changes.
- **Thinking time** (`latency_ticks`, default {t['latency_ticks']}): a decision takes effect this many {tick}-minute
  ticks later; the old settings keep running meanwhile, so slow methods pay in lost production. A row still thinking
  when the next event comes skips that event."""

    pr = [[f"**{p['name']}**", p["what"], p["heads"], p["outputs"], f"{p['combinations']:,}"] for p in F["presets"]]
    out["levels"] = f"""## The choice levels ready to use

{table(['Preset', 'The agent chooses', 'Heads', 'Agent outputs (sum)', 'Combinations (product)'], pr)}

Options used: priority lbfs / fbfs; minimum batch {P['A0']['options']['min_batch']}; campaign
{P['A0']['options']['campaign']} (A2: {a2['options']['campaign[E]']}); look-ahead {P['A0']['options']['lookahead']}
shifts; WIP cap {P['A0']['options']['wip_cap']} lots; release quantity {P['B']['options']['release_qty']} lots per
shift. Every option list can be changed."""

    names = F["obs_names"]
    out["sees"] = f"""## What it sees and what it is paid

**Observation** ({len(names)} numbers, roughly unit scale): lots waiting at each step; finished goods, backlog and
lots in the line; per machine whether it is busy and for how long, whether it is down and for how long, and whether a
failure is pending; litho's last step and run count; orders due in each of the next four weeks (as known at the
time); how far into the month and into the shift.

**Reward:** the exact profit earned up to the next decision (revenue minus production, WIP, finished-goods and
backorder costs), computed from integer counters, so an episode's rewards add up to its profit."""

    out["change"] = """## How to change it

```python
from tensorfab.minifab.agent_env import AgentEnv, Timing
from tensorfab.minifab.choices import ChoiceSpace, Knob, preset

env = AgentEnv("PEAK_120", cond="D1", seed=0)          # pattern + disruption scenario

space = preset(env.spec, "A2", base="fbfs-mb2-camp6-L14")   # a named level

space = ChoiceSpace(env.spec, [                        # or your own
    Knob("priority", ("lbfs", "fbfs"), scope="group"), # one choice per tool group
    Knob("wip_cap", (None, 9, 12, 18)),                # fab-wide
    Knob("release_qty", tuple(range(0, 11))),          # lots per shift
], base="fbfs-mb2-camp6-L14")                          # everything else fixed here

timing = Timing(every_shifts=1, on_events=True, latency_ticks=0)
es = env.reset(B=1024, space=space, timing=timing)     # 1,024 fabs in lockstep
while not es.done:
    actions = agent(env.observe(es))                   # [B, space.n_heads]
    es, reward = env.step(es, actions)                 # only rows in es.due take their action
```

Also available: `env.score(es, row, space.all_actions())` scores every choice from a row's current state (rolling
re-selection, the teacher and the regret yardstick); `env.reference_profit(es, row)` replays a row in the reference
simulator."""

    out["verified"] = f"""## What was verified

Run `{F['gate_run']}`: **{F['gates_passed']} of {F['gates_total']} checks passed**
(`python -m tensorfab.minifab.verify_env`, also part of `tensorfab.minifab.gates`). Profits are compared in dollars;
"fab state" means every integer the simulator carries (lots in every buffer and machine, counters, clocks).

{table(['Gate', 'What it checks', 'Passed', 'Evidence'], gate_summary(F['gates']))}"""

    out["step0f"] = step0f_md(F)

    out["limits"] = """## Limits and next steps

- **One demand pattern per batch.** Rows share the demand (each has its own disruption script and settings). Training
  on random patterns needs the simulator to take demand per row: the next build step, before training.
- **A row that is still thinking skips an event** that happens meanwhile (only matters for slow methods).
- **Events are status changes**: a breakdown counts when the machine stops (after its current job), not when the
  fault is first requested.
- **Next:** teacher logging (enumeration's score for every choice at every decision), the per-row demand change, the
  JAX PPO learner on the RTX 4080 machine, and the dial A timing runs."""

    out["files"] = """## Where the code is

| File | What it holds |
|---|---|
| `tensorfab/minifab/choices.py` | settings, knobs, scopes, heads, presets |
| `tensorfab/minifab/flexrule.py` | the rule that reads its settings per row and machine; its reference twin |
| `tensorfab/minifab/agent_env.py` | the environment: timing, observation, reward, enumeration, reference replay |
| `tensorfab/minifab/verify_env.py` | the gates |
| `tensorfab/minifab/step0f.py` | Step 0f: release vs dispatch |
| `tensorfab/minifab/env_doc.py` | generates this document's numbers |"""
    return out


def step0f_md(F: Dict[str, Any]) -> str:
    m = F["step0f"]
    head = """## Step 0f: which half of the decision matters, release or dispatch?

Pre-registered in the plan (§3.5.13) before the run. Rolling re-selection (Step 0c's method, no foresight, decisions
at shift starts) is run three ways on Step 0b's 66 scenarios, everything not chosen fixed at the best fixed rule F:
**R** switches only the release gate (64 settings), **D** only dispatch (12 rules), **RD** both (768). If R captures
at least half of RD's gain, releases grow with dial A and design B becomes a level of the paper's second part; below a
quarter, releases stay at 64 settings; in between, design B is tested once."""
    if not m or "rows" not in m:
        return head + f"\n\n**Status:** running (`{F['step0f_run'] or 'pending'}`); results are added when it finishes."
    by, pred = m["gain_by_group"], m["predictions"]
    pc = lambda x: "n/a" if x is None else f"{100 * x:.2f}%"
    tab = [[grp, by[f"{grp}_RD"]["n"]] + [f"{pc(by[f'{grp}_{a}']['mean'])} ({pc(by[f'{grp}_{a}']['median'])})"
                                         for a in ("R", "D", "RD")] for grp in ("machine", "demand")]

    def val(k):
        v = pred[k]["value"]
        if isinstance(v, dict):
            return ", ".join(f"{a} {'n/a' if x is None else f'{x:.2f}'}" for a, x in v.items())
        return "n/a" if v is None else (pc(v) if k == "SF4" else f"{v:.2f}")
    pr = [[k, pred[k]["text"], pred[k]["p"], ("held" if pred[k]["held"] else "**wrong**") + f": {val(k)}"]
          for k in pred]
    sf = m["SF-R1"]
    c = m["controls"]
    from tensorfab.minifab.step0f import overlap
    ov = overlap(m)
    mo, dm = ov["machine"], ov["demand"]
    f2 = lambda x: "n/a" if x is None else f"{x:.2f}"
    ot = [[g, ov[g]["n"], ov[g]["D_beats_RD"], ov[g]["R_beats_RD"], ov[g]["RD_loses_to_F"],
           f2(ov[g]["share_sum_median"])] for g in ("machine", "demand")]
    sd = ov["decision_s_median"]
    return head + f"""

**Result** (run `{F['step0f_run']}`, {m['status']}). Gain over F, % of the LP bound, mean (median):

{table(['Disruptions', 'Scenarios', 'R: release only', 'D: dispatch only', 'RD: both'], tab)}

{table(['ID', 'Prediction', 'p', 'Result'], pr)}

**Decision (SF-R1):** R captures a median {f2(sf['overall_median_share_R'])} of RD's gain ({m['n_eligible']}
scenarios where RD gains at least 0.1% of LP) → **{sf['outcome']}**.

**What the run also showed** (looked at after the run, not predicted):

{table(['Disruptions', 'Scenarios', 'D beats RD', 'R beats RD', 'RD loses to F', 'Median of R share + D share'], ot)}

- **The halves overlap; they don't split the gain.** If release and dispatch each carried their own part, the two
  shares would add to about 1. They add to {f2(mo['share_sum_median'])} on machine disruptions and
  {f2(dm['share_sum_median'])} on demand changes: either half alone recovers much of the same gain. The question
  "which half matters" has the answer "both can": releases are not the minor half, so the agent keeps both.
- **More choices did not mean better choices for the no-foresight teacher.** On machine disruptions, re-selecting
  over the 12 dispatch rules beat re-selecting over all 768 in {mo['D_beats_RD']} of {mo['n']} scenarios, and RD
  lost to never switching in {mo['RD_loses_to_F']}. A likely reason, not yet tested: the teacher scores each choice
  against a forecast with no future failures, and a larger space offers more choices that look best only in that
  forecast. This is a warning for dial A: a larger choice space helps only if the decider can use it, so the agent
  must also be measured against a teacher that plans for failures (sampled futures, or CP-SAT), not only against
  rolling enumeration.
- Median time per decision on the Mac: R {sd['R']:.2f} s, D {sd['D']:.2f} s, RD {sd['RD']:.2f} s (other work
  running: not a timing claim).

Controls: RD reproduces Step 0c on {c['SF-C1_n']} scenarios to {c['SF-C1_worst']:.0e} $; every schedule replays in
the reference simulator to {c['SF-C2_worst']:.0e} $; F reproduces Step 0b on {c['SF-C3_n']} to
{c['SF-C3_worst']:.0e} $."""


def unwrap(md: str) -> str:
    """Join hard-wrapped lines into paragraphs and list items; leave tables, code and headings alone."""
    out, para, code = [], [], False

    def flush():
        if para:
            out.append(" ".join(x.strip() for x in para))
            para.clear()
    for line in md.split("\n"):
        st = line.strip()
        if st.startswith("```"):
            flush()
            code = not code
            out.append(line)
        elif code or not st or st.startswith(("|", "#")):
            flush()
            out.append(line)
        elif st.startswith(("- ", "* ")) or (st[:1].isdigit() and st[1:3] in (". ", ") ")):
            flush()
            para.append(line)
        else:
            para.append(line)
    flush()
    return "\n".join(out)


def markdown(F: Dict[str, Any]) -> str:
    return unwrap("# Agent environment: what it decides, where and when\n\n" + "\n\n".join(sections(F).values())) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    d = Path(a.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    F = facts()
    (d / "env_doc.md").write_text(markdown(F))
    for k, v in sections(F).items():
        (d / f"env_{k}.md").write_text(unwrap(v) + "\n")
    (d / "facts.json").write_text(json.dumps({k: v for k, v in F.items() if k != "step0f"}, indent=1, default=str))
    print(f"wrote {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
