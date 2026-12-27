"""
env_doc — the facts and the text of the agent-environment document (plan §3.5.13), generated from the code and the
logged runs so no number is typed by hand. Used for the Claude Doc and by `explainer.py` (study page §9), which share
its definitions (`terms`, `SETTING_TEXT`) and its catalogue of the choice levels (`facts()["presets"]`).

    python -m tensorfab.minifab.env_doc --out-dir <dir>       # writes env_doc.md, env_<section>.md, facts.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from tensorfab import device

device.configure()

from minifab.config import DEMAND_PATTERNS  # noqa: E402
from tensorfab.logbook import RUNS_DIR  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing  # noqa: E402
from tensorfab.minifab.choices import MACHINE_SETTINGS, PRESETS, SETTINGS, applies_to, base_values, preset  # noqa: E402
from tensorfab.minifab.choices import tool_groups  # noqa: E402
from tensorfab.minifab.experiment_register import LATEST_ENV_GATE_RUN as ENV_GATE_RUN, STEP0F_RUN  # noqa: E402
from tensorfab.minifab import experiment_register as ER  # noqa: E402
from tensorfab.minifab import months as MO  # noqa: E402
from tensorfab.minifab.step0 import RO_RUN  # noqa: E402

# (name, what it does, what "off" means or ""): the one place these settings are explained, also used by the study page
SETTING_TEXT = {
    "priority": ("Priority", "When lots wait for both of a machine's steps, which step it serves first: **lbfs** the "
                 "later step (finish lots already in the line), **fbfs** the earlier step (keep the front of the line "
                 "fed)", ""),
    "min_batch": ("Minimum batch", "A diffusion furnace runs up to 3 lots at once; it starts only when at least this "
                  "many lots wait (1 = start with whatever is there, 3 = full loads only)", ""),
    "campaign": ("Litho campaign", "Litho stays on its current step for up to this many runs in a row while that step "
                 "has work, saving its 10-minute set-ups; then it chooses by priority again", "litho chooses by "
                 "priority before every run"),
    "lookahead": ("Look-ahead", "Release only enough lots to cover the orders that arrive within this many shifts, "
                  "net of finished stock and lots already in the line (a base-stock rule)", "no limit from it"),
    "wip_cap": ("WIP cap", "Never more than this many lots in the line at once (CONWIP)", "no limit from it"),
    "release_qty": ("Release quantity", "At most this many lots released in a shift; unused allowance carries over "
                    "(the release-plan rule of the earlier phases RQ and RO)", "no limit from it"),
}
UNITS = {"priority": "", "min_batch": " lots", "campaign": " runs", "lookahead": " shifts", "wip_cap": " lots",
         "release_qty": " lots per shift"}
PRESET_TEXT = {
    "A0": "one rule of the 768 used in Steps 0–0f",
    "A1": "as A0, but priority set separately for each tool group, and A2's release point",
    "A2": "priority for each machine, minimum batch for each furnace, more campaign lengths, two more look-aheads and a "
          "release quantity per shift",
    "B": "design B, how many lots to release this shift, plus one of the 12 dispatch rules (no gate)",
    "release_only": "the release gate alone (dispatch stays at the base rule)",
    "dispatch_only": "dispatch alone (the release gate stays at the base rule)",
}
PRESET_TITLE = {"A0": "A0", "A1": "A1", "A2": "A2", "B": "B", "release_only": "Release only",
                "dispatch_only": "Dispatch only"}


def fmt_opts(opts) -> str:
    return ", ".join("off" if o is None else str(o) for o in opts)


def opts_text(setting: str, opts) -> str:
    """Options in words: 'lbfs or fbfs', '1, 2 or 3 lots', '0 to 10 lots per shift'."""
    xs = ["off" if o is None else str(o) for o in opts]
    ints = [o for o in opts if isinstance(o, int)]
    if setting == "release_qty" and len(ints) == len(opts) > 3 and ints == list(range(ints[0], ints[-1] + 1)):
        return f"{ints[0]} to {ints[-1]}{UNITS[setting]}"
    words = xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " or " + xs[-1]
    return words + UNITS[setting]


def and_list(xs: List[str]) -> str:
    xs = list(xs)
    if not xs:
        return ""
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def rule_words(name: str) -> Dict[str, str]:
    """A rule name in words, one entry per setting."""
    v = base_values(name)
    return {"priority": v["priority"], "min_batch": f"{v['min_batch']}",
            "campaign": "off" if v["campaign"] is None else f"{v['campaign']} runs",
            "lookahead": "off" if v["lookahead"] is None else f"{v['lookahead']:g} shifts",
            "wip_cap": "off" if v["wip_cap"] is None else f"{v['wip_cap']} lots"}


def catalogue(sp, name: str) -> Dict[str, Any]:
    """A choice level in readable form: every head with its options, the sum and product, what stays fixed."""
    c = preset(sp, name, base="fbfs-mb2-camp6-L14")
    heads = []
    for h in c.heads:
        ms = [sp.machines[m] for m in h.machines]
        if h.setting not in MACHINE_SETTINGS:
            where = "the release point"
        elif len(ms) == 1:
            where = f"machine {ms[0]}"
        else:
            where = f"{and_list(ms)} (one value shared)"
        heads.append({"label": h.label, "setting": SETTING_TEXT[h.setting][0], "where": where,
                      "options": opts_text(h.setting, h.options), "count": len(h.options)})
    off, at_base = [], []
    for s in SETTINGS:
        if s in {k.setting for k in c.knobs}:
            continue
        nm = SETTING_TEXT[s][0]
        nm = nm if nm.startswith("WIP") else nm[0].lower() + nm[1:]
        (off if s == "release_qty" or (name == "B" and s in ("lookahead", "wip_cap")) else at_base).append(nm)
    fixed = ([f"{and_list(at_base)} at the base rule's values"] if at_base else []) + \
        ([f"{and_list(off)} off"] if off else [])
    sizes = [h["count"] for h in heads]
    return {"name": name, "title": PRESET_TITLE[name], "what": PRESET_TEXT[name], "heads": len(heads),
            "outputs": c.n_outputs, "combinations": c.n_choices, "head_list": heads, "fixed": fixed,
            "sum_expr": " + ".join(map(str, sizes)), "prod_expr": " × ".join(map(str, sizes)),
            "chooses": [h["label"] for h in heads], "options": {h["label"]: fmt_opts(o.options)
                                                               for h, o in zip(heads, c.heads)}}


def facts() -> Dict[str, Any]:
    env = AgentEnv("PEAK_120")
    sp, cfg = env.spec, env.cfg
    tick = int(cfg["tick_minutes"])
    week = 7 * 24 * 60 // tick
    groups = ["/".join(sp.machines[m] for m in g) for g in tool_groups(sp)]
    applies = {s: and_list([sp.machines[m] for m in applies_to(sp, s)]) or "release point" for s in SETTINGS}
    # the fab, from the config
    machines = []
    for m in sp.machines:
        mc = cfg["machines"][m]
        st = list(mc["steps"])
        su = cfg["setup_times"][m][st[0]][st[1]] * tick
        machines.append({"name": m, "type": mc["station"], "steps": [f"S{s}" for s in st], "batch": mc["max_batch"],
                         "minutes": {f"S{s}": cfg["steps"][s]["occupancy"] * tick for s in st},
                         "setup": su})
    route = [{"step": f"S{s}", "station": cfg["steps"][s]["station"], "machines": list(cfg["steps"][s]["machines"])}
             for s in sorted(cfg["steps"])]
    econ = cfg["econ"]
    wipw = [econ["wip_cost_per_step"][s] * week for s in sorted(econ["wip_cost_per_step"])]
    fab = {"machines": machines, "route": route, "tick": tick, "shift_h": sp.shift_ticks * tick // 60,
           "bottleneck_per_shift": cfg["anchors"]["bottleneck_lots_per_shift"],      # [T97], maintenance on
           "cap_week": MO.CAP_WEEK,                                                 # maintenance off (this study)
           "revenue": econ["revenue_per_lot"], "production": sum(econ["production_cost_per_step"].values()),
           "fg_week": econ["fg_holding_per_lot_tick"] * week, "backorder_week": econ["backorder_per_lot_tick"] * week,
           "wip_week": (min(wipw), max(wipw)), "warmup_shifts": cfg["demand"]["warmup_shifts"],
           "initial_fg": cfg["demand"]["initial_fg"]}
    d2 = inspect.signature(AgentEnv.__init__).parameters["d2"].default
    fab["d2"] = {"per_week": d2[0], "lo_h": d2[1] / 2, "hi_h": 1.5 * d2[1]}
    # the 11 test patterns and their best fixed rules (phase RO)
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    patterns = [{"name": P, "weekly": list(DEMAND_PATTERNS[P]), "total": sum(DEMAND_PATTERNS[P]), "rule": v["rule"],
                 **rule_words(v["rule"])} for P, v in ro.items()]
    presets = [catalogue(sp, n) for n in PRESETS]
    t = Timing()
    gate = json.loads((RUNS_DIR / ENV_GATE_RUN / "metrics.json").read_text())
    s0f = None
    if STEP0F_RUN and (RUNS_DIR / STEP0F_RUN / "metrics.json").exists():
        s0f = json.loads((RUNS_DIR / STEP0F_RUN / "metrics.json").read_text())
    # the training and test months (months.py) and their gates
    mo = MO.describe()
    mo["gate_run"] = ER.MONTHS_GATE_RUN
    mo["gates"] = json.loads((RUNS_DIR / ER.MONTHS_GATE_RUN / "metrics.json").read_text()) if ER.MONTHS_GATE_RUN else None
    mo["T1"] = [{"pattern": m.pattern, "cond": m.cond, "seed": m.seed} for m in MO.test_sets()["T1"][:6]]
    # speed on each machine: the same commands on the GPU, the PC's CPU and the Mac (register 5.25)
    met = lambda r: json.loads((RUNS_DIR / r / "metrics.json").read_text())
    rows = lambda r: {x["B"]: x["ticks_per_s"] for x in met(r)["rows"]}
    gpu = rows(ER.PC1_RUNS["bench_gpu"])
    gpu.update({k: v for k, v in rows(ER.PC2_RUNS["sweep"]).items() if k not in gpu})
    dec = lambda r, a: float(np.median([x[a]["decision_s"] for x in met(r)["results"].values()]))
    wall = lambda r, a: float(np.median([x[a]["wall_s"] for x in met(r)["results"].values()]))
    warm = lambda r: [v["grid_warm_s"] for v in met(r)["cases"].values()]
    speed = {"gpu": gpu, "pc": rows(ER.PC1_RUNS["bench_cpu"]), "mac": rows(ER.MAC_CMP_RUNS["bench"]),
             "dec": {a: {"gpu": dec(ER.PC1_RUNS["env_gpu"], a), "pc": dec(ER.PC1_RUNS["env_cpu"], a),
                         "mac": dec(ER.MAC_CMP_RUNS["env"], a)} for a in ("RD", "R", "D")},
             "month_wall": {"gpu": wall(ER.PC1_RUNS["env_gpu"], "RD"), "mac": wall(ER.MAC_CMP_RUNS["env"], "RD")},
             "rules": {"gpu": warm(ER.PC1_RUNS["rules_gpu"]), "pc": warm(ER.PC1_RUNS["rules_cpu"]),
                       "mac": warm(ER.TIMING_RUN)},
             "runs": {**ER.PC1_RUNS, **{"sweep": ER.PC2_RUNS["sweep"]}, **{"mac_" + k: v for k, v in ER.MAC_CMP_RUNS.items()},
                      "rules_mac": ER.TIMING_RUN},
             "window_ticks": int((env.H - env.t_s))}
    return {"machines": list(sp.machines), "groups": groups, "applies": applies, "presets": presets, "fab": fab,
            "months": mo, "speed": speed,
            "patterns": patterns, "ro_run": RO_RUN,
            "timing": {"every_shifts": t.every_shifts, "on_events": t.on_events, "latency_ticks": t.latency_ticks},
            "tick_minutes": tick, "shift_ticks": int(sp.shift_ticks),
            "shifts": (env.H - env.t_s) // sp.shift_ticks, "obs_names": env.obs_names,
            "gate_run": ENV_GATE_RUN, "gates": gate["gates"], "gates_passed": gate["passed"],
            "gates_total": gate["total"], "step0f_run": STEP0F_RUN, "step0f": s0f}


def terms(F: Dict[str, Any]) -> List[List[str]]:
    """The glossary, in reading order. Shared with the study page."""
    f = F["fab"]
    S, tick = F["shift_ticks"], F["tick_minutes"]
    E = next(m for m in f["machines"] if m["setup"])
    return [
        ["Lot", "A batch of wafers that moves through the line together. Everything is counted in lots."],
        ["Tick, shift, month", f"The simulator moves in {tick}-minute ticks. A shift is {f['shift_h']} hours ({S} "
                               f"ticks). The agent runs one month: the four scored weeks, {F['shifts']} shifts."],
        ["Step (S1–S6), buffer", "The six process steps every lot goes through, in order. Lots waiting for a step sit "
                                 "in that step's buffer."],
        ["Tool group", f"Machines that do the same steps: {', '.join(F['groups'])}."],
        ["Release", f"Starting a new lot: raw material enters step S1 on furnace A or B. Too early costs waiting and "
                    f"holding; too late costs backorders."],
        ["Dispatch", "Choosing what a free machine does next: which step's lots, and for a furnace how many."],
        ["Dispatching rule", "A fixed recipe for both decisions, applied at every tick: its six settings are below. The "
                             "agent never schedules single lots; it chooses the rule's settings."],
        ["lbfs", "Last buffer first served: a machine with lots waiting for both of its steps serves the later step "
                 "first (S5 before S1 on A and B, S4 before S2 on C and D, S6 before S3 on E). It finishes lots "
                 "already in the line before starting new ones."],
        ["fbfs", "First buffer first served: the earlier step first. It keeps the front of the line fed."],
        ["Set-up", f"Litho ({E['name']}) loses {E['setup']} minutes whenever it switches between its two steps."],
        ["Campaign", "Running the same step several times in a row to avoid set-ups."],
        ["Base stock (look-ahead)", "Releasing just enough to cover known orders a set time ahead, counting stock and "
                                    "lots already in the line."],
        ["CONWIP (WIP cap)", "Constant work in process: a new lot may start only while fewer than a set number are in "
                             "the line."],
        ["Demand pattern", "How the month's orders are spread over the four weeks. Eleven test patterns, each with "
                           "the same total (listed under the fab)."],
        ["Best fixed rule (F)", "For each pattern, the one of the 768 rules that earns most when run unchanged for the "
                                "whole month (found in phase RO). It is the baseline, and the base rule that fixes "
                                "every setting the agent is not given."],
        ["LP bound", "An upper limit on profit from a relaxed model: no schedule can beat it. Gains are reported as a "
                     "percentage of it."],
        ["Enumeration (rolling re-selection)", "At each decision, simulate every choice from the current state to the "
                                               "month's end and take the most profitable. With no foresight it assumes "
                                               "no further breakdowns. It is the agent's teacher and its yardstick."],
        ["CP-SAT", "Google's exact solver; it schedules every lot. A strong but slow comparator."],
        ["Head", "One independent choice the agent makes, like one drop-down menu: one setting, for one machine, one "
                 "tool group, all machines, or the release point."],
        ["Choice level", "A named set of heads, ready to use: A0, A1, A2, B, release only, dispatch only."],
        ["Dial A, dial B", "The paper's two ways to grow the problem. Dial A gives the agent more choices on the same "
                           "fab (A0, then A1, then A2). Dial B makes the fab bigger (coupled copies of it)."],
        ["Design B", "An alternative to the release gate: the agent says how many lots to release this shift, plus "
                     "one of the 12 dispatch rules."],
        ["Steps 0–0f", "Measurements made before training, each pre-registered (predictions and decision rules "
                       "written before the run): is choosing the rule worth anything, when, and (0f) which half of "
                       "the choice matters."],
        ["Load (utilisation)", f"A month's orders as a share of what the fab can make: {F['months']['cap_week']} lots "
                               f"a week, {F['months']['cap_month']} a month, is 100%."],
        ["Shape family", "A way of splitting a month's orders over its four weeks (uniform, ramps, peaks, alternating, "
                         "hump, valley, spike, random), each at a mild, strong and extreme setting."],
        ["Held-out family", "A shape the agent never trains on (the single spike), kept to test whether what it "
                            "learned carries over to something new."],
        ["Training, validation, test", "Training months teach the agent; a fixed validation set picks which saved "
                                       "version to keep; the test sets are run once, at the end, and never used "
                                       "for any choice before that."],
        ["Teacher logging", "Recording enumeration's score for every choice at every decision of many training "
                            "months: the data the agent first learns to imitate."],
        ["Imitation (warm start)", "Training the agent to reproduce the teacher's choices before it learns from "
                                   "rewards, so it does not start from random behaviour."],
        ["PPO", "Proximal policy optimisation: a standard reinforcement-learning method that improves the agent from "
                "the profit its choices earn, in small, safe steps."],
        ["Regret", "At one decision, how much less the agent's choice is worth than the best choice, as scored by "
                   "enumeration from that same state."],
    ]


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
    "E10": "Demand per fab: giving each fab its own orders and order book changes nothing when they are all the same",
    "E11": "Each fab's warm-up, run together in one batch, equals that pattern's own warm-up",
    "E12": "A batch of fabs running different scenarios: each fab behaves exactly as its scenario run alone",
    "E13": "Enumeration on one fab of a mixed batch scores exactly as on its scenario alone",
    "E14": "Giving fabs each other's orders is caught",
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
        elif gid == "E10":
            cases = [x for x in g if "per-row == shared" in x["gate"]]
            mid = sum("announced at shift 0)" not in x["gate"] for x in cases)
            ev = (f"{len(cases)} scenarios ({mid} with an order change announced mid-month) × 64 random settings and "
                  f"64 scored choices: fab and rule state equal")
        elif gid == "E11":
            ev = g[0]["detail"]
        elif gid == "E12":
            ev = (g[0]["gate"].split("(", 1)[1].rstrip(")") + "; reference simulator: "
                  + g[-1]["detail"].replace("max |tensor - reference|", "largest difference"))
        elif gid == "E13":
            ev = g[0]["gate"].split("(", 1)[1].rstrip(")")
        else:
            ev = "caught" if ok == len(g) else "not caught"
        rows.append([gid, text, f"{ok} of {len(g)}", ev])
    return rows


def sections(F: Dict[str, Any]) -> Dict[str, str]:
    """The document, one markdown string per section (keys in order)."""
    P = {p["name"]: p for p in F["presets"]}
    a0, a1, a2 = P["A0"], P["A1"], P["A2"]
    S, tick = F["shift_ticks"], F["tick_minutes"]
    f = F["fab"]
    out: Dict[str, str] = {}
    done = F["step0f"] and "rows" in F["step0f"]

    out["summary"] = f"""## Summary

This project trains a reinforcement-learning (RL) agent to run a small simulated wafer fab, Intel's **Mini-Fab**, for a
month at a time while machines break down and orders change. The agent does not schedule individual lots. At each
decision it sets a **dispatching rule**, a recipe the fab then follows every {tick} minutes: which step each machine
serves first, how full the furnaces must be, how long litho stays on one step, and how many new lots to start.

This document describes the **environment**: the simulated fab the agent acts in, built and checked on 2026-12-09.
Three things about the agent are settings rather than code: **what** it chooses (which of the rule's six settings,
from which options), **where** each choice applies (all machines, each tool group, or each machine), and **when** it
chooses (every shift, and right after a breakdown, a repair or an order change, with its thinking time charged as fab
time). The choice levels the paper needs, from the {a0['combinations']} rules of the first measurements (level A0) up
to {a2['combinations']:,} combinations (level A2), are ready-made settings of the same code. All {F['gates_total']}
checks pass. The first measurement made with it, Step 0f, {('is done: ' + F['step0f']['SF-R1']['outcome'] + '.')
if done else 'is running.'}

New to the project? Read **The fab in brief** and **Terms** first; everything after builds on them."""

    mrows = []
    for m in f["machines"]:
        mins = ", ".join(f"{s}: {v} min" for s, v in m["minutes"].items())
        mrows.append([f"**{m['name']}**", m["type"], " and ".join(m["steps"]),
                      f"up to {m['batch']}" if m["batch"] > 1 else "1", mins,
                      f"{m['setup']} min to switch between {' and '.join(m['steps'])}" if m["setup"] else "none"])
    route = " → ".join(f"{r['step']} {r['station']} ({' or '.join(r['machines'])})" for r in f["route"]) + " → shipped"
    prow = [[p["name"], " / ".join(map(str, p["weekly"])), p["total"], f"`{p['rule']}`"] for p in F["patterns"]]
    lo, hi = f["wip_week"]
    profit = (f"> Profit = revenue (${f['revenue']:.0f} per lot shipped) − production (${f['production']:.0f} per lot) − "
              f"waiting (${lo:.2f} to ${hi:.2f} per lot per week, by step) − finished-goods holding "
              f"(${f['fg_week']:.2f} per lot per week) − backorders (${f['backorder_week']:.2f} per late lot per week)")
    out["fab"] = f"""## The fab in brief

**Machines.** The Mini-Fab has five machines in three tool groups. Two diffusion furnaces (**A**, **B**) bake up to 3
lots at once; two implanters (**C**, **D**) and one lithography stepper (**E**, "litho") take one lot at a time. Litho
is the only machine of its kind and the bottleneck: with preventive maintenance off, as in this study, the line
finishes at most about {f['cap_week'] / 14:.1f} lots a shift, {f['cap_week']} a week ({f['bottleneck_per_shift']:.2f} a
shift with maintenance on, the benchmark's published figure).

{table(['Machine', 'Type', 'Steps it does', 'Lots per run', 'Machine busy per run', 'Set-up'], mrows)}

**Route.** Every lot goes through six steps, visiting each tool group twice (a *re-entrant* line):

{route}

So every machine serves two steps, one early and one late, and must keep choosing between new lots and nearly
finished ones. That choice is the rule's *priority* setting.

**The planning problem.** Orders for each week arrive at the start of the week and are due one week later. A run
scores four weeks. Before them, a fixed warm-up rule runs the fab for {f['warmup_shifts']} shifts, so every method
starts from the same half-full line with {f['initial_fg']} finished lots in stock. The score is profit:

{profit}

**Eleven test patterns** spread the same total demand differently over the four weeks. For each, the best fixed
rule F is the rule that earns most when kept all month; it is the baseline, and the base rule for the agent's choices
(how to read its name: **The {a0['combinations']} rules**).

{table(['Pattern', 'Lots ordered, weeks 1–4', 'Total', 'Best fixed rule F'], prow)}

**Disruptions** (one per scenario):

{table(['Code', 'What happens'], [
    ['D1', 'Implanters C and D break down: each runs 24 to 76 hours between failures; a repair takes 6 to 8 hours'],
    ['D2', f"Litho E has outages: about {f['d2']['per_week']:g} a week, each {f['d2']['lo_h']:g} to {f['d2']['hi_h']:g} "
           "hours"],
    ['Q1', "One week's order (week 2, 3 or 4) changes by 20 to 40%, up or down, announced 7 days ahead"],
    ['Q2', "One week's orders (week 3 or 4) arrive and fall due a week earlier, announced 7 days ahead"]])}

A breakdown lets the machine finish its current job first; nothing is scrapped. Steps 0b–0f used
{6 * len(F['patterns'])} scenarios: the {len(F['patterns'])} patterns × (D1 with two random seeds, D2 with two, Q1, Q2).
They are now the set T1-old; the agent's test sets are under **The months it trains and is tested on**."""

    out["terms"] = f"""## Terms

{table(['Term', 'Meaning'], [[f'**{a}**', b] for a, b in terms(F)])}"""

    rows = [[f"**{SETTING_TEXT[s][0]}**", F["applies"][s], SETTING_TEXT[s][1] + ("" if not SETTING_TEXT[s][2] else
            f". Off: {SETTING_TEXT[s][2]}")] for s in SETTINGS]
    out["what"] = f"""## What the agent decides

At each decision the agent sets the dispatching rule; the rule then runs the fab every {tick}-minute tick until the
next decision. The rule has six settings: three for **dispatch** (what free machines do) and three for **release**
(when new lots start).

{table(['Setting', 'Acts on', 'What it does'], rows)}

The release settings combine: a lot may start only when every release setting that is on allows it. Any setting the
agent is not given stays at the **base rule**, normally the pattern's best fixed rule F."""

    look = next(h for h in a0["head_list"] if h["label"] == "lookahead")
    cap = next(h for h in a0["head_list"] if h["label"] == "wip_cap")
    r768 = [[h["setting"], h["options"], h["count"]] for h in a0["head_list"]]
    ex = F["patterns"][0]
    exw = rule_words(ex["rule"])
    out["rules768"] = f"""## The {a0['combinations']} rules of Steps 0–0f (level A0)

The first measurements, and level A0, use one rule for the whole fab, with these options:

{table(['Setting', 'Options', 'Count'], r768)}

Every combination is one rule: {a0['prod_expr']} = **{a0['combinations']} rules**. The first three settings give the
{P['dispatch_only']['combinations']} dispatch rules; the last two give the {P['release_only']['combinations']} release
gates. Look-ahead "off" and WIP cap "off" together mean no gate: release whenever a furnace is free.

**How a rule is named.** `{ex['rule']}` reads: priority {exw['priority']}, minimum batch {exw['min_batch']}
(`mb`), litho campaign {exw['campaign']} (`camp`), look-ahead {exw['lookahead']} (`L`), WIP cap {exw['wip_cap']}
(`N`). A part that is missing is off (minimum batch 1). This is {ex['name']}'s best fixed rule."""

    out["heads"] = f"""## How the agent gives its answer: heads

Think of each setting the agent chooses as a drop-down menu; each menu is called a **head**. At level A0 there are
{a0['heads']} heads (the five settings in the table above); the agent picks one option in each.

- The agent's output has one score per option on every menu: {a0['sum_expr']} = **{a0['outputs']} outputs** at A0.
- Enumeration must try every combination of options: {a0['prod_expr']} = **{a0['combinations']}** at A0.

The first grows with the **sum** of the menu sizes, the second with their **product**. At A2 the agent has
{a2['outputs']} outputs while enumeration has {a2['combinations']:,} combinations to score. That gap is dial A's
argument: more choices barely change the agent's work but multiply enumeration's."""

    g = F["groups"]
    out["where"] = f"""## Where each choice applies: scope

A dispatch setting can be chosen at three scopes:

- **Whole fab**: one value for every machine the setting acts on (one head).
- **Tool group**: one value per group ({', '.join(g)}), so A and B share one, C and D share one, E has its own.
- **Machine**: one value per machine ({', '.join(F['machines'])}).

Release settings always have one value: the line has one release point.

For example, priority for the whole fab is one head with 2 options; per tool group it is {len(g)} heads
({' × '.join(['2'] * len(g))} = {2 ** len(g)} combinations); per machine, {len(F['machines'])} heads
({' × '.join(['2'] * len(F['machines']))} = {2 ** len(F['machines'])}). Minimum batch acts only on the furnaces
({F['applies']['min_batch']}) and campaign only on litho ({F['applies']['campaign']}), so per machine they have
{len(F['applies']['min_batch'].split(' and '))} heads and 1 head."""

    lv = [[f"**{p['title']}**", p["what"], p["heads"], p["outputs"], f"{p['combinations']:,}"] for p in F["presets"]]
    cat = []
    for p in F["presets"]:
        hr = [[h["setting"], h["where"], h["options"], h["count"]] for h in p["head_list"]]
        cat.append(f"""### {('Level ' + p['title']) if len(p['title']) <= 2 else p['title']}: {p['what']}

{table(['Head (setting)', 'For', 'Options', 'Count'], hr)}

{p['heads']} heads · outputs {p['sum_expr']} = {p['outputs']} · combinations {p['prod_expr']} =
{p['combinations']:,}. Fixed: {'; '.join(p['fixed']) or 'nothing'}.""")
    out["levels"] = f"""## The choice levels

Six levels are ready to use. Each is the base rule plus the heads listed; any of them can be changed, or a new one
made (see **How to change it**).

{table(['Level', 'The agent chooses', 'Heads', 'Outputs (sum)', 'Combinations (product)'], lv)}

**A0, A1, A2** are dial A's steps, used in parts 1 and 2 of the paper. **B** is design B (release quantities instead
of the gate). **Release only** and **dispatch only** are the two halves of A0, used by Step 0f.

""" + "\n\n".join(cat)

    t = F["timing"]
    out["when"] = f"""## When it decides, and how long it may think

- **Every n-th shift** (`every_shifts`, default {t['every_shifts']}): a decision at the start of every
  {S * tick // 60}-hour shift, {F['shifts']} a month.
- **Right after an event** (`on_events`, default {'on' if t['on_events'] else 'off'}): a machine goes down, a machine
  comes back up, or the order book changes.
- **Thinking time** (`latency_ticks`, default {t['latency_ticks']}): a decision takes effect this many {tick}-minute
  ticks later; the old settings keep running meanwhile, so slow methods pay in lost production. A fab still waiting
  for a decision when the next event comes skips that event."""

    names = F["obs_names"]
    out["sees"] = f"""## What it sees and what it is paid

**Observation** ({len(names)} numbers, scaled to roughly unit size: lots ÷ 10, ticks ÷ 144, orders ÷ 100): lots waiting at each of the six steps; finished goods,
backlog and lots in the line; for each machine whether it is busy and for how long, whether it is down and for how
long, and whether a failure is pending; litho's last step and how many runs it has made on it; orders due in each of
the next four weeks (as known at the time); how far into the month and into the shift.

**Reward:** the exact profit earned until the next decision (revenue minus production, waiting, finished-goods and
backorder costs). It is computed from integer counters, so an episode's rewards add up to its profit exactly."""

    out["change"] = """## How to change it

```python
from tensorfab.minifab.agent_env import AgentEnv, Timing
from tensorfab.minifab.choices import ChoiceSpace, Knob, preset

env = AgentEnv("PEAK_120", cond="D1", seed=0)          # pattern + disruption scenario (the default)

space = preset(env.spec, "A2", base="fbfs-mb2-camp6-L14")   # a ready-made level

space = ChoiceSpace(env.spec, [                        # or your own
    Knob("priority", ("lbfs", "fbfs"), scope="group"), # one head per tool group
    Knob("wip_cap", (None, 9, 12, 18)),                # one head, release point
    Knob("release_qty", tuple(range(0, 11))),          # lots per shift
], base="fbfs-mb2-camp6-L14")                          # everything else fixed here

timing = Timing(every_shifts=1, on_events=True, latency_ticks=0)
es = env.reset(B=1024, space=space, timing=timing)     # 1,024 fabs side by side, all on the default scenario

scens = [env.scenario("SHAPE_PPLL", "Q1", 1),          # or one scenario per fab: a named pattern,
         env.scenario([70, 90, 110, 72], "D2", 3)]     # or any orders per week, with its own disruptions
es = env.reset(B=2, space=space, timing=timing, scenarios=scens)
while not es.done:
    actions = agent(env.observe(es))                   # one option index per head, per fab
    es, reward = env.step(es, actions)                 # only fabs due for a decision take theirs
```

Also available: `env.score(es, row, space.all_actions())` scores every combination from one fab's current state
(enumeration: the teacher and the yardstick); `env.reference_profit(es, row)` replays a fab in the separately written
reference simulator."""

    out["verified"] = f"""## What was verified

Run `{F['gate_run']}`: **{F['gates_passed']} of {F['gates_total']} checks passed**
(`python -m tensorfab.minifab.verify_env`, also part of `tensorfab.minifab.gates`). Profits are compared in dollars;
"fab state" means every integer the simulator carries (lots in every buffer and machine, counters, clocks).

{table(['Check', 'What it checks', 'Passed', 'Evidence'], gate_summary(F['gates']))}"""

    out["step0f"] = step0f_md(F)

    out["months"] = months_md(F)

    out["speed"] = speed_md(F)

    out["limits"] = """## Limits and next steps

- **Demand per fab is built** (checks E10–E14). Each fab in a batch can run its own scenario: its own orders, order
  book and announcement, breakdown script and warm-up. The training and test months are built too (checks M1–M9).
- **A fab that is still thinking skips an event** that happens meanwhile (matters only for slow methods).
- **Events are status changes**: a breakdown counts when the machine stops (after its current job), not when the
  fault first occurs.
- **Baselines on the test months are done** (stage 1; experiment register §5.27).
- **Next:** teacher logging (enumeration's score for every choice at every decision), imitation and the PPO learner on
  the RTX 4080 machine, and the dial A timing runs. Step 0f adds one: a teacher that plans for breakdowns."""

    out["files"] = """## Where the code is

| File | What it holds |
|---|---|
| `tensorfab/minifab/choices.py` | settings, knobs, scopes, heads, levels |
| `tensorfab/minifab/flexrule.py` | the rule that reads its settings per fab and machine; its reference twin |
| `tensorfab/minifab/agent_env.py` | the environment: timing, observation, reward, enumeration, reference replay |
| `tensorfab/minifab/verify_env.py` | the environment's checks |
| `tensorfab/minifab/months.py` | the training, validation and test months: load × shape |
| `tensorfab/minifab/verify_months.py` | the months' checks |
| `tensorfab/minifab/step0f.py` | Step 0f: release vs dispatch |
| `tensorfab/minifab/env_doc.py` | generates this document's numbers and tables |"""
    return out


def months_md(F: Dict[str, Any]) -> str:
    """The months the agent trains, is validated and is tested on (months.py)."""
    d = F["months"]
    pct = lambda v: "/".join(f"{x:g}" for x in v)
    fam = []
    for f, s in MO.FAMILIES.items():
        if f == MO.HELD_OUT:
            cells = ["40 in one week, 20 in the others", "55 / 15", "70 / 10"]
        elif f == "F1":
            cells = [pct(s["only"]), "–", "–"]
        else:
            cells = [pct(s["mild"]), pct(s["strong"]), pct(s["extreme"])]
        ex = d["example_92"][f]
        fam.append([f, d["family_names"][f]] + cells + [", ".join(map(str, ex))])
    fam.append(["F11", d["family_names"]["F11"], "Dirichlet, alpha " + ", ".join(f"{a:g}" for a in d["alphas"]) +
                " (smooth to spiky)", "", "", "drawn"])
    sz = d["sizes"]
    lt, lv = d["loads_train"], d["loads_val"]
    t1 = ", ".join(f"{c} seed {s}" for c, s in d["t1_conds"])
    sets = [
        ["Training", "a fresh stream", f"loads {lt[0]}–{lt[-1]}% in steps of 2 × families F1–F9 and F11 × settings × "
                                        "5 conditions", "learning"],
        ["Validation", str(sz["val"]), f"loads {lv[0]}, {lv[1]}, …, {lv[-1]}% × 12 shapes (F1–F9 strong, 3 random), "
                                        "conditions in turn", "choosing which saved version to keep"],
        ["T1", str(sz["T1"]), f"the 11 test patterns × 6 conditions with fresh seeds ({t1})", "the main test"],
        ["T1-old", str(sz["T1-old"]), "the same with the seeds of Steps 0b–0f", "continuity only, reported apart"],
        ["T2", str(sz["T2"]), f"loads {', '.join(map(str, d['loads_t2']))}% × F1–F9 strong × 5 conditions",
         "loads between the training levels"],
        ["T3", str(sz["T3"]), f"the single spike (4 weeks × 3 settings) × loads {', '.join(map(str, d['loads_t3']))}% "
                              "× 5 conditions", "a shape never trained on"],
        ["T4", str(sz["T4"]), f"loads {' and '.join(map(str, d['loads_t4']))}% × F1–F9 strong, no disruption",
         "outside the training range"],
    ]
    g = d.get("gates")
    gates = ""
    if g:
        rows = [[x["gate"].split(" ", 1)[0], x["gate"].split(" ", 1)[1], "passed" if x["pass"] else "**failed**",
                 x["detail"]] for x in g["gates"]]
        gates = f"""

**Checked** (run `{d['gate_run']}`, `python -m tensorfab.minifab.verify_months`): **{g['passed']} of {g['total']}
checks passed**.

{table(['Check', 'What it checks', 'Result', 'Evidence'], rows)}"""
    return f"""## The months it trains and is tested on

Every month is four weekly orders, described by two things: its **load**, how busy it is, and its **shape**, how its
orders are split over the weeks. Holding every month at the test patterns' 342 lots would fix the load at about 92%;
the agent has to learn to run a half-empty fab, a full one and an overloaded one, so both vary.

**Load.** What the fab can make is the raw material delivered each week, {d['cap_week']} lots (litho's ceiling with
maintenance off, rounded down to whole furnace batches): {d['cap_month']} lots a month is 100%. A month at load u has
round(u × {d['cap_month']}) lots. Training uses {len(lt)} loads, {lt[0]}%, {lt[1]}%, …, {lt[-1]}%. Above 100% some
orders must be late however the fab is run, so the agent also learns which to let slip.

**Shape.** Each family gives the four weeks' shares of the month, at three settings. The last column is the strong
setting at 92% load (342 lots), for comparison with the test patterns:

{table(['Family', 'Shape', 'Mild, %', 'Strong, %', 'Extreme, %', 'Lots per week at 92%'], fam)}

Weekly orders are rounded so that the four weeks add up to the month's total exactly.

**What the agent never trains on.** The single spike (F10) is held out of training and validation entirely: a random
training shape that comes within L1 distance {d['radius']:g} of any spike shape is drawn again, and the named families
are all further away. A training month whose weekly orders equal one of the eleven test patterns exactly is drawn
again too (the mild late peak at 92% is PEAK_110), so those patterns are never trained on.

**Warm-up.** Each month starts from a fab warmed for {F['fab']['warmup_shifts']} shifts at the month's average weekly
orders, capped at {d['cap_week']} lots a week, so a month above 100% does not flood the line before it starts.

**Disruptions.** Each month gets one condition: none, implant breakdowns (D1), litho outages (D2), an order change
(Q1) or orders pulled in (Q2), drawn by the generator of Steps 0b–0f. Seeds never overlap between sets: test
{d['seeds']['test']}, validation {d['seeds']['val']}, training {d['seeds']['train']}.

**The sets.**

{table(['Set', 'Months', 'What is in it', 'Used for'], sets)}{gates}

```python
from tensorfab.minifab.months import training_months, validation_set, test_sets
batch = training_months(np.random.default_rng(0), 1024)        # 1,024 training months, one per fab
es = env.reset(1024, space, timing, scenarios=[m.scenario(env) for m in batch])
```"""


def speed_md(F: Dict[str, Any]) -> str:
    """Speed on each machine: the same commands on the GPU, the PC's CPU and the Mac."""
    s = F["speed"]
    g, p, m = s["gpu"], s["pc"], s["mac"]
    f = lambda d, B: f"{d[B] / 1e6:.2f}" if B in d else "–"
    ratio = lambda x: f"{x:.1f}×" if x >= 1 else f"{x:.2f}×"
    rows = [[f"{B:,}", f(g, B), f(p, B), f(m, B), ratio(g[B] / m[B]) if B in m else ""] for B in sorted(g)]
    gb, mb = max(g, key=g.get), max(m, key=m.get)
    d = s["dec"]
    drows = [[n, f"{d[a]['gpu']:.2f} s", f"{d[a]['pc']:.2f} s", f"{d[a]['mac']:.2f} s", ratio(d[a]["mac"] / d[a]["gpu"])]
             for a, n in (("RD", "all 768 (level A0)"), ("R", "release only, 64"), ("D", "dispatch only, 12"))]
    W = s["window_ticks"]
    r = s["rules"]
    R = s["runs"]
    above = sorted(b for b in g if b > gb)
    drop = (f"at {above[0]:,} fabs its speed falls to {g[above[0]] / g[gb]:.0%} of its best, and to "
            f"{g[above[-1]] / g[gb]:.0%} at {above[-1]:,}") if above else ""
    return f"""## Speed on each machine

The same commands, run alone, on the PC's RTX 4080 (GPU), the same PC's processor (CPU) and the Mac's M5 Pro (CPU).
Simulator speed is counted in **fab-ticks a second**: one fab-tick is one copy of the Mini-Fab advanced by one
5-minute tick, so 10,000 fabs simulated together for one tick are 10,000 fab-ticks. The benchmark is the bare
simulator: every fab runs one dispatching rule (last step first, full batches) at a constant release rate for 300
shifts, with no demand months, breakdowns or agent decisions, so it is the simulator's ceiling, not the speed of
training. In the table, M/s is million fab-ticks a second (runs `{R['bench_gpu']}`, `{R['bench_cpu']}`, `{R['sweep']}`,
`{R['mac_bench']}`):

{table(['Fabs at once', 'GPU, M/s', 'PC CPU, M/s', 'Mac CPU, M/s', 'GPU speed ÷ Mac speed'], rows)}

At its best the GPU runs {g[gb] / m[mb]:.0f} times the Mac's best ({g[gb] / 1e6:.1f} against {m[mb] / 1e6:.2f} million,
at {gb:,} and {mb:,} fabs), and {g[gb] / m[gb]:.0f} times the Mac at the same {gb:,} fabs. A four-week month is {W:,}
ticks, so the GPU's best is about {g[gb] / W * 3600 / 1e6:.0f} million four-week fab-months an hour against
{m[mb] / W * 3600 / 1e6:.1f} million on the Mac. With few fabs at once the GPU is slower; {drop}. Training adds the
agent's own work on both machines, so its gain will be smaller and is measured when the learner is built.

**Enumeration: average time per decision** over one month of rolling re-selection (one month of uniform orders with
implant breakdowns, a decision every shift; decisions late in the month simulate less of it and are quicker; runs
`{R['env_gpu']}`, `{R['env_cpu']}`, `{R['mac_env']}`):

{table(['Choices scored', 'GPU', 'PC CPU', 'Mac CPU', 'GPU speed ÷ Mac speed'], drows)}

768 choices are too few fabs for the GPU to pull ahead far; a whole month of rolling enumeration took
{s['month_wall']['gpu']:.0f} s on the GPU and {s['month_wall']['mac']:.0f} s on the Mac. Scoring many months' decisions
in one batch (possible now that each fab can run its own month) is how the baselines filled the GPU, and how the teacher logging will.
The older 768-rule search, which runs twelve small batches one after another, took {min(r['gpu']):.1f}–{max(r['gpu']):.1f} s
on the GPU and {min(r['mac']):.1f}–{max(r['mac']):.1f} s on the Mac: small jobs stay on the Mac."""


def step0f_md(F: Dict[str, Any]) -> str:
    m = F["step0f"]
    head = """## Step 0f: which half of the decision matters, release or dispatch?

**Question.** Switching the rule every shift earns more than keeping the best fixed rule F all month (the earlier
Steps 0b and 0c showed this). How much of that gain comes from switching the release settings, and how much from
switching dispatch? The answer decides whether release choices grow with dial A.

**Method.** Enumeration re-picks the rule at every shift start (no foresight) on the 66 test scenarios, three ways,
with everything not chosen fixed at F: **R** switches only the release gate (the 64 gates: level *release only*),
**D** only dispatch (the 12 dispatch rules: *dispatch only*), **RD** both (the 768 rules: A0). An arm's **share** is
its gain over F divided by RD's gain over F. Predictions and the
decision rule were written in the plan (§3.5.13) before the run: if R gets at least half of RD's gain, releases grow
with dial A and design B becomes a level in the paper's second part; below a quarter, releases stay at the 64 gates;
in between, design B is tested once."""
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
    dz = lambda x: "exactly" if x == 0 else f"to within ${x:.0e}"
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

Controls: RD reproduces Step 0c's results on {c['SF-C1_n']} scenarios {dz(c['SF-C1_worst'])}; every schedule
replays in the reference simulator {dz(c['SF-C2_worst'])}; F reproduces Step 0b's on {c['SF-C3_n']}
{dz(c['SF-C3_worst'])}."""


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
    return unwrap("# Agent training: environment, months and speed\n\n" + "\n\n".join(sections(F).values())) + "\n"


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
