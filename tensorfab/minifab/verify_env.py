"""
verify_env — gates for the agent environment (choices.py, flexrule.py, agent_env.py; plan §3.5.13).

  E1  choice spaces       preset sizes (A0 768, A1 46,080, A2 1,382,400, B 132, release_only 64, dispatch_only 12); A0's
                          order is Steps 0-0e's rule order; decode(action_for(rule)) is the rule
  E2  same as the old     FlexRule with each of the 768 rules as data == the 12 compiled DispatchRules x 64 gates,
      rules               every integer of the final fab state, no disruptions (2 patterns)
  E3  same under          ... and == disrupt.DisruptedRule under D1 and D2 scripts (768 rules each)
      disruptions
  E4  thinking time       a decision with latency L == the old rule chained with the new one from tick t + L;
                          and latency does change the outcome in some case (the check can fail)
  E5  release plans       release_qty per shift == phase RQ's QuotaRule on the same integer plan (both spreads)
  E6  Step 0c, exactly    the environment replays Step 0c's 44 rule sequences: profit == logged MPC (and F) to 1e-6
  E7  tensor == reference random per-machine settings, release quantities, events, latency, every disruption
                          condition: the environment's profit == the reference simulator's (FlexPolicy), to 1e-6
  E8  events              decisions fire right after each failure and repair end the reference logs, and at the
                          order-book change
  E9  mutation            a deliberately wrong reference twin (one priority for every machine) is caught by E7's check
  E10 demand per row:     the per-row path (orders in the fab state, order book in the rule state) == the shared path,
      same as shared      every integer of the fab and rule state, scenarios with a mid-month announcement
  E11 warm-up per row     batched warm-ups, one rate per row == each pattern's own `Problem.open_state`, every integer
  E12 mixed batch         a batch whose rows run different scenarios (named and custom patterns, D1, D2, Q1, Q2), random
                          choices, events, thinking time: each row == its scenario run alone (decision ticks, every
                          observation, every integer of the final state, profit) and == the reference simulator
  E13 enumeration per row `score` on a mixed-batch row == on its scenario alone, before and after an announcement
  E14 mutation            rows given each other's orders are caught by E12's comparison

    python -m tensorfab.minifab.verify_env            # all, logged as a run (~5 min on the Mac)
    python -m tensorfab.minifab.verify_env --quick    # fewer cases
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Any, Dict, List

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab import cpsat  # noqa: E402
from tensorfab.logbook import RUNS_DIR, Run  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing  # noqa: E402
from tensorfab.minifab.choices import ChoiceSpace, Knob, PRIORITIES, preset  # noqa: E402
from tensorfab.minifab.demand import tile_state  # noqa: E402
from tensorfab.minifab.demand_probe import DISPATCH_FULL  # noqa: E402
from tensorfab.minifab.disrupt import DisruptedRule, with_book  # noqa: E402
from tensorfab.minifab.flexrule import decide  # noqa: E402
from tensorfab.minifab.policies import BIG, DispatchRule, QuotaRule, make_rule  # noqa: E402
from tensorfab.minifab.release import allowed_table  # noqa: E402
from tensorfab.minifab.step0 import NAMES  # noqa: E402

STEP0C_RUN = "20261206-031055_minifab_step0c"
TOL = 1e-6
FULL = [Knob("priority", PRIORITIES, "machine"), Knob("min_batch", (1, 2, 3), "machine"),
        Knob("campaign", (None, 2, 6, 12), "machine"), Knob("lookahead", (None, 0, 7, 21)),
        Knob("wip_cap", (None, 9, 15, 36)), Knob("release_qty", (None, 0, 3, 5, 7, 9))]


class Gates:
    def __init__(self, log):
        self.log, self.n, self.ok, self.rows = log, 0, 0, []

    def check(self, name: str, passed: bool, detail: str = ""):
        self.n += 1
        self.ok += bool(passed)
        self.rows.append({"gate": name, "pass": bool(passed), "detail": detail})
        self.log(f"  [{'PASS' if passed else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


def states_equal(a, b) -> bool:
    """Every simulator field equal (the per-row scenario data `dem` is input, not state)."""
    return all(np.array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f))) for f in a._fields if f != "dem")


def trees_equal(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def run_flex(env: AgentEnv, settings, trig=None, rep=None):
    """FlexRule with fixed settings per row over the whole window."""
    B = np.asarray(settings.priority).shape[0]
    tr = np.broadcast_to(env.trig if trig is None else trig, (B,) + env.trig.shape)
    rp = np.broadcast_to(env.rep if rep is None else rep, (B,) + env.rep.shape)
    p = env.rule.init(env.fab, B, env.t_s, settings, tr, rp)
    s, p, _ = env._advance(False, False)(tile_state(env.open1, B), p, jnp.int32(env.t_s), jnp.int32(env.H))
    return s, p


def grid_rules(env: AgentEnv):
    S = env.S
    from tensorfab.minifab.choices import CAPS, LOOK_SHIFTS
    gates = [(L, N) for L in LOOK_SHIFTS for N in CAPS]
    la = np.array([-1 if L is None else L * S for L, _ in gates], dtype=np.int32)
    cap = np.array([BIG if N is None else N for _, N in gates], dtype=np.int32)
    return [with_book(DispatchRule(env.spec, pr, mb, camp, lookahead=la, wip_cap=cap), env.books[1])
            for pr, mb, camp in DISPATCH_FULL]


def seg_runner(env: AgentEnv, rule):
    fab, rel = env.fab, jnp.asarray(env.fab.releases_for())

    def run(s, p, a, b):
        def body(carry, t):
            s, p = carry
            s = fab.prepare(s, t, rel[t])
            act, p = rule(fab, s, p)
            s = fab.start(s, act)
            s = fab.accrue(s, t)
            return (fab.shift(s), p), None
        (s, p), _ = jax.lax.scan(body, (s, p), jnp.arange(a, b, dtype=jnp.int32))
        return s, p
    return run


# ---------------------------------------------------------------------------------------------------------------------
def e1(g: Gates):
    env = AgentEnv("PEAK_120")
    want = {"A0": 768, "A1": 46080, "A2": 1382400, "B": 132, "release_only": 64, "dispatch_only": 12}
    got = {n: preset(env.spec, n, base="fbfs-mb2-camp6-L14").n_choices for n in want}
    g.check("E1 preset sizes", got == want, json.dumps(got))
    a0 = preset(env.spec, "A0")
    dec = a0.decode(a0.all_actions())
    ok = True
    for i in range(0, 768, 37):
        one = a0.decode(a0.action_for(NAMES[i]))
        ok &= all(np.array_equal(np.asarray(x)[i], np.asarray(y)[0]) for x, y in zip(dec, one))
    g.check("E1 A0 order = Steps 0-0e rule order", ok, "every 37th of 768 rules")
    sp = ChoiceSpace(env.spec, FULL)
    g.check("E1 per-machine space", sp.sizes == (2,) * 5 + (3, 3) + (4,) + (4, 4, 6) and sp.n_heads == 11,
            f"heads {[h.label for h in sp.heads]}")


def e2_e3(g: Gates, patterns, conds):
    a0_cache = {}
    for P in patterns:
        for cond, seed in [("none", 0)] + conds:
            env = AgentEnv(P, cond=cond, seed=seed)
            a0 = a0_cache.setdefault(P, preset(env.spec, "A0"))
            s_f, _ = run_flex(env, a0.decode(a0.all_actions()))
            outs = []
            for r in grid_rules(env):
                if cond == "none":
                    p0 = r.init(env.fab, 64, t0=env.t_s)
                    rr = r
                else:
                    rr = DisruptedRule(r, env.kinds)
                    p0 = rr.init(env.fab, 64, env.t_s, env.trig, env.rep)
                outs.append(seg_runner(env, rr)(tile_state(env.open1, 64), p0, env.t_s, env.H)[0])
            s_old = jax.tree_util.tree_map(lambda *x: jnp.concatenate(x, axis=0), *outs)
            same = states_equal(s_f, s_old)
            dp = float(np.max(np.abs(env.profit_of(s_f) - env.profit_of(s_old))))
            g.check(f"E{'2' if cond == 'none' else '3'} {P} {cond}{'' if cond == 'none' else f' seed {seed}'}: "
                    "768 rules as data == compiled", same, f"all state integers equal; max profit diff {dp:.1e}")


def e4(g: Gates, cases):
    seen: Dict[tuple, float] = {}
    for P, cond, x, y, L in cases:
        env = AgentEnv(P, cond=cond, seed=0)
        a0 = preset(env.spec, "A0", base=x)
        p = env.rule.init(env.fab, 1, env.t_s, a0.base_settings(1), env.trig[None], env.rep[None])
        t_dec = env.t_s + 3 * env.S
        adv = env._advance(False, False)
        s, p, _ = adv(env.open1, p, jnp.int32(env.t_s), jnp.int32(t_dec))
        p = decide(p, np.ones(1, bool), a0.decode(a0.action_for(y)), L)
        s, p, _ = adv(s, p, jnp.int32(t_dec), jnp.int32(env.H))
        rx, ry = (DisruptedRule(with_book(make_rule(env.spec, n), env.books[1]), env.kinds) for n in (x, y))
        po = rx.init(env.fab, 1, env.t_s, env.trig, env.rep)
        so, po = seg_runner(env, rx)(env.open1, po, env.t_s, t_dec + L)
        so, po = seg_runner(env, ry)(so, po, t_dec + L, env.H)
        g.check(f"E4 {P} {cond}: {x} -> {y}, latency {L} ticks", states_equal(s, so),
                f"profit {env.profit_of(s)[0]:.4f} vs {env.profit_of(so)[0]:.4f}")
        seen[(P, cond, x, y, L)] = float(env.profit_of(s)[0])
    # the check above can only fail if latency changes the outcome: show it does for some case
    differs = [k for k, v in seen.items() if k[4] > 0 and (k[:4] + (0,)) in seen and abs(v - seen[k[:4] + (0,)]) > 1e-6]
    g.check("E4 latency changes the outcome in at least one case (the check is sensitive)", bool(differs),
            f"{len(differs)} case(s)")


def e5(g: Gates, cases):
    rng = np.random.default_rng(5)
    for P, base, spread in cases:
        env = AgentEnv(P, release_spread=spread)
        sp = ChoiceSpace(env.spec, [Knob("release_qty", tuple(range(0, 11)))], base=base)
        nS = (env.H - env.t_s) // env.S
        q = rng.integers(3, 10, size=nS)
        es = env.reset(1, sp, Timing(every_shifts=1, on_events=False))
        k = 0
        while not es.done:
            es, _ = env.step(es, np.array([[q[k]]]))
            k += 1
        from minifab.policies import parse_rule_name
        bp = parse_rule_name(base)
        rule = QuotaRule(env.spec, allowed_table(q.astype(float), env.S, spread)[0], env.t_s,
                         priority=bp["priority"], min_batch=bp["min_batch"], e_campaign=bp["e_campaign"])
        s_q = env.pb.run_rule(rule, env.open1)
        g.check(f"E5 {P} {base} spread={spread}: plan of {nS} shifts == QuotaRule", states_equal(es.s, s_q),
                f"profit {env.profit(es)[0]:.4f} vs {env.profit_of(s_q)[0]:.4f}")


def e6(g: Gates, quick: bool):
    m = json.loads((RUNS_DIR / STEP0C_RUN / "metrics.json").read_text())["results"]
    keys = list(m)[::6] if quick else list(m)
    worst_mpc = worst_f = 0.0
    by_p: Dict[str, AgentEnv] = {}
    for key in keys:
        P, cond, sd = key.split("|")
        env = AgentEnv(P, cond=cond, seed=int(sd))
        a0 = preset(env.spec, "A0")
        seq = m[key]["seq"]
        es = env.reset(1, a0, Timing(every_shifts=1, on_events=False), record=False)
        k = 0
        while not es.done:
            es, _ = env.step(es, a0.action_for(seq[k])[None])
            k += 1
        worst_mpc = max(worst_mpc, abs(float(env.profit(es)[0]) - m[key]["MPC"]))
        es = env.reset(1, a0, Timing(every_shifts=56, on_events=False), record=False)
        es, _ = env.step(es, a0.action_for(_f_rule(P))[None])
        worst_f = max(worst_f, abs(float(env.profit(es)[0]) - m[key]["F"]))
    g.check(f"E6 Step 0c's rolling sequences replayed ({len(keys)} scenarios)", worst_mpc <= TOL,
            f"max |env - MPC| ${worst_mpc:.1e}")
    g.check(f"E6 Step 0c's fixed rule F ({len(keys)} scenarios)", worst_f <= TOL, f"max |env - F| ${worst_f:.1e}")


def _f_rule(P: str) -> str:
    from tensorfab.minifab.step0 import RO_RUN
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    return ro[P]["rule"]


def e7_e8_e9(g: Gates, n_cases: int):
    rng = np.random.default_rng(7)
    pats = ["ALTERNATING_92", "PEAK_120", "SHAPE_PPLL", "RANDOM_1", "PEAK_145"]
    conds = [("D1", 0), ("D2", 1), ("Q1", 0), ("Q2", 0), ("D1", 1)]
    worst, n_rows, mut_caught, ev_ok, ev_n = 0.0, 0, False, True, 0
    for c in range(n_cases):
        P, (cond, sd) = pats[c % len(pats)], conds[c % len(conds)]
        spread = ("start", "even")[c % 2]
        env = AgentEnv(P, cond=cond, seed=sd, release_spread=spread)
        sp = ChoiceSpace(env.spec, FULL, base="fbfs-mb2-L7")
        tm = Timing(every_shifts=int(rng.choice([1, 2])), on_events=True, latency_ticks=int(rng.choice([0, 3, 12])))
        B = 2
        trig = np.stack([env.trig, env.trig])
        rep = np.stack([env.rep, env.rep])
        if cond in ("D1", "D2"):                                     # row 1: another script of the same kind
            from tensorfab.minifab.step0b import scenario
            _, _, t2, r2, _ = scenario(P, cond, sd + 10, env.t_s, env.H, env.machines, 14 * env.S)
            trig[1], rep[1] = t2, r2
        es = env.reset(B, sp, tm, trig=trig, rep=rep)
        boundaries, due_ticks = set(), [set() for _ in range(B)]
        while not es.done:
            for b in np.flatnonzero(es.due):
                due_ticks[b].add(es.t)
            es, _ = env.step(es, sp.sample_actions(rng, B))
        prof = env.profit(es)
        for b in range(B):
            ref = env.reference_profit(es, b)
            worst = max(worst, abs(ref - float(prof[b])))
            n_rows += 1
            if not mut_caught:
                mut_caught = abs(env.reference_profit(es, b, mutate=True) - float(prof[b])) > TOL
        # E8 events: rerun row 0 with latency 0 so no event is lost while thinking
        if cond in ("D1", "D2", "Q1", "Q2"):
            tm0 = Timing(every_shifts=tm.every_shifts, on_events=True, latency_ticks=0)
            es = env.reset(1, sp, tm0)
            due = set()
            a = sp.sample_actions(rng, 1)
            while not es.done:
                if es.due[0]:
                    due.add(es.t)
                es, _ = env.step(es, a)
            pol = env.reference_policy(es, 0)
            cpsat.replay(env.cfg, pol)
            L = tm0.every_shifts * env.S
            bounds = {env.t_s + k * L for k in range((env.H - env.t_s) // L + 1)}
            want = set()
            for (t, _m, r, _i) in pol.log:
                want |= {t + 1, t + r}
            if env.t_s < env.ann < env.H:
                want.add(env.ann)
            want = {t for t in want if t < env.H} - bounds
            got = due - bounds
            ev_ok &= got == want
            ev_n += len(want)
    g.check(f"E7 tensor == reference, random choices ({n_rows} rows, {n_cases} scenarios, events on, latency 0/3/12)",
            worst <= TOL, f"max |tensor - reference| ${worst:.1e}")
    g.check(f"E8 decisions fire at every failure, repair end and order change ({ev_n} events)", ev_ok, "")
    g.check("E9 mutation (one priority for all machines in the reference) is caught", mut_caught, "")


# ---------------------------------------------------------------------------------------------------------------------
# demand per row
# ---------------------------------------------------------------------------------------------------------------------
TEST_PATTERNS = ["ALTERNATING_92", "PEAK_100", "PEAK_110", "PEAK_120", "PEAK_145", "SHAPE_LPLP", "SHAPE_LPPL",
                 "SHAPE_PPLL", "RANDOM_0", "RANDOM_1", "RANDOM_2"]
CUSTOM = [[70, 90, 110, 72], [120, 40, 100, 82]]


def _mid_seed(env: AgentEnv, pattern, cond: str) -> int:
    """The first seed whose order change is announced inside the window (so the book switches mid-run)."""
    for sd in range(50):
        if env.t_s < env.scenario(pattern, cond, sd).ann < env.H:
            return sd
    raise RuntimeError(f"no mid-window announcement for {pattern} {cond}")


def e10(g: Gates, quick: bool):
    base = AgentEnv("PEAK_120")
    cases = [("PEAK_120", "none", 0), ("ALTERNATING_92", "D1", 0)]
    cases += [("SHAPE_PPLL", "Q1", _mid_seed(base, "SHAPE_PPLL", "Q1")), ("PEAK_145", "Q2", _mid_seed(base, "PEAK_145", "Q2"))]
    if not quick:
        cases += [("RANDOM_1", "D2", 1), (CUSTOM[0], "Q1", _mid_seed(base, CUSTOM[0], "Q1"))]
    rng = np.random.default_rng(10)
    book_matters = []
    for P, cond, sd in cases:
        env = AgentEnv(P, cond=cond, seed=sd)
        sp = ChoiceSpace(env.spec, FULL, base="fbfs-mb2-L7")
        B = 64
        st = sp.decode(sp.sample_actions(rng, B))
        tr = np.broadcast_to(env.trig, (B,) + env.trig.shape)
        rp = np.broadcast_to(env.rep, (B,) + env.rep.shape)
        adv = env._advance(False, False)
        s0, p0, _ = adv(tile_state(env.open1, B), env.rule.init(env.fab, B, env.t_s, st, tr, rp), jnp.int32(env.t_s),
                        jnp.int32(env.H))
        dem, book = env.row_data([env.scen0] * B)
        s1, p1, _ = adv(env.open_states([env.scen0] * B)._replace(dem=dem),
                        env.rule.init(env.fab, B, env.t_s, st, tr, rp, book=book), jnp.int32(env.t_s), jnp.int32(env.H))
        ok = states_equal(s0, s1) and trees_equal(p0._replace(book=None), p1._replace(book=None))
        # enumeration at the window start, with and without foresight: per-row scoring (orders and book swapped to
        # the known ones before the announcement) == the shared path's (the known Problem and rule)
        es = env.reset(1, sp, Timing())
        es_d = replace(es, s=es.s._replace(dem=None), p=es.p._replace(book=None))
        A = sp.sample_actions(rng, 64)
        sc = {f: env.score(es, 0, A, foresight=f) for f in (False, True)}
        ok &= all(np.array_equal(sc[f], env.score(es_d, 0, A, foresight=f)) for f in (False, True))
        if env.ann > env.t_s:
            book_matters.append(not np.array_equal(sc[False], sc[True]))
        label = P if isinstance(P, str) else "custom " + str(P)
        g.check(f"E10 {label} {cond} seed {sd} (announced at shift {(env.ann - env.t_s) // env.S}): per-row == shared, "
                f"{B} random settings, and enumeration of 64 choices", ok,
                f"profit {env.profit_of(s1)[:2].round(4).tolist()}")
    g.check("E10 before an announcement, enumeration scores with the known orders (differs from foresight)",
            bool(book_matters) and all(book_matters), f"{sum(book_matters)}/{len(book_matters)} cases")


def e11(g: Gates, quick: bool):
    from minifab.config import make_demand_config
    from tensorfab.minifab.agent_env import WARMUP, _base_rate
    from tensorfab.minifab.demand import Problem
    env = AgentEnv("PEAK_120")
    pats = (TEST_PATTERNS[:4] if quick else TEST_PATTERNS) + CUSTOM
    opened = env.open_states([env.scenario(P) for P in pats])
    bad = []
    for j, P in enumerate(pats):
        ref = Problem(make_demand_config(P if isinstance(P, str) else list(P), warmup_shifts=WARMUP,
                                         warmup_rate=_base_rate(P))).open_state(1)
        if not states_equal(jax.tree_util.tree_map(lambda x: x[j:j + 1], opened), ref):
            bad.append(str(P))
    g.check(f"E11 warm-up per row: {len(pats)} rates in one batch == each pattern's own warm-up", not bad,
            "mismatch: " + ", ".join(bad) if bad else f"{len(pats)} patterns, {len(set(map(str, pats)))} rates")


def _mixed_cases(base: AgentEnv, quick: bool):
    c = [("ALTERNATING_92", "D1", 0), ("SHAPE_PPLL", "Q1", _mid_seed(base, "SHAPE_PPLL", "Q1")),
         (CUSTOM[1], "D2", 2), ("PEAK_145", "Q2", _mid_seed(base, "PEAK_145", "Q2"))]
    if not quick:
        c += [("PEAK_100", "none", 0), (CUSTOM[0], "Q1", _mid_seed(base, CUSTOM[0], "Q1")), ("RANDOM_1", "D2", 1),
              ("SHAPE_LPLP", "D1", 3)]
    return c


def e12_e13_e14(g: Gates, quick: bool):
    base = AgentEnv("PEAK_120")
    cases = _mixed_cases(base, quick)
    scens = [base.scenario(P, cond, sd) for P, cond, sd in cases]
    B = len(scens)
    sp = ChoiceSpace(base.spec, FULL, base="fbfs-mb2-L7")
    tm = Timing(every_shifts=1, on_events=True, latency_ticks=3)
    rng = np.random.default_rng(12)
    probe_ticks = (base.t_s + 2 * base.S, base.t_s + 40 * base.S)        # before / after the mid-month announcements
    probe_acts = sp.sample_actions(np.random.default_rng(13), 32)
    es = base.reset(B, sp, tm, scenarios=scens)
    dec = [[] for _ in range(B)]                                         # per row: (tick, action, observation)
    probes = [dict() for _ in range(B)]                                  # per row: probe index -> scores
    while not es.done:
        obs = base.observe(es)
        a = sp.sample_actions(rng, B)
        for b in np.flatnonzero(es.due):
            dec[b].append((es.t, a[b].copy(), obs[b].copy()))
            for k, tp in enumerate(probe_ticks):
                if k not in probes[b] and es.t >= tp:
                    probes[b][k] = (es.t, base.score(es, int(b), probe_acts))
        es, _ = base.step(es, a)
    prof = base.profit(es)
    worst_ref, bad_rows, n_dec, n_probe, bad_probe = 0.0, [], 0, 0, []
    for b, (P, cond, sd) in enumerate(cases):
        alone = AgentEnv(P, cond=cond, seed=sd)
        spa = ChoiceSpace(alone.spec, FULL, base="fbfs-mb2-L7")
        e1_ = alone.reset(1, spa, tm)
        k, ok = 0, True
        while not e1_.done:
            if e1_.due[0]:
                t, a, o = dec[b][k] if k < len(dec[b]) else (None, None, None)
                ok &= (t == e1_.t) and np.array_equal(alone.observe(e1_)[0], o)
                for j, tp in enumerate(probe_ticks):
                    if j in probes[b] and probes[b][j][0] == e1_.t:
                        n_probe += 1
                        if not np.array_equal(alone.score(e1_, 0, probe_acts), probes[b][j][1]):
                            bad_probe.append(f"row {b} probe {j}")
                act = a if a is not None else spa.sample_actions(rng, 1)[0]
                k += 1
            else:
                act = np.zeros(spa.n_heads, dtype=np.int32)
            e1_, _ = alone.step(e1_, act[None, :])
        ok &= k == len(dec[b])
        ok &= states_equal(jax.tree_util.tree_map(lambda x: x[b:b + 1], es.s), e1_.s)
        ok &= float(alone.profit(e1_)[0]) == float(prof[b])
        n_dec += k
        if not ok:
            bad_rows.append(b)
        worst_ref = max(worst_ref, abs(base.reference_profit(es, b) - float(prof[b])))
    labels = ", ".join(f"{P if isinstance(P, str) else 'custom'} {c}" for P, c, _ in cases)
    g.check(f"E12 mixed batch of {B} scenarios == each alone ({n_dec} decisions: ticks, observations, final state, "
            f"profit)", not bad_rows, f"rows: {labels}" + (f"; FAILED rows {bad_rows}" if bad_rows else ""))
    g.check(f"E12 mixed batch == reference simulator ({B} rows)", worst_ref <= TOL, f"max |tensor - reference| "
            f"${worst_ref:.1e}")
    g.check(f"E13 enumeration on a mixed-batch row == alone ({n_probe} probes x {len(probe_acts)} choices, before and "
            f"after announcements)", n_probe >= B and not bad_probe, ", ".join(bad_probe))
    # E14: the same batch with every row given the next row's orders (book unchanged) must not match
    st0 = sp.decode(sp.sample_actions(np.random.default_rng(14), B))
    dem, book = base.row_data(scens)
    p0 = base.rule.init(base.fab, B, base.t_s, st0, np.stack([s.trig for s in scens]),
                        np.stack([s.rep for s in scens]), book=book)
    o = base.open_states(scens)
    adv = base._advance(False, False)
    right, _, _ = adv(o._replace(dem=dem), p0, jnp.int32(base.t_s), jnp.int32(base.H))
    wrong, _, _ = adv(o._replace(dem=dem._replace(qty=jnp.roll(dem.qty, 1, axis=0))), p0, jnp.int32(base.t_s),
                      jnp.int32(base.H))
    diff = int(np.sum(base.profit_of(right, o) != base.profit_of(wrong, o)))
    g.check("E14 mutation (rows given each other's orders) changes the outcome", diff > 0, f"{diff}/{B} rows differ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    with Run("minifab_env_gate", params=vars(args).copy(),
             note="agent environment gates E1-E14 (choices, FlexRule, AgentEnv, demand per row)") as run:
        g = Gates(run.log)
        e1(g)
        e2_e3(g, ["ALTERNATING_92"] if args.quick else ["ALTERNATING_92", "PEAK_120"],
              [("D1", 0), ("D2", 0)])
        e4(g, [("PEAK_120", "D1", "lbfs-full-L7", "fbfs-mb2-camp6-N12", 0),
               ("PEAK_120", "D1", "lbfs-full-L7", "fbfs-mb2-camp6-N12", 5),
               ("SHAPE_PPLL", "D2", "fbfs-mb1-camp6-L14-N18", "lbfs-mb3-L3", 0),
               ("SHAPE_PPLL", "D2", "fbfs-mb1-camp6-L14-N18", "lbfs-mb3-L3", 37)])
        e5(g, [("PEAK_120", "fbfs-mb2-camp6", "start"), ("ALTERNATING_92", "lbfs-full", "even")])
        e6(g, args.quick)
        e7_e8_e9(g, 4 if args.quick else 10)
        e10(g, args.quick)
        e11(g, args.quick)
        e12_e13_e14(g, args.quick)
        run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n)
        run.log(f"{g.ok}/{g.n} gates")
        run.headline(f"agent environment: {g.ok}/{g.n} gates" + ("" if g.ok == g.n else " — FAILURES"))
    return 0 if g.ok == g.n else 1


if __name__ == "__main__":
    sys.exit(main())
