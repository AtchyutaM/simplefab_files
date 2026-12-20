"""
verify_baselines — gates for the batched baselines (baselines.py) before any baseline run.

  B0  rule order       Steps 0-0f's 768 rule names map one-to-one onto level A0's choices, in order
  B1  batched scoring  `score_rows` (many fabs' choices in one batch) == `score` one fab at a time, exactly: a mixed
                       batch (order change announced mid-month, machine disruptions, a custom month), at the window
                       start and later, with and without foresight
  B2  fixed tables     the 768 fixed rules in batches of several months == one month at a time == `score` with
                       foresight from the window start, exactly
  B3  batched teacher  rolling re-selection, several months in lockstep (decisions at shifts and events) == the same
                       months alone through `agent_env.rolling`: profit and switches, exactly
  B4  F, control C1    F re-chosen on known orders == phase RO's best rule and its profit
  B5  Step 0c, C2      the shift-only teacher == Step 0c's logged MPC profit

    python -m tensorfab.minifab.verify_baselines          # logged (~10 min on the Mac)
    python -m tensorfab.minifab.verify_baselines --quick
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import RUNS_DIR, Run  # noqa: E402
from tensorfab.minifab import baselines as BL  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing, rolling  # noqa: E402
from tensorfab.minifab.choices import preset  # noqa: E402
from tensorfab.minifab.step0 import NAMES, RO_RUN  # noqa: E402
from tensorfab.minifab.verify_env import TOL, Gates, _mid_seed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    with Run("minifab_baselines_gate", params=vars(args).copy(),
             note="gates for the batched baselines B0-B5 (scoring, fixed tables, teacher, C1, C2)") as run:
        g = Gates(run.log)
        env = AgentEnv("PEAK_120")
        a0 = preset(env.spec, "A0")
        A = a0.all_actions()
        # B0
        ok0 = len(NAMES) == len(A) and all(np.array_equal(a0.action_for(n), A[i]) for i, n in enumerate(NAMES))
        g.check(f"B0 the {len(NAMES)} rule names map onto A0's choices in order", ok0, "")
        # B1
        scens = [env.scenario("SHAPE_PPLL", "Q1", _mid_seed(env, "SHAPE_PPLL", "Q1")),
                 env.scenario("ALTERNATING_92", "D1", 0), env.scenario([70, 90, 110, 72], "D2", 3)]
        rng = np.random.default_rng(1)
        acts = A[rng.choice(len(A), 48, replace=False)]
        es = env.reset(len(scens), a0, BL.SHIFT_ONLY, record=False, scenarios=scens)
        worst1, probes = 0.0, 0
        for step in range(40):
            if step in (0, 20, 39):
                for fs in (False, True):
                    many = env.score_rows(es, [0, 1, 2], acts, foresight=fs)
                    one = np.stack([env.score(es, b, acts, foresight=fs) for b in range(3)])
                    worst1 = max(worst1, float(np.max(np.abs(many - one))))
                    probes += 1
            es, _ = env.step(es, a0.sample_actions(rng, len(scens)))
        g.check(f"B1 batched scoring == one fab at a time ({probes} probes x 3 fabs x {len(acts)} choices, before and "
                f"after the announcement)", worst1 == 0.0, f"largest difference ${worst1:.1e}")
        # B2
        ts = M.test_sets()
        three = [ts["T2"][7].scenario(env), ts["T3"][41].scenario(env), ts["T1"][4].scenario(env)]
        t2 = BL.fixed_table(env, a0, three, chunk=2)
        t1 = BL.fixed_table(env, a0, three, chunk=1)
        ref = []
        for sc in three:
            e1 = env.reset(1, a0, BL.SHIFT_ONLY, record=False, scenarios=[sc])
            ref.append(env.score(e1, 0, A, foresight=True))
        ok2 = np.array_equal(t2, t1) and np.array_equal(t1, np.stack(ref))
        g.check("B2 fixed tables in batches of months == one month at a time == score with foresight", ok2,
                f"{len(three)} months x {len(A)} rules")
        # B3
        months3 = [ts["T1"][4], ts["T2"][7], ts["T3"][41]][:1 if args.quick else 3]
        sc3 = [m.scenario(env) for m in months3]
        known = [env.scenario(m.pattern if m.pattern else list(m.weekly), "none", 0) for m in months3]
        fidx = BL.fixed_table(env, a0, known).argmax(axis=1)
        batched = BL.teacher(env, a0, sc3, fidx, BL.SHIFT_EVENTS, BL.EPS, chunk=3)
        bad3, detail = [], []
        for m, f, b in zip(months3, fidx, batched):
            alone = AgentEnv(m.pattern if m.pattern else list(m.weekly), cond=m.cond, seed=m.seed)
            r = rolling(alone, preset(alone.spec, "A0"), A[f], BL.EPS, BL.SHIFT_EVENTS)
            detail.append(f"{m.set} {m.cond}: ${b['profit']:,.2f}, {b['switches']} switches")
            if r["profit"] != b["profit"] or r["switches"] != b["switches"]:
                bad3.append(f"{m.set} {m.cond}: batched {b['profit']:.6f}/{b['switches']} vs alone "
                            f"{r['profit']:.6f}/{r['switches']}")
        g.check(f"B3 batched teacher == each month alone ({len(months3)} months, decisions at shifts and events)",
                not bad3, "; ".join(bad3 or detail))
        # B4 (control C1)
        ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
        pats = ["PEAK_120"] if args.quick else ["PEAK_120", "SHAPE_PPLL", "RANDOM_1"]
        tk = BL.fixed_table(env, a0, [env.scenario(P, "none", 0) for P in pats])
        c1 = [(P, NAMES[int(np.argmax(row))] == ro[P]["rule"], abs(float(row.max()) - ro[P]["rule_profit"]))
              for P, row in zip(pats, tk)]
        g.check(f"B4 F re-chosen on known orders == phase RO's best rule ({len(pats)} patterns)",
                all(x[1] for x in c1) and max(x[2] for x in c1) <= TOL,
                f"largest profit difference ${max(x[2] for x in c1):.1e}")
        # B5 (control C2)
        logged = json.loads((RUNS_DIR / BL.STEP0C_RUN / "metrics.json").read_text())["results"]
        keys = ["PEAK_120|D1|0"] if args.quick else ["PEAK_120|D1|0", "SHAPE_PPLL|D2|1"]
        ms = [M.named("T1-old", k.split("|")[0], k.split("|")[1], int(k.split("|")[2])) for k in keys]
        res = BL.teacher(env, a0, [m.scenario(env) for m in ms], [NAMES.index(ro[m.pattern]["rule"]) for m in ms],
                         BL.SHIFT_ONLY, BL.EPS)
        d5 = max(abs(r["profit"] - logged[k]["MPC"]) for r, k in zip(res, keys))
        g.check(f"B5 shift-only teacher == Step 0c's logged MPC ({len(keys)} months)", d5 <= TOL,
                f"largest difference ${d5:.1e}")
        run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n)
        run.log(f"{g.ok}/{g.n} gates")
        run.headline(f"batched baselines: {g.ok}/{g.n} gates" + ("" if g.ok == g.n else " — FAILURES"))
    return 0 if g.ok == g.n else 1


if __name__ == "__main__":
    sys.exit(main())
