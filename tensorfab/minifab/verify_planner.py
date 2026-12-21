"""
verify_planner — checks for the sampled-futures planner (sampled_planner.py) before its run (plan §3.5.19, P1-P7).

  P1  sampler          the sampler's averages from the window start: D1 time to failure and repair, D2 outages in the
                       window, each within 4 standard errors of its setting (control P-C3)
  P2  scoring path     the planner's scoring with K copies of the breakdown-free future == `AgentEnv.score_rows` at
                       decisions mid-month, exactly; splitting the fabs into smaller calls changes nothing
  P3  K = 1 teacher    K = 1 with the breakdown-free future == stage 1's teacher on T1 breakdown months: profit and
                       every decision's tick and choice (control P-C1)
  P4  Step 0e          shift starts only, K = 4, Step 0e's streams == Step 0e's logged profit (control P-C2)
  P5  reference        planner months (shift starts only, and shift starts with events) replay in the reference
                       simulator to $0.000001 (control P-C4)
  P6  no leakage       changing a month's true future breakdowns at a decision changes no sampled future; the
                       breakdowns that already happened are kept
  P7  determinism      the same month planned twice gives the same choices and profit

    python -m tensorfab.minifab.verify_planner            # the PC's GPU: 4 months in P3, 3 scenarios in P4
    python -m tensorfab.minifab.verify_planner --quick    # the Mac: 2 months in P3, 1 scenario in P4
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import RUNS_DIR, Run  # noqa: E402
from tensorfab.minifab import experiment_register as ER  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab import sampled_planner as SP  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402
from tensorfab.minifab.baselines import EPS, SHIFT_EVENTS, SHIFT_ONLY  # noqa: E402
from tensorfab.minifab.choices import preset  # noqa: E402
from tensorfab.minifab.disrupt import CALENDAR, RUNNING  # noqa: E402
from tensorfab.minifab.verify_env import TOL, Gates  # noqa: E402


def advance_to(env, space, scen, start_idx, n_decisions):
    """One month run with its start rule held, stopped after `n_decisions` decision points (an event or a shift)."""
    A = space.all_actions()
    es = env.reset(1, space, SHIFT_EVENTS, record=False, scenarios=[scen])
    k = 0
    while not es.done and k < n_decisions:
        es, _ = env.step(es, A[[start_idx]])
        k += int(es.due[0])
    return es


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer months (the Mac)")
    args = ap.parse_args()
    n3, n4 = (2, 1) if args.quick else (4, 3)
    with Run("minifab_planner_gate", params=vars(args).copy(),
             note="checks P1-P7 for the sampled-futures planner (plan §3.5.19)") as run:
        g = Gates(run.log)
        env = AgentEnv("PEAK_120")
        space = preset(env.spec, "A0")
        A = space.all_actions()
        bl = {(r["set"], r["pattern"], r["cond"], r["seed"]): r
              for r in json.loads((RUNS_DIR / ER.BASELINES_RUN / "metrics.json").read_text())["rows"]}
        sets = M.test_sets()
        t1 = [m for m in sets["T1"] if m.cond in ("D1", "D2")]
        pick = [t1[0], t1[3], t1[17], t1[30]][:n3]           # D1 and D2 months of different patterns
        old = [m for m in sets["T1-old"] if m.cond in ("D1", "D2") and m.seed == 0][:n4]

        # P1: sampler moments
        mo = SP.sampler_moments(env)
        g.check("P1 sampler averages within 4 standard errors (D1 time to failure, repair; D2 outages)", mo["pass"],
                "; ".join(f"{k} {mo['got'][k]:.2f} vs {mo['expected'][k]:.2f} (se {mo['se'][k]:.2f})"
                          for k in mo["expected"]))

        # P2: the scoring path with K copies of the nominal future == score_rows; grouping changes nothing
        worst2, worst2g, n2 = 0.0, 0.0, 0
        for m in pick[:2]:
            b = bl[("T1", m.pattern, m.cond, m.seed)]
            for nd in (3, 25):
                es = advance_to(env, space, m.scenario(env), b["F_idx"], nd)
                if es.done:
                    continue
                ref = env.score_rows(es, [0], A)
                nf = SP.nominal_future(env, es, 0)
                fK = tuple(np.repeat(x, 3, axis=0) for x in nf)
                got = SP.score_rows_futures(env, es, [0], A, [fK])
                got_small = SP.score_rows_futures(env, es, [0], A, [fK], max_fabs=1000)
                worst2 = max(worst2, float(np.abs(got - ref).max()))
                worst2g = max(worst2g, float(np.abs(got_small - got).max()))
                n2 += 1
        g.check(f"P2 scoring with 3 copies of the breakdown-free future == score_rows ({n2} decisions x 768)",
                n2 > 0 and worst2 <= TOL and worst2g == 0.0,
                f"largest difference ${worst2:.1e}; smaller calls change ${worst2g:.1e}")

        # P3: K = 1 nominal == stage 1's teacher
        base = [bl[("T1", m.pattern, m.cond, m.seed)] for m in pick]
        r3 = SP.planner(env, space, [m.scenario(env) for m in pick], [b["F_idx"] for b in base], SP.nominal_fn(env),
                        SHIFT_EVENTS, EPS, len(pick))
        d3 = max(abs(r["profit"] - b["T_profit"]) for r, b in zip(r3, base))
        same3 = all([list(x) for x in r["seq"]] == b["T_seq"] for r, b in zip(r3, base))
        g.check(f"P3 K = 1 breakdown-free == stage 1's teacher ({len(pick)} T1 months, "
                f"{sum(r['decisions'] for r in r3)} decisions)", d3 <= TOL and same3,
                f"largest profit difference ${d3:.1e}; choices {'identical' if same3 else 'DIFFER'}")

        # P4 + P5 (shift starts only): Step 0e reproduced, and replayed in the reference simulator
        e = json.loads((RUNS_DIR / ER.STEP0E_RUN / "metrics.json").read_text())["results"]
        f_old = [bl[("T1-old", m.pattern, m.cond, m.seed)]["F_idx"] for m in old]
        r4 = SP.planner(env, space, [m.scenario(env) for m in old], f_old, SP.sampled(env, old, 4), SHIFT_ONLY, EPS,
                        len(old), ref_rows={0})
        d4 = max(abs(r["profit"] - e[f"{m.pattern}|{m.cond}|{m.seed}"]["MS"]) for m, r in zip(old, r4))
        g.check(f"P4 shift starts only, K = 4, Step 0e's streams == Step 0e ({len(old)} scenarios)", d4 <= TOL,
                f"largest difference ${d4:.1e}; e.g. {old[0].pattern} {old[0].cond}: ${r4[0]['profit']:,.3f} vs "
                f"${e[f'{old[0].pattern}|{old[0].cond}|{old[0].seed}']['MS']:,.3f}")

        # P5 (shift starts and events, K = 2) and P7 (determinism)
        m5 = pick[0]
        b5 = bl[("T1", m5.pattern, m5.cond, m5.seed)]
        r5a = SP.planner(env, space, [m5.scenario(env)], [b5["F_idx"]], SP.sampled(env, [m5], 2), SHIFT_EVENTS, EPS, 1,
                         ref_rows={0})
        r5b = SP.planner(env, space, [m5.scenario(env)], [b5["F_idx"]], SP.sampled(env, [m5], 2), SHIFT_EVENTS, EPS, 1)
        d5 = max(abs(r4[0]["ref"] - r4[0]["profit"]), abs(r5a[0]["ref"] - r5a[0]["profit"]))
        g.check("P5 planner months replay in the reference simulator (shift starts only K = 4; shift starts and "
                "events K = 2)", d5 <= TOL, f"largest difference ${d5:.1e}")
        g.check("P7 the same month planned twice: same choices and profit", r5a[0]["seq"] == r5b[0]["seq"] and
                r5a[0]["profit"] == r5b[0]["profit"], f"{r5a[0]['decisions']} decisions, {r5a[0]['switches']} switches")

        # P6: no leakage — the true future breakdowns do not reach the sampled futures
        leak, kept, n6 = 0, True, 0
        for m in pick:
            b = bl[("T1", m.pattern, m.cond, m.seed)]
            for nd in (5, 30):
                es = advance_to(env, space, m.scenario(env), b["F_idx"], nd)
                if es.done:
                    continue
                st = SP.row_state(es, 0)
                alt = dict(st, trig=st["trig"].copy(), rep=st["rep"].copy())
                slots = np.arange(alt["trig"].shape[1])[None, :]
                kind = RUNNING if m.cond == "D1" else CALENDAR
                mine = (np.asarray(env.kinds) == kind)[:, None]           # only the condition's machines are sampled
                fut = mine & (slots >= (st["idx"][:, None] + st["pending"][:, None].astype(int)))
                rng_alt = np.random.default_rng(99)
                alt["trig"] = np.where(fut, rng_alt.integers(st["t"] + 1, env.H, size=alt["trig"].shape), alt["trig"])
                alt["rep"] = np.where(fut, rng_alt.integers(1, 200, size=alt["rep"].shape), alt["rep"])
                Fa = SP.sample_futures(env, st, m.cond, 4, SP.rng_for(m.pattern, m.cond, 0))
                Fb = SP.sample_futures(env, alt, m.cond, 4, SP.rng_for(m.pattern, m.cond, 0))
                leak += int(not all(np.array_equal(x, y) for x, y in zip(Fa, Fb)))
                past = slots < st["idx"][:, None]
                kept &= bool(np.all(np.where(past[None], Fa[0] == st["trig"][None], True)))
                n6 += 1
        g.check(f"P6 no leakage: true future breakdowns changed at {n6} decisions; sampled futures unchanged, past "
                "breakdowns kept", n6 > 0 and leak == 0 and kept,
                f"{leak} decisions with a different future; past {'kept' if kept else 'CHANGED'}")

        run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n,
                        timing={"p4_wall_s": r4[0]["group_wall_s"], "p5_wall_s": r5a[0]["group_wall_s"]})
        run.log(f"{g.ok}/{g.n} gates")
        run.headline(f"sampled-futures planner: {g.ok}/{g.n} gates" + ("" if g.ok == g.n else " — FAILURES"))
    return 0 if g.ok == g.n else 1


if __name__ == "__main__":
    sys.exit(main())
