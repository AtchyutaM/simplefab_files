"""
verify_months — gates for the training and test months (months.py; publication plan §3.5.14).

  M1  totals          every month's weekly orders add up to round(u x 372), none negative: every fixed set and 20,000
                      training draws
  M2  shapes          the family tables add up to 100%; each month's weeks are within one lot of total x share
  M3  held out        the single-spike family F10 appears only in T3; no training draw (20,000) or validation month
                      lies within L1 0.10 of any F10 shape; no training draw equals a test pattern's weekly orders
  M4  disjoint seeds  test seeds 0-999, validation 1,000-1,999, training >= 10,000; T1's seeds differ from T1-old's
  M5  sizes           validation 120; T1 66, T1-old 66, T2 405, T3 300, T4 18
  M6  continuity      T1-old reproduces Steps 0b-0f's 66 scenarios exactly (orders, announcement, disruption scripts)
  M7  warm-up cap     the warm-up rate is the month's mean weekly orders / 14 up to 100% load and capacity / 14 above;
                      every month at or below 100% keeps its uncapped rate
  M8  determinism     the same seeded generator gives the same training months
  M9  extreme months  a mixed batch of new months (25%, 30%, 120%, 125%, a spike, random shapes; every condition),
                      random choices, events and thinking time: tensor profit == the reference simulator's, every row

    python -m tensorfab.minifab.verify_months           # logged as a run (~2 min on the Mac)
    python -m tensorfab.minifab.verify_months --quick
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import RAW_PER_WEEK, AgentEnv, Timing, _base_rate  # noqa: E402
from tensorfab.minifab.choices import ChoiceSpace  # noqa: E402
from tensorfab.minifab.verify_env import FULL, TOL, Gates  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    with Run("minifab_months_gate", params=vars(args).copy(),
             note="gates for the training and test months M1-M9 (load x shape, held-out family, sets, warm-up cap)") as run:
        g = Gates(run.log)
        n_train = 5000 if args.quick else 20000
        train = M.training_months(np.random.default_rng(1), n_train)
        val, ts = M.validation_set(), M.test_sets()
        fixed = val + [m for v in ts.values() for m in v]
        made = [m for m in train + fixed if m.pattern is None]

        # M1 totals
        bad = [m for m in made if sum(m.weekly) != M.total_for(m.u) or min(m.weekly) < 0]
        g.check(f"M1 weekly orders add up to round(u x {M.CAP_MONTH}) ({len(made)} months)", not bad,
                f"{len(bad)} wrong" if bad else f"loads {min(m.u for m in made):g}-{max(m.u for m in made):g}%")
        # M2 shapes
        sums = {f"{f}/{k}": sum(v) for f, s in M.FAMILIES.items() for k, v in s.items()}
        off = [k for k, v in sums.items() if abs(v - 100) > 1e-9]
        dev = max(max(abs(w - m.total * s) for w, s in zip(m.weekly, m.shares)) for m in made)
        g.check("M2 family tables add up to 100%; weeks within one lot of total x share", not off and dev < 1,
                f"largest deviation {dev:.2f} lots" + (f"; tables off: {off}" if off else ""))
        # M3 held out
        f10_sets = {m.set for m in fixed + train if m.family == M.HELD_OUT}
        near = [m for m in train + val if M.near_held_out(m.shares)]
        test_hit = [m for m in train if m.weekly in M.TEST_WEEKLY]
        dmin = min(M.l1(a, b) for f in M.TRAIN_FAMILIES if f != "F11" for a in M.FAMILIES[f].values()
                   for b in M.FAMILIES[M.HELD_OUT].values())
        g.check("M3 F10 only in T3; no training or validation month near it; no test pattern trained on",
                f10_sets == {"T3"} and not near and not test_hit,
                f"F10 in {sorted(f10_sets)}; {len(near)} near; {len(test_hit)} test patterns; named families' "
                f"closest L1 to F10 {dmin:.2f}")
        # M4 seeds
        s_test = {m.seed for v in ts.values() for m in v}
        ok4 = (max(s_test) <= 999 and all(1000 <= m.seed <= 1999 for m in val) and all(m.seed >= 10_000 for m in train)
               and not ({(m.pattern, m.cond, m.seed) for m in ts["T1"]} & {(m.pattern, m.cond, m.seed) for m in ts["T1-old"]}))
        g.check("M4 seeds disjoint by set; T1's seeds are fresh", ok4,
                f"test {min(s_test)}-{max(s_test)}, validation {min(m.seed for m in val)}-{max(m.seed for m in val)}, "
                f"training >= {min(m.seed for m in train)}")
        # M5 sizes
        sizes = {"val": len(val), **{k: len(v) for k, v in ts.items()}}
        want = {"val": 120, "T1": 66, "T1-old": 66, "T2": 405, "T3": 300, "T4": 18}
        g.check("M5 set sizes", sizes == want, str(sizes))
        # M6 continuity with Steps 0b-0f
        env = AgentEnv("PEAK_120")
        from tensorfab.minifab.step0b import scenario as draw
        bad6 = 0
        for m in ts["T1-old"]:
            sc = m.scenario(env)
            weekly, ann, trig, rep, _ = draw(m.pattern, m.cond, m.seed, env.t_s, env.H, env.machines, env.week)
            same = (tuple(sc.weekly) == (tuple(weekly) if weekly is not None else sc.weekly_known)
                    and np.array_equal(sc.trig, trig) and np.array_equal(sc.rep, rep)
                    and sc.ann == (env.t_s if (ann is None or ann <= env.t_s) else ann))
            bad6 += not same
        g.check("M6 T1-old reproduces Steps 0b-0f's 66 scenarios exactly", bad6 == 0, f"{bad6} differ")
        # M7 warm-up cap
        rates = [(m, m.scenario(env).rate) for m in fixed[::7]]
        ok7 = all(abs(r - min(m.total / 4, RAW_PER_WEEK) / 14) < 1e-12 for m, r in rates)
        under = [m for m, _ in rates if m.total / 4 <= RAW_PER_WEEK]
        ok7 &= all(abs(_base_rate(list(m.weekly)) - m.total / 4 / 14) < 1e-12 for m in under)
        g.check("M7 warm-up rate = mean weekly orders / 14, capped at capacity / 14 above 100%", ok7,
                f"{len(rates)} months checked, {len(rates) - len(under)} above 100%")
        # M8 determinism
        a, b = M.training_months(np.random.default_rng(5), 200), M.training_months(np.random.default_rng(5), 200)
        g.check("M8 the same seeded generator gives the same months", a == b, "")
        # M9 extreme and new months in the environment, against the reference simulator
        rng = np.random.default_rng(9)
        pick = [ts["T4"][0], ts["T4"][-1], ts["T3"][3], ts["T3"][-1]]
        pick += [m for m in train if m.u in (30.0, 120.0)][:2] + [m for m in train if m.family == "F11"][:2]
        pick += [next(m for m in train if m.cond == c) for c in ("D1", "D2")]
        if args.quick:
            pick = pick[:4]
        scens = [m.scenario(env) for m in pick]
        sp = ChoiceSpace(env.spec, FULL, base="fbfs-mb2-L7")
        es = env.reset(len(scens), sp, Timing(every_shifts=1, on_events=True, latency_ticks=3), scenarios=scens)
        while not es.done:
            es, _ = env.step(es, sp.sample_actions(rng, len(scens)))
        prof = env.profit(es)
        worst = max(abs(env.reference_profit(es, b) - float(prof[b])) for b in range(len(scens)))
        g.check(f"M9 new months (loads {sorted({m.u for m in pick})}%, conditions {sorted({m.cond for m in pick})}) == reference "
                f"simulator ({len(scens)} rows, random choices, events, thinking time)", worst <= TOL,
                f"max |tensor - reference| ${worst:.1e}")
        run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n, sizes=sizes)
        run.log(f"{g.ok}/{g.n} gates")
        run.headline(f"training and test months: {g.ok}/{g.n} gates" + ("" if g.ok == g.n else " — FAILURES"))
    return 0 if g.ok == g.n else 1


if __name__ == "__main__":
    sys.exit(main())
