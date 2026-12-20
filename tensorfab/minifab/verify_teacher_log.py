"""
verify_teacher_log — checks for the teacher logger (teacher_log.py) before the logging run (plan §3.5.16, TL1-TL10).

  TL1  same teacher      the logger, unperturbed, == stage 1's `baselines.teacher` on the same months: each month's
                         profit, and every decision's tick and choice, exactly
  TL2  same scores       the logged 768 scores == single-fab `env.score` at sampled decisions (shift and event
                         decisions; before and after an order change)
  TL3  replay            replaying the logged applied choices in a fresh environment reproduces every logged
                         observation exactly and each month's profit (perturbed months)
  TL4  reference         logged months (unperturbed and perturbed) replay in the separately written reference simulator
  TL5  truth             on months without a disruption, the last decision's score of the applied choice == the
                         realised profit
  TL6  months            the training months regenerate from the seed; none is a validation or test month (seeds,
                         weekly orders, family); one in three is perturbed, in the stream's order
  TL7  determinism       one batch logged twice gives identical arrays
  TL8  planted errors    observations shifted by one decision fail TL3's replay; another fab's scores fail TL2
  TL9  A0 inside A2      every A0 rule written as an A2 action decodes to the same settings, and gives the same
                         whole-month profit, exactly
  TL10 A2 changes        the logged scores of the A2 single-setting changes == single-fab `env.score` of those actions

    python -m tensorfab.minifab.verify_teacher_log            # 13 months (the PC's GPU)
    python -m tensorfab.minifab.verify_teacher_log --quick    # 3 months (the Mac)
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab import baselines as BL  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab import teacher_log as TL  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing  # noqa: E402
from tensorfab.minifab.verify_env import TOL, Gates  # noqa: E402


def check_months(quick: bool):
    """Validation months at 90-100% load covering every condition (13), or three of them (none, D1, Q1)."""
    val = M.validation_set()
    if not quick:
        return val[72:85]
    want, out = ["none", "D1", "Q1"], []
    for m in val[72:85]:
        if m.cond in want and m.cond not in [x.cond for x in out]:
            out.append(m)
    return out


class Sampler:
    """The `check` callback of `log_batch`: at sampled decisions, score each due fab alone with `env.score` and compare
    with the batched scores (TL2: the 768; TL10: the A2 changes); once, compare a fab's own scores with another fab's
    batched scores, which must differ (TL8b)."""

    def __init__(self, env, n768: int, every: int, cap: int = 30):
        self.env, self.n768, self.every, self.cap = env, n768, every, cap
        self.calls = 0
        self.d768 = self.dch = 0.0
        self.n = self.n_event = self.n_before = self.n_after = 0
        self.planted = None

    def __call__(self, es, due, acts, prof):
        self.calls += 1
        event = np.asarray(es.p.event)[due]
        ann = np.asarray(es.p.book.ann)[due]
        before = es.t < ann
        want_event = event.any() and self.n_event < self.cap // 3
        want_before = before.any() and self.n_before < self.cap // 3
        take = (self.calls % self.every == 1) or want_event or want_before
        if not take or self.n >= self.cap:
            return
        if want_event:
            j = int(np.flatnonzero(event)[0])
        elif want_before:
            j = int(np.flatnonzero(before)[0])
        else:
            j = self.n % len(due)
        b = int(due[j])
        alone = self.env.score(es, b, acts[j])
        self.d768 = max(self.d768, float(np.abs(alone[:self.n768] - prof[j, :self.n768]).max()))
        self.dch = max(self.dch, float(np.abs(alone[self.n768:] - prof[j, self.n768:]).max()))
        self.n += 1
        self.n_event += int(event[j])
        self.n_before += int(es.t < ann[j])
        self.n_after += int(es.t >= ann[j])
        if self.planted is None and len(due) > 1:
            other = (j + 1) % len(due)
            self.planted = float(np.abs(alone[:self.n768] - prof[other, :self.n768]).max())


def by_month(arrays, key):
    out = defaultdict(list)
    for i, m in enumerate(arrays["month"]):
        out[int(m)].append(arrays[key][i])
    return out


def replay(env, sp, scens, ids, arrays, profits):
    """Fresh environment, the logged applied choices: (every logged observation equal, largest profit difference)."""
    q = defaultdict(deque)
    for i, m in enumerate(arrays["month"]):
        q[int(m)].append((int(arrays["t"][i]), arrays["obs"][i], int(arrays["applied"][i])))
    es = env.reset(len(scens), sp.a2, BL.SHIFT_EVENTS, record=False, scenarios=list(scens))
    cur = np.zeros(len(scens), dtype=np.int64)
    ok = True
    while not es.done:
        due = np.flatnonzero(es.due)
        if len(due):
            obs = env.observe(es)
            for b in due:
                if not q[ids[b]]:
                    return False, float("inf")
                t, o, a = q[ids[b]].popleft()
                ok &= (t == es.t) and np.array_equal(obs[b], o)
                cur[b] = a
        es, _ = env.step(es, sp.E[cur])
    ok &= all(len(v) == 0 for v in q.values())
    d = float(np.abs(env.profit(es) - np.asarray(profits)).max())
    return ok, d


def fixed_actions(env, space, actions, scens, chunk):
    """[len(scens), len(actions)] whole-month profit of each action held all month (`baselines.fixed_table` for an
    explicit list of actions)."""
    whole = Timing(every_shifts=(env.H - env.t_s) // env.S, on_events=False, latency_ticks=0)
    N, out = len(actions), []
    for i in range(0, len(scens), chunk):
        grp = list(scens[i:i + chunk])
        es = env.reset(len(grp) * N, space, whole, record=False, scenarios=[sc for sc in grp for _ in range(N)])
        acts = np.tile(actions, (len(grp), 1))
        while not es.done:
            es, _ = env.step(es, acts)
        out.append(env.profit(es).reshape(len(grp), N))
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 months instead of 13 (the Mac)")
    args = ap.parse_args()
    with Run("minifab_teacher_log_gate", params=vars(args).copy(),
             note="checks TL1-TL10 for the teacher logger (plan §3.5.16)") as run:
        g = Gates(run.log)
        env = AgentEnv("PEAK_120")
        sp = TL.Spaces(env)
        ms = check_months(args.quick)
        k = len(ms)
        scens = [m.scenario(env) for m in ms]
        ids = list(range(k))
        run.log(f"  {k} validation months at 90-100% load: " + ", ".join(f"{m.u:g}% {m.family} {m.cond}" for m in ms))
        base = TL.baselines_for(env, sp.a0, ms, k)
        F = [x["F_idx"] for x in base]

        # TL9: A0 inside A2
        d0, d2 = sp.a0.decode(sp.A0), sp.a2.decode(sp.E)
        same = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(d0, d2))
        n9 = min(k, 3)
        t0 = BL.fixed_table(env, sp.a0, scens[:n9], n9)
        t2 = fixed_actions(env, sp.a2, sp.E, scens[:n9], n9)
        d9 = float(np.abs(t0 - t2).max())
        g.check(f"TL9 every A0 rule as an A2 action: same settings, same whole-month profit ({n9} months x "
                f"{len(sp.E)} rules)", same and d9 <= TOL, f"settings {'equal' if same else 'DIFFER'}; largest "
                                                            f"profit difference ${d9:.1e}")

        # the unperturbed logger, with the sampler and reference replays
        smp = Sampler(env, len(sp.E), every=6)
        ref_u = set(range(min(5, k)))
        res = TL.log_batch(env, sp, scens, ids, F, F, [False] * k, [m.seed for m in ms], record=True,
                           ref_rows=ref_u, check=smp)
        arr = res["arrays"]

        # TL1: == stage 1's teacher
        bl = BL.teacher(env, sp.a0, scens, F, BL.SHIFT_EVENTS, BL.EPS, k)
        d1 = max(abs(r["profit"] - m["profit"]) for r, m in zip(bl, res["months"]))
        seq = by_month({"month": arr["month"], "ta": [(int(t), int(a)) for t, a in zip(arr["t"], arr["applied"])]}, "ta")
        same_seq = all(seq[i] == [(int(t), int(a)) for t, a in r["seq"]] for i, r in enumerate(bl))
        g.check(f"TL1 unperturbed logger == stage 1's teacher ({k} months, {len(arr['month'])} decisions)",
                d1 <= TOL and same_seq, f"largest profit difference ${d1:.1e}; every tick and choice "
                                        f"{'equal' if same_seq else 'NOT equal'}")

        # TL2, TL10: batched scores == one fab alone
        cover = smp.n_event > 0 and smp.n_before > 0 and smp.n_after > 0
        g.check(f"TL2 logged 768 scores == single-fab scoring ({smp.n} decisions: {smp.n_event} at events, "
                f"{smp.n_before} before an announcement, {smp.n_after} after)", smp.d768 <= TOL and cover,
                f"largest difference ${smp.d768:.1e}")
        g.check(f"TL10 logged scores of the {arr['changes'].shape[1]} A2 changes == single-fab scoring ({smp.n} "
                "decisions)", smp.dch <= TOL and arr["changes"].shape[1] == 25,
                f"largest difference ${smp.dch:.1e}; {arr['changes'].shape[1]} changes a decision")

        # TL5: truth on months without a disruption
        none = [i for i, m in enumerate(ms) if m.cond == "none"]
        last = {}
        for i, m in enumerate(arr["month"]):
            last[int(m)] = i
        d5 = max(abs(arr["scores"][last[i]][arr["applied"][last[i]]] - res["months"][i]["profit"]) for i in none)
        g.check(f"TL5 last decision's score of the applied choice == realised profit ({len(none)} months without a "
                "disruption)", d5 <= TOL, f"largest difference ${d5:.1e}")

        # the perturbed logger: every month perturbed
        ref_p = set(range(min(5, k)))
        resp = TL.log_batch(env, sp, scens, ids, F, F, [True] * k, [m.seed for m in ms], record=True, ref_rows=ref_p)
        ap_ = resp["arrays"]
        n_pert = int(ap_["perturbed"].sum())

        # TL3: replay
        ok3, d3 = replay(env, sp, scens, ids, ap_, [m["profit"] for m in resp["months"]])
        g.check(f"TL3 replaying the logged choices reproduces every observation and profit ({k} perturbed months, "
                f"{len(ap_['month'])} decisions, {n_pert} perturbed)", ok3 and d3 <= TOL and n_pert > 0,
                f"observations {'equal' if ok3 else 'NOT equal'}; largest profit difference ${d3:.1e}")

        # TL4: reference simulator
        refs = [(m["ref"], m["profit"]) for m in res["months"] + resp["months"] if m["ref"] is not None]
        d4 = max(abs(a - b) for a, b in refs)
        g.check(f"TL4 logged months replay in the reference simulator ({len(refs)} months, half perturbed)",
                d4 <= TOL, f"largest difference ${d4:.1e}")

        # TL6: the months
        p1, p2 = TL.plan_months(TL.N_TRAIN), TL.plan_months(TL.N_TRAIN)
        rows = lambda p: [(TL.month_row(m, i), q) for i, (m, q) in enumerate(p)]
        train = [m for m, _ in p1 if m.set == "train"]
        val_seeds = {m.seed for m in M.validation_set()}
        test_seeds = {m.seed for s in M.test_sets().values() for m in s}
        ok6 = (rows(p1) == rows(p2) and len(train) == TL.N_TRAIN and all(m.seed >= M.SEED_TRAIN for m in train)
               and not ({m.seed for m in train} & (val_seeds | test_seeds))
               and all(tuple(m.weekly) not in M.TEST_WEEKLY for m in train) and all(m.family != M.HELD_OUT for m in train)
               and [q for m, q in p1 if m.set == "train"] == [(i + 1) % TL.PERTURB_EVERY == 0 for i in range(TL.N_TRAIN)]
               and not any(q for m, q in p1 if m.set == "val"))
        g.check(f"TL6 the logged months: {len(p1)} ({len(p1) - len(train)} validation, {len(train)} training), "
                f"regenerated; no validation or test month among the training months; every third perturbed", ok6,
                f"{sum(q for _, q in p1)} perturbed; training seeds >= {M.SEED_TRAIN}")

        # TL7: determinism
        two = [0, 1]
        r_a = TL.log_batch(env, sp, [scens[i] for i in two], two, [F[i] for i in two], [F[i] for i in two], [True] * 2,
                           [ms[i].seed for i in two])
        r_b = TL.log_batch(env, sp, [scens[i] for i in two], two, [F[i] for i in two], [F[i] for i in two], [True] * 2,
                           [ms[i].seed for i in two])
        ok7 = (r_a["arrays"].keys() == r_b["arrays"].keys()
               and all(np.array_equal(r_a["arrays"][x], r_b["arrays"][x]) for x in r_a["arrays"])
               and [m["profit"] for m in r_a["months"]] == [m["profit"] for m in r_b["months"]])
        g.check("TL7 one batch logged twice gives identical arrays (2 perturbed months)", ok7,
                f"{len(r_a['arrays'])} arrays, {len(r_a['arrays']['month'])} decisions")

        # TL8: planted errors
        bad = {x: v.copy() for x, v in ap_.items()}
        rows0 = np.flatnonzero(bad["month"] == 0)
        bad["obs"][rows0[1:]] = ap_["obs"][rows0[:-1]]            # month 0's observations one decision late
        ok8a, _ = replay(env, sp, scens, ids, bad, [m["profit"] for m in resp["months"]])
        caught_b = smp.planted is not None and smp.planted > TOL
        g.check("TL8 planted errors are caught: observations one decision late (TL3), another fab's scores (TL2)",
                (not ok8a) and caught_b, f"late observations {'caught' if not ok8a else 'MISSED'}; another fab's "
                                         f"scores differ by up to ${smp.planted if smp.planted is not None else 0:.2f}")

        run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n,
                        timing={"unperturbed_wall_s": round(res["wall_s"], 1), "perturbed_wall_s": round(resp["wall_s"], 1),
                                "calls": res["calls"], "decisions": int(len(arr["month"])), "months": k})
        run.log(f"{g.ok}/{g.n} gates")
        run.headline(f"teacher logger: {g.ok}/{g.n} gates" + ("" if g.ok == g.n else " — FAILURES"))
    return 0 if g.ok == g.n else 1


if __name__ == "__main__":
    sys.exit(main())
