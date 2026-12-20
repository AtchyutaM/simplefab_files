"""
baselines — the yardsticks on the test months (publication plan §3.5.14, stage 1), many months per GPU batch.

For every month (from `months.test_sets()`):
  F        the best of the 768 fixed rules (level A0, Steps 0-0f's order; ties go to the first) on the month's KNOWN
           orders without disruptions, then run unchanged on the actual month
  HF       the best fixed rule with hindsight: the best of the 768 held for the whole actual month
  teacher  rolling re-selection over the 768 (Step 0c's method, in the agent environment): at every decision — each
           shift start and, unless `shift_only`, right after every event — every choice is scored from the current
           state to the month's end with no foresight (future failures removed, current repairs at their expected
           length, orders and book as known then); it switches if the best beats the current by more than $0.01.
           Starts from F.
Months run `chunk` at a time in lockstep, so one decision's scoring (chunk x 768 fabs) stays near the GPU's best batch
(about 10,000 fabs). F's tables are computed once per distinct order profile (months that differ only in their
disruption share one).

Controls in the run: C1 F re-chosen on the 11 test patterns == phase RO's best rule and its profit; C2 the teacher
with shift-only decisions on T1-old's machine-disruption months == Step 0c's logged MPC profit; C3 a sample of months'
teacher schedules replay in the reference simulator. All to 1e-6.

    python -m tensorfab.minifab.baselines                                   # the pre-registered run (GPU, alone)
    python -m tensorfab.minifab.baselines --smoke                           # one month per set: plumbing, not a result
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Scenario, Timing  # noqa: E402
from tensorfab.minifab.choices import preset  # noqa: E402
from tensorfab.minifab.step0 import NAMES, RO_RUN  # noqa: E402

STEP0C_RUN = "20261206-031055_minifab_step0c"
EPS = 0.01
CHUNK = 13                                     # 13 x 768 = 9,984 fabs per scoring batch
SHIFT_EVENTS = Timing(every_shifts=1, on_events=True, latency_ticks=0)
SHIFT_ONLY = Timing(every_shifts=1, on_events=False, latency_ticks=0)
TOL = 1e-6


def fixed_table(env: AgentEnv, space, scens: Sequence[Scenario], chunk: int = CHUNK) -> np.ndarray:
    """[len(scens), 768] window profit of each fixed rule held for the whole month, per scenario."""
    A = space.all_actions()
    N = len(A)
    whole = Timing(every_shifts=(env.H - env.t_s) // env.S, on_events=False, latency_ticks=0)
    out = []
    for i in range(0, len(scens), chunk):
        grp = list(scens[i:i + chunk])
        rows = [sc for sc in grp for _ in range(N)]
        es = env.reset(len(rows), space, whole, record=False, scenarios=rows)
        acts = np.tile(A, (len(grp), 1))
        while not es.done:
            es, _ = env.step(es, acts)
        out.append(env.profit(es).reshape(len(grp), N))
    return np.concatenate(out) if out else np.zeros((0, N))


def teacher(env: AgentEnv, space, scens: Sequence[Scenario], start: Sequence[int], timing: Timing = SHIFT_EVENTS,
            eps: float = EPS, chunk: int = CHUNK, ref_rows: Optional[set] = None) -> List[Dict[str, Any]]:
    """Rolling re-selection over the space, `chunk` months in lockstep, each starting from its `start` index.
    `ref_rows` (indices into scens): also replay those months' realised schedules in the reference simulator."""
    A = space.all_actions()
    index = {tuple(a): i for i, a in enumerate(A)}
    ref_rows = ref_rows or set()
    res: List[Dict[str, Any]] = []
    for i in range(0, len(scens), chunk):
        grp = list(scens[i:i + chunk])
        k = len(grp)
        es = env.reset(k, space, timing, record=True, scenarios=grp)
        cur = A[np.asarray(start[i:i + k], dtype=np.int64)].copy()
        sw, nd = np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.int64)
        seq: List[List] = [[] for _ in range(k)]
        dec_s, n_calls, t0 = 0.0, 0, time.perf_counter()
        while not es.done:
            due = np.flatnonzero(es.due)
            if len(due):
                t1 = time.perf_counter()
                prof = env.score_rows(es, due, A)
                dec_s += time.perf_counter() - t1
                n_calls += 1
                for j, b in enumerate(due):
                    bi, ci = int(np.argmax(prof[j])), index[tuple(cur[b])]
                    if prof[j, bi] > prof[j, ci] + eps:
                        cur[b] = A[bi]
                        sw[b] += 1
                    nd[b] += 1
                    seq[b].append((int(es.t), index[tuple(cur[b])]))
            es, _ = env.step(es, cur)
        pr = env.profit(es)
        wall = time.perf_counter() - t0
        for b in range(k):
            ref = env.reference_profit(es, b) if (i + b) in ref_rows else None
            res.append({"profit": float(pr[b]), "switches": int(sw[b]), "decisions": int(nd[b]), "seq": seq[b],
                        "ref": ref, "group_wall_s": round(wall, 2), "group_decision_s": round(dec_s, 2),
                        "group_calls": n_calls})
    return res


def known_key(m: M.Month):
    return m.pattern if m.pattern else tuple(m.weekly)


def run_months(env: AgentEnv, space, months: Sequence[M.Month], chunk: int = CHUNK, timing: Timing = SHIFT_EVENTS,
               ref_rows: Optional[set] = None, log=print) -> List[Dict[str, Any]]:
    """F, HF and the teacher for each month; one row per month."""
    keys = list(dict.fromkeys(known_key(m) for m in months))
    known = [env.scenario(k if isinstance(k, str) else list(k), "none", 0) for k in keys]
    t0 = time.perf_counter()
    tk = dict(zip(keys, fixed_table(env, space, known, chunk)))
    log(f"    F tables: {len(keys)} order profiles in {time.perf_counter() - t0:.0f} s")
    actual = [m.scenario(env) for m in months]
    t0 = time.perf_counter()
    ta = fixed_table(env, space, actual, chunk)
    log(f"    actual-month tables: {len(months)} months in {time.perf_counter() - t0:.0f} s")
    fidx = np.array([int(np.argmax(tk[known_key(m)])) for m in months])
    t0 = time.perf_counter()
    tch = teacher(env, space, actual, fidx, timing, EPS, chunk, ref_rows)
    log(f"    teacher: {len(months)} months in {time.perf_counter() - t0:.0f} s")
    rows = []
    for j, m in enumerate(months):
        fk = tk[known_key(m)]
        h = int(np.argmax(ta[j]))
        rows.append({"set": m.set, "pattern": m.pattern, "u": m.u, "family": m.family, "setting": m.setting,
                     "weekly": list(m.weekly), "cond": m.cond, "seed": m.seed, "ann": actual[j].ann,
                     "F": NAMES[fidx[j]], "F_idx": int(fidx[j]), "F_known": float(fk[fidx[j]]),
                     "F_actual": float(ta[j][fidx[j]]), "HF": NAMES[h], "HF_idx": h, "HF_profit": float(ta[j][h]),
                     **{f"T_{k}": v for k, v in tch[j].items() if k != "seq"}, "T_seq": tch[j]["seq"]})
    return rows


def controls(env: AgentEnv, space, sets: Dict[str, List[M.Month]], rows: List[Dict[str, Any]], chunk: int, log=print
             ) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    t1 = {r["pattern"]: r for r in rows if r["set"] in ("T1", "T1-old") and r["pattern"]}
    c1 = [(P, t1[P]["F"] == ro[P]["rule"], abs(t1[P]["F_known"] - ro[P]["rule_profit"])) for P in t1 if P in ro]
    out["C1"] = {"n": len(c1), "names_match": all(x[1] for x in c1), "worst": max((x[2] for x in c1), default=0.0)}
    log(f"  C1 F re-chosen == phase RO's best rule on {len(c1)} patterns: names {'all match' if out['C1']['names_match'] else 'DIFFER'}, "
        f"largest profit difference ${out['C1']['worst']:.1e}")
    old = [m for m in sets.get("T1-old", []) if m.cond in ("D1", "D2")]
    if old:
        logged = json.loads((RUNS_DIR / STEP0C_RUN / "metrics.json").read_text())["results"]
        f_idx = [NAMES.index(ro[m.pattern]["rule"]) for m in old]
        res = teacher(env, space, [m.scenario(env) for m in old], f_idx, SHIFT_ONLY, EPS, chunk)
        diffs = [abs(r["profit"] - logged[f"{m.pattern}|{m.cond}|{m.seed}"]["MPC"]) for m, r in zip(old, res)]
        out["C2"] = {"n": len(old), "worst": max(diffs)}
        log(f"  C2 shift-only teacher == Step 0c's MPC on {len(old)} months: largest difference ${max(diffs):.1e}")
    refs = [abs(r["T_ref"] - r["T_profit"]) for r in rows if r.get("T_ref") is not None]
    out["C3"] = {"n": len(refs), "worst": max(refs) if refs else None}
    log(f"  C3 teacher schedules replayed in the reference simulator: {len(refs)} months, largest difference "
        f"${(max(refs) if refs else float('nan')):.1e}")
    out["pass"] = (out["C1"]["names_match"] and out["C1"]["worst"] <= TOL and out.get("C2", {"worst": 0})["worst"] <= TOL
                   and refs and max(refs) <= TOL)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["T1", "T1-old", "T2", "T3", "T4"])
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--ref-sample", type=int, default=20, help="months replayed in the reference simulator (C3)")
    ap.add_argument("--deadline", default="2026-12-21T12:00", help="stop rule: report what finished by then")
    ap.add_argument("--smoke", action="store_true", help="one month per set: plumbing only, not a result")
    ap.add_argument("--prereg", default="", help="where the run's pre-registration is written")
    args = ap.parse_args()
    name = "minifab_baselines_smoke" if args.smoke else "minifab_baselines"
    deadline = datetime.fromisoformat(args.deadline)
    with Run(name, params=vars(args).copy(),
             note="baselines on the test months: F, hindsight fixed rule, rolling teacher (plan §3.5.14 stage 1)") as run:
        env = AgentEnv("PEAK_120")
        space = preset(env.spec, "A0")
        allsets = M.test_sets()
        sets = {k: (allsets[k][:1] if args.smoke else allsets[k]) for k in args.sets}
        flat = [m for k in args.sets for m in sets[k]]
        rng = np.random.default_rng(21)
        sample = set(rng.choice(len(flat), size=min(args.ref_sample, len(flat)), replace=False).tolist())
        rows, offset, status = [], 0, "complete"
        with LoadMonitor() as lm:
            for k in args.sets:
                if datetime.now() > deadline:
                    status = f"partial: stopped before {k} (deadline {args.deadline})"
                    run.log(f"  deadline passed: {status}")
                    break
                ms = sets[k]
                run.log(f"  {k}: {len(ms)} months")
                local = {j - offset for j in sample if offset <= j < offset + len(ms)}
                rows += run_months(env, space, ms, args.chunk, SHIFT_EVENTS, local, run.log)
                offset += len(ms)
                (run.dir / "partial.json").write_text(json.dumps({"rows": rows, "status": f"after {k}"}))
            ctl = controls(env, space, {k: sets[k] for k in args.sets}, rows, args.chunk, run.log)
        summ = {}
        for k in args.sets:
            rk = [r for r in rows if r["set"] == k]
            if rk:
                summ[k] = {"n": len(rk), "F": float(np.mean([r["F_actual"] for r in rk])),
                           "HF": float(np.mean([r["HF_profit"] for r in rk])),
                           "teacher": float(np.mean([r["T_profit"] for r in rk])),
                           "teacher_beats_F": int(sum(r["T_profit"] > r["F_actual"] for r in rk))}
                run.log(f"  {k}: n={len(rk)}  mean F ${summ[k]['F']:,.0f}  HF ${summ[k]['HF']:,.0f}  teacher "
                        f"${summ[k]['teacher']:,.0f}  teacher > F in {summ[k]['teacher_beats_F']}")
        run.set_metrics(rows=rows, summary=summ, controls=ctl, status=status, load=lm.summary(),
                        prereg=args.prereg)
        run.headline(f"baselines: {sum(s['n'] for s in summ.values())} months ({status}); controls "
                     f"{'pass' if ctl['pass'] else 'FAIL'}; " + "; ".join(
                         f"{k} teacher-F ${s['teacher'] - s['F']:,.0f}" for k, s in summ.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
