"""
sampled_planner — stage 2 of the agent's training: the sampled-futures planner, G1 (b)'s comparator
(publication plan §3.5.19, drafted 2026-12-21).

Rolling re-selection over level A0's 768 rules at every shift start and right after every event, exactly as stage 1's
teacher (`baselines.teacher`), except that each rule is scored by its MEAN window profit over K sampled futures of
breakdowns instead of the one future without breakdowns. The futures are Step 0e's (plan §3.5.11, `step0e.py`), drawn
from what is observable at the decision:
  - D1 (implant C, D): the current failure's time to failure uniform on [24, 76] h of running time CONDITIONED on the
    running clock already elapsed; later failures fresh; repairs uniform on [6, 8] h;
  - D2 (litho E): outages a Poisson process (one a week) from now to the horizon, durations uniform on [4, 12] h;
  - a machine down now: its repair ends uniformly within what is still possible given the time it has been down;
  - a raised request (the machine finishing its last job before repair) is known; its repair time is sampled.
The month then runs under its TRUE breakdowns. The planner knows the month's breakdown kind (D1 or D2), as Step 0e did.
Switch if the best beats the rule in force by more than $0.01; start from F; no thinking time.

`sample_futures` is Step 0e's sampler line for line (same draws in the same order), on the agent environment's rule
state, so with shift-start decisions, K = 4 and Step 0e's random streams the planner reproduces Step 0e (control P-C2).

    python -m tensorfab.minifab.sampled_planner                 # the registered run (PC GPU, alone, after the checks)
    python -m tensorfab.minifab.sampled_planner --smoke         # 1 month each, controls included, K = 2: plumbing
    python -m tensorfab.minifab.sampled_planner --analyze <run> # recompute the verdicts (also on a partial run)

Checks: `python -m tensorfab.minifab.verify_planner` (P1-P5).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, EnvState, Timing  # noqa: E402
from tensorfab.minifab.baselines import EPS, SHIFT_EVENTS, SHIFT_ONLY, TOL  # noqa: E402
from tensorfab.minifab.choices import preset  # noqa: E402
from tensorfab.minifab.disrupt import CALENDAR, K_SLOTS, NEVER, RUNNING  # noqa: E402
from tensorfab.minifab.flexrule import decide, nominal  # noqa: E402
from tensorfab.minifab.step0e import D1_REP, D1_TTF, D2_RATE, D2_REP, WEEK  # noqa: E402

KS = (4, 32)                    # the registered K values (plan §3.5.19)
MAX_FABS = 24_576               # fabs per scoring call (= 32 x 768: one month's K = 32 decision)
DEADLINE = "2026-12-23T08:00"   # stop rule (plan §3.5.19)
COND_CODE = {"D1": 1, "D2": 2}

Future = Tuple[np.ndarray, np.ndarray, np.ndarray]     # trig [K, M, S], rep [K, M, S], down_until [K, M]


# ---------------------------------------------------------------------------------------------------------------------
# futures
# ---------------------------------------------------------------------------------------------------------------------
def rng_for(label: str, cond: str, seed: int) -> np.random.Generator:
    """A month's futures stream: Step 0e's formula (pattern, condition, seed, 7), independent of the month's true
    breakdowns, which `step0b.scenario` draws from (pattern, condition, seed)."""
    return np.random.default_rng([zlib.crc32(label.encode()), COND_CODE[cond], int(seed), 7])


def row_state(es: EnvState, row: int) -> Dict[str, Any]:
    """What the sampler reads for one row: tick, disruption script so far, failures used, running clock, raised
    requests, repair ends."""
    p = es.p
    g = lambda x: np.asarray(x)[row]
    return {"t": int(g(p.t)), "trig": g(p.trig), "rep": g(p.rep), "idx": g(p.idx), "clock": g(p.clock),
            "pending": g(p.pending), "du": g(p.down_until)}


def sample_futures(env: AgentEnv, st: Dict[str, Any], cond: str, K: int, rng: np.random.Generator) -> Future:
    """K futures consistent with what is observable in one row's state `st` (Step 0e's `sample_futures`, unchanged
    in its draws and their order)."""
    t, trig, rep = st["t"], st["trig"], st["rep"]
    idx, clock, pending, du = st["idx"], st["clock"], st["pending"], st["du"]
    T, R, DU = np.repeat(trig[None], K, 0).copy(), np.repeat(rep[None], K, 0).copy(), np.repeat(du[None], K, 0).copy()
    for i in range(len(env.machines)):
        kind = int(env.kinds[i])
        if not ((cond == "D1" and kind == RUNNING) or (cond == "D2" and kind == CALENDAR)):
            continue
        j0 = int(idx[i])
        lo, hi = D1_REP if kind == RUNNING else D2_REP
        for f in range(K):
            if t < du[i]:                                    # down now: the true end is not observable
                start = int(du[i]) - int(rep[i, j0 - 1])
                DU[f, i] = start + rng.integers(max(lo, t - start + 1), hi + 1)
            if j0 >= K_SLOTS:
                continue
            if kind == RUNNING:
                if not pending[i]:
                    T[f, i, j0] = rng.integers(max(D1_TTF[0], int(clock[i]) + 1), D1_TTF[1] + 1)
                R[f, i, j0] = rng.integers(lo, hi + 1)
                n = K_SLOTS - j0 - 1
                T[f, i, j0 + 1:] = rng.integers(D1_TTF[0], D1_TTF[1] + 1, size=n)
                R[f, i, j0 + 1:] = rng.integers(lo, hi + 1, size=n)
            else:
                s0 = j0
                if pending[i]:
                    R[f, i, j0] = rng.integers(lo, hi + 1)
                    s0 = j0 + 1
                T[f, i, s0:], R[f, i, s0:] = NEVER, 0
                if t + 1 < env.H:
                    n = min(int(rng.poisson(D2_RATE * (env.H - t) / WEEK)), K_SLOTS - s0)
                    T[f, i, s0:s0 + n] = np.sort(rng.integers(t + 1, env.H, size=n))
                    R[f, i, s0:s0 + n] = rng.integers(lo, hi + 1, size=n)
    return T, R, DU


def nominal_future(env: AgentEnv, es: EnvState, row: int) -> Future:
    """The one future without further breakdowns (current repairs at their expected length) as a K = 1 future: what
    stage 1's teacher scores with (control P-C1 runs the planner's scoring path with it)."""
    p1 = jax.tree_util.tree_map(lambda x: x[row:row + 1], es.p._replace(book=None))
    pn = nominal(p1, env.exp_rep)
    return np.asarray(pn.trig), np.asarray(pn.rep), np.asarray(pn.down_until)


# ---------------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------------
def score_rows_futures(env: AgentEnv, es: EnvState, rows: Sequence[int], actions: np.ndarray, futs: Sequence[Future],
                       max_fabs: int = MAX_FABS) -> np.ndarray:
    """[len(rows), N]: for each row, the mean over its K futures of the window profit if it held each of the N choices
    in `actions` [N, n_heads] from now to the month's end. Orders and book as known now (exactly as
    `AgentEnv.score_rows`). Rows are scored in groups of at most `max_fabs` fabs."""
    rows = [int(r) for r in rows]
    actions = np.asarray(actions)
    N = actions.shape[0]
    K = futs[0][0].shape[0]
    per = max(1, max_fabs // (K * N))
    out = []
    for g in range(0, len(rows), per):
        rr, ff = rows[g:g + per], futs[g:g + per]
        R = len(rr)
        idx = jnp.asarray(np.repeat(np.asarray(rr), K * N))                     # fab order: (row, future, choice)
        take = lambda tree: jax.tree_util.tree_map(lambda x: x[idx], tree)
        s, p = take(es.s), take(es.p)
        open_ = None if es.open is None else take(es.open)
        T = np.concatenate([np.repeat(f[0], N, axis=0) for f in ff])
        Rp = np.concatenate([np.repeat(f[1], N, axis=0) for f in ff])
        DU = np.concatenate([np.repeat(f[2], N, axis=0) for f in ff])
        p = p._replace(trig=jnp.asarray(T, dtype=p.trig.dtype), rep=jnp.asarray(Rp, dtype=p.rep.dtype),
                       down_until=jnp.asarray(DU, dtype=p.down_until.dtype))
        p = decide(p, np.ones(R * K * N, dtype=bool), es.space.decode(np.tile(actions, (R * K, 1))), 0)
        if p.book is not None:     # before its announcement a row is scored with its orders and book as known then
            known = jnp.asarray(np.repeat(es.t < np.asarray(es.p.book.ann)[rr], K * N))
            s = s._replace(dem=s.dem._replace(qty=jnp.where(known[:, None], p.book.old, s.dem.qty)))
            p = p._replace(book=p.book._replace(new=jnp.where(known[:, None], p.book.old, p.book.new),
                                                ann=jnp.where(known, env.H + 1, p.book.ann)))
        s, p, _ = env._advance(False, False)(s, p, jnp.int32(es.t), jnp.int32(env.H))
        out.append(env.profit_of(s, open_).reshape(R, K, N).mean(1))
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------------------------------------------------
# the planner
# ---------------------------------------------------------------------------------------------------------------------
def planner(env: AgentEnv, space, scens: Sequence, start: Sequence[int],
            futures: Callable[[int, EnvState, int], Future], timing: Timing = SHIFT_EVENTS, eps: float = EPS,
            chunk: int = 13, max_fabs: int = MAX_FABS, ref_rows: Optional[set] = None,
            stop: Optional[Callable[[], bool]] = None) -> List[Dict[str, Any]]:
    """Rolling re-selection scored over sampled futures, `chunk` months in lockstep, each from its `start` index.
    `futures(i, es, row)` gives month i's futures at the current decision (i indexes `scens`; `row` is its row in the
    batch). Same bookkeeping as `baselines.teacher`. `stop()` true before a chunk: return what is finished."""
    A = space.all_actions()
    index = {tuple(a): i for i, a in enumerate(A)}
    ref_rows = ref_rows or set()
    res: List[Dict[str, Any]] = []
    for i in range(0, len(scens), chunk):
        if stop is not None and stop():
            break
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
                futs = [futures(i + int(b), es, int(b)) for b in due]
                prof = score_rows_futures(env, es, due, A, futs, max_fabs)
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


def sampled(env: AgentEnv, months: Sequence[M.Month], K: int):
    """The futures function for `planner`: month i's futures from its own stream (`rng_for` its pattern, condition
    and seed), drawn at each of its decisions in turn."""
    rngs = [rng_for(m.pattern or "custom", m.cond, m.seed) for m in months]
    return lambda i, es, row: sample_futures(env, row_state(es, row), months[i].cond, K, rngs[i])


def nominal_fn(env: AgentEnv):
    return lambda i, es, row: nominal_future(env, es, row)


# ---------------------------------------------------------------------------------------------------------------------
# the registered run
# ---------------------------------------------------------------------------------------------------------------------
def sampler_moments(env: AgentEnv, n: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """P-C3: the sampler's averages from the window start (nothing used, clocks 0, nothing down)."""
    es = env.reset(1, preset(env.spec, "A0"), SHIFT_EVENTS, record=False)
    st = row_state(es, 0)
    rng = np.random.default_rng(seed)
    T1, R1, _ = sample_futures(env, st, "D1", n, rng)
    T2, _, _ = sample_futures(env, st, "D2", n, rng)
    ic, ie = env.machines.index("C"), env.machines.index("E")
    ttf, rep = T1[:, ic, :].astype(np.float64), R1[:, ic, :].astype(np.float64)
    n_out = (T2[:, ie, :] < NEVER).sum(1).astype(np.float64)
    exp = {"ttf": sum(D1_TTF) / 2, "rep": sum(D1_REP) / 2, "d2_n": D2_RATE * (env.H - st["t"]) / WEEK}
    got = {"ttf": float(ttf.mean()), "rep": float(rep.mean()), "d2_n": float(n_out.mean())}
    se = {"ttf": float(ttf.std() / np.sqrt(ttf.size)), "rep": float(rep.std() / np.sqrt(rep.size)),
          "d2_n": float(n_out.std() / np.sqrt(n_out.size))}
    ok = all(abs(got[k] - exp[k]) <= 4 * se[k] for k in exp)
    return {"expected": exp, "got": got, "se": se, "pass": bool(ok)}


def lp_for(months: Sequence[M.Month]) -> List[Optional[float]]:
    from tensorfab.minifab import experiment_register as ER
    from tensorfab.minifab.baselines_report import lp_table
    lp = lp_table(ER.LP_BOUNDS_RUN)
    return [lp.get(m.pattern or tuple(m.weekly)) for m in months]


def analyze(res: Dict[str, Any]) -> Dict[str, Any]:
    """Per-month table, predictions SP1-SP3 and G1 (b)'s comparator from the run's results (also partial)."""
    rows = res.get("rows", [])
    out: Dict[str, Any] = {"n": len(rows)}
    have = [k for k in KS if all(f"K{k}" in r for r in rows)] if rows else []
    if not rows:
        return out
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    out["mean"] = {"F": mean("F"), "teacher": mean("T"), **{f"K{k}": mean(f"K{k}") for k in have}}
    pct = lambda r, key: None if r["lp"] is None else 100.0 * (r[key] - r["F"]) / r["lp"]
    out["gain_pct"] = {key: float(np.mean([pct(r, key) for r in rows if r["lp"] is not None]))
                       for key in ["T"] + [f"K{k}" for k in have]}
    out["beats_teacher"] = {f"K{k}": int(sum(r[f"K{k}"] > r["T"] for r in rows)) for k in have}
    pred = {}
    if 4 in have:
        pred["SP1"] = {"text": "K = 4 earns more than the teacher on average over the 44 months", "p": 0.70,
                       "value": out["mean"]["K4"] - out["mean"]["teacher"],
                       "held": out["mean"]["K4"] > out["mean"]["teacher"]}
    if 4 in have and 32 in have:
        pred["SP2"] = {"text": "K = 32 earns at least as much as K = 4 on average", "p": 0.65,
                       "value": out["mean"]["K32"] - out["mean"]["K4"],
                       "held": out["mean"]["K32"] >= out["mean"]["K4"]}
    if 32 in have:
        pred["SP3"] = {"text": "K = 32 beats the teacher in at least 26 of the 44 months", "p": 0.50,
                       "value": out["beats_teacher"]["K32"], "held": out["beats_teacher"]["K32"] >= 26}
    out["predictions"] = pred
    if have:
        best = max(have, key=lambda k: out["mean"][f"K{k}"])
        out["g1b_comparator"] = {"K": best, "mean_gain_over_F": out["mean"][f"K{best}"] - out["mean"]["F"],
                                 "gain_pct_of_lp": out["gain_pct"][f"K{best}"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=13)
    ap.add_argument("--max-fabs", type=int, default=MAX_FABS)
    ap.add_argument("--deadline", default=DEADLINE)
    ap.add_argument("--smoke", action="store_true", help="1 month each (controls included), K = 2: plumbing only, not a result")
    ap.add_argument("--no-ref", action="store_true", help="skip the reference replays (P-C4): not for the registered run")
    ap.add_argument("--analyze", help="recompute the verdicts from a (partial) run directory name")
    ap.add_argument("--prereg", default="publication_plan.md §3.5.19")
    args = ap.parse_args()
    if args.analyze:
        d = RUNS_DIR / args.analyze
        m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        res = m if m.get("rows") else json.loads((d / "partial.json").read_text())
        print(json.dumps(analyze(res), indent=1))
        return 0
    from tensorfab.minifab import experiment_register as ER
    name = "minifab_sampled_planner_smoke" if args.smoke else "minifab_sampled_planner"
    deadline = datetime.fromisoformat(args.deadline)
    late = lambda: datetime.now() > deadline
    with Run(name, params=vars(args).copy(),
             note="stage 2: sampled-futures planner on T1's breakdown months (plan §3.5.19)") as run:
        env = AgentEnv("PEAK_120")
        space = preset(env.spec, "A0")
        bl = {(r["set"], r["pattern"], r["cond"], r["seed"]): r
              for r in json.loads((RUNS_DIR / ER.BASELINES_RUN / "metrics.json").read_text())["rows"]}
        sets = M.test_sets()
        t1 = [m for m in sets["T1"] if m.cond in ("D1", "D2")]
        old = [m for m in sets["T1-old"] if m.cond in ("D1", "D2") and m.seed == 0]
        if args.smoke:                       # the whole path, controls included, on one month each
            t1, old = t1[:1], old[:1]
        base = [bl[("T1", m.pattern, m.cond, m.seed)] for m in t1]
        lps = lp_for(t1)
        rows = [{"pattern": m.pattern, "cond": m.cond, "seed": m.seed, "F_idx": b["F_idx"], "F": b["F_actual"],
                 "T": b["T_profit"], "HF": b["HF_profit"], "lp": L} for m, b, L in zip(t1, base, lps)]
        ctl: Dict[str, Any] = {}
        status = "complete"
        save = lambda: (run.dir / "partial.json").write_text(json.dumps({"rows": rows, "controls": ctl,
                                                                          "status": status}))
        with LoadMonitor() as lm:
            # controls (on one month each in a smoke run)
            # P-C3: sampler moments
            ctl["P-C3"] = sampler_moments(env)
            run.log(f"  P-C3 sampler: {ctl['P-C3']['got']} vs {ctl['P-C3']['expected']} -> "
                    f"{'pass' if ctl['P-C3']['pass'] else 'FAIL'}")
            # P-C2: Step 0e reproduced (shift starts only, K = 4, Step 0e's streams)
            e = json.loads((RUNS_DIR / ER.STEP0E_RUN / "metrics.json").read_text())["results"]
            f_old = [bl[("T1-old", m.pattern, m.cond, m.seed)]["F_idx"] for m in old]
            fn = sampled(env, old, 4)
            t0 = time.perf_counter()
            r2 = planner(env, space, [m.scenario(env) for m in old], f_old, fn, SHIFT_ONLY, EPS, args.chunk,
                         args.max_fabs)
            d2 = [abs(r["profit"] - e[f"{m.pattern}|{m.cond}|{m.seed}"]["MS"]) for m, r in zip(old, r2)]
            ctl["P-C2"] = {"n": len(old), "worst": max(d2), "pass": max(d2) <= TOL,
                           "wall_s": round(time.perf_counter() - t0, 1)}
            run.log(f"  P-C2 shift-only K=4 == Step 0e on {len(old)} scenarios: largest difference "
                    f"${max(d2):.1e} -> {'pass' if ctl['P-C2']['pass'] else 'FAIL'} ({ctl['P-C2']['wall_s']} s)")
            # P-C1: K = 1 with the breakdown-free future reproduces stage 1's teacher
            t0 = time.perf_counter()
            r1 = planner(env, space, [m.scenario(env) for m in t1], [r["F_idx"] for r in rows], nominal_fn(env),
                         SHIFT_EVENTS, EPS, args.chunk, args.max_fabs)
            d1 = [abs(r["profit"] - b["T_profit"]) for r, b in zip(r1, base)]
            same = [[list(x) for x in r["seq"]] == b["T_seq"] for r, b in zip(r1, base)]
            ctl["P-C1"] = {"n": len(t1), "worst": max(d1), "same_choices": int(sum(same)),
                           "pass": max(d1) <= TOL and all(same), "wall_s": round(time.perf_counter() - t0, 1)}
            run.log(f"  P-C1 K=1 nominal == stage 1's teacher on {len(t1)} months: largest difference "
                    f"${max(d1):.1e}, same choices in {sum(same)} -> {'pass' if ctl['P-C1']['pass'] else 'FAIL'}")
            save()
            if not (ctl["P-C1"]["pass"] and ctl["P-C2"]["pass"] and ctl["P-C3"]["pass"]):
                status = "stopped: a control failed"
                run.log(f"  {status}; nothing is claimed but the failure")
            for K in ((2,) if args.smoke else KS):
                if status != "complete":
                    break
                if late():
                    status = f"partial: deadline {args.deadline} passed before K = {K}"
                    break
                fn = sampled(env, t1, K)
                t0 = time.perf_counter()
                ref_rows = set() if args.no_ref else set(range(len(t1)))
                rk = planner(env, space, [m.scenario(env) for m in t1], [r["F_idx"] for r in rows], fn, SHIFT_EVENTS,
                             EPS, args.chunk, args.max_fabs, ref_rows, stop=late)
                for r, x in zip(rows, rk):
                    r[f"K{K}"], r[f"K{K}_switches"], r[f"K{K}_decisions"] = x["profit"], x["switches"], x["decisions"]
                    r[f"K{K}_ref"], r[f"K{K}_seq"] = x["ref"], x["seq"]
                    r[f"K{K}_group_decision_s"], r[f"K{K}_group_calls"] = x["group_decision_s"], x["group_calls"]
                refd = [abs(x["ref"] - x["profit"]) for x in rk if x["ref"] is not None]
                ctl[f"P-C4 K{K}"] = {"n": len(refd), "worst": max(refd) if refd else None,
                                     "pass": bool(refd) and max(refd) <= TOL}
                run.log(f"  K = {K}: {len(rk)} months in {time.perf_counter() - t0:.0f} s; mean ${np.mean([x['profit'] for x in rk]):,.2f}; "
                        f"reference replay largest difference {max(refd) if refd else float('nan'):.1e}")
                if len(rk) < len(t1):
                    status = f"partial: deadline {args.deadline} passed during K = {K} ({len(rk)} of {len(t1)} months)"
                save()
        out = analyze({"rows": [r for r in rows if all(f"K{k}" in r for k in KS)] if not args.smoke else rows})
        run.set_metrics(rows=rows, controls=ctl, status=status, load=lm.summary(), prereg=args.prereg,
                        baselines_run=ER.BASELINES_RUN, step0e_run=ER.STEP0E_RUN, **out)
        pr = out.get("predictions", {})
        run.headline(f"stage 2 sampled-futures planner: {status}; controls "
                     f"{'pass' if all(v.get('pass') for v in ctl.values()) else 'FAIL or none'}; "
                     + "; ".join(f"{k} {'held' if v['held'] else 'WRONG'}" for k, v in pr.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
