"""
step0e — agent Step 0e: does anticipating failures add value over the rolling-rule baseline? (plan §3.5.11)

Step 0c's rolling re-selection (MPC) scores every rule assuming NO further failures. Step 0e's sampled-future MPC
(MPC-S) scores every rule as the mean over K sampled futures, drawn from what is observable at the decision:
  - D1 (implant C, D): the current failure's time to failure is uniform on [24, 76] h of running time CONDITIONED on
    the running clock already elapsed; later failures fresh; repairs uniform [360, 480] min;
  - D2 (litho E): outages a Poisson process (1 a week) from now to the horizon, durations uniform on [4, 12] h;
  - a machine down now: its repair ends uniform on [max(min repair, elapsed + 1 tick), max repair] after it began;
  - a raised request (the machine finishing its last job before repair) is known; its repair time is sampled.
The run then executes under the TRUE script, exactly as in Step 0c. The gap MPC-S - MPC is the value of anticipating
failures in expectation, the profit case an agent could make over the rolling-rule baseline.

    python -m tensorfab.minifab.step0e --gate     # MS-C1 (K=1 with the nominal future == Step 0c's MPC, on UNIFORM),
                                                  # MS-C2 (sampler moments), timing of K=4 on UNIFORM
    python -m tensorfab.minifab.step0e            # the registered run (22 scenarios), alone
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from typing import Any, Dict, List

import numpy as np

from tensorfab import device

device.configure()

import jax.numpy as jnp  # noqa: E402

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import tile_state  # noqa: E402
from tensorfab.minifab.demand_probe import DISPATCH_FULL  # noqa: E402
from tensorfab.minifab.disrupt import CALENDAR, K_SLOTS, NEVER, RUNNING, DisruptedRule, with_book  # noqa: E402
from tensorfab.minifab.policies import BIG, DispatchRule  # noqa: E402
from tensorfab.minifab.step0 import EPS, INDEX, NAMES, NG, RO_RUN, tile  # noqa: E402
from tensorfab.minifab.step0b import GATES, CaseB, scenario, split_seq  # noqa: E402
from tensorfab.minifab.step0c import nominal, rolling  # noqa: E402

K_FUT = 4
WEEK = 2016
D1_TTF = (24 * 12, 76 * 12)       # running ticks (5-min ticks)
D1_REP = (72, 96)
D2_RATE, D2_REP = 1.0, (48, 144)  # outages per week; 4-12 h


def grid_k(cs: CaseB, K: int) -> List[DisruptedRule]:
    """The 12 dispatch rules with the 64 gates repeated K times: row f * 64 + g = gate g under future f."""
    S = cs.spec.shift_ticks
    la = np.array([-1 if L is None else L * S for L, _ in GATES], dtype=np.int32)
    cap = np.array([BIG if N is None else N for _, N in GATES], dtype=np.int32)
    return [DisruptedRule(with_book(DispatchRule(cs.spec, pr, mb, camp, lookahead=np.tile(la, K),
                                                 wip_cap=np.tile(cap, K)), cs.book_t["new"]), cs.kinds)
            for pr, mb, camp in DISPATCH_FULL]


def sample_futures(cs: CaseB, p, cond: str, K: int, rng: np.random.Generator):
    """K futures (trig [K,M,S], rep [K,M,S], down_until [K,M]) consistent with what is observable in policy state p."""
    bp, (trig, rep, idx, clock, pending, du) = p
    t = int(np.asarray(bp[2])[0])
    trig, rep = np.asarray(trig)[0], np.asarray(rep)[0]
    idx, clock, pending, du = (np.asarray(x)[0] for x in (idx, clock, pending, du))
    T, R, DU = np.repeat(trig[None], K, 0).copy(), np.repeat(rep[None], K, 0).copy(), np.repeat(du[None], K, 0).copy()
    for i in range(len(cs.machines)):
        kind = int(cs.kinds[i])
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
                if t + 1 < cs.H:
                    n = min(int(rng.poisson(D2_RATE * (cs.H - t) / WEEK)), K_SLOTS - s0)
                    T[f, i, s0:s0 + n] = np.sort(rng.integers(t + 1, cs.H, size=n))
                    R[f, i, s0:s0 + n] = rng.integers(lo, hi + 1, size=n)
    return T, R, DU


def nominal_future(cs: CaseB, p):
    _, (trig, rep, _, _, _, du) = nominal(cs, p)
    return np.asarray(trig), np.asarray(rep), np.asarray(du)


def continuation_s(cs: CaseB, gk, s, p, fut, k: int, sh, open_b) -> np.ndarray:
    """[768] window profits of every single rule from shift k to the end, averaged over the K futures in `fut`."""
    T, R, DU = fut
    K = T.shape[0]
    B = NG * K
    bp, (trig, rep, idx, clock, pending, du) = p
    pB = (tile(bp, B), (jnp.asarray(np.repeat(T, NG, 0), dtype=trig.dtype),
                        jnp.asarray(np.repeat(R, NG, 0), dtype=rep.dtype), tile(idx, B), tile(clock, B),
                        tile(pending, B), jnp.asarray(np.repeat(DU, NG, 0), dtype=du.dtype)))
    sB = tile(s, B)
    out = []
    for i in range(len(DISPATCH_FULL)):
        s_i, p_i = sB, pB
        for a, b in sh[k:]:
            s_i, p_i = cs.seg(gk[i], s_i, p_i, a, b)
        out.append(cs.profit(open_b, s_i).reshape(K, NG).mean(0))
    return np.concatenate(out)


def rolling_s(cs: CaseB, gk, sh, start_rule: str, futures):
    """Like step0c.rolling, but candidates are scored on futures(p) instead of the nominal (no-failure) one."""
    K = gk[0].base.lookahead.shape[0] // NG
    open_b = tile_state(cs.open1, NG * K)
    s, p = cs.open1, cs.init_pst(1)
    cur, seq, switches = start_rule, [], 0
    for k, (a, b) in enumerate(sh):
        prof = continuation_s(cs, gk, s, p, futures(p), k, sh, open_b)
        j = int(np.argmax(prof))
        if prof[j] > prof[INDEX[cur]] + EPS:
            cur, switches = NAMES[j], switches + 1
        seq.append(cur)
        s, p = cs.seg(cs.single(cur, "new"), s, p, a, b)
    return seq, float(cs.profit(cs.open1, s)[0]), switches


def gate(run) -> bool:
    ok = True
    cs = CaseB("UNIFORM")
    _, _, trig, rep, _ = scenario("UNIFORM", "D2", 0, cs.t_s, cs.H, cs.machines, WEEK)
    cs.trig, cs.rep = np.asarray(trig, dtype=np.int32), np.asarray(rep, dtype=np.int32)
    sh = cs.bounds(56)
    from tensorfab.minifab.demand_probe import grid_eval
    m1 = max(grid_eval(cs.pb, DISPATCH_FULL).items(), key=lambda kv: kv[1]["profit"])[0]
    # MS-C1: K = 1 with the nominal future reproduces Step 0c's MPC exactly (same choices, same profit)
    t0 = time.perf_counter()
    seq_c, mpc_c, _ = rolling(cs, sh, m1)
    t_c = time.perf_counter() - t0
    g1 = grid_k(cs, 1)
    seq_n, mpc_n, _ = rolling_s(cs, g1, sh, m1, lambda p: nominal_future(cs, p))
    c1 = abs(mpc_c - mpc_n)
    run.log(f"MS-C1 K=1 nominal vs Step 0c MPC on UNIFORM D2 seed 0: ${mpc_n:,.2f} vs ${mpc_c:,.2f}, diff {c1:.1e}, "
            f"same choices {seq_c == seq_n}")
    ok &= c1 <= 1e-6 and seq_c == seq_n
    # MS-C2: sampler moments at the window start (idx 0, clock 0, nothing down)
    rng = np.random.default_rng(0)
    p0 = cs.init_pst(1)
    cs1 = cs
    Td1, Rd1, _ = sample_futures(cs1, p0, "D1", 2000, rng)
    Td2, Rd2, _ = sample_futures(cs1, p0, "D2", 2000, rng)
    ic = cs1.machines.index("C")
    ie = cs1.machines.index("E")
    m_ttf, m_rep = float(Td1[:, ic, :].mean()), float(Rd1[:, ic, :].mean())
    n_out = float((Td2[:, ie, :] < NEVER).sum(1).mean())
    exp_out = D2_RATE * (cs1.H - cs1.t_s) / WEEK
    run.log(f"MS-C2 sampler: D1 TTF mean {m_ttf:.1f} (expect {sum(D1_TTF) / 2:.1f}), repair {m_rep:.2f} "
            f"(expect {sum(D1_REP) / 2:.1f}); D2 outages per window {n_out:.2f} (expect {exp_out:.2f})")
    ok &= abs(m_ttf - sum(D1_TTF) / 2) < 5 and abs(m_rep - sum(D1_REP) / 2) < 0.5 and abs(n_out - exp_out) < 0.15
    # timing of the registered K
    gk = grid_k(cs, K_FUT)
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    seq_s, mpc_s, sw = rolling_s(cs, gk, sh, m1, lambda p: sample_futures(cs, p, "D2", K_FUT, rng))
    t_s = time.perf_counter() - t0
    ref, _ = cs.reference(seq_s, sh)
    run.log(f"timing: MPC {t_c:.0f} s, MPC-S (K={K_FUT}) {t_s:.0f} s per scenario; MPC-S reference diff "
            f"{abs(ref - mpc_s):.1e}; MPC-S - MPC ${mpc_s - mpc_c:,.0f} (UNIFORM, not a test pattern)")
    ok &= abs(ref - mpc_s) <= 1e-6
    run.set_metrics(c1=c1, same_choices=seq_c == seq_n, sampler={"ttf": m_ttf, "rep": m_rep, "d2_n": n_out,
                    "d2_expect": exp_out}, t_mpc=t_c, t_mpcs=t_s, ok=bool(ok))
    run.headline(f"Step 0e gate: {'PASS' if ok else 'FAIL'}; MPC-S {t_s:.0f} s per scenario")
    return bool(ok)


def analyze(res: Dict[str, Any], ro, C) -> Dict[str, Any]:
    """Rows, predictions MS1-MS3 and controls from per-scenario results (also usable on a partial run)."""
    lp = {P: float(ro[P]["lp"]) for P in ro}
    Bm = json.loads((RUNS_DIR / C["step0b_run"] / "metrics.json").read_text())["results"]
    rows = []
    for key, r in res.items():
        P = key.split("|")[0]
        c, b = C["results"][key], Bm[key]
        gap = (b["HS"] - c["MPC"]) / lp[P]
        d = (r["MS"] - c["MPC"]) / lp[P]
        rows.append({"key": key, "cond": key.split("|")[1], "ms_minus_mpc": d, "ms_minus_f": (r["MS"] - r["F"]) / lp[P],
                     "mpc_minus_f": (c["MPC"] - c["F"]) / lp[P], "hs_minus_mpc": gap,
                     "share": d / gap if gap > 0.001 else None, "f_same": abs(r["F"] - c["F"]) <= 1e-6})
    d = [x["ms_minus_mpc"] for x in rows]
    shr = [x["share"] for x in rows if x["share"] is not None]
    n = len(rows)
    pred = {
        "MS1": {"text": "mean (MPC-S - MPC) / LP over the 22 scenarios >= 0.25%", "p": 0.35,
                "value": float(np.mean(d)), "held": float(np.mean(d)) >= 0.0025},
        "MS2": {"text": "MPC-S beats MPC on >= 14 of 22 scenarios", "p": 0.45,
                "value": sum(x > 0 for x in d), "held": sum(x > 0 for x in d) >= 14},
        "MS3": {"text": "MPC-S closes >= 1/4 of the gap from MPC to Step 0b's hindsight switching (median, "
                        "scenarios with a gap > 0.1% of LP)", "p": 0.30,
                "value": float(np.median(shr)) if shr else None, "held": bool(shr) and float(np.median(shr)) >= 0.25},
    }
    c_ref = max(r["c_ref"] for r in res.values())
    f_same = all(x["f_same"] for x in rows)
    return {"rows": rows, "predictions": pred, "c_ref_worst": c_ref, "f_matches": f_same, "n": n,
            "mean_ms_minus_mpc": float(np.mean(d)), "wins": sum(x > 0 for x in d),
            "status": ("complete" if n == 22 else f"PARTIAL {n} of 22") if (c_ref <= 1e-6 and f_same)
            else "CONTROL FAILED"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--analyze", help="recompute predictions from a (partial) step0e run directory name")
    args = ap.parse_args()
    if args.gate:
        with Run("minifab_step0e_gate", params={"K": K_FUT}, note="Step 0e gate: K=1 nominal == Step 0c; sampler") as run:
            return 0 if gate(run) else 1
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    pats = list(ro)
    conds = [("D1", 0), ("D2", 0)]
    c_runs = sorted(q.name for q in RUNS_DIR.iterdir() if q.name.endswith("_minifab_step0c")
                    and (q / "metrics.json").exists())
    C = json.loads((RUNS_DIR / c_runs[-1] / "metrics.json").read_text())
    if args.analyze:
        mp = RUNS_DIR / args.analyze / "metrics.json"
        m = json.loads(mp.read_text()) if mp.exists() else {}
        if "results" not in m:
            m["results"] = json.loads((RUNS_DIR / args.analyze / "partial.json").read_text())
        m.update(analyze(m["results"], ro, C))
        mp.write_text(json.dumps(m, indent=1))
        print(m["status"], m["predictions"])
        return 0
    with Run("minifab_step0e", params={"patterns": pats, "conditions": conds, "K": K_FUT, "eps": EPS,
                                       "step0c_run": c_runs[-1], "prereg": "publication_plan.md §3.5.11"},
             note="agent Step 0e: sampled-future rolling re-selection vs Step 0c's nominal one") as run:
        res: Dict[str, Any] = {}
        with LoadMonitor() as lm:
            for P in pats:
                base = CaseB(P)
                gk = grid_k(base, K_FUT)
                m1 = ro[P]["rule"]
                for cond, sd in conds:
                    t0 = time.perf_counter()
                    _, _, trig, rep, _ = scenario(P, cond, sd, base.t_s, base.H, base.machines, WEEK)
                    base.trig, base.rep = np.asarray(trig, dtype=np.int32), np.asarray(rep, dtype=np.int32)
                    sh = base.bounds(56)
                    rng = np.random.default_rng([zlib.crc32(P.encode()), {"D1": 1, "D2": 2}[cond], sd, 7])
                    seq, MS, sw = rolling_s(base, gk, sh, m1, lambda p: sample_futures(base, p, cond, K_FUT, rng))
                    ref, ne = base.reference(seq, sh)
                    F = base.evaluate(split_seq(m1, base.book_bounds()), base.book_bounds())
                    res[f"{P}|{cond}|{sd}"] = {"F": F, "MS": MS, "switches": sw, "rules": len(set(seq)), "seq": seq,
                                               "ref": ref, "c_ref": abs(ref - MS), "repairs": ne,
                                               "wall_s": round(time.perf_counter() - t0, 1)}
                    run.log(f"  {P} {cond} seed {sd}: {time.perf_counter() - t0:.0f} s, {sw} switches, "
                            f"reference diff {abs(ref - MS):.1e}")
                    (run.dir / "partial.json").write_text(json.dumps(res))
            load = lm.summary()
        out = analyze(res, ro, C)
        run.set_metrics(results=res, load=load, step0c_run=c_runs[-1], partial=False, **out)
        run.headline(f"Step 0e: MPC-S - MPC mean {100 * out['mean_ms_minus_mpc']:.2f}% of LP, wins {out['wins']} of "
                     f"{len(res)}; reference diff {out['c_ref_worst']:.1e}; {out['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
