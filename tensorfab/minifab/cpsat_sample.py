"""
cpsat_sample — stage 3: CP-SAT on a sample of test months without disruptions (publication plan §3.5.18).

On each sampled month's KNOWN orders without disruptions, from the fixed warm-up, CP-SAT (the time-indexed window model
`minifab/cpsat.py`, exact against the reference simulator) runs for 30 minutes on 8 workers, hinted with F's schedule
(F = the best of the 768 fixed rules on the month, from stage 1) — the same set-up as phase RO's "CP-SAT from the rule".
Compared on the same month: F and the no-foresight teacher (stage 1's run) and the LP bound (stage 1's LP-bounds run).

The sample: test sets T2 and T3, their no-disruption months only, loads 35, 55, 75, 95 and 115%, two months per load
and set drawn by a fixed seed (20 months). T1's eleven patterns already have phase RO's 30-minute CP-SAT draws; two of
them are re-solved first as a control (they must land within CONTROL_TOL of phase RO's draws, else the run stops).

Every schedule is scored three ways: the reference simulator, the CP-SAT model pinned to it, and (CP-SAT's incumbent)
the tensor simulator. CP-SAT runs are run ALONE (HANDOFF.md; memory: concurrent load degrades incumbents).

    python -m tensorfab.minifab.cpsat_sample --list            # the sample, nothing solved
    python -m tensorfab.minifab.cpsat_sample --smoke           # one control + one month, 30 s each (a smoke run)
    python -m tensorfab.minifab.cpsat_sample                   # controls + 20 months, 1,800 s each (~11.5 h, alone)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import numpy as np

from tensorfab import device

device.configure()

from minifab import cpsat  # noqa: E402
from minifab.policies import make_policy  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_cpsat import to_tensor_tape  # noqa: E402
from tensorfab.minifab.demand_probe import exact_terms  # noqa: E402
from tensorfab.minifab.step0 import RO_RUN  # noqa: E402

SEED = 20261220                     # draws the sample
SETS = ("T2", "T3")
LOADS = (35, 55, 75, 95, 115)       # % of capacity: present in both T2 and T3
PER_LOAD = 2
BUDGET = 1800.0                     # seconds per solve
WORKERS = 8
CP_SEED = 0                         # CP-SAT's random seed (phase RO's draws used 0)
CHECKPOINTS = (60.0, 120.0, 300.0, 600.0, 1800.0)
CONTROL = {"ALTERNATING_92": "20261111-223341_minifab_demand_cpsat",
           "PEAK_120": "20261112-224725_minifab_demand_cpsat"}
CONTROL_TOL = 50.0                  # dollars between this draw and phase RO's draw
EXACT_TOL, TENSOR_TOL = 1e-6, 1e-2  # dollars: reference vs pinned model; tensor (float32) vs reference
LOAD_FLAG = 10.5                    # mean machine load above this during a solve = something else was running
DEADLINE = "2026-12-21T09:00"       # stop rule: no solve starts that could not end by then
BASE_RUN = "20261219-174215_minifab_baselines"
LP_RUN = "20261219-174324_minifab_lp_bounds"


# ---------------------------------------------------------------------------------------------------------------------
def sample():
    """The 20 sampled months, in solving order (set, then load)."""
    ts = M.test_sets()
    rng = np.random.default_rng(SEED)
    out = []
    for k in SETS:
        clean = [m for m in ts[k] if m.cond == "none"]
        for u in LOADS:
            pool = [m for m in clean if m.u == u]
            assert pool, (k, u)
            pick = sorted(int(i) for i in rng.choice(len(pool), PER_LOAD, replace=False))
            out += [pool[i] for i in pick]
    return out


def stage1():
    """Stage 1's rows on the clean months (F's name and profit, the teacher) and the LP bounds, keyed by weekly orders."""
    rows = json.loads((RUNS_DIR / BASE_RUN / "metrics.json").read_text())["rows"]
    base = {(r["set"], tuple(r["weekly"])): r for r in rows if r["cond"] == "none"}
    lp = {tuple(r["weekly"]): r for r in json.loads((RUNS_DIR / LP_RUN / "metrics.json").read_text())["rows"]}
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    return base, lp, ro


def label(m: M.Month) -> str:
    return m.pattern if m.pattern else f"{m.set} u={m.u:g}% {m.family} {m.setting} {list(m.weekly)}"


def at_time(curve, t):
    vals = [p for (s, p, *_) in curve if s <= t]
    return max(vals) if vals else None


# ---------------------------------------------------------------------------------------------------------------------
def solve_month(env: AgentEnv, m: M.Month, f_name: str, f_expected: float, budget: float, log):
    """F replayed and pinned (the hint), CP-SAT from it, its incumbent scored three ways."""
    cfg = env.cfg_for(env.scenario(m.pattern if m.pattern else list(m.weekly), "none", 0))
    w, _ = cpsat.open_window(cfg)
    p_f, _, fab_f = cpsat.replay(cfg, make_policy(cfg, f_name))
    st_f = cpsat.starts_from_jobs(fab_f, w)
    ev_f = cpsat.evaluate(w, st_f)
    f_ok = (ev_f.profit is not None and abs(p_f - f_expected) <= EXACT_TOL and abs(ev_f.profit - p_f) <= EXACT_TOL
            and fab_f.invalid_total == 0)
    t0 = time.perf_counter()
    model = cpsat.WindowModel(w)
    build = time.perf_counter() - t0
    lines = []
    c0 = time.process_time()
    with LoadMonitor() as lm:
        res = model.solve(budget, workers=WORKERS, hint=ev_f.values, seed=CP_SEED, log=lines)
    load = lm.summary()
    load["cpu_s"] = round(time.process_time() - c0, 1)
    out = {"F": f_name, "F_expected": f_expected, "F_ref": p_f, "F_pinned": ev_f.profit, "F_ok": f_ok,
           "status": res.status, "wall": res.wall, "build_s": round(build, 2), "model": model.stats(), "load": load,
           "disturbed": res.status != "OPTIMAL" and res.wall < 0.95 * budget,
           "load_flag": (load.get("load_mean") or 0) > LOAD_FLAG}
    if res.profit is None:
        out.update(cp=None, cp_ok=False)
        return out, None, lines
    tape_ref = cpsat.to_tape(w, res.starts)
    p_sol, _, fab = cpsat.replay(cfg, cpsat.TapePolicy(cfg, tape_ref, w.t0))
    pb = Problem(cfg)
    tape_ten = to_tensor_tape(cfg, pb.spec, tape_ref)
    p_ten = float(exact_terms(pb, tape_ten[:, None, :])[-1, 0])
    cp_ok = abs(p_sol - res.profit) <= EXACT_TOL and abs(p_ten - res.profit) <= TENSOR_TOL and fab.invalid_total == 0
    out.update(cp=res.profit, cp_ref=p_sol, cp_tensor=p_ten, refused=int(fab.invalid_total), cp_ok=cp_ok,
               bound=res.bound, terms=res.terms, curve=[list(c) for c in res.curve],
               at={f"{c:.0f}s": at_time(res.curve, c) for c in CHECKPOINTS})
    return out, {"tape_ref": tape_ref, "tape_tensor": tape_ten}, lines


def verdicts(rows, ctl):
    """The pre-registered predictions of plan §3.5.18, computed (None where the data do not exist)."""
    if not rows:
        return {}
    cp = np.array([r["cp"] for r in rows], float)
    F = np.array([r["F_ref"] for r in rows], float)
    T = np.array([r["teacher"] for r in rows], float)
    L = np.array([r["lp"] for r in rows], float)
    gap = L - F
    share = np.where(gap > 1e-6, (cp - F) / np.where(gap > 1e-6, gap, 1.0), np.nan)
    t_beats = int(np.sum(T > cp + 1e-6))
    cp_bound = np.array([r["bound"] for r in rows], float)
    return {
        "n": len(rows),
        "C0": all(r["F_ok"] and r["cp_ok"] for r in rows) and all(c["F_ok"] and c["cp_ok"] for c in ctl),
        "C1": bool(ctl) and all(c.get("control_ok") for c in ctl),
        "S1": bool(np.all(cp >= F - EXACT_TOL)), "S1_count": int(np.sum(cp >= F - EXACT_TOL)),
        "S2_median_share": float(np.nanmedian(share)), "S2": bool(0.05 <= np.nanmedian(share) <= 0.25),
        "S3_teacher_beats_cp": t_beats, "S3": t_beats >= (len(rows) + 1) // 2,
        "S4_cp_bound_looser": int(np.sum(cp_bound > L + 1e-6)), "S4": bool(np.all(cp_bound > L + 1e-6)),
        "S5_short": sum(r["disturbed"] for r in rows + ctl), "S5_load_flag": sum(r["load_flag"] for r in rows + ctl),
        "S5": not any(r["disturbed"] or r["load_flag"] for r in rows + ctl),
    }


# ---------------------------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print the sample and the controls; solve nothing")
    ap.add_argument("--smoke", action="store_true", help="one control and one month at 30 s: plumbing only")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--deadline", default=DEADLINE)
    args = ap.parse_args()
    months = sample()
    base, lp, ro = stage1()
    if args.list:
        print(f"controls (phase RO's draws, tolerance ${CONTROL_TOL:g}): "
              + ", ".join(f"{P} ${json.loads((RUNS_DIR / r / 'metrics.json').read_text())['incumbent']:,.2f} ({r})"
                          for P, r in CONTROL.items()))
        for j, m in enumerate(months):
            b, l_ = base[(m.set, m.weekly)], lp[m.weekly]["bound"]
            print(f"  [{j + 1:2d}] {label(m):<52} F {b['F']:<24} F ${b['F_actual']:>9,.2f}  teacher "
                  f"${b['T_profit']:>9,.2f}  LP ${l_:>9,.2f}  gap ${l_ - b['F_actual']:>7,.0f}")
        return 0
    budget = 30.0 if args.smoke else args.budget
    deadline = datetime.fromisoformat(args.deadline)
    name = "minifab_cpsat_sample_smoke" if args.smoke else "minifab_cpsat_sample"
    params = {**vars(args), "budget": budget, "workers": WORKERS, "cp_seed": CP_SEED, "seed": SEED, "loads": LOADS,
              "per_load": PER_LOAD, "sets": SETS, "control": CONTROL, "control_tol": CONTROL_TOL}
    with Run(name, params=params, note="stage 3: CP-SAT from F on sampled clean test months (plan §3.5.18)") as run:
        run.log(device.describe())
        env = AgentEnv("PEAK_120")
        ctl, rows, stopped = [], [], None

        def record(j, n, m, r, sched, lines, extra):
            row = {"set": m.set, "u": m.u, "family": m.family, "setting": m.setting, "weekly": list(m.weekly),
                   **extra, **r}
            tag = f"{j:02d}" if j >= 0 else f"c{-j}"
            if sched is not None:
                np.savez_compressed(run.dir / f"schedule_{tag}.npz", **sched)
            (run.dir / f"cpsat_log_{tag}.txt").write_text("\n".join(lines) + "\n")
            cp = r.get("cp")
            run.log(f"  [{n}] {label(m)}: F ${r['F_ref']:,.2f} ({'ok' if r['F_ok'] else 'F MISMATCH'}); CP-SAT "
                    + (f"${cp:,.2f} ({r['status']}, {r['wall']:.0f} s, load {r['load'].get('load_mean')}; "
                       f"reference ${r['cp_ref']:,.2f}, tensor ${r['cp_tensor']:,.2f}: "
                       f"{'agree' if r['cp_ok'] else 'DISAGREE'})" if cp is not None else f"none ({r['status']})")
                    + "".join(f"; {k} ${v:,.2f}" for k, v in extra.items() if isinstance(v, float))
                    + ("  ** STOPPED SHORT OF THE BUDGET **" if r["disturbed"] else "")
                    + ("  ** MACHINE LOAD HIGH **" if r["load_flag"] else ""))
            return row

        def time_left():
            return (deadline - datetime.now()).total_seconds() > budget + 120

        # ---- controls: two of T1's patterns, against phase RO's draws ---------------------------------------------
        if True:                                   # the smoke runs the first control too (plumbing; 30 s cannot match)
            for i, (P, rid) in enumerate(list(CONTROL.items())[:1] if args.smoke else CONTROL.items(), 1):
                m = M.named("control", P, "none", 0)
                ref = json.loads((RUNS_DIR / rid / "metrics.json").read_text())["incumbent"]
                r, sched, lines = solve_month(env, m, ro[P]["rule"], ro[P]["rule_profit"], budget, run.log)
                ok = r["F_ok"] and r["cp_ok"] and abs(r["cp"] - ref) <= CONTROL_TOL
                ctl.append(record(-i, f"control {i}/{len(CONTROL)}", m, r, sched, lines,
                                  {"ro_cp": ref, "ro_run": rid, "diff": r["cp"] - ref if r["cp"] else None,
                                   "control_ok": ok}))
                diff = "n/a" if r["cp"] is None else f"${r['cp'] - ref:+,.2f}"
                run.log(f"      vs phase RO's draw ${ref:,.2f}: difference {diff} -> {'pass' if ok else 'FAIL'}")
                (run.dir / "partial.json").write_text(json.dumps({"control": ctl, "rows": rows}, default=float))
            if not args.smoke and not all(c["control_ok"] for c in ctl):
                stopped = "control failed"
                run.log("  CONTROL FAILED: stopping before the test months (stop rule)")

        # ---- the sampled months ---------------------------------------------------------------------------------
        todo = months[:1] if args.smoke else months
        for j, m in enumerate(todo):
            if stopped:
                break
            if not args.smoke and not time_left():
                stopped = f"deadline {args.deadline}"
                run.log(f"  DEADLINE: {len(todo) - j} months not started (stop rule)")
                break
            b = base[(m.set, m.weekly)]
            r, sched, lines = solve_month(env, m, b["F"], b["F_actual"], budget, run.log)
            rows.append(record(j, f"{j + 1}/{len(todo)}", m, r, sched, lines,
                               {"teacher": b["T_profit"], "lp": lp[m.weekly]["bound"]}))
            (run.dir / "partial.json").write_text(json.dumps({"control": ctl, "rows": rows}, default=float))
            if not (r["F_ok"] and r["cp_ok"]):
                stopped = "a schedule's scores disagree"
                run.log("  SCORES DISAGREE: stopping (stop rule)")

        # ---- a disturbed solve is re-run once, at the end, alone ------------------------------------------------
        reruns = []
        for row, m in [(r, mm) for r, mm in zip(rows, todo) if r["disturbed"]]:
            if stopped or args.smoke or not time_left():
                break
            b = base[(m.set, m.weekly)]
            r, sched, lines = solve_month(env, m, b["F"], b["F_actual"], budget, run.log)
            reruns.append(record(100 + len(reruns), "re-run", m, r, sched, lines,
                                 {"teacher": b["T_profit"], "lp": lp[m.weekly]["bound"]}))

        v = verdicts(rows, ctl) if not args.smoke else {}
        run.set_metrics(control=ctl, rows=rows, reruns=reruns, stopped=stopped, verdicts=v,
                        prereg="publication_plan.md §3.5.18")
        if args.smoke:
            ok = all(x["F_ok"] and x.get("cp_ok") for x in rows + ctl)
            run.headline(f"CP-SAT sample smoke: 1 control + 1 month, {budget:.0f} s each; F replays and CP-SAT "
                         f"scores {'all agree' if ok else 'DISAGREE'} (plumbing only)")
        elif v:
            run.headline(f"CP-SAT sample: control {'pass' if v['C1'] else 'FAIL'}; {v['n']} months"
                         + (f" (stopped: {stopped})" if stopped else "")
                         + f"; CP-SAT >= F in {v['S1_count']}, median share of F's LP gap {v['S2_median_share']:.2f}; "
                         f"teacher beats CP-SAT in {v['S3_teacher_beats_cp']}; scores agree {v['C0']}")
        else:
            run.headline(f"CP-SAT sample: no test month solved (stopped: {stopped})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
