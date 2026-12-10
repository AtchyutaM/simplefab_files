"""
step0c — agent Step 0c: the rolling-rule baseline (plan §3.5.9). A reactive method that needs no learning: at the start
of every shift, score all 768 rules for the rest of the month from the CURRENT state, assuming no further failures
(machines already failed or failing are repaired after the EXPECTED repair time: the true end is not known), and run
the best one for the shift. Same machine-disruption scenarios as Step 0b (D1, D2; identical scripts by seed).

It answers: how much of Step 0b's hindsight room (HS - F) does a fast, foresight-free re-selection capture?

    python -m tensorfab.minifab.step0c --seeds-d 2      # alone
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List

import numpy as np

from tensorfab import device

device.configure()

import jax.numpy as jnp  # noqa: E402

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import tile_state  # noqa: E402
from tensorfab.minifab.demand_probe import DISPATCH_FULL  # noqa: E402
from tensorfab.minifab.disrupt import NEVER  # noqa: E402
from tensorfab.minifab.step0 import EPS, INDEX, NAMES, NG, RO_RUN, tile  # noqa: E402
from tensorfab.minifab.step0b import CaseB, scenario, split_seq  # noqa: E402

EXP_REP = {"C": 84, "D": 84, "E": 96}   # expected repair ticks: D1 uniform 72..96, D2 uniform 48..144 (4-12 h)


def nominal(cs: CaseB, p):
    """Policy state with every FUTURE failure removed and known repairs ending at their expected time."""
    bp, (trig, rep, idx, clock, pending, down_until) = p
    t = bp[2][:, None]
    K = trig.shape[2]
    slots = jnp.arange(K)[None, None, :]
    exp = jnp.asarray([EXP_REP.get(m, 0) for m in cs.machines], dtype=trig.dtype)[None, :]
    trig_n = jnp.where(slots >= idx[..., None], NEVER, trig)
    rep_n = jnp.where((slots == idx[..., None]) & pending[..., None], exp[..., None], rep)
    prev = jnp.maximum(idx - 1, 0)[..., None]
    start = down_until - jnp.take_along_axis(rep, prev, axis=2)[..., 0]
    down = t < down_until
    du_n = jnp.where(down, jnp.maximum(start + exp, t + 1), down_until)
    return bp, (trig_n, rep_n, idx, clock, pending, du_n)


def continuation(cs: CaseB, s, p, k: int, sh) -> np.ndarray:
    """[768] window profits: every single rule from shift k to the end, from state (s, p), shift by shift."""
    sN, pN = tile(s, NG), tile(p, NG)
    out = []
    for i in range(len(DISPATCH_FULL)):
        s_i, p_i = sN, pN
        for a, b in sh[k:]:
            s_i, p_i = cs.seg(cs.grid["new"][i], s_i, p_i, a, b)
        out.append(cs.profit(tile_state(cs.open1, NG), s_i))
    return np.concatenate(out)


def rolling(cs: CaseB, sh, start_rule: str):
    s, p = cs.open1, cs.init_pst(1)
    cur, seq, switches = start_rule, [], 0
    for k, (a, b) in enumerate(sh):
        prof = continuation(cs, s, nominal(cs, p), k, sh)
        j = int(np.argmax(prof))
        if prof[j] > prof[INDEX[cur]] + EPS:
            cur, switches = NAMES[j], switches + 1
        seq.append(cur)
        s, p = cs.seg(cs.single(cur, "new"), s, p, a, b)
    return seq, float(cs.profit(cs.open1, s)[0]), switches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-d", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    pats = ["UNIFORM"] if args.smoke else list(ro)
    conds = [("D1", s) for s in range(args.seeds_d)] + [("D2", s) for s in range(args.seeds_d)]
    if args.smoke:
        conds = [("D1", 0)]
    name = "minifab_step0c_smoke" if args.smoke else "minifab_step0c"
    with Run(name, params={"patterns": pats, "conditions": conds, "exp_rep": EXP_REP, "eps": EPS,
                           "prereg": "publication_plan.md §3.5.9"},
             note="agent Step 0c: rolling re-selection of the best rule each shift, no foresight") as run:
        res: Dict[str, Any] = {}
        with LoadMonitor() as lm:
            for P in pats:
                base = CaseB(P)
                m1 = ro[P]["rule"] if P in ro else None
                if m1 is None:
                    from tensorfab.minifab.demand_probe import grid_eval
                    m1 = max(grid_eval(base.pb, DISPATCH_FULL).items(), key=lambda kv: kv[1]["profit"])[0]
                for cond, sd in conds:
                    t0 = time.perf_counter()
                    _, _, trig, rep, desc = scenario(P, cond, sd, base.t_s, base.H, base.machines, 2016)
                    base.trig, base.rep = np.asarray(trig, dtype=np.int32), np.asarray(rep, dtype=np.int32)
                    sh = base.bounds(56)
                    bb = base.book_bounds()
                    F = base.evaluate(split_seq(m1, bb), bb)
                    seq, MPC, sw = rolling(base, sh, m1)
                    ref, ne = base.reference(seq, sh)
                    res[f"{P}|{cond}|{sd}"] = {"F": F, "MPC": MPC, "switches": sw, "rules": len(set(seq)),
                                               "ref": ref, "c_ref": abs(ref - MPC), "repairs": ne, "seq": seq,
                                               "wall_s": round(time.perf_counter() - t0, 1)}
                    run.log(f"  {P} {cond} seed {sd}: {time.perf_counter() - t0:.0f} s, {sw} switches, {ne} repairs, "
                            f"reference diff {abs(ref - MPC):.1e}")
            load = lm.summary()
        out: Dict[str, Any] = {"results": res, "load": load, "c_ref_worst": max(r["c_ref"] for r in res.values())}
        if not args.smoke:
            b_runs = sorted(q.name for q in RUNS_DIR.iterdir() if q.name.endswith("_minifab_step0b")
                            and (q / "metrics.json").exists())
            B = json.loads((RUNS_DIR / b_runs[-1] / "metrics.json").read_text())
            lp = {P: float(ro[P]["lp"]) for P in pats}
            rows, f_same = [], True
            for key, r in res.items():
                P = key.split("|")[0]
                b = B["results"][key]
                f_same &= abs(b["F"] - r["F"]) <= 1e-6
                room = (b["HS"] - b["F"]) / lp[P]
                rows.append({"key": key, "cond": key.split("|")[1], "mpc_gain": (r["MPC"] - r["F"]) / lp[P],
                             "room": room, "share": ((r["MPC"] - r["F"]) / lp[P] / room) if room > 0.001 else None,
                             "hs_minus_mpc": (b["HS"] - r["MPC"]) / lp[P]})
            g = [x["mpc_gain"] for x in rows]
            sh_ = [x["share"] for x in rows if x["share"] is not None]
            pred = {
                "MR1": {"text": "mean (MPC - F) / LP over the machine-disruption scenarios >= 0.5%", "p": 0.40,
                        "value": float(np.mean(g)), "held": float(np.mean(g)) >= 0.005},
                "MR2": {"text": "rolling re-selection captures >= half of Step 0b's room (median share)", "p": 0.35,
                        "value": float(np.median(sh_)) if sh_ else None,
                        "held": bool(sh_) and float(np.median(sh_)) >= 0.5},
                "MR3": {"text": "rolling re-selection does worse than the fixed rule on >= 25% of scenarios", "p": 0.40,
                        "value": float(np.mean([x < 0 for x in g])), "held": float(np.mean([x < 0 for x in g])) >= 0.25},
            }
            out.update({"step0b_run": b_runs[-1], "rows": rows, "predictions": pred, "f_matches_step0b": f_same,
                        "status": "complete" if (f_same and out["c_ref_worst"] <= 1e-6) else "CONTROL FAILED"})
        run.set_metrics(**out)
        run.headline(f"Step 0c{' SMOKE' if args.smoke else ''}: {len(res)} scenarios; reference diff "
                     f"{max(r['c_ref'] for r in res.values()):.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
