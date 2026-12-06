"""
setup_grad_check — does the differentiable last step (`Relax(setup_grad=True)`) predict E's decisions better than the
default relaxation, which holds E's last step fixed in the backward pass?

Pre-registered 2026-11-15 before any run (publication plan §2.11.2 item 6; register "Phase SG"):

  bases    the cold gradient's g3 schedule (best of seeds 0-2, as logged by the campaign) on each of the 11 campaign
           patterns at W = 14: the points the optimiser actually ends at
  flips    E: at every tick where E is free to start in the base run, both alternative options (idle / step 3 /
           step 6). Control: N_CTRL random flips on A-D at ticks where that machine is free. Plumbing: N_BUSY flips
           on E at ticks where E is busy, which must change nothing
  truth    each flipped tape replayed in the exact tensor sim (window profit; E's set-up count)
  forecast the profit gradient of both relaxations at the base schedule (scores 2 x one-hot, as demand_probe part 3):
           predicted change = g[t, m, new] - g[t, m, old]
  measure  sign agreement on flips that change the exact profit, against the majority-sign bar; rank correlation as
           a secondary. Flips split by whether they change E's set-up count

  C0 (gate)  plumbing: each base replay equals its logged reference profit (1e-3 relative); both relaxations' in-graph
             window profit equals the exact one (1e-5 relative, float32); every busy-tick flip changes nothing
  K1 (kill)  pooled over 11 patterns, on E flips that change E's set-up count, the new gradient's sign agreement is
             >= the default's + 5 points AND above the majority-sign bar. Fails -> stop; no campaign
  K2 (kill)  no harm, pooled: on E flips that change no set-ups, and on A-D flips, new >= default - 2 points
  P1         default agreement is lower on set-up-changing E flips than on E flips that change none (0.7)
  P2         new > default on set-up-changing E flips on >= 8 of 11 patterns (0.5)
  P3         K1 holds (0.45)

    python -m tensorfab.minifab.setup_grad_check                 # ~10 min, run alone
    python -m tensorfab.minifab.setup_grad_check --patterns PEAK_100 --n-ctrl 64 --n-busy 16    # smoke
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

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.demand_probe import flip_stats  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402

CHUNK = 512
SCALE = 2.0                 # scores = SCALE x one-hot around the base schedule (demand_probe part 3)
MODES = {"default": Relax(mode="st"), "setup_grad": Relax(mode="st", setup_grad=True)}
CATS = ("E_setup", "E_nosetup", "ctrl")


def g3_of(P: str, W: int):
    """(grad run, seed, tape [Hw, M], logged reference profit) of the campaign's g3 on pattern P."""
    from tensorfab.minifab import campaign as C
    L = C.load_ledger()["steps"]
    g = L[f"F-g{W}" if P == "ALTERNATING_92" else f"S-{P}-g"]["run"]
    m = json.loads((RUNS_DIR / g / "metrics.json").read_text())
    s3 = max((s for s in m["seeds"] if s["seed"] in (0, 1, 2)), key=lambda s: s["profit"])
    tape = np.load(RUNS_DIR / g / "schedules.npz")[f"seed{s3['seed']}"]
    return g, int(s3["seed"]), np.asarray(tape, np.int32), float(s3["reference_profit"])


def free_ticks(tr, m: int) -> np.ndarray:
    """[Hw] bool: machine m is free at tick t's start phase (every lot inside completes by t). Tick 0 left out."""
    lots = np.asarray(tr.inside)[:, 0, m].sum(axis=-1)                     # [Hw] at the end of each tick
    rw = np.asarray(tr.run_w)[:, 0, m]
    rem = np.where(lots > 0, rw / np.maximum(lots, 1), 0.0)
    free = np.zeros(lots.shape[0], dtype=bool)
    free[1:] = rem[:-1] <= 1.0
    return free


def exact_flips(pb: Problem, tape: np.ndarray, ticks, mach, news, E: int):
    """Exact window profit and E set-up count for every single flip of `tape` [Hw, M]."""
    n = len(ticks)
    prof, setups = np.zeros(n), np.zeros(n)
    s_open = pb.open_state(CHUNK)
    for lo in range(0, n, CHUNK):
        hi = min(n, lo + CHUNK)
        fl = np.repeat(tape[:, None, :], CHUNK, axis=1)                    # fixed shape: one compile
        idx = np.arange(hi - lo)
        fl[ticks[lo:hi], idx, mach[lo:hi]] = news[lo:hi]
        fin = pb.run_tape(s_open, fl)
        prof[lo:hi] = np.asarray(pb.score(s_open, fin)["profit"], np.float64)[: hi - lo]
        setups[lo:hi] = np.asarray(fin.setups)[: hi - lo, E]
    return prof, setups


def main() -> int:
    from tensorfab.minifab import campaign as C
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", default=["ALTERNATING_92"] + list(C.SWEEP))
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--n-ctrl", type=int, default=1000)
    ap.add_argument("--n-busy", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    with Run("minifab_setup_grad_check", params=vars(args).copy(),
             note="sign test of Relax(setup_grad=True) against the default relaxation around each pattern's g3 "
                  "schedule (pre-registered: plan §2.11.2 item 6)") as run, LoadMonitor() as lm:
        out: Dict[str, Any] = {}
        pooled = {mode: {c: ([], []) for c in CATS} for mode in MODES}
        c0_bad: List[str] = []
        for P in args.patterns:
            t0 = time.perf_counter()
            cfg = make_demand_config(P, warmup_shifts=args.warmup)
            pb = Problem(cfg)
            sp = pb.spec
            E = sp.machines.index("E")
            g, seed, tape, ref = g3_of(P, args.warmup)
            s1 = pb.open_state(1)
            fin, tr = pb.run_tape(s1, tape[:, None, :], trace=True)
            base = float(np.asarray(pb.score(s1, fin)["profit"])[0])
            base_setups = float(np.asarray(fin.setups)[0, E])
            ok_base = abs(base - ref) <= 1e-3 * max(1.0, abs(ref))

            # flips: every E alternative at E-free ticks; A-D controls at free ticks; E at busy ticks (plumbing)
            fe = np.nonzero(free_ticks(tr, E))[0]
            nE = int(sp.n_valid_opts[E])
            e_t = np.repeat(fe, nE - 1)
            e_new = np.array([o for t in fe for o in range(nE) if o != tape[t, E]], dtype=np.int32)
            pairs = [(m, t) for m in range(sp.M) if m != E for t in np.nonzero(free_ticks(tr, m))[0]]
            pick = rng.choice(len(pairs), size=min(args.n_ctrl, len(pairs)), replace=False)
            c_m = np.array([pairs[i][0] for i in pick], dtype=np.int32)
            c_t = np.array([pairs[i][1] for i in pick], dtype=np.int32)
            c_new = np.array([rng.choice([o for o in range(int(sp.n_valid_opts[m])) if o != tape[t, m]])
                              for m, t in zip(c_m, c_t)], dtype=np.int32)
            busy = np.nonzero(~free_ticks(tr, E))[0]
            busy = busy[busy > 0]
            b_t = rng.choice(busy, size=min(args.n_busy, len(busy)), replace=False)
            b_new = np.array([rng.choice([o for o in range(nE) if o != tape[t, E]]) for t in b_t], dtype=np.int32)

            ticks = np.concatenate([e_t, c_t, b_t]).astype(np.int64)
            mach = np.concatenate([np.full(len(e_t), E), c_m, np.full(len(b_t), E)]).astype(np.int64)
            news = np.concatenate([e_new, c_new, b_new]).astype(np.int32)
            olds = tape[ticks, mach]
            kind = np.array(["E"] * len(e_t) + ["ctrl"] * len(c_t) + ["busy"] * len(b_t))
            prof, setups = exact_flips(pb, tape, ticks, mach, news, E)
            act = prof - base
            dsu = setups - base_setups
            busy_moved = int(np.sum((kind == "busy") & ((np.abs(act) > 0) | (dsu != 0))))

            # forecasts from both relaxations
            rec: Dict[str, Any] = {"grad_run": g, "g3_seed": seed, "base_profit": base, "logged_reference": ref,
                                   "base_matches": ok_base, "base_E_setups": base_setups,
                                   "n_flips": {k: int(np.sum(kind == k)) for k in ("E", "ctrl", "busy")},
                                   "busy_flips_moved": busy_moved, "modes": {}}
            cats = {"E_setup": (kind == "E") & (dsu != 0), "E_nosetup": (kind == "E") & (dsu == 0),
                    "ctrl": kind == "ctrl"}
            rec["n_cat"] = {c: int(v.sum()) for c, v in cats.items()}
            preds = {}
            for mode, relax in MODES.items():
                d = DiffMiniFab(sp, relax)
                s0 = d.from_exact(s1)
                th = d.encode(jnp.asarray(tape[:, None, :]), SCALE)
                p, gr = d.value_and_grad(th, s0=s0, t0=pb.t_s)
                win = float(np.asarray(p)[0] - np.asarray(d.profit(s0))[0])
                fwd_ok = abs(win - base) <= 1e-5 * max(1.0, abs(base))
                G = np.asarray(gr, np.float64)[0]                                  # [Hw, M, O]
                pred = G[ticks, mach, news] - G[ticks, mach, olds]
                preds[mode] = pred
                st = {c: flip_stats(pred[v], act[v]) for c, v in cats.items()}
                rec["modes"][mode] = {"window_profit_in_graph": win, "fwd_matches": fwd_ok,
                                      "grad_norm": float(np.linalg.norm(G)), "stats": st}
                for c, v in cats.items():
                    pooled[mode][c][0].append(pred[v])
                    pooled[mode][c][1].append(act[v])
                if not fwd_ok:
                    c0_bad.append(f"{P} {mode}: in-graph ${win:,.4f} vs exact ${base:,.4f}")
            if not ok_base:
                c0_bad.append(f"{P}: base replay ${base:,.4f} vs logged ${ref:,.4f}")
            if busy_moved:
                c0_bad.append(f"{P}: {busy_moved} busy-tick flips changed something")
            out[P] = rec
            run.save_series(**{f"{P}_ticks": ticks, f"{P}_mach": mach, f"{P}_new": news, f"{P}_act": act,
                               f"{P}_dsetups": dsu, f"{P}_pred_default": preds["default"],
                               f"{P}_pred_setup_grad": preds["setup_grad"]})
            line = [f"{P:<16} g3 seed {seed}, ${base:,.2f} ({'matches' if ok_base else 'DIFFERS'}); E set-ups "
                    f"{base_setups:.0f}; flips E {rec['n_flips']['E']}, ctrl {rec['n_flips']['ctrl']}, busy "
                    f"{rec['n_flips']['busy']} (moved {busy_moved}); {time.perf_counter() - t0:.0f}s"]
            for c in CATS:
                a, b = rec["modes"]["default"]["stats"][c], rec["modes"]["setup_grad"]["stats"][c]
                line.append(f"    {c:<10} moved {a['moved']:>5}: agree default {a['agree']:.1%}, setup_grad "
                            f"{b['agree']:.1%}, bar {a['bar']:.1%}; rho {a['rho']:+.2f} / {b['rho']:+.2f}")
            run.log("\n".join(line))

        pool = {mode: {c: flip_stats(np.concatenate(pooled[mode][c][0]), np.concatenate(pooled[mode][c][1]))
                       for c in CATS} for mode in MODES}
        d_, s_ = pool["default"], pool["setup_grad"]
        k1 = (s_["E_setup"]["agree"] >= d_["E_setup"]["agree"] + 0.05) and (s_["E_setup"]["agree"] > s_["E_setup"]["bar"])
        k2 = all(s_[c]["agree"] >= d_[c]["agree"] - 0.02 for c in ("E_nosetup", "ctrl"))
        p1 = d_["E_setup"]["agree"] < d_["E_nosetup"]["agree"]
        wins = sum(out[P]["modes"]["setup_grad"]["stats"]["E_setup"]["agree"]
                   > out[P]["modes"]["default"]["stats"]["E_setup"]["agree"] for P in out)
        p2 = wins >= 8
        verdict = {"C0": not c0_bad, "C0_failures": c0_bad, "K1": bool(k1), "K2": bool(k2), "P1": bool(p1),
                   "P2": bool(p2), "P2_patterns_better": int(wins), "P3": bool(k1)}
        run.set_metrics(patterns=out, pooled=pool, verdict=verdict, load=lm.summary())
        for c in CATS:
            run.log(f"POOLED {c:<10} moved {d_[c]['moved']:>6}: agree default {d_[c]['agree']:.1%}, setup_grad "
                    f"{s_[c]['agree']:.1%}, bar {d_[c]['bar']:.1%}; rho {d_[c]['rho']:+.2f} / {s_[c]['rho']:+.2f}")
        run.log(f"verdict {verdict}; load {lm.summary()}")
        run.headline(f"setup_grad sign test, {len(out)} patterns: set-up-changing E flips agree "
                     f"{s_['E_setup']['agree']:.1%} vs default {d_['E_setup']['agree']:.1%} (bar "
                     f"{s_['E_setup']['bar']:.1%}); C0 {'held' if not c0_bad else 'FAILED'}, K1 "
                     f"{'held' if k1 else 'FAILED'}, K2 {'held' if k2 else 'FAILED'}")
    return 0 if not c0_bad else 1


if __name__ == "__main__":
    sys.exit(main())
