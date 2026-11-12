"""
verify_cpsat — gates for the CP-SAT window model (`minifab/cpsat.py`) against
the reference simulator.

  Q1  exactness: pinned to the runs a reference schedule actually started in the
      window, the model is feasible and its profit and every cost term equal the
      reference sim's, to 1e-6 $. Rules (push, gated, late) and random tapes, on
      several patterns and opening states.
  Q2  round trip: the pinned schedule, turned back into an option tape by
      `to_tape` (twin assignment), replays in the reference sim with no refused
      request and the same profit.
  Q3  mutations: each perturbation of the model's inputs (E setup, an
      occupancy, a price, the late interval, FG0, a buffer, E's configuration)
      must change the pinned profit or make it infeasible for some schedule.
  Q4  solve: a short solve hinted with the best rule; its schedule replays in the
      reference sim with no refused request and scores exactly the model's
      objective, which is >= the hint's.
  Q5  LP relaxation (`lp_bound`): on a pinned model it must equal the pinned
      profit, which checks the proto -> LP conversion, the sign and the scale.
  Q6  windows opening mid-run (outstanding and late demand at t0, sub-window
      ends): pinned = reference over [t0, H), every term.
  Q7  rolling horizon end to end: the committed schedule replays with no refused
      request and equals the pinned full-window model; window 1 >= its hint.

    python -m minifab.verify_cpsat            # ~3 min
    python -m minifab.verify_cpsat --quick
"""

from __future__ import annotations

import argparse
import copy
import sys
from typing import List

import numpy as np

from minifab import cpsat
from minifab.config import make_demand_config
from minifab.policies import make_policy

RESULTS: List[bool] = []
TOL = 1e-6


def check(ok: bool, label: str, detail: str = "") -> bool:
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"   {detail}" if detail else ""))
    return ok


TERM_MAP = {"revenue": "revenue", "production": "production", "wip": "wip_step", "fg": "inventory",
            "backorder": "backorder"}


class RandomTape:
    """Uniform random option per machine per tick (most requests are refused)."""

    def __init__(self, cfg, seed, idle=0.5):
        self.opts = cpsat.action_space(cfg)
        self.rng = np.random.default_rng(seed)
        self.idle = idle

    def decide(self, state):
        out = {}
        for m, opts in self.opts.items():
            out[m] = None if self.rng.random() < self.idle else opts[self.rng.integers(1, len(opts))]
        return out


def schedules(cfg, rules, n_random):
    out = [(r, make_policy(cfg, r)) for r in rules]
    out += [(f"random-{k}", RandomTape(cfg, 100 + k)) for k in range(n_random)]
    return out


def gate_exact(cases, rules, n_random) -> List[tuple]:
    print("\nQ1/Q2  pinned schedules reproduce the reference sim; round trip through to_tape")
    kept = []
    for pattern, W in cases:
        cfg = make_demand_config(pattern, warmup_shifts=W)
        w, _ = cpsat.open_window(cfg)
        print(f"  {pattern} W={W}: buffers {w.buffers}, in flight {w.inflight}, E config S{w.e_config}, FG {w.fg}")
        for name, pol in schedules(cfg, rules, n_random):
            p_ref, c_ref, fab = cpsat.replay(cfg, pol)
            st = cpsat.starts_from_jobs(fab, w)
            r = cpsat.evaluate(w, st)
            if r.profit is None:
                check(False, f"{pattern} W={W} {name}: model infeasible when pinned", r.status)
                continue
            dterm = max(abs(r.terms[k] - c_ref[v]) for k, v in TERM_MAP.items())
            check(abs(r.profit - p_ref) <= TOL and dterm <= TOL,
                  f"{pattern} W={W} {name}: model ${r.profit:,.4f} vs reference ${p_ref:,.4f}",
                  f"max term diff {dterm:.1e}; backorder ${c_ref['backorder']:,.2f}, FG ${c_ref['inventory']:,.2f}")
            tape = cpsat.to_tape(w, st)
            p2, _, fab2 = cpsat.replay(cfg, cpsat.TapePolicy(cfg, tape, w.t0))
            check(abs(p2 - p_ref) <= TOL and fab2.invalid_total == 0,
                  f"{pattern} W={W} {name}: round trip ${p2:,.4f}, refused {fab2.invalid_total}")
            kept.append((cfg, w, name, st, p_ref))
    return kept


MUTATIONS = {
    "E setup 2 -> 0": lambda w: setattr(w, "e_setup", 0),
    "S5 occupancy +1": lambda w: w.occupancy.__setitem__(5, w.occupancy[5] + 1),
    "S2 occupancy -1": lambda w: w.occupancy.__setitem__(2, w.occupancy[2] - 1),
    "FG price +1/SCALE": lambda w: w.prices.__setitem__("fg", w.prices["fg"] + 1),
    "b4 WIP price +1/SCALE": lambda w: w.prices["wip"].__setitem__(4, w.prices["wip"][4] + 1),
    "late interval -1 tick": lambda w: setattr(w, "interval", w.interval - 1),
    "initial FG +1": lambda w: setattr(w, "fg", w.fg + 1),
    "b3 at open +1": lambda w: w.buffers.__setitem__(3, w.buffers[3] + 1),
    "E configuration flipped": lambda w: setattr(w, "e_config", 9 - w.e_config),
}


def gate_mutations(kept) -> None:
    print("\nQ3  every mutation of the model's inputs is caught by some pinned schedule")
    for label, mut in MUTATIONS.items():
        caught, how = False, ""
        for cfg, w, name, st, p_ref in kept:
            wm = copy.deepcopy(w)
            mut(wm)
            r = cpsat.evaluate(wm, st)
            if r.profit is None or abs(r.profit - p_ref) > TOL:
                caught = True
                how = f"by {name} ({'infeasible' if r.profit is None else f'${r.profit - p_ref:+,.4f}'})"
                break
        check(caught, f"mutation '{label}' caught", how)


def gate_solve(pattern, W, hint_rule, seconds) -> None:
    print(f"\nQ4  short solve ({seconds:.0f}s) on {pattern} W={W}, hinted with {hint_rule}")
    cfg = make_demand_config(pattern, warmup_shifts=W)
    w, _ = cpsat.open_window(cfg)
    p_hint, _, fab = cpsat.replay(cfg, make_policy(cfg, hint_rule))
    hint = cpsat.evaluate(w, cpsat.starts_from_jobs(fab, w)).values
    res = cpsat.WindowModel(w).solve(seconds, hint=hint)
    if res.profit is None:
        check(False, "solve found a schedule", res.status)
        return
    tape = cpsat.to_tape(w, res.starts)
    p, c, fab2 = cpsat.replay(cfg, cpsat.TapePolicy(cfg, tape, w.t0))
    check(abs(p - res.profit) <= TOL and fab2.invalid_total == 0,
          f"solved schedule replays: reference ${p:,.4f} vs model ${res.profit:,.4f}, refused {fab2.invalid_total}",
          f"{res.status}, bound ${res.bound:,.2f}, wall {res.wall:.0f}s")
    check(res.profit >= p_hint - TOL, f"solve >= hint: ${res.profit:,.2f} vs ${p_hint:,.2f}")


def gate_lp(kept, n=3) -> None:
    print("\nQ5  the LP relaxation (cpsat.lp_bound) of a pinned model equals the pinned profit (sign, scale, conversion)")
    for cfg, w, name, st, p_ref in kept[:n]:
        r = cpsat.lp_bound(cpsat.WindowModel(w, fixed=st))
        check(r["status"] == "OPTIMAL" and abs(r["bound"] - p_ref) <= 1e-4,
              f"{name}: LP ${r['bound']:,.4f} vs reference ${p_ref:,.4f}", f"{r['status']}, {r['wall']:.1f}s")


def gate_subwindow(cases) -> None:
    print("\nQ6  windows opening mid-run (outstanding and late demand): pinned model = reference over [t0, H)")
    for pattern, W, rule, offsets, lengths in cases:
        cfg = make_demand_config(pattern, warmup_shifts=W)
        t_s, Hr = int(cfg["demand"]["start"]), int(cfg["horizon"])
        seen = set()
        for off in offsets:
            for L in lengths:
                t0, H = t_s + off, min(Hr, t_s + off + L)
                if (t0, H) in seen:                     # a length capped at the horizon repeats a window
                    continue
                seen.add((t0, H))
                pol = RandomTape(cfg, 7) if rule == "random" else make_policy(cfg, rule)
                fab = cpsat.warm_fab(cfg, after=pol)
                fab.run(horizon=t0)
                w = cpsat.window_from_fab(cfg, fab, H=H)
                late0 = sum(1 for a in fab.demand_q if t0 >= a + w.interval)
                p0, c0 = fab.profit_total(), dict(fab.costs)
                fab.run(horizon=H)
                p_ref, c_ref = fab.profit_total() - p0, {k: fab.costs[k] - c0[k] for k in c0}
                r = cpsat.evaluate(w, cpsat.starts_from_jobs(fab, w))
                if r.profit is None:
                    check(False, f"{pattern} W={W} {rule} [{t0}, {H}): infeasible when pinned", r.status)
                    continue
                dterm = max(abs(r.terms[k] - c_ref[v]) for k, v in TERM_MAP.items())
                check(abs(r.profit - p_ref) <= TOL and dterm <= TOL,
                      f"{pattern} W={W} {rule} [{t0}, {H}): model ${r.profit:,.4f} vs reference ${p_ref:,.4f}",
                      f"backlog {len(w.backlog)} ({late0} late) and FG {w.fg} at t0; window backorder "
                      f"${c_ref['backorder']:,.2f}")


def gate_rolling(pattern, W, rule, seconds) -> None:
    print(f"\nQ7  rolling horizon end to end ({pattern} W={W}, 1-week commit + 1-week look-ahead, {seconds:.0f}s)")
    cfg = make_demand_config(pattern, warmup_shifts=W)
    wk = int(cfg["demand"]["week_ticks"])
    out = cpsat.rolling(cfg, wk, wk, seconds, rule, workers=8, log=lambda m: print("  " + m))
    r = cpsat.evaluate(out["w_full"], out["starts"])
    check(out["refused"] == 0 and r.profit is not None and abs(r.profit - out["profit"]) <= TOL,
          f"rolling schedule replays: reference ${out['profit']:,.4f}, pinned full model "
          f"${(r.profit or float('nan')):,.4f}, refused {out['refused']}", f"{out['wall']:.0f}s")
    p_rule, _, _ = cpsat.replay(cfg, make_policy(cfg, rule))
    first = out["windows"][0]
    check(first["objective"] is None or first["objective"] >= max(first["hints"].values()) - TOL,
          f"window 1 solve >= its hint: ${(first['objective'] or float('nan')):,.2f} vs "
          f"${max(first['hints'].values()):,.2f}", f"(whole run ${out['profit']:,.2f}, rule ${p_rule:,.2f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--solve-seconds", type=float, default=60.0)
    args = ap.parse_args()
    print("Mini-Fab CP-SAT window model — verification against the reference simulator")
    if args.quick:
        cases = [("ALTERNATING_92", 14), ("UNIFORM_50", 7)]
        rules = ["lbfs-mb3", "fbfs-mb2-camp6-L14", "lbfs-mb3-L0-N18"]
        n_random = 1
    else:
        cases = [("ALTERNATING_92", 14), ("ALTERNATING_92", 7), ("UNIFORM", 10), ("UNIFORM_50", 7),
                 ("ALTERNATING_50", 14)]
        rules = ["lbfs-mb3", "lbfs-full", "fbfs-mb2-camp6-L14", "lbfs-mb1-L0-N15", "lbfs-mb3-L0-N18",
                 "fbfs-mb3-L14"]
        n_random = 2
    kept = gate_exact(cases, rules, n_random)
    gate_mutations(kept)
    gate_lp(kept)
    wk = 2016
    sub = [("ALTERNATING_92", 14, "lbfs-mb3-L0-N18", [2 * wk + 300, 3 * wk + 50], [1008, 4032]),
           ("ALTERNATING_92", 7, "random", [wk + 17, 3 * wk + 999], [1500, 4032])]
    if not args.quick:
        sub += [("UNIFORM", 10, "lbfs-mb3-L0-N18", [5, wk, 2 * wk + 77], [2016, 4032]),
                ("ALTERNATING_50", 14, "fbfs-mb2-camp6-L14", [wk - 1, 3 * wk], [700, 2016])]
    gate_subwindow(sub)
    gate_solve("ALTERNATING_92", 14, "fbfs-mb2-camp6-L14", args.solve_seconds)
    gate_rolling("ALTERNATING_92", 14, "fbfs-mb2-camp6-L14", 40.0 if args.quick else 120.0)
    print("\n" + "=" * 64)
    ok = all(RESULTS)
    print(f"CP-SAT MODEL VERIFICATION {'PASSED' if ok else 'FAILED'}  ({sum(RESULTS)}/{len(RESULTS)} gates)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
