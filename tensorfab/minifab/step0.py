"""
step0 — agent Step 0: the value of choosing a rule when demand is known.

Pre-registered in the publication plan §3.5.7 (2026-12-06, 00:35 MST) before this file existed. On the 11 campaign
patterns at warm-up 14 (one opening state), PM off, no disruptions, the 768-rule library:

  M1  per-pattern best rule (hindsight best of 768 over the whole window)
  M2  one fixed rule for all 11: in-sample (best mean profit over the 11) and leave-one-out (best on the other 10)
  M3  one rule per week: coordinate ascent from M1 over the 4 weeks (all 768 tried per week, others fixed; accept
      if better by > $0.01; at most 4 sweeps)
  M4  one rule per shift: coordinate ascent from M3 over the 56 shifts (same; at most 3 sweeps)

A switch carries litho's campaign state (current step, run count) over as the machine's history; the release gate
reads only the fab state and the tick. Controls: VC-C0 (M1 reproduces phase RO's best rule and profit), VC-C1 (four
chained week segments == one straight run, every dispatch rule x 64 gates), VC-C2 (every M1/M3/M4 sequence replayed in
the reference simulator with the same switching matches the tensor profit to 1e-6). Predictions VC1–VC6 and decision
rules VC-R1..R3 are scored here exactly as worded in the plan.

    python -m tensorfab.minifab.step0              # the registered run, alone (estimate < 2 h)
    python -m tensorfab.minifab.step0 --smoke      # plumbing + timing on UNIFORM / UNIFORM_50 (not test patterns)
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from minifab import cpsat  # noqa: E402
from minifab.config import make_demand_config  # noqa: E402
from minifab.policies import make_policy  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem, tile_state  # noqa: E402
from tensorfab.minifab.demand_probe import CAPS, DISPATCH_FULL, LOOK_SHIFTS, grid_eval, rule_name  # noqa: E402
from tensorfab.minifab.policies import BIG, DispatchRule, make_rule  # noqa: E402

RO_RUN = "20261115-121225_minifab_release_opt"
WARMUP = 14
EPS = 0.01                     # $ an improvement must exceed to be accepted
TOL_C0 = 0.01
TOL_C1 = 0.01
TOL_C2 = 1e-6
GATES = [(L, N) for L in LOOK_SHIFTS for N in CAPS]
NAMES = [rule_name(pr, mb, camp, L, N) for (pr, mb, camp) in DISPATCH_FULL for (L, N) in GATES]   # dispatch-major
INDEX = {n: i for i, n in enumerate(NAMES)}
NG = len(GATES)


def tile(tree, n: int):
    return jax.tree_util.tree_map(lambda x: jnp.repeat(x, n, axis=0), tree)


def concat(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *trees)


class SeqPolicy:
    """Reference-simulator twin of a rule sequence: rule i from tick starts[i], E's campaign state shared across
    switches (the tensor rule carries it in its policy state)."""

    def __init__(self, cfg: Dict[str, Any], seq: List[str], starts: List[int]):
        self.pols = [make_policy(cfg, n) for n in seq]
        self.starts = [int(a) for a in starts]
        self.step, self.count = None, 0

    def decide(self, state: Dict[str, Any]):
        i = max(0, bisect.bisect_right(self.starts, int(state["Time"])) - 1)
        p = self.pols[i]
        p._e_run_step, p._e_run_count = self.step, self.count
        acts = p.decide(state)
        self.step, self.count = p._e_run_step, p._e_run_count
        return acts


class Case:
    """One demand pattern: the warmed fab, the 12 grid rules (64 gates each as rows), chained segment rollouts."""

    def __init__(self, pattern: str):
        self.pattern = pattern
        self.cfg = make_demand_config(pattern, warmup_shifts=WARMUP)
        self.pb = Problem(self.cfg)
        self.fab, self.spec = self.pb.fab, self.pb.spec
        self.t_s, self.H = int(self.pb.t_s), int(self.pb.H)
        self.rel = self.fab.releases_for()
        S = self.spec.shift_ticks
        la = np.array([-1 if L is None else L * S for L, _ in GATES], dtype=np.int32)
        cap = np.array([BIG if N is None else N for _, N in GATES], dtype=np.int32)
        self.grid = [DispatchRule(self.spec, pr, mb, camp, lookahead=la, wip_cap=cap) for pr, mb, camp in DISPATCH_FULL]
        self._single: Dict[str, DispatchRule] = {}
        self._runners: Dict[int, Any] = {}
        self._xs: Dict[Tuple[int, int], Any] = {}
        self.open1 = self.pb.open_state(1)
        self.open768 = tile_state(self.open1, len(NAMES))

    # -- building blocks ---------------------------------------------------------------------------------------
    def single(self, name: str) -> DispatchRule:
        if name not in self._single:
            self._single[name] = make_rule(self.spec, name)
        return self._single[name]

    def runner(self, rule):
        key = id(rule)
        if key not in self._runners:
            fab = self.fab

            def run(s0, p0, t, rel):
                def body(carry, x):
                    s, pst = carry
                    tt, r = x
                    s = fab.prepare(s, tt, r)
                    act, pst = rule(fab, s, pst)
                    s = fab.start(s, act)
                    s = fab.accrue(s, tt)
                    return (fab.shift(s), pst), None
                (final, pst), _ = lax.scan(body, (s0, p0), (t, rel))
                return final, pst
            self._runners[key] = (rule, jax.jit(run))
        return self._runners[key][1]

    def seg(self, rule, s, pst, a: int, b: int):
        if (a, b) not in self._xs:
            self._xs[(a, b)] = (jnp.arange(a, b, dtype=jnp.int32), self.rel[a:b])
        t, rel = self._xs[(a, b)]
        return self.runner(rule)(s, pst, t, rel)

    def init_pst(self, B: int):
        return self.grid[0].init(self.fab, B, t0=self.t_s)          # every DispatchRule starts (0, 0, t_s)

    def bounds(self, n_seg: int) -> List[Tuple[int, int]]:
        L, r = divmod(self.H - self.t_s, n_seg)
        assert r == 0, "window does not split evenly"
        return [(self.t_s + i * L, self.t_s + (i + 1) * L) for i in range(n_seg)]

    def profit(self, s_open, s_end) -> np.ndarray:
        return np.asarray(self.pb.score(s_open, s_end)["profit"], dtype=np.float64)

    # -- controls ----------------------------------------------------------------------------------------------
    def control_c1(self) -> float:
        """Max |straight - four chained week segments| over every dispatch rule x 64 gates."""
        worst = 0.0
        s_open = self.pb.open_state(NG)
        for g in self.grid:
            straight = self.profit(s_open, self.pb.run_rule(g, s_open))
            s, p = s_open, self.init_pst(NG)
            for a, b in self.bounds(4):
                s, p = self.seg(g, s, p, a, b)
            worst = max(worst, float(np.max(np.abs(self.profit(s_open, s) - straight))))
        return worst

    def reference(self, seq: List[str], bnds) -> float:
        p_ref, _, _ = cpsat.replay(self.cfg, SeqPolicy(self.cfg, seq, [a for a, _ in bnds]))
        return float(p_ref)

    # -- sequences -----------------------------------------------------------------------------------------------
    def evaluate(self, seq: List[str], bnds) -> float:
        s, p = self.open1, self.init_pst(1)
        for name, (a, b) in zip(seq, bnds):
            s, p = self.seg(self.single(name), s, p, a, b)
        return float(self.profit(self.open1, s)[0])

    def candidates(self, seq: List[str], bnds, k: int, s_pre, p_pre) -> np.ndarray:
        """[768] window profits: segment k run with every rule, the other segments as in `seq`."""
        a, b = bnds[k]
        s64, p64 = tile(s_pre, NG), tile(p_pre, NG)
        outs = [self.seg(g, s64, p64, a, b) for g in self.grid]
        s, p = concat([o[0] for o in outs]), concat([o[1] for o in outs])
        for j in range(k + 1, len(bnds)):
            a, b = bnds[j]
            s, p = self.seg(self.single(seq[j]), s, p, a, b)
        return self.profit(self.open768, s)

    def ascend(self, seq: List[str], bnds, max_sweeps: int, log, label: str):
        seq = list(seq)
        val = self.evaluate(seq, bnds)
        hist = []
        for sweep in range(max_sweeps):
            t0, changed = time.perf_counter(), 0
            s_pre, p_pre = self.open1, self.init_pst(1)
            for k in range(len(bnds)):
                prof = self.candidates(seq, bnds, k, s_pre, p_pre)
                cur = float(prof[INDEX[seq[k]]])
                if abs(cur - val) > 1e-6:
                    raise AssertionError(f"{self.pattern} {label} segment {k}: batched path ${cur:.6f} != "
                                         f"incumbent ${val:.6f}")
                j = int(np.argmax(prof))
                if prof[j] > val + EPS:
                    seq[k], val, changed = NAMES[j], float(prof[j]), changed + 1
                a, b = bnds[k]
                s_pre, p_pre = self.seg(self.single(seq[k]), s_pre, p_pre, a, b)
            hist.append({"sweep": sweep + 1, "changed": changed, "profit": val,
                         "wall_s": round(time.perf_counter() - t0, 1)})
            log(f"    {label} sweep {sweep + 1}: {changed} segment(s) changed, {time.perf_counter() - t0:.0f} s")
            if changed == 0:
                break
        check = self.evaluate(seq, bnds)
        if abs(check - val) > 1e-6:
            raise AssertionError(f"{self.pattern} {label}: re-evaluation ${check:.6f} != ${val:.6f}")
        return seq, val, hist


# ---------------------------------------------------------------------------------------------------------------------
def pct(x: float, lp: float) -> float:
    return 100.0 * x / lp


def score(res: Dict[str, Dict[str, Any]], ro: Dict[str, Any]) -> Dict[str, Any]:
    """Predictions VC1–VC6 and decision rules VC-R1..R3, as worded in plan §3.5.7."""
    pats = list(res)
    lp = {p: float(ro[p]["lp"]) for p in pats}
    loss_in = {p: res[p]["m1_profit"] - res[p]["m2_in_profit"] for p in pats}
    loss_loo = {p: res[p]["m1_profit"] - res[p]["m2_loo_profit"] for p in pats}
    g3 = {p: res[p]["m3_profit"] - res[p]["m1_profit"] for p in pats}
    g4 = {p: res[p]["m4_profit"] - res[p]["m1_profit"] for p in pats}
    g43 = {p: res[p]["m4_profit"] - res[p]["m3_profit"] for p in pats}
    ro_best = {p: max(float(ro[p]["RA"]), float(ro[p]["LS"])) for p in pats}
    rel = lambda d: {p: d[p] / lp[p] for p in pats}  # noqa: E731
    med = lambda d: float(np.median(list(rel(d).values())))  # noqa: E731
    beats_ro = [p for p in pats if res[p]["m4_profit"] > ro_best[p]]
    v = {
        "VC1": {"text": "median in-sample fixed-rule loss >= 0.5% of LP", "p": 0.60,
                "value": med(loss_in), "held": med(loss_in) >= 0.005},
        "VC2": {"text": "in-sample fixed-rule loss >= 2% of LP on >= 2 of 11", "p": 0.50,
                "value": sum(x >= 0.02 for x in rel(loss_in).values()),
                "held": sum(x >= 0.02 for x in rel(loss_in).values()) >= 2},
        "VC3": {"text": "week switching gains >= 1% of LP on both ALTERNATING_92 and PEAK_145", "p": 0.60,
                "value": {p: rel(g3)[p] for p in ("ALTERNATING_92", "PEAK_145")},
                "held": all(rel(g3)[p] >= 0.01 for p in ("ALTERNATING_92", "PEAK_145"))},
        "VC4": {"text": "median week-switching gain >= 0.5% of LP", "p": 0.35,
                "value": med(g3), "held": med(g3) >= 0.005},
        "VC5": {"text": "shift switching beats RO's best release plan on >= 4 of 11", "p": 0.40,
                "value": len(beats_ro), "held": len(beats_ro) >= 4},
        "VC6": {"text": "shift switching adds >= 0.5% of LP beyond week switching on at most 3 of 11", "p": 0.55,
                "value": sum(x >= 0.005 for x in rel(g43).values()),
                "held": sum(x >= 0.005 for x in rel(g43).values()) <= 3},
    }
    negligible = med(loss_in) < 0.005 and med(g4) < 0.005
    n = len(beats_ro)
    r2 = "design A first" if n >= 6 else ("design B first" if n <= 2 else "both, as planned")
    decisions = {
        "VC-R1": {"rule": "known-demand case negligible if median(M1-M2 in) < 0.5% and median(M4-M1) < 0.5% of LP",
                  "median_fixed_loss_pct": 100 * med(loss_in), "median_shift_gain_pct": 100 * med(g4),
                  "negligible": negligible},
        "VC-R2": {"rule": ">= 6 beat RO -> A first; <= 2 -> B first; else both", "beats_ro": n,
                  "patterns": beats_ro, "outcome": r2},
        "VC-R3": {"median_loo_loss_pct": 100 * med(loss_loo), "median_in_loss_pct": 100 * med(loss_in)},
    }
    table = {p: {"lp": lp[p], "fixed_in_loss_pct": pct(loss_in[p], lp[p]), "fixed_loo_loss_pct": pct(loss_loo[p], lp[p]),
                 "week_gain_pct": pct(g3[p], lp[p]), "shift_gain_pct": pct(g4[p], lp[p]),
                 "shift_beyond_week_pct": pct(g43[p], lp[p]), "ro_best": ro_best[p],
                 "m4_minus_ro": res[p]["m4_profit"] - ro_best[p],
                 "m1_pct_lp": pct(res[p]["m1_profit"], lp[p]), "m4_pct_lp": pct(res[p]["m4_profit"], lp[p]),
                 "ro_pct_lp": pct(ro_best[p], lp[p])} for p in pats}
    return {"predictions": v, "decisions": decisions, "table": table}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="UNIFORM and UNIFORM_50 only, 1 sweep each; not a result")
    ap.add_argument("--week-sweeps", type=int, default=4)
    ap.add_argument("--shift-sweeps", type=int, default=3)
    args = ap.parse_args()
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    pats = ["UNIFORM", "UNIFORM_50"] if args.smoke else list(ro)
    week_sweeps, shift_sweeps = (1, 1) if args.smoke else (args.week_sweeps, args.shift_sweeps)
    params = {"patterns": pats, "warmup_shifts": WARMUP, "week_sweeps": week_sweeps, "shift_sweeps": shift_sweeps,
              "eps": EPS, "n_rules": len(NAMES), "ro_run": RO_RUN, "smoke": args.smoke,
              "prereg": "publication_plan.md §3.5.7 (2026-12-06 00:35 MST)"}
    name = "minifab_step0_smoke" if args.smoke else "minifab_step0"
    with Run(name, params=params, note="agent Step 0: value of choosing a rule per pattern / week / shift on known "
                                       "demand (pre-registered, plan §3.5.7)" + (" — SMOKE, not a result" if args.smoke else "")) as run:
        res: Dict[str, Dict[str, Any]] = {}
        grids: Dict[str, Dict[str, Dict[str, float]]] = {}
        controls: Dict[str, Any] = {"c0": {}, "c1": {}, "c2": {}}
        with LoadMonitor() as lm:
            for P in pats:
                t0 = time.perf_counter()
                cs = Case(P)
                grid = grid_eval(cs.pb, DISPATCH_FULL)
                grids[P] = {n: grid[n]["profit"] for n in NAMES}
                m1 = max(NAMES, key=lambda n: grids[P][n])
                m1p = grids[P][m1]
                c1 = cs.control_c1()
                controls["c1"][P] = c1
                run.log(f"{P}: grid + C1 in {time.perf_counter() - t0:.0f} s; C1 max |straight - chained| ${c1:.6f}")
                if c1 > TOL_C1:
                    run.set_metrics(status=f"STOPPED at VC-C1 on {P}", controls=controls)
                    raise SystemExit(f"VC-C1 failed on {P}: {c1}")
                if not args.smoke:
                    ok = abs(m1p - float(ro[P]["rule_profit"])) <= TOL_C0
                    controls["c0"][P] = {"m1": m1, "ro_rule": ro[P]["rule"], "m1_profit": m1p,
                                         "ro_profit": float(ro[P]["rule_profit"]), "name_same": m1 == ro[P]["rule"],
                                         "ok": ok}
                    if not ok:
                        run.set_metrics(status=f"STOPPED at VC-C0 on {P}", controls=controls)
                        raise SystemExit(f"VC-C0 failed on {P}: {m1} ${m1p} vs {ro[P]['rule']} {ro[P]['rule_profit']}")
                wk = cs.bounds(4)
                t1 = time.perf_counter()
                m3, m3p, h3 = cs.ascend([m1] * 4, wk, week_sweeps, run.log, "week")
                t2 = time.perf_counter()
                sh = cs.bounds(56)
                m4, m4p, h4 = cs.ascend([r for r in m3 for _ in range(14)], sh, shift_sweeps, run.log, "shift")
                t3 = time.perf_counter()
                refs = {"m1": cs.reference([m1], cs.bounds(1)), "m3": cs.reference(m3, wk), "m4": cs.reference(m4, sh)}
                tens = {"m1": m1p, "m3": m3p, "m4": m4p}
                c2 = {k: abs(refs[k] - tens[k]) for k in refs}
                controls["c2"][P] = {"reference": refs, "tensor": tens, "abs_diff": c2,
                                     "ok": all(x <= TOL_C2 for x in c2.values())}
                res[P] = {"m1": m1, "m1_profit": m1p, "m3": m3, "m3_profit": m3p, "m3_history": h3,
                          "m4": m4, "m4_profit": m4p, "m4_history": h4, "n_rules_m4": len(set(m4)),
                          "wall_s": {"grid_c1": round(t1 - t0, 1), "week": round(t2 - t1, 1),
                                     "shift": round(t3 - t2, 1), "reference": round(time.perf_counter() - t3, 1)}}
                run.log(f"  {P}: week search {t2 - t1:.0f} s, shift search {t3 - t2:.0f} s; C2 max diff "
                        f"{max(c2.values()):.2e} ({'ok' if controls['c2'][P]['ok'] else 'MISMATCH'})")
            # M2: one fixed rule (needs every pattern's grid)
            M = np.array([[grids[p][n] for n in NAMES] for p in pats])
            fin = int(np.argmax(M.mean(axis=0)))
            for i, p in enumerate(pats):
                others = [j for j in range(len(pats)) if j != i]
                loo = int(np.argmax(M[others].sum(axis=0))) if others else fin
                res[p].update({"m2_in": NAMES[fin], "m2_in_profit": float(M[i, fin]),
                               "m2_loo": NAMES[loo], "m2_loo_profit": float(M[i, loo])})
            load = lm.summary()
        c2_ok = all(v["ok"] for v in controls["c2"].values())
        out: Dict[str, Any] = {"results": res, "controls": controls, "c2_all_ok": c2_ok, "load": load}
        if not args.smoke:
            sc = score(res, ro)
            out.update(sc)
            out["status"] = "complete" if c2_ok else "C2 MISMATCH: numbers withheld (plan §3.5.7)"
            run.set_metrics(**out)
            if c2_ok:
                v = sc["predictions"]
                d = sc["decisions"]
                run.headline(
                    f"Step 0: fixed-rule loss median {d['VC-R1']['median_fixed_loss_pct']:.2f}% of LP (LOO "
                    f"{d['VC-R3']['median_loo_loss_pct']:.2f}%); shift-switching gain median "
                    f"{d['VC-R1']['median_shift_gain_pct']:.2f}%; beats RO on {d['VC-R2']['beats_ro']}/11; "
                    f"held {[k for k in v if v[k]['held']]}, wrong {[k for k in v if not v[k]['held']]}; "
                    f"R1 negligible={d['VC-R1']['negligible']}, R2 {d['VC-R2']['outcome']}")
            else:
                run.headline("Step 0: VC-C2 reference mismatch — numbers withheld until resolved")
        else:
            out["status"] = "smoke"
            run.set_metrics(**out)
            run.headline(f"Step 0 SMOKE (UNIFORM, UNIFORM_50; not a result): C1 max "
                         f"{max(controls['c1'].values()):.2e}, C2 ok={c2_ok}; wall per pattern "
                         + ", ".join(f"{p} {sum(r['wall_s'].values()):.0f} s" for p, r in res.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
