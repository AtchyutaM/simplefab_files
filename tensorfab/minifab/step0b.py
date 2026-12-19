"""
step0b — agent Step 0b, gate G0: how much room is there to react to disruptions? (plan §3.5.5–3.5.6; registration
§3.5.8, written before the registered run.)

Per scenario (a pattern + a disruption script):
  F    the undisrupted pattern's best rule (phase RO's / Step 0's M1), kept all month, reading the order book as known
  HB   the hindsight best single rule for the scenario (all 768 scored on it), order book as known
  HS   hindsight switching: one rule per shift, coordinate ascent from HB, 1 sweep (a lower bound on switching)
  HR   (demand changes only) reaction-only switching: F until the announcement, then per-shift coordinate ascent over
       the shifts from the announcement on, 1 sweep
G0 measure: mean over scenarios of (HS - F) / LP.

    python -m tensorfab.minifab.step0b --gate     # DR-C1 (empty script == plain rule), DR-C2 (tensor == reference
                                                  # under random scripts + switching + book changes), mutation check
    python -m tensorfab.minifab.step0b --smoke    # timing on UNIFORM (not a test pattern)
    python -m tensorfab.minifab.step0b            # the registered run, alone
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from itertools import accumulate
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from minifab import cpsat  # noqa: E402
from minifab.config import DEMAND_PATTERNS, make_demand_config  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab.demand import Problem, tile_state  # noqa: E402
from tensorfab.minifab.demand_probe import CAPS, DISPATCH_FULL, LOOK_SHIFTS  # noqa: E402
from tensorfab.minifab.disrupt import (DisruptedPolicy, DisruptedRule, announce_tick, changed_weekly,  # noqa: E402
                                       empty_script, kinds_for, sample_script, with_book)
from tensorfab.minifab.policies import BIG, DispatchRule, make_rule  # noqa: E402
from tensorfab.minifab.step0 import EPS, INDEX, NAMES, NG, RO_RUN, WARMUP, SeqPolicy, concat, tile  # noqa: E402

GATES = [(L, N) for L in LOOK_SHIFTS for N in CAPS]
TOL = 1e-6


def base_rate(pattern: str) -> float:
    w = DEMAND_PATTERNS[pattern]
    return sum(w) / len(w) / 14


class CaseB:
    """One scenario: actual demand cfg, the original order book before `ann`, a disruption script."""

    def __init__(self, pattern: str, weekly: Optional[List[int]] = None, ann: Optional[int] = None,
                 trig=None, rep=None):
        self.pattern = pattern
        self.orig_cfg = make_demand_config(pattern, warmup_shifts=WARMUP, warmup_rate=base_rate(pattern))
        self.cfg = (self.orig_cfg if weekly is None else
                    make_demand_config(list(weekly), warmup_shifts=WARMUP, warmup_rate=base_rate(pattern)))
        self.pb = Problem(self.cfg)
        self.fab, self.spec = self.pb.fab, self.pb.spec
        self.t_s, self.H = int(self.pb.t_s), int(self.pb.H)
        self.ann = None if (ann is None or ann <= self.t_s or weekly is None) else int(ann)
        self.ann_any = ann
        self.rel = self.fab.releases_for()
        self.machines = list(self.spec.machines)
        self.kinds = kinds_for(self.machines)
        M = len(self.machines)
        e_trig, e_rep = empty_script(M)
        self.trig = e_trig if trig is None else np.asarray(trig, dtype=np.int32)
        self.rep = e_rep if rep is None else np.asarray(rep, dtype=np.int32)
        orig_sched = self.orig_cfg["demand"]["schedule"]
        self.book_t = {"new": np.asarray(self.spec.demand_cum, dtype=np.int32),
                       "old": np.asarray(list(accumulate(orig_sched)), dtype=np.int32)}
        self.book_r = {"old": list(accumulate(orig_sched))}
        S = self.spec.shift_ticks
        la = np.array([-1 if L is None else L * S for L, _ in GATES], dtype=np.int32)
        cap = np.array([BIG if N is None else N for _, N in GATES], dtype=np.int32)
        self.grid = {bk: [DisruptedRule(with_book(DispatchRule(self.spec, pr, mb, camp, lookahead=la, wip_cap=cap),
                                                  self.book_t[bk]), self.kinds) for pr, mb, camp in DISPATCH_FULL]
                     for bk in ("old", "new")}
        self._single: Dict[Tuple[str, str], DisruptedRule] = {}
        self._runners: Dict[int, Any] = {}
        self._xs: Dict[Tuple[int, int], Any] = {}
        self.open1 = self.pb.open_state(1)
        self.open768 = tile_state(self.open1, len(NAMES))

    def book_at(self, a: int) -> str:
        return "old" if (self.ann is not None and a < self.ann) else "new"

    def single(self, name: str, book: str) -> DisruptedRule:
        key = (name, book)
        if key not in self._single:
            self._single[key] = DisruptedRule(with_book(make_rule(self.spec, name), self.book_t[book]), self.kinds)
        return self._single[key]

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
        return self.grid["new"][0].init(self.fab, B, self.t_s, self.trig, self.rep)

    def bounds(self, n_seg: int) -> List[Tuple[int, int]]:
        L, r = divmod(self.H - self.t_s, n_seg)
        assert r == 0
        return [(self.t_s + i * L, self.t_s + (i + 1) * L) for i in range(n_seg)]

    def book_bounds(self) -> List[Tuple[int, int]]:
        return [(self.t_s, self.H)] if self.ann is None else [(self.t_s, self.ann), (self.ann, self.H)]

    def profit(self, s_open, s_end) -> np.ndarray:
        return np.asarray(self.pb.score(s_open, s_end)["profit"], dtype=np.float64)

    # -- evaluation ------------------------------------------------------------------------------------------------
    def evaluate(self, seq: List[str], bnds) -> float:
        s, p = self.open1, self.init_pst(1)
        for name, (a, b) in zip(seq, bnds):
            s, p = self.seg(self.single(name, self.book_at(a)), s, p, a, b)
        return float(self.profit(self.open1, s)[0])

    def grid_window(self) -> np.ndarray:
        """[768] profits of every single rule over the window (order book switching at the announcement)."""
        out = []
        s_open = tile_state(self.open1, NG)
        for i in range(len(DISPATCH_FULL)):
            s, p = s_open, self.init_pst(NG)
            for a, b in self.book_bounds():
                s, p = self.seg(self.grid[self.book_at(a)][i], s, p, a, b)
            out.append(self.profit(s_open, s))
        return np.concatenate(out)

    def candidates(self, seq, bnds, k, s_pre, p_pre) -> np.ndarray:
        a, b = bnds[k]
        g = self.grid[self.book_at(a)]
        s64, p64 = tile(s_pre, NG), tile(p_pre, NG)
        outs = [self.seg(r, s64, p64, a, b) for r in g]
        s, p = concat([o[0] for o in outs]), concat([o[1] for o in outs])
        for j in range(k + 1, len(bnds)):
            a, b = bnds[j]
            s, p = self.seg(self.single(seq[j], self.book_at(a)), s, p, a, b)
        return self.profit(self.open768, s)

    def ascend(self, seq, bnds, sweeps: int, free: Optional[set] = None):
        seq = list(seq)
        val = self.evaluate(seq, bnds)
        free = set(range(len(bnds))) if free is None else set(free)
        changed_total = 0
        for _ in range(sweeps):
            changed = 0
            s_pre, p_pre = self.open1, self.init_pst(1)
            for k in range(len(bnds)):
                if k in free:
                    prof = self.candidates(seq, bnds, k, s_pre, p_pre)
                    cur = float(prof[INDEX[seq[k]]])
                    if abs(cur - val) > 1e-6:
                        raise AssertionError(f"{self.pattern} segment {k}: batched ${cur:.6f} != incumbent ${val:.6f}")
                    j = int(np.argmax(prof))
                    if prof[j] > val + EPS:
                        seq[k], val, changed = NAMES[j], float(prof[j]), changed + 1
                a, b = bnds[k]
                s_pre, p_pre = self.seg(self.single(seq[k], self.book_at(a)), s_pre, p_pre, a, b)
            changed_total += changed
            if changed == 0:
                break
        check = self.evaluate(seq, bnds)
        if abs(check - val) > 1e-6:
            raise AssertionError(f"{self.pattern}: re-evaluation ${check:.6f} != ${val:.6f}")
        return seq, val, changed_total

    # -- reference ---------------------------------------------------------------------------------------------------
    def ref_policy(self, seq: List[str], bnds, broken: bool = False):
        sp = SeqPolicy(self.cfg, seq, [a for a, _ in bnds])
        for i, (a, _) in enumerate(bnds):
            if self.book_at(a) == "old":
                sp.pols[i]._dcum = list(self.book_r["old"])
        if broken:                                      # mutation: the reference ignores every disruption
            return sp, None
        dp = DisruptedPolicy(sp, self.machines, self.trig, self.rep)
        return dp, dp

    def reference(self, seq: List[str], bnds, broken: bool = False) -> Tuple[float, int]:
        pol, dp = self.ref_policy(seq, bnds, broken)
        p, _, _ = cpsat.replay(self.cfg, pol)
        return float(p), (len(dp.log) if dp is not None else 0)


def split_seq(name: str, bnds) -> List[str]:
    return [name] * len(bnds)


# ---------------------------------------------------------------------------------------------------------------------
def scenario(pattern: str, cond: str, seed: int, t_s: int, H: int, machines, week_ticks: int, d2=(1.0, 8.0),
             weekly=None):
    """(weekly or None, ann or None, trig, rep, description) for a condition D1 | D2 | Q1 | Q2.
    `weekly` gives the orders of a pattern that is not in DEMAND_PATTERNS (then `pattern` is only its label, which
    seeds the random draws)."""
    rng = np.random.default_rng([zlib.crc32(pattern.encode()), {"D1": 1, "D2": 2, "Q1": 3, "Q2": 4}[cond], seed])
    weekly = list(DEMAND_PATTERNS[pattern]) if weekly is None else [int(x) for x in weekly]
    if cond in ("D1", "D2"):
        trig, rep = sample_script(machines, t_s, H, 5, rng, d1=(cond == "D1"), d2=(d2 if cond == "D2" else None))
        return None, None, trig, rep, {"cond": cond, "seed": seed}
    trig, rep = empty_script(len(machines))
    if cond == "Q1":
        k = int(rng.choice([2, 3, 4]))
        f = float(rng.choice([-1, 1]) * rng.uniform(0.2, 0.4))
        new = changed_weekly(weekly, "Q1", k, f)
    else:
        k = int(rng.choice([3, 4]))
        f = 0.0
        new = changed_weekly(weekly, "Q2", k)
    ann = announce_tick(t_s, week_ticks, cond, k, week_ticks)          # notice = 7 days
    return new, ann, trig, rep, {"cond": cond, "seed": seed, "k": k, "f": f, "weekly": new, "ann": ann}


def gate(run) -> bool:
    """DR-C1 and DR-C2 on patterns that are not test patterns, plus a mutation check."""
    ok = True
    # DR-C1: empty script == the plain rule, all 768 rules
    cs = CaseB("UNIFORM_50")
    from tensorfab.minifab.demand_probe import grid_eval
    plain = grid_eval(cs.pb, DISPATCH_FULL)
    wrapped = cs.grid_window()
    c1 = float(np.max(np.abs(wrapped - np.array([plain[n]["profit"] for n in NAMES]))))
    run.log(f"DR-C1 empty script vs plain rule, 768 rules on UNIFORM_50: max diff ${c1:.2e}")
    ok &= c1 <= 0.01
    # DR-C2: random scripts (D1 + D2 heavy), random per-shift rule sequences, and book changes; tensor vs reference
    rng = np.random.default_rng(7)
    worst, n_events, cases = 0.0, 0, 0
    for P in ("UNIFORM_50", "ALTERNATING_50", "UNIFORM"):
        base = CaseB(P)
        for j in range(3):
            trig, rep = sample_script(base.machines, base.t_s, base.H, 5, rng, d1=True, d2=(2.0, 8.0))
            weekly, ann = None, None
            if j == 2:
                weekly = changed_weekly(DEMAND_PATTERNS[P], "Q2" if P != "UNIFORM" else "Q1", 3, 0.3)
                ann = base.t_s + 2016 * (1 if P != "UNIFORM" else 1)
            cs = CaseB(P, weekly, ann, trig, rep)
            bnds = cs.bounds(56)
            seq = [NAMES[int(i)] for i in rng.integers(0, len(NAMES), size=len(bnds))]
            pt = cs.evaluate(seq, bnds)
            pr, ne = cs.reference(seq, bnds)
            d = abs(pt - pr)
            worst, n_events, cases = max(worst, d), n_events + ne, cases + 1
            run.log(f"DR-C2 {P} case {j}{' (book change)' if weekly else ''}: tensor ${pt:,.4f} reference ${pr:,.4f} "
                    f"diff {d:.2e}; {ne} repairs in the reference")
            if j == 0:
                pb_, _ = cs.reference(seq, bnds, broken=True)
                run.log(f"  mutation (reference ignores disruptions): diff ${abs(pt - pb_):,.2f} "
                        f"({'caught' if abs(pt - pb_) > 1e-3 else 'NOT CAUGHT'})")
                ok &= abs(pt - pb_) > 1e-3
    run.log(f"DR-C2: {cases} cases, {n_events} repairs, worst diff {worst:.2e}")
    ok &= worst <= TOL and n_events > 0
    run.set_metrics(c1=c1, c2_worst=worst, c2_cases=cases, c2_repairs=n_events, passed=bool(ok))
    run.headline(f"Step 0b gate: DR-C1 {c1:.1e}, DR-C2 worst {worst:.1e} over {cases} cases ({n_events} repairs); "
                 f"{'PASS' if ok else 'FAIL'}")
    return ok


_CACHE: Dict[str, "CaseB"] = {}


def one(P: str, cond: str, seed: int, m1: str, run, sweeps: int = 1) -> Dict[str, Any]:
    """One scenario. Machine-disruption scenarios of a pattern share one compiled case (the script is a runtime input
    in the policy state); a demand change needs its own case (the simulated demand is compiled in)."""
    t0 = time.perf_counter()
    if P not in _CACHE:
        _CACHE.clear()                                  # one pattern at a time keeps memory flat
        _CACHE[P] = CaseB(P)
    probe = _CACHE[P]
    weekly, ann, trig, rep, desc = scenario(P, cond, seed, probe.t_s, probe.H, probe.machines, 2016)
    if weekly is None:
        cs = probe
        cs.trig, cs.rep = np.asarray(trig, dtype=np.int32), np.asarray(rep, dtype=np.int32)
    else:
        cs = CaseB(P, weekly, ann, trig, rep)
    same_open = all(bool(jnp.array_equal(a, b)) for a, b in zip(jax.tree_util.tree_leaves(cs.open1),
                                                                 jax.tree_util.tree_leaves(probe.open1)))
    bb = cs.book_bounds()
    sh = cs.bounds(56)
    F = cs.evaluate(split_seq(m1, bb), bb)
    g = cs.grid_window()
    hb_i = int(np.argmax(g))
    HB, hb = float(g[hb_i]), NAMES[hb_i]
    hs_seq, HS, hs_ch = cs.ascend([hb] * 56, sh, sweeps)
    out = {"desc": desc, "same_open": same_open, "F": F, "HB": HB, "HB_rule": hb, "HS": HS, "HS_changed": hs_ch,
           "HS_rules": len(set(hs_seq)), "m1": m1}
    refs = {"F": cs.reference(split_seq(m1, bb), bb)[0], "HB": cs.reference(split_seq(hb, bb), bb)[0]}
    pr, ne = cs.reference(hs_seq, sh)
    refs["HS"], out["repairs"] = pr, ne
    if cond in ("Q1", "Q2"):
        k_ann = next(i for i, (a, _) in enumerate(sh) if a >= (cs.ann_any if cs.ann_any is not None else cs.t_s))
        hr_seq, HR, hr_ch = cs.ascend([m1] * 56, sh, sweeps, free=set(range(k_ann, 56)))
        out.update({"HR": HR, "HR_changed": hr_ch, "k_ann_shift": k_ann})
        refs["HR"] = cs.reference(hr_seq, sh)[0]
    out["ref"] = refs
    out["c3"] = max(abs(refs[k] - out[k]) for k in refs)
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    run.log(f"  {P} {cond} seed {seed}: done in {out['wall_s']:.0f} s; {ne} repairs; reference diff {out['c3']:.1e}; "
            f"same opening state {same_open}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds-d", type=int, default=1)
    args = ap.parse_args()
    if args.gate:
        with Run("minifab_step0b_gate", params={}, note="Step 0b disruption gate: DR-C1, DR-C2, mutation") as run:
            return 0 if gate(run) else 1
    ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
    if args.smoke:
        with Run("minifab_step0b_smoke", params={}, note="Step 0b timing on UNIFORM (not a test pattern); not a result") as run:
            res = {}
            from tensorfab.minifab.demand_probe import grid_eval
            m1u = max(grid_eval(CaseB("UNIFORM").pb, DISPATCH_FULL).items(), key=lambda kv: kv[1]["profit"])[0]
            for cond in ("D1", "D2", "Q1"):
                res[cond] = one("UNIFORM", cond, 0, m1u, run)
            run.set_metrics(results=res)
            run.headline("Step 0b SMOKE (UNIFORM): wall " + ", ".join(f"{c} {r['wall_s']:.0f} s" for c, r in res.items()))
        return 0
    pats = list(ro)
    conds = [("D1", s) for s in range(args.seeds_d)] + [("D2", s) for s in range(args.seeds_d)] + [("Q1", 0), ("Q2", 0)]
    params = {"patterns": pats, "conditions": conds, "d2": [1.0, 8.0], "notice_days": 7, "sweeps": 1, "eps": EPS,
              "ro_run": RO_RUN, "prereg": "publication_plan.md §3.5.8"}
    with Run("minifab_step0b", params=params, note="agent Step 0b (gate G0): room to react under disruptions "
                                                   "(pre-registered, plan §3.5.8)") as run:
        res: Dict[str, Any] = {}
        with LoadMonitor() as lm:
            for P in pats:
                m1 = ro[P]["rule"]
                for cond, s in conds:
                    res[f"{P}|{cond}|{s}"] = one(P, cond, s, m1, run)
                    run.set_metrics(results=res, partial=True)
            load = lm.summary()
        lp = {P: float(ro[P]["lp"]) for P in pats}
        m1p = {P: float(ro[P]["rule_profit"]) for P in pats}
        rows = []
        for key, r in res.items():
            P, cond, s = key.split("|")
            rows.append({"key": key, "P": P, "cond": cond, "room": (r["HS"] - r["F"]) / lp[P],
                         "hb_gain": (r["HB"] - r["F"]) / lp[P], "cost": (r["F"] - m1p[P]) / lp[P],
                         "react": ((r["HR"] - r["F"]) / lp[P]) if "HR" in r else None})
        room = float(np.mean([x["room"] for x in rows]))
        by = {c: [x for x in rows if x["cond"] == c] for c in ("D1", "D2", "Q1", "Q2")}
        mean_by = {c: float(np.mean([x["room"] for x in v])) for c, v in by.items() if v}
        cost_d1 = float(np.median([x["cost"] for x in by["D1"]])) if by["D1"] else None
        q = by["Q1"] + by["Q2"]
        react_share = [x["react"] / x["room"] for x in q if x["room"] > 1e-9]
        hb_share = [x["hb_gain"] / x["room"] for x in rows if x["room"] > 1e-9]
        c3 = max(r["c3"] for r in res.values())
        same_open = all(r["same_open"] for r in res.values())
        pred = {
            "DR1": {"text": "mean (HS - F) / LP over all scenarios >= 1% (G0 passes)", "p": 0.55, "value": room,
                    "held": room >= 0.01},
            "DR2": {"text": "litho outages (D2) give the largest mean room of the four conditions", "p": 0.45,
                    "value": mean_by, "held": max(mean_by, key=mean_by.get) == "D2"},
            "DR3": {"text": "implant breakdowns alone cost the fixed rule < 1% of LP (median, vs undisrupted)", "p": 0.60,
                    "value": cost_d1, "held": cost_d1 is not None and -cost_d1 < 0.01},
            "DR4": {"text": "demand changes: reaction-only switching captures >= half of HS - F (median)", "p": 0.50,
                    "value": float(np.median(react_share)) if react_share else None,
                    "held": bool(react_share) and float(np.median(react_share)) >= 0.5},
            "DR5": {"text": "one re-chosen rule (HB) captures >= half of HS - F (median over scenarios)", "p": 0.50,
                    "value": float(np.median(hb_share)) if hb_share else None,
                    "held": bool(hb_share) and float(np.median(hb_share)) >= 0.5},
        }
        status = "complete" if (c3 <= TOL and same_open) else "CONTROL FAILED: numbers withheld"
        run.set_metrics(results=res, rows=rows, predictions=pred, room_mean=room, room_by_cond=mean_by, c3_worst=c3,
                        same_open=same_open, g0_pass=room >= 0.01, status=status, load=load, partial=False)
        run.headline(f"Step 0b: mean room (HS - F) {100 * room:.2f}% of LP → G0 {'PASS' if room >= 0.01 else 'FAIL'}; "
                     f"by condition " + ", ".join(f"{c} {100 * v:.2f}%" for c, v in mean_by.items())
                     + f"; reference diff {c3:.1e}; {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
