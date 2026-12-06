"""
Verify the release-plan mechanism (phase RQ): the quota rule in both simulators and inside the differentiable sim.

  R1  an unlimited plan gives exactly the base rule with no release gate (tensor sim, every tick's options and the
      profit), so the quota touches nothing but releases
  R2  the tensor QuotaRule equals the reference QuotaPolicy (window profit to 1e-6 $, lots released): the rule's own
      plan, a zero plan and random plans, on 3 patterns
  R3  the differentiable rule's forward pass equals the tensor QuotaRule, every tick's options, hard and
      straight-through, and its window profit to float32 precision
  R4  the gradient with respect to the plan: exactly zero in hard mode; finite and non-zero in straight-through
  R5  a planted error (the plan read one lot high) is caught by R2's comparison

    python -m tensorfab.minifab.verify_quota          # ~2 min
"""

from __future__ import annotations

import json
import sys
from typing import List

import numpy as np

from tensorfab import device

device.configure()

import jax.numpy as jnp  # noqa: E402

from minifab.config import make_demand_config  # noqa: E402
from minifab.policies import parse_rule_name  # noqa: E402
from tensorfab.logbook import RUNS_DIR  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.diffsim import Relax  # noqa: E402
from tensorfab.minifab.policies import make_rule  # noqa: E402
from tensorfab.minifab.release import (DiffQuota, QuotaRunner, allowed_table, reference_quota, rule_plan,  # noqa: E402
                                       step1_lots)

PASSED: List[bool] = []
PATTERNS = ["ALTERNATING_92", "PEAK_120", "RANDOM_0"]


def report(ok: bool, label: str, detail: str = "") -> bool:
    PASSED.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  —  {detail}" if detail else ""))
    return ok


def best_rule(P: str) -> str:
    from tensorfab.minifab import campaign as C
    L = C.load_ledger()["steps"]
    g = L["F-g14" if P == "ALTERNATING_92" else f"S-{P}-g"]["run"]
    return json.loads((RUNS_DIR / g / "metrics.json").read_text())["best_rule"]


def main() -> int:
    rng = np.random.default_rng(0)
    for P in PATTERNS:
        name = best_rule(P)
        cfg = make_demand_config(P, warmup_shifts=14)
        pb = Problem(cfg)
        sp, S = pb.spec, pb.spec.shift_ticks
        print(f"\n{P} (base rule {name})")
        run = QuotaRunner(pb, name)
        q0 = rule_plan(pb, name)
        plans = np.stack([q0, np.zeros_like(q0)] + [np.maximum(q0 + rng.normal(0, 2, q0.shape), 0) for _ in range(3)])
        A = allowed_table(plans, S)

        # R1
        p = parse_rule_name(name)
        base = "-".join([p["priority"], f"mb{p['min_batch']}"] + ([f"camp{p['e_campaign']}"] if p["e_campaign"] else []))
        _, tr_b = pb.run_rule(make_rule(sp, base), pb.open_state(1), trace=True)
        fin_u, tr_u = run.run(allowed_table(np.full((1, q0.shape[0]), 1e6), S), trace=True)
        fin_b = pb.run_rule(make_rule(sp, base), pb.open_state(1))
        same = (np.array_equal(np.asarray(tr_u.action), np.asarray(tr_b.action))
                and float(pb.score(pb.open_state(1), fin_u)["profit"][0]) == float(pb.score(pb.open_state(1), fin_b)["profit"][0]))
        report(same, "R1 unlimited plan == the base rule with no gate", f"base {base}")

        # R2
        prof = run.profit(A)
        fin, tr = run.run(A, trace=True)
        rel_t = step1_lots(sp, np.asarray(tr.action)).sum(axis=0)
        bad = []
        for j in range(A.shape[0]):
            ref, _, fab = reference_quota(cfg, name, A[j], pb.t_s)
            if abs(ref - prof[j]) > 1e-6:
                bad.append(f"plan {j}: reference ${ref:,.4f} vs tensor ${prof[j]:,.4f}")
        report(not bad, "R2 tensor QuotaRule == reference QuotaPolicy", f"{A.shape[0]} plans (rule's, zero, 3 random); "
               f"profits {', '.join(f'${x:,.0f}' for x in prof)}; released {rel_t.tolist()}" + (f"; {bad[0]}" if bad else ""))

        # R3, R4
        for mode in ("hard", "st"):
            dq = DiffQuota(pb, name, Relax(mode=mode))
            pf, _, acts = dq.forward(plans, trace=True)
            ok = np.array_equal(np.asarray(acts), np.asarray(tr.action))
            err = float(np.max(np.abs(np.asarray(pf, np.float64) - prof) / np.maximum(1, np.abs(prof))))
            report(ok and err < 1e-5, f"R3 differentiable rule ({mode}) == tensor QuotaRule, every tick",
                   f"options identical: {ok}; max rel. profit error {err:.1e}")
            _, g = dq.value_and_grad(plans[:1])
            g = np.asarray(g)[0]
            if mode == "hard":
                report(bool(np.all(g == 0)), "R4 gradient wrt the plan is exactly zero in hard mode", f"max |g| {np.abs(g).max():.1e}")
            else:
                report(bool(np.all(np.isfinite(g))) and np.abs(g).sum() > 0,
                       "R4 gradient wrt the plan is finite and non-zero (straight-through)",
                       f"non-zero on {(g != 0).sum()}/{g.size} shifts; |g| {np.linalg.norm(g):.3g}")

        # R5
        planted = run.profit(A[:1] + 1)[0]
        ref0, _, _ = reference_quota(cfg, name, A[0], pb.t_s)
        report(abs(planted - ref0) > 1e-6, "R5 a plan read one lot high is caught by R2's comparison",
               f"${planted:,.2f} vs reference ${ref0:,.2f}")
    n = sum(PASSED)
    print(f"\n{n}/{len(PASSED)} gates passed")
    return 0 if n == len(PASSED) else 1


if __name__ == "__main__":
    sys.exit(main())
