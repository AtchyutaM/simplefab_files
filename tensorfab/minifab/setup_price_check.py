"""
setup_price_check — gate SP1 of phase SP: does the training-only setup price's gradient point the right way?

The price adds `- price x setup_soft` to what the gradient climbs (diffsim Relax.setup_price). That only helps if the
gradient of `setup_soft` predicts which single changes add setups and which remove them. Phase SG's sign test
(run `20261115-101651`) replayed every single E flip around each pattern's g3 schedule and logged the exact change in
E's setup count. Here the gradient of the setup count at the same schedule (scores 2 x one-hot) predicts that change:
predicted = G[t, E, new] - G[t, E, old].

  full   d setup_soft / d scores with the price's tracking (both setups of a switch: the choice, and the last step)
  half   d (the default relaxation's setup counter) / d scores: `last` held fixed, so only the setup into a switch

SP1 (pre-registered, plan §2.11.2 item 7): pooled over the 11 patterns, on flips that change E's setup count, the
full count's sign agreement is >= 75% and above the majority-sign bar. Exit code 1 if it fails (the campaign runner
then stops phase SP). `half` is reported for comparison only.

    python -m tensorfab.minifab.setup_price_check          # ~1 min
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import make_demand_config  # noqa: E402
from tensorfab.logbook import RUNS_DIR, Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402

SG_RUN = "20261115-101651_minifab_setup_grad_check"
SCALE = 2.0
MIN_AGREE = 0.75


def count_grad(dfab: DiffMiniFab, pb: Problem, tape: np.ndarray, which: str, E: int) -> np.ndarray:
    s0 = dfab.from_exact(pb.open_state(1))
    rel = dfab.releases_for(None, pb.t_s)
    th = dfab.encode(jnp.asarray(tape[:, None, :]), SCALE)

    def f(t):
        _, fin, _ = dfab._forward(t, rel, s0, jnp.int32(pb.t_s))
        return fin.setup_soft.sum() if which == "full" else fin.setups[:, E].sum()
    return np.asarray(jax.grad(f)(th), np.float64)[0]                     # [Hw, M, O]


def stats(pred: np.ndarray, act: np.ndarray) -> Dict[str, float]:
    mv = act != 0
    up = float(np.mean(act[mv] > 0))
    return {"n": int(mv.sum()), "agree": float(np.mean(np.sign(pred[mv]) == np.sign(act[mv]))),
            "bar": max(up, 1 - up), "zero_pred": float(np.mean(pred[mv] == 0))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=14)
    ap.add_argument("--posthoc", action="store_true",
                    help="post-hoc diagnostic after the gate failed (2026-11-15): agreement by the size of the exact "
                         "setup change; not the registered gate")
    args = ap.parse_args()
    sg = json.loads((RUNS_DIR / SG_RUN / "metrics.json").read_text())
    ser = np.load(RUNS_DIR / SG_RUN / "series.npz")
    with Run("minifab_setup_price_check", params=vars(args).copy(),
             note="gate SP1: does the setup price's gradient predict which single E flips add or remove setups?") as run:
        out: Dict[str, Any] = {}
        pool = {"full": ([], []), "half": ([], [])}
        series = {}
        for P, r in sg["patterns"].items():
            pb = Problem(make_demand_config(P, warmup_shifts=args.warmup))
            sp = pb.spec
            E = sp.machines.index("E")
            tape = np.load(RUNS_DIR / r["grad_run"] / "schedules.npz")[f"seed{r['g3_seed']}"]
            nE = r["n_flips"]["E"]
            t, m, new = ser[f"{P}_ticks"][:nE], ser[f"{P}_mach"][:nE], ser[f"{P}_new"][:nE]
            dsu = ser[f"{P}_dsetups"][:nE]
            old = tape[t, m]
            rec = {}
            for which, relax in (("full", Relax(mode="st", setup_price=1.0)), ("half", Relax(mode="st"))):
                G = count_grad(DiffMiniFab(sp, relax), pb, tape, which, E)
                pred = G[t, m, new] - G[t, m, old]
                rec[which] = stats(pred, dsu)
                series[f"{P}_pred_{which}"] = pred
                pool[which][0].append(pred)
                pool[which][1].append(dsu)
            out[P] = rec
            run.log(f"{P:<16} flips changing E's setups {rec['full']['n']:>5}: full {rec['full']['agree']:.1%}, half "
                    f"{rec['half']['agree']:.1%}, bar {rec['full']['bar']:.1%}")
        pooled = {k: stats(np.concatenate(v[0]), np.concatenate(v[1])) for k, v in pool.items()}
        run.save_series(**series)
        size = {}                                  # agreement by the size of the exact setup change (diagnostic)
        for k, (pr, ac) in pool.items():
            pr, ac = np.concatenate(pr), np.concatenate(ac)
            for lab, sel in (("|change| = 2", np.abs(ac) == 2), ("|change| 4-8", (np.abs(ac) >= 4) & (np.abs(ac) <= 8)),
                             ("|change| >= 10", np.abs(ac) >= 10)):
                size.setdefault(lab, {})[k] = stats(pr[sel], ac[sel])
        for lab, v in size.items():
            run.log(f"by size {lab:<15} n {v['full']['n']:>5}: full {v['full']['agree']:.1%}, half {v['half']['agree']:.1%}, "
                    f"bar {v['full']['bar']:.1%}")
        ok = pooled["full"]["agree"] >= MIN_AGREE and pooled["full"]["agree"] > pooled["full"]["bar"]
        run.set_metrics(patterns=out, pooled=pooled, by_size=size, SP1=bool(ok), min_agree=MIN_AGREE, sg_run=SG_RUN,
                        posthoc=bool(args.posthoc))
        run.headline(f"SP1 {'held' if ok else 'FAILED'}: the price's setup-count gradient predicts the sign of E's setup "
                     f"change on {pooled['full']['agree']:.1%} of {pooled['full']['n']:,} flips (bar "
                     f"{pooled['full']['bar']:.1%}); last step held fixed: {pooled['half']['agree']:.1%}")
    return 0 if (ok or args.posthoc) else 1


if __name__ == "__main__":
    sys.exit(main())
