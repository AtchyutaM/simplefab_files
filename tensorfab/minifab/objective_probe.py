"""
How the objective shapes the stage A verdict and the gradient.

The stage A objective has two terms: revenue per lot out, minus holding per
lot-tick in the system. With releases a fixed input, lots are conserved, so

    WIP-ticks = sum_t released_by(t) - sum_t out_by(t)
    profit    = -h * sum_t released_by(t)                         (a constant)
                + sum over finished lots of (revenue + h * ticks left at finish)

i.e. every finished lot earns its revenue plus h for every tick it finishes
before the horizon; an unfinished lot earns nothing, however close it is. This
probe checks that identity on the stage A schedules, then measures:

  1. h sensitivity: re-score the saved stage A schedules and re-pick the best
     of the 42 rules at several holding prices (rules are re-picked per price;
     the gradient and hill-climb schedules were optimised at h = 0.1 only, so
     their numbers at other prices are a lower bound on what they would reach)
  2. truncation: lots left unfinished at the horizon, and the share of the
     gradient that falls in the final stretch where a started lot can no longer
     finish, without and with a terminal value for unfinished work

    python -m tensorfab.minifab.objective_probe [--run tensorfab/runs/<stage A run>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import make_minifab_config  # noqa: E402
from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.gradst import all_rules, idle_bias  # noqa: E402
from tensorfab.minifab.spec import spec_from_config  # noqa: E402
from tensorfab.minifab.tensor_sim import TensorMiniFab  # noqa: E402

STAGE_A = "tensorfab/runs/20261108-092340_minifab_gradst"
METHODS = ("best_rule", "grad-cold", "hc-cold", "grad-warm", "hc-warm")


class TerminalValue(DiffMiniFab):
    """Profit plus credit for unfinished work: each lot is worth revenue x the
    share of its route's busy time already behind it (steps before the one it
    is waiting for or running). A candidate for stage B's window objective."""

    def __init__(self, spec, relax):
        super().__init__(spec, relax)
        step_occ = np.zeros(spec.n_steps)
        for m in range(spec.M):
            for k in range(spec.n_slots):
                step_occ[spec.step_of[m, k]] = spec.occ[m, k]
        done = np.concatenate([[0.0], np.cumsum(step_occ)[:-1]]) / step_occ.sum()
        self._done = jnp.asarray(done, dtype=self.dtype)                    # [S]

    def profit(self, s):
        inside = jnp.einsum("bmkl,mks->bs", s.reg, self._step_oh)
        tv = self.spec.revenue_per_lot * ((s.b + inside) * self._done).sum(axis=-1)
        return super().profit(s) + tv


def anatomy(spec, opts):
    """Exact rollout of [H, B, M] tapes -> outs, earliness sum_t out_by(t),
    WIP-ticks, lots left, and the identity check."""
    fab = TensorMiniFab(spec)
    final, tr = fab.rollout_tape(jnp.asarray(opts), trace=True)
    out_by = np.asarray(tr.outs, dtype=np.int64)                            # [H, B]
    rel_by = np.cumsum(np.asarray(spec.releases, dtype=np.int64))           # [H]
    wip = np.asarray(final.sum_wip, dtype=np.int64)
    ident = np.array_equal(wip, rel_by.sum() - out_by.sum(axis=0))
    return {"outs": np.asarray(final.outs, dtype=np.int64), "early": out_by.sum(axis=0),
            "wip": wip, "left": rel_by[-1] - out_by[-1], "const": int(rel_by.sum()), "identity": ident}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=STAGE_A, help="stage A run directory with schedules_r*.npz")
    ap.add_argument("--holdings", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.2])
    args = ap.parse_args()
    params = json.loads((Path(args.run) / "params.json").read_text())

    with Run("minifab_objective_probe", params=vars(args) | {"stage_a": params},
             note="Objective anatomy: identity, holding-price sensitivity, horizon truncation") as run:
        rev = params["revenue"]
        out_metrics = {}
        for rate in params["rates"]:
            cfg = make_minifab_config(horizon_shifts=params["shifts"], release_rate_per_shift=rate, pm=False,
                                      revenue_per_lot=rev, wip_holding_per_lot_tick=params["holding"])
            sp = spec_from_config(cfg)
            H = sp.H
            z = np.load(Path(args.run) / f"schedules_r{rate}.npz")
            tapes = np.stack([z[k] for k in METHODS], axis=1)                # [H, 5, M]
            a = anatomy(sp, tapes)

            fab = TensorMiniFab(sp)
            xs = (jnp.arange(H, dtype=jnp.int32), fab.releases_for())
            rules = []
            for name, rule in all_rules(sp):
                _, tr = fab.compile_policy_rollout(rule, trace=True)(fab.init_state(1), rule.init(fab, 1), xs)
                rules.append((name, np.asarray(tr.action)[:, 0]))
            ra = anatomy(sp, np.stack([r[1] for r in rules], axis=1))

            run.log(f"\n--- release {rate} lots/shift, {H:,} ticks, {int(sp.releases.sum())} lots released ---")
            run.log(f"    identity WIP-ticks == sum released_by - sum out_by: "
                    f"{'EXACT' if a['identity'] and ra['identity'] else 'BROKEN'} on all {len(METHODS) + len(rules)} schedules")
            h0 = params["holding"]
            run.log(f"    at h = {h0}: constant -${h0 * a['const']:,.0f}; a lot finishing at tick t earns "
                    f"${rev:.0f} + ${h0:.2f} x ({H} - t), i.e. ${rev:.0f}-${rev + h0 * H:.0f}")
            run.log(f"    {'schedule':<12}{'outs':>6}{'left':>6}{'revenue':>10}{'earliness':>11}"
                    f"{'mean finish':>13}")
            for j, k in enumerate(METHODS):
                mean_fin = H - a["early"][j] / max(a["outs"][j], 1)
                run.log(f"    {k:<12}{a['outs'][j]:>6}{a['left'][j]:>6}{rev * a['outs'][j]:>10,.0f}"
                        f"{h0 * a['early'][j]:>11,.0f}{mean_fin:>13,.0f}")

            run.log(f"    holding price sensitivity (rules re-picked per price; others fixed at h = {h0}):")
            run.log(f"    {'h':>6}{'best rule':>22}" + "".join(f"{k:>12}" for k in METHODS[1:]))
            rows = {}
            for h in args.holdings:
                rp = rev * ra["outs"] + h * ra["early"] - h * ra["const"]
                i = int(np.argmax(rp))
                p = rev * a["outs"] + h * a["early"] - h * a["const"]
                rows[h] = {"best_rule": rules[i][0], "best_rule_profit": float(rp[i]),
                           **{k: float(p[j] - rp[i]) for j, k in enumerate(METHODS) if j}}
                run.log(f"    {h:>6}{rules[i][0] + f' {rp[i]:,.0f}':>22}"
                        + "".join(f"{p[j] - rp[i]:>+12,.0f}" for j in range(1, len(METHODS))))
            out_metrics[str(rate)] = rows

        # ---- where the gradient lands in time -------------------------------
        rate = params["rates"][-1]
        cfg = make_minifab_config(horizon_shifts=params["shifts"], release_rate_per_shift=rate, pm=False,
                                  revenue_per_lot=rev, wip_holding_per_lot_tick=params["holding"])
        sp = spec_from_config(cfg)
        H, tail = sp.H, 169            # tail: the 845-minute single-lot flow time, in ticks
        key = jax.random.PRNGKey(0)
        th = jax.random.normal(key, (16, H, sp.M, sp.n_opts))
        th = th.at[..., 0].add(jnp.asarray(idle_bias(sp, rate), jnp.float32)[None, None, :])
        run.log(f"\n--- where the gradient lands in time (release {rate}, 16 random score tapes) ---")
        run.log(f"    final {tail} ticks = the shortest time any lot needs to finish "
                f"({tail / H:.0%} of the horizon)")
        shares = {}
        for label, cls in (("profit as used", DiffMiniFab), ("profit + terminal value", TerminalValue)):
            _, g = cls(sp, Relax(mode="st")).value_and_grad(th)
            per_t = np.abs(np.asarray(g)).sum(axis=(0, 2, 3))
            share = float(per_t[-tail:].sum() / per_t.sum())
            q = [float(per_t[i * H // 4:(i + 1) * H // 4].sum() / per_t.sum()) for i in range(4)]
            shares[label] = {"tail": share, "quarters": q}
            run.log(f"    {label:<26} final stretch {share:6.1%}   by quarter "
                    + " / ".join(f"{x:.0%}" for x in q))
        run.set_metrics(holding_sensitivity=out_metrics, gradient_time_shares=shares)
        r636 = out_metrics.get(str(rate), {})
        run.headline("objective = finished lots x (revenue + h x ticks to spare) - const; "
                     + "; ".join(f"h={h}: grad-cold {v['grad-cold']:+,.0f} vs best rule"
                                 for h, v in r636.items()) + f" at {rate}; gradient in final stretch "
                     f"{shares['profit as used']['tail']:.1%} -> {shares['profit + terminal value']['tail']:.1%} "
                     f"with a terminal value")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
