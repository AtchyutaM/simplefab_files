"""
Which cost terms can change the answer, and what each does to the gradient.

Candidate terms for the Mini-Fab objective. Each prices a count the simulator
already keeps:

  revenue      $ per lot out                      outs
  holding      $ per lot per tick in the fab      sum_wip
  production   $ per lot processed at a step      lots_in (all steps)
  batch run    $ per A/B furnace load             runs at A and B
  setup        $ per E step change                setups at E

Part 1, exact sim, the agreed judging run (300 shifts from empty, scored on
shifts 20-295): all 42 of stage A's rules at four release rates. Among the rules
that keep up, how much does each count vary? A count that is the same for every
such schedule only adds a constant: its price cannot change which schedule wins.
Then which rule wins as each price is raised from zero.

Part 2, gradient, 300 shifts at release 6.36: the gradient of each count through
the straight-through surrogate, around a random score tape (stage A's start) and
around the Commander tape (LBFS, full batches). Single-decision flips replayed
through the exact sim give each count's true change. Per term: how often a flip
changes it at all; whether the gradient predicts the sign, against the
majority-sign bar; the rank correlation; how much of the gradient's predicted
change falls on flips that change nothing (pure surrogate bias); and where along
the run the gradient lands. Then whole objectives (sets of prices): how well
each one's gradient predicts the exact change of the score we judge on.

Adam divides each step by a running gradient scale, so multiplying every price
by the same factor changes nothing. Only ratios between terms matter.

    python -m tensorfab.minifab.cost_probe              # ~10 min on CPU
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import make_minifab_config  # noqa: E402
from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.gradst import all_rules, idle_bias  # noqa: E402
from tensorfab.minifab.long_horizon_probe import rank_corr  # noqa: E402
from tensorfab.minifab.policies import DispatchRule  # noqa: E402
from tensorfab.minifab.spec import spec_from_config  # noqa: E402
from tensorfab.minifab.tensor_sim import TensorMiniFab  # noqa: E402

RATES = (5.0, 6.0, 6.36, 6.5)
SHIFTS, WARM, END = 300, 20, 295          # the agreed judging run
TERMS = ("outs", "wip", "production", "ab_runs", "e_setups")
SWEEPS = {"production": (0, 1, 5, 10, 24, 50, 100),          # $ per lot-step
          "ab_runs": (0, 1, 2, 5, 10, 20, 50),               # $ per A/B load
          "e_setups": (0, 5, 10, 20, 50, 100, 200)}          # $ per E setup


def make_spec(rate, shifts=SHIFTS, revenue=100.0, holding=0.1):
    cfg = make_minifab_config(horizon_shifts=shifts, release_rate_per_shift=rate, pm=False,
                              revenue_per_lot=revenue, wip_holding_per_lot_tick=holding)
    return spec_from_config(cfg)


def idx(sp):
    return [sp.machines.index("A"), sp.machines.index("B")], sp.machines.index("E")


def exact_counts(sp, final):
    """{term: [B] int64} plus per-step lots, from an exact FabState."""
    ab, e = idx(sp)
    lots_in = np.asarray(final.lots_in, dtype=np.int64)                  # [B, M, K]
    runs = np.asarray(final.runs, dtype=np.int64)
    per_step = np.zeros((lots_in.shape[0], sp.n_steps), dtype=np.int64)
    for m in range(sp.M):
        for k in range(sp.n_slots):
            s = int(sp.step_of[m, k])
            if s >= 0:
                per_step[:, s] += lots_in[:, m, k]
    return {"outs": np.asarray(final.outs, dtype=np.int64),
            "wip": np.asarray(final.sum_wip, dtype=np.int64),
            "production": lots_in.sum(axis=(1, 2)),
            "ab_runs": runs[:, ab].sum(axis=(1, 2)),
            "ab_lots": lots_in[:, ab].sum(axis=(1, 2)),
            "e_setups": np.asarray(final.setups, dtype=np.int64)[:, e],
            "per_step": per_step}


# ----------------------------------------------------------------------
# part 1: exact, every rule, scored window
# ----------------------------------------------------------------------
def part1(rate, run):
    sp = make_spec(rate)
    fab = TensorMiniFab(sp)
    S = sp.shift_ticks
    xs = (jnp.arange(sp.H, dtype=jnp.int32), fab.releases_for())
    names, tapes = [], []
    for name, rule in all_rules(sp):
        _, tr = fab.compile_policy_rollout(rule, trace=True)(fab.init_state(1), rule.init(fab, 1), xs)
        names.append(name)
        tapes.append(np.asarray(tr.action)[:, 0])                         # [H, M]
    tape = jnp.asarray(np.stack(tapes, axis=1), dtype=jnp.int32)          # [H, R, M]
    lo, hi = exact_counts(sp, fab.rollout_tape(tape[:WARM * S])), exact_counts(sp, fab.rollout_tape(tape[:END * S]))
    w = {k: hi[k] - lo[k] for k in hi}
    rel = np.asarray(sp.releases)
    released = int(rel[WARM * S:END * S].sum())
    keep = w["outs"] >= 0.99 * released
    win = END - WARM
    tpt = w["wip"] / np.maximum(w["outs"], 1)

    run.log(f"\n--- release {rate} lots/shift: {released} lots released in shifts {WARM}-{END}; "
            f"{int(keep.sum())}/{len(names)} rules keep up (outs >= 99% of releases) ---")
    if not keep.any():
        return {"rate": rate, "keep": 0}
    K = np.flatnonzero(keep)

    def spread(x, label, unit=""):
        x = x[K].astype(float)
        mean = x.mean()
        run.log(f"    {label:<34}{x.min():>10,.0f}{x.max():>10,.0f}{x.max() - x.min():>10,.0f}"
                f"{(x.max() - x.min()) / mean if mean else 0:>9.2%}  {unit}")
        return {"min": float(x.min()), "max": float(x.max()), "rel_spread": float((x.max() - x.min()) / mean) if mean else 0.0}

    run.log(f"    across the {len(K)} rules that keep up:{'min':>10}{'max':>10}{'spread':>10}{'of mean':>9}")
    sp_out = {"outs": spread(w["outs"], "lots out", "lots"),
              "wip": spread(w["wip"], "lot-ticks in the fab (holding)", "lot-ticks"),
              "production": spread(w["production"], "lot-steps processed (production)", "lot-steps")}
    for s in range(sp.n_steps):
        spread(w["per_step"][:, s], f"  of which step {s + 1}", "lots")
    sp_out["ab_runs"] = spread(w["ab_runs"], "A/B loads (batch runs)", "runs")
    sp_out["e_setups"] = spread(w["e_setups"], "E setups", "setups")
    fill = w["ab_lots"] / np.maximum(w["ab_runs"], 1)
    run.log(f"    mean A/B batch fill {fill[K].min():.2f}-{fill[K].max():.2f} lots per load; "
            f"TPT {tpt[K].min():.0f}-{tpt[K].max():.0f} ticks ({tpt[K].max() / tpt[K].min() - 1:.1%} apart)")
    # production cost per lot-step, but only as far as the lots the window could ever reach
    resid = w["production"][K] - 6 * w["outs"][K]
    run.log(f"    lot-steps minus 6 x lots out (work on lots still inside at the window edges): "
            f"{resid.min():+,}..{resid.max():+,}")

    def winner(prices):
        val = (100.0 * w["outs"] - 0.1 * w["wip"]
               - sum(prices.get(t, 0.0) * w[t] for t in ("production", "ab_runs", "e_setups"))).astype(float)
        val[~keep] = -np.inf
        j = int(np.argmax(val))
        return names[j], j

    base_name, base_j = winner({})
    tpt_j = int(K[np.argmin(tpt[K])])
    run.log(f"    winner on revenue $100/lot - holding $0.10/lot-tick: {base_name} (TPT {tpt[base_j]:.1f}); "
            f"lowest TPT: {names[tpt_j]} ({tpt[tpt_j]:.1f})")
    sweeps = {}
    for term, prices in SWEEPS.items():
        row = []
        for c in prices:
            n, j = winner({term: float(c)})
            row.append({"price": c, "winner": n, "tpt": float(tpt[j]),
                        "ab_fill": float(fill[j]), "e_setups_per_shift": float(w["e_setups"][j] / win)})
        sweeps[term] = row
        run.log(f"    price on {term:<11}: " + "; ".join(
            f"${r['price']} -> {r['winner']} (TPT {r['tpt']:.0f}, fill {r['ab_fill']:.2f}, "
            f"E setups {r['e_setups_per_shift']:.2f}/shift)" for r in row))
    return {"rate": rate, "released": released, "keep": int(keep.sum()), "spread": sp_out,
            "winner_base": base_name, "winner_tpt": names[tpt_j], "sweeps": sweeps,
            "tpt_range": [float(tpt[K].min()), float(tpt[K].max())]}


# ----------------------------------------------------------------------
# part 2: gradient of each term, and of whole objectives
# ----------------------------------------------------------------------
def make_jac(sp, dfab):
    ab, e = idx(sp)
    ab = jnp.asarray(ab)
    rel = dfab.releases_for(None)

    def f(th):
        _, fin, _ = dfab._forward(th, rel, dfab.init_state(th.shape[0]), jnp.int32(0))
        return jnp.stack([fin.outs, fin.sum_wip, fin.lots_in.sum(axis=(1, 2)),
                          fin.runs[:, ab].sum(axis=(1, 2)), fin.setups[:, e]], axis=-1)   # [B, T]

    @jax.jit
    def jac(th):
        val, vjp = jax.vjp(f, th)
        eye = jnp.eye(val.shape[-1], dtype=val.dtype)
        return val, jax.vmap(lambda c: vjp(jnp.broadcast_to(c, val.shape))[0])(eye)   # [T, B, H, M, O]
    return jac


OBJECTIVES = {   # prices on (outs, wip, production, ab_runs, e_setups); costs negative
    "stage A: $100/lot out, $0.10/lot-tick": (100.0, -0.1, 0.0, 0.0, 0.0),
    "holding only": (0.0, -0.1, 0.0, 0.0, 0.0),
    "stage A + $24/lot production": (100.0, -0.1, -4.0, 0.0, 0.0),       # $24 per lot over 6 steps
    "stage A + $5/A-B load + $20/E setup": (100.0, -0.1, 0.0, -5.0, -20.0),
}


def part2(args, run):
    sp = make_spec(args.rate)
    dfab, fab = DiffMiniFab(sp, Relax(mode="st")), TensorMiniFab(sp)
    jac = make_jac(sp, dfab)
    rule = DispatchRule(sp, priority="lbfs", min_batch=3, e_campaign=None)
    xs = (jnp.arange(sp.H, dtype=jnp.int32), fab.releases_for())
    _, tr = fab.compile_policy_rollout(rule, trace=True)(fab.init_state(1), rule.init(fab, 1), xs)
    th_rand = jax.random.normal(jax.random.PRNGKey(args.seed + 7), (1, sp.H, sp.M, sp.n_opts))
    th_rand = th_rand.at[..., 0].add(jnp.asarray(idle_bias(sp, args.rate), jnp.float32)[None, None, :])
    bases = {"random scores": th_rand, "Commander tape": dfab.encode(jnp.asarray(tr.action), 2.0)}
    rng = np.random.default_rng(args.seed)
    n = args.flips
    out = {}
    run.log(f"\n=== part 2: gradient of each term, {SHIFTS} shifts, release {args.rate}, {n} single-decision flips ===")
    for label, th in bases.items():
        t0 = time.perf_counter()
        val, G = jac(th)
        G = np.asarray(G)[:, 0]                                           # [T, H, M, O]
        base = np.asarray(dfab.decode(th))                                # [H, 1, M]
        flips = np.repeat(base, n, axis=1)
        ticks, pred = np.zeros(n, dtype=np.int64), np.zeros((len(TERMS), n))
        for j in range(n):
            t, m = int(rng.integers(sp.H)), int(rng.integers(sp.M))
            old = int(base[t, 0, m])
            new = int(rng.choice([o for o in range(int(sp.n_valid_opts[m])) if o != old]))
            flips[t, j, m] = new
            ticks[j], pred[:, j] = t, G[:, t, m, new] - G[:, t, m, old]
        c0 = exact_counts(sp, fab.rollout_tape(jnp.asarray(base)))
        act = np.zeros((len(TERMS), n))
        for lo in range(0, n, 256):
            c = exact_counts(sp, fab.rollout_tape(jnp.asarray(flips[:, lo:lo + 256])))
            for i, term in enumerate(TERMS):
                act[i, lo:lo + 256] = c[term] - c0[term][0]
        fwd_ok = all(abs(float(val[0, i]) - float(c0[t][0])) < 0.5 for i, t in enumerate(TERMS))
        run.log(f"\n  around the {label} ({time.perf_counter() - t0:.0f}s; surrogate forward == exact counts: {fwd_ok}); "
                f"base counts: " + ", ".join(f"{t} {int(c0[t][0]):,}" for t in TERMS))
        run.log(f"    {'term':<12}{'flips that':>11}{'sign':>7}{'majority':>10}{'rank':>7}{'pred. change on':>17}"
                f"{'grad mass in':>14}{'gradient':>10}")
        run.log(f"    {'':<12}{'change it':>11}{'agrees':>7}{'bar':>10}{'corr':>7}{'no-change flips':>17}"
                f"{'last tenth':>14}{'norm':>10}")
        res = {"fwd_ok": fwd_ok, "terms": {}, "objectives": {}}
        for i, term in enumerate(TERMS):
            a, p = act[i], pred[i]
            mv = np.abs(a) > 1e-9
            agree = float(np.mean(np.sign(p[mv]) == np.sign(a[mv]))) if mv.any() else float("nan")
            worse = float(np.mean(a[mv] < 0)) if mv.any() else float("nan")
            bar = max(worse, 1 - worse) if mv.any() else float("nan")
            rho = rank_corr(p[mv], a[mv]) if mv.sum() >= 3 else float("nan")
            phantom = float(np.abs(p[~mv]).sum() / max(np.abs(p).sum(), 1e-30))
            per_t = np.abs(G[i]).sum(axis=(1, 2))
            last = float(per_t[9 * sp.H // 10:].sum() / max(per_t.sum(), 1e-30))
            norm = float(np.sqrt((G[i] ** 2).sum()))
            res["terms"][term] = {"moved": int(mv.sum()), "agree": agree, "bar": bar, "rho": rho,
                                  "phantom_share": phantom, "last_tenth": last, "norm": norm,
                                  "tenths": [float(per_t[k * sp.H // 10:(k + 1) * sp.H // 10].sum()
                                                   / max(per_t.sum(), 1e-30)) for k in range(10)]}
            run.log(f"    {term:<12}{mv.mean():>11.1%}{agree:>7.0%}{bar:>10.0%}{rho:>+7.2f}{phantom:>17.0%}"
                    f"{last:>14.0%}{norm:>10.3g}")
        # whole objectives: gradient of objective i against the exact change of objective j
        names = list(OBJECTIVES)
        P = np.array([OBJECTIVES[k] for k in names])                       # [n_obj, T]
        po, ao = P @ pred, P @ act                                          # [n_obj, n]
        run.log(f"    whole objectives: does objective i's gradient predict the exact change of the judged score?")
        judged = {"judged: stage A profit": ao[0], "judged: lot-ticks (T97 TPT at fixed releases)": -act[1]}
        for jn, target in judged.items():
            mv = np.abs(target) > 1e-9
            worse = float(np.mean(target[mv] < 0))
            run.log(f"      {jn}: {int(mv.sum())} flips change it, majority bar {max(worse, 1 - worse):.0%}")
            for k, on in enumerate(names):
                ag = float(np.mean(np.sign(po[k][mv]) == np.sign(target[mv])))
                rho = rank_corr(po[k][mv], target[mv])
                res["objectives"][f"{on} -> {jn}"] = {"agree": ag, "rho": rho, "bar": max(worse, 1 - worse),
                                                      "moved": int(mv.sum())}
                run.log(f"        {on:<40} agrees {ag:.0%}, rank corr {rho:+.2f}")
        g_rev, g_hold = 100.0 * G[0], 0.1 * G[1]
        cos = float((g_rev * g_hold).sum() / (np.linalg.norm(g_rev) * np.linalg.norm(g_hold) + 1e-30))
        share = float(np.linalg.norm(g_rev) / (np.linalg.norm(g_rev) + np.linalg.norm(g_hold)))
        res["stageA_revenue_share"], res["stageA_rev_hold_cos"] = share, cos
        run.log(f"    stage A's gradient: revenue term {np.linalg.norm(g_rev):.3g}, holding term "
                f"{np.linalg.norm(g_hold):.3g} (revenue {share:.0%} of the two norms); cosine between them {cos:+.2f}")
        run.save_series(**{f"{label.split()[0]}_ticks": ticks, f"{label.split()[0]}_pred": pred,
                           f"{label.split()[0]}_actual": act})
        out[label] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=list(RATES))
    ap.add_argument("--rate", type=float, default=6.36, help="release rate for part 2")
    ap.add_argument("--flips", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--skip-part2", action="store_true")
    args = ap.parse_args()

    with Run("minifab_cost_probe", params=vars(args) | {"shifts": SHIFTS, "window": [WARM, END], "pm": False},
             note="Which cost terms vary between schedules that keep up, which change the winner, "
                  "and what each does to the straight-through gradient") as run:
        run.log(device.describe())
        p1 = [] if args.skip_part1 else [part1(r, run) for r in args.rates]
        p2 = {} if args.skip_part2 else part2(args, run)
        run.set_metrics(part1=p1, part2=p2)
        bits = []
        for r in p1:
            if r.get("keep"):
                bits.append(f"{r['rate']}: production spread {r['spread']['production']['rel_spread']:.2%}, "
                            f"A/B runs {r['spread']['ab_runs']['rel_spread']:.0%}, "
                            f"E setups {r['spread']['e_setups']['rel_spread']:.0%}")
        for label, res in p2.items():
            t = res["terms"]
            bits.append(f"{label}: phantom share production {t['production']['phantom_share']:.0%}, "
                        f"outs grad in last tenth {t['outs']['last_tenth']:.0%}")
        run.headline("; ".join(bits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
