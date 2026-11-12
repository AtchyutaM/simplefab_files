"""
demand_probe — SimpleFab's demand problem on the Mini-Fab: how long a warm-up,
how good simple rules are, and what the straight-through gradient can see.

Pre-registered in the plan (§2.7.2, P1-P5) before the first run. Every score is
the exact integer simulator over the scored window (4 weeks after the warm-up).

  part 1  warm-up   W in {0..28} shifts: the fab handed to the window, and the
                    window profit of 256 rules; how much the score and the ranking
                    move with W
  part 2  baselines the full rule grid at one W: 12 dispatch rules x 64 release
                    gates (lookahead x WIP cap, incl. push); a revenue-minus-
                    production ceiling
  part 3  gradient  around random scores, Commander's tape and the best rule's tape:
                    which cost term the gradient comes from, which decisions and
                    weeks it lands on, and single-decision flips replayed exactly
                    (sign agreement against the majority bar, rank correlation),
                    split into release flips (A/B step-1 starts) and dispatch flips
  part 4  optimise  Adam on per-tick scores, cold and warm-started from the best
                    rule, against hill-climb at equal simulator calls

    python -m tensorfab.minifab.demand_probe --parts 1
    python -m tensorfab.minifab.demand_probe --parts 2 3 4 --warmup 14
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import SHIFTS_PER_WEEK, make_demand_config  # noqa: E402
from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab.demand import Problem  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, Relax  # noqa: E402
from tensorfab.minifab.gradst import hill_climb, idle_bias  # noqa: E402
from tensorfab.minifab.long_horizon_probe import rank_corr  # noqa: E402
from tensorfab.minifab.policies import BIG, DispatchRule  # noqa: E402
from tensorfab.minifab.tensor_sim import production_by_slot  # noqa: E402

PATTERNS = ("UNIFORM", "ALTERNATING_92")
WARMUPS = (0, 1, 2, 3, 5, 7, 10, 14, 21, 28)
LOOK_SHIFTS = (None, 0, 3, 7, 14, 21, 28, 42)
CAPS = (None, 6, 9, 12, 15, 18, 24, 36)
DISPATCH_FULL = [(pr, mb, camp) for pr in ("lbfs", "fbfs") for mb in (1, 2, 3) for camp in (None, 6)]
DISPATCH_WARM = [("lbfs", 3, None), ("lbfs", 3, 6), ("fbfs", 3, None), ("lbfs", 1, None)]
TERMS = ("revenue", "production", "wip", "fg", "backorder")
WINDOW_KEYS = ("profit", "revenue", "production", "wip", "fg", "backorder", "shipped", "fg_end", "backlog_end")


def rule_name(pr, mb, camp, look, cap) -> str:
    return (f"{pr}-mb{mb}" + (f"-camp{camp}" if camp else "") + ("" if look is None else f"-L{look}")
            + ("" if cap is None else f"-N{cap}"))


def window_terms(sc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {"profit": sc["profit"], "revenue": sc["revenue"], "production": sc["production"],
            "wip": sc["wip"] + sc["wip_step"], "fg": sc["inventory"], "backorder": sc["backorder"],
            "shipped": sc["shipped"], "fg_end": sc["fg"], "backlog_end": sc["backlog"]}


def grid_eval(pb: Problem, dispatch) -> Dict[str, Dict[str, float]]:
    """Every dispatch rule x every release gate, from the warmed fab. One compile per
    dispatch rule: the gate settings are per-row arrays."""
    S = pb.spec.shift_ticks
    gates = [(L, N) for L in LOOK_SHIFTS for N in CAPS]
    la = np.array([-1 if L is None else L * S for L, _ in gates], dtype=np.int32)
    cap = np.array([BIG if N is None else N for _, N in gates], dtype=np.int32)
    out = {}
    for pr, mb, camp in dispatch:
        rule = DispatchRule(pb.spec, pr, mb, camp, lookahead=la, wip_cap=cap)
        s_open = pb.open_state(len(gates))
        sc = window_terms(pb.score(s_open, pb.run_rule(rule, s_open)))
        for j, (L, N) in enumerate(gates):
            out[rule_name(pr, mb, camp, L, N)] = {k: float(v[j]) for k, v in sc.items()}
    return out


def ceiling(pb: Problem) -> Dict[str, float]:
    """Upper bound on window profit: ship all demand, pay only the production a
    shipped lot cannot avoid (initial FG free, inherited lots their remaining
    steps, cheapest first, new lots $24). Ignores capacity, WIP, FG, backorder."""
    sp, s = pb.spec, pb.open_state(1)
    pc = np.asarray(sp.prod_cost, dtype=np.float64)
    rem = np.array([pc[k:].sum() for k in range(sp.n_steps)])            # waiting for step k
    b = np.asarray(s.b)[0, :, 0]
    costs: List[float] = []
    for k in range(1, sp.n_steps):                                        # b1 is raw, not started
        costs += [rem[k]] * int(b[k])
    lots = np.asarray(s.reg)[0, :, :, 0, :].sum(axis=-1)                  # [M, K]
    for m in range(sp.M):
        for k in range(sp.n_slots):
            st = int(sp.step_of[m, k])
            costs += [pc[st + 1:].sum()] * int(lots[m, k])
    costs.sort()
    D = int(np.sum(sp.demand))
    need = max(0, D - int(sp.init_fg))
    used = costs[:need]
    new = need - len(used)
    floor = float(sum(used)) + pc.sum() * new
    return {"ceiling": sp.revenue_per_lot * D - floor, "demand": D, "inherited_lots": len(costs),
            "production_floor": floor}


def open_summary(pb: Problem) -> Dict[str, Any]:
    s = pb.open_state(1)
    b = np.asarray(s.b)[0, :, 0]
    inside = int(np.asarray(s.reg).sum())
    e = pb.spec.machines.index("E")
    return {"raw_b1": int(b[0]), "waiting_b2_b6": [int(x) for x in b[1:]], "inside": inside,
            "started": int(b[1:].sum()) + inside, "e_last_step": int(np.asarray(s.last)[0, e])}


# ----------------------------------------------------------------------
# part 1: warm-up length
# ----------------------------------------------------------------------
def part1(args, run) -> Dict[str, Any]:
    run.log("\n=== part 1: warm-up length (Commander at the mean demand rate, then the 4 scored weeks) ===")
    out: Dict[str, Any] = {}
    for pattern in args.patterns:
        res: Dict[int, Dict[str, Any]] = {}
        t0 = time.perf_counter()
        for W in WARMUPS:
            pb = Problem(make_demand_config(pattern, warmup_shifts=W))
            res[W] = {"open": open_summary(pb), "rules": grid_eval(pb, DISPATCH_WARM), "ceiling": ceiling(pb)}
        ref = res[WARMUPS[-1]]["rules"]
        names = list(ref)
        pref = np.array([ref[n]["profit"] for n in names])
        run.log(f"\n  {pattern} ({len(names)} rules per warm-up, {time.perf_counter() - t0:.0f}s)")
        run.log(f"    {'W':>3} {'started':>8} {'waiting b2-b6':>22} {'E last':>7} {'ceiling':>9} {'best rule':>28}"
                f" {'best $':>8} {'median |dP|':>12} {'max |dP|':>9} {'rank corr':>10}")
        rows = []
        for W in WARMUPS:
            r = res[W]
            p = np.array([r["rules"][n]["profit"] for n in names])
            d = np.abs(p - pref) / np.abs(pref)
            j = int(np.argmax(p))
            row = {"W": W, "open": r["open"], "ceiling": r["ceiling"], "best": names[j], "best_profit": float(p[j]),
                   "median_rel_diff": float(np.median(d)), "max_rel_diff": float(d.max()),
                   "rank_corr": rank_corr(p, pref)}
            rows.append(row)
            o = r["open"]
            run.log(f"    {W:>3} {o['started']:>8} {str(o['waiting_b2_b6']):>22} {'S' + str(o['e_last_step'] * 3 if o['e_last_step'] else '-'):>7}"
                    f" {r['ceiling']['ceiling']:>9,.0f} {names[j]:>28} {p[j]:>8,.0f} {np.median(d):>12.2%}"
                    f" {d.max():>9.2%} {row['rank_corr']:>+10.3f}")
        out[pattern] = rows
        run.save_series(**{f"p1_{pattern}_profits": np.array([[res[W]["rules"][n]["profit"] for n in names]
                                                                for W in WARMUPS])})
    return out


# ----------------------------------------------------------------------
# part 2: baselines
# ----------------------------------------------------------------------
def part2(pb: Problem, pattern: str, run) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rules = grid_eval(pb, DISPATCH_FULL)
    ceil = ceiling(pb)
    ranked = sorted(rules, key=lambda n: -rules[n]["profit"])
    push = {n: v for n, v in rules.items() if "-L" not in n and "-N" not in n}
    best_push = max(push, key=lambda n: push[n]["profit"])
    cmd = rules["lbfs-mb3"]
    run.log(f"\n  {pattern}: {len(rules)} rules in {time.perf_counter() - t0:.0f}s; {pb.describe()}")
    run.log(f"    ceiling (ship all {ceil['demand']} lots, unavoidable production only): ${ceil['ceiling']:,.0f}"
            f" ({ceil['inherited_lots']} started lots inherited from the warm-up)")
    run.log(f"    {'rule':<28}{'profit':>9}{'of ceil.':>9}{'revenue':>9}{'prod.':>8}{'WIP':>6}{'FG':>7}{'backord.':>9}"
            f"{'shipped':>8}{'FG end':>7}{'unmet':>6}")
    show = ranked[:8] + [best_push, "lbfs-mb3"]
    seen = set()
    for n in show:
        if n in seen:
            continue
        seen.add(n)
        r = rules[n]
        tag = " (Commander)" if n == "lbfs-mb3" else (" (best push)" if n == best_push else "")
        run.log(f"    {n + tag:<28}{r['profit']:>9,.0f}{r['profit'] / ceil['ceiling']:>9.1%}{r['revenue']:>9,.0f}"
                f"{r['production']:>8,.0f}{r['wip']:>6,.0f}{r['fg']:>7,.0f}{r['backorder']:>9,.0f}"
                f"{int(r['shipped']):>8}{int(r['fg_end']):>7}{int(r['backlog_end']):>6}")
    return {"rules": rules, "ranked": ranked[:20], "best": ranked[0], "best_push": best_push,
            "commander": cmd, "ceiling": ceil}


# ----------------------------------------------------------------------
# part 3: what the gradient sees
# ----------------------------------------------------------------------
def make_jac(pb: Problem, dfab: DiffMiniFab, B: int):
    s0 = dfab.from_exact(pb.open_state(B))
    rel = dfab.releases_for(None, pb.t_s)
    t0 = jnp.int32(pb.t_s)

    def f(th):
        _, fin, _ = dfab._forward(th, rel, s0, t0)
        return dfab.terms(fin) - dfab.terms(s0)                                  # [B, 5] window

    @jax.jit
    def jac(th):
        val, vjp = jax.vjp(f, th)
        eye = jnp.eye(val.shape[-1], dtype=val.dtype)
        return val, jax.vmap(lambda c: vjp(jnp.broadcast_to(c, val.shape))[0])(eye)   # [5, B, H, M, O]
    return jac


def exact_terms(pb: Problem, opts: np.ndarray) -> np.ndarray:
    """[5 + 1, B] exact window terms (revenue, production, wip, fg, backorder, profit)."""
    s_open = pb.open_state(opts.shape[1])
    sc = window_terms(pb.score(s_open, pb.run_tape(s_open, opts)))
    return np.stack([sc[k] for k in TERMS + ("profit",)])


def flip_stats(p: np.ndarray, a: np.ndarray) -> Dict[str, float]:
    mv = np.abs(a) > 1e-6
    if mv.sum() < 3:
        return {"moved": int(mv.sum()), "agree": float("nan"), "bar": float("nan"), "rho": float("nan")}
    worse = float(np.mean(a[mv] < 0))
    return {"moved": int(mv.sum()), "agree": float(np.mean(np.sign(p[mv]) == np.sign(a[mv]))),
            "bar": max(worse, 1 - worse), "rho": rank_corr(p[mv], a[mv])}


def part3(pb: Problem, pattern: str, best_name: str, args, run) -> Dict[str, Any]:
    sp = pb.spec
    dfab = DiffMiniFab(sp, Relax(mode="st"))
    jac = make_jac(pb, dfab, 1)
    Hw, M, O = sp.H - pb.t_s, sp.M, sp.n_opts
    S = sp.shift_ticks
    week = SHIFTS_PER_WEEK * S
    rate = float(np.sum(sp.demand)) / (Hw / S)
    # release options: A/B options that start step 1 (raw material -> line)
    rel_opt = np.zeros((M, O), dtype=bool)
    for m in range(M):
        for o in range(int(sp.n_valid_opts[m])):
            k = int(sp.opt_slot[m, o])
            rel_opt[m, o] = k >= 0 and int(sp.step_of[m, k]) == 0
    bases: Dict[str, np.ndarray] = {}
    th = jax.random.normal(jax.random.PRNGKey(args.seed + 11), (1, Hw, M, O))
    bases["random scores"] = np.asarray(dfab.decode(th.at[..., 0].add(jnp.asarray(idle_bias(sp, rate))[None, None, :])))
    from tensorfab.minifab.policies import make_rule
    for label, name in (("Commander", "lbfs-mb3"), (f"best rule {best_name}", best_name)):
        _, tr = pb.run_rule(make_rule(sp, name), pb.open_state(1), trace=True)
        bases[label] = np.asarray(tr.action)                                     # [Hw, 1, M]
    rng = np.random.default_rng(args.seed)
    n = args.flips
    res: Dict[str, Any] = {}
    run.log(f"\n  {pattern}: gradient around three schedules, {n} single-decision flips each")
    for label, tape in bases.items():
        t0 = time.perf_counter()
        theta = dfab.encode(jnp.asarray(tape), 2.0) if label != "random scores" else \
            th.at[..., 0].add(jnp.asarray(idle_bias(sp, rate))[None, None, :])
        val, G = jac(theta)
        G = np.asarray(G, dtype=np.float64)[:, 0]                                # [5, Hw, M, O]
        Gp = G[0] - G[1:].sum(axis=0)                                            # profit
        base_ex = exact_terms(pb, tape)[:, 0]
        fwd_err = float(np.max(np.abs(np.asarray(val[0], np.float64) - base_ex[:5])))
        # anatomy
        norms = {t: float(np.linalg.norm(G[i])) for i, t in enumerate(TERMS)}
        absg = np.abs(Gp)
        on_release = float(absg[:, rel_opt].sum() / max(absg.sum(), 1e-30))
        per_t = absg.sum(axis=(1, 2))
        weeks = [float(per_t[k * week:(k + 1) * week].sum() / max(per_t.sum(), 1e-30)) for k in range(Hw // week)]
        rev_t = np.abs(G[0]).sum(axis=(1, 2))
        rev_last = float(rev_t[9 * Hw // 10:].sum() / max(rev_t.sum(), 1e-30))
        # flips
        ticks = rng.integers(Hw, size=n)
        mach = rng.integers(M, size=n)
        olds = tape[ticks, 0, mach]
        news = np.array([rng.choice([o for o in range(int(sp.n_valid_opts[m])) if o != old])
                         for m, old in zip(mach, olds)])
        pred = G[:, ticks, mach, news] - G[:, ticks, mach, olds]                 # [5, n]
        predp = Gp[ticks, mach, news] - Gp[ticks, mach, olds]
        act = np.zeros((6, n))
        for lo in range(0, n, 256):
            hi = min(n, lo + 256)
            fl = np.repeat(tape, hi - lo, axis=1)
            fl[ticks[lo:hi], np.arange(hi - lo), mach[lo:hi]] = news[lo:hi]
            act[:, lo:hi] = exact_terms(pb, fl) - base_ex[:, None]
        is_rel = rel_opt[mach, olds] | rel_opt[mach, news]
        r = {"base": {k: float(v) for k, v in zip(TERMS + ("profit",), base_ex)}, "fwd_err": fwd_err,
             "norms": norms, "on_release": on_release, "weeks": weeks, "revenue_last_tenth": rev_last,
             "terms": {t: flip_stats(pred[i], act[i]) for i, t in enumerate(TERMS)},
             "profit_all": flip_stats(predp, act[5]),
             "profit_release": flip_stats(predp[is_rel], act[5][is_rel]),
             "profit_dispatch": flip_stats(predp[~is_rel], act[5][~is_rel]),
             "release_flips": int(is_rel.sum())}
        # what release flips actually do, exactly
        if is_rel.any():
            add = is_rel & rel_opt[mach, news] & ~rel_opt[mach, olds]
            r["release_add_mean"] = {k: float(act[i][add].mean()) if add.any() else float("nan")
                                     for i, k in enumerate(TERMS + ("profit",))}
            r["release_add_n"] = int(add.sum())
        res[label] = r
        run.log(f"\n    around {label}: exact window profit ${base_ex[5]:,.0f} ({time.perf_counter() - t0:.0f}s;"
                f" surrogate forward == exact terms to {fwd_err:.1e})")
        run.log("      gradient norm by term: " + ", ".join(f"{t} {v:.3g}" for t, v in norms.items()))
        run.log(f"      profit gradient on release options (A/B step-1 starts): {on_release:.0%}; by week: "
                + ", ".join(f"{w:.0%}" for w in weeks) + f"; revenue gradient in the last tenth: {rev_last:.0%}")
        run.log(f"      {'flips: term':<26}{'change it':>10}{'sign agrees':>12}{'majority bar':>13}{'rank corr':>10}")
        for t in TERMS:
            st = r["terms"][t]
            run.log(f"      {t:<26}{st['moved'] / n:>10.1%}{st['agree']:>12.0%}{st['bar']:>13.0%}{st['rho']:>+10.2f}")
        for key, lab in (("profit_all", "PROFIT, all flips"), ("profit_release", f"PROFIT, release ({int(is_rel.sum())})"),
                         ("profit_dispatch", f"PROFIT, dispatch ({int((~is_rel).sum())})")):
            st = r[key]
            run.log(f"      {lab:<26}{st['moved'] / max(1, n if key == 'profit_all' else (is_rel.sum() if key == 'profit_release' else (~is_rel).sum())):>10.1%}"
                    f"{st['agree']:>12.0%}{st['bar']:>13.0%}{st['rho']:>+10.2f}")
        if r.get("release_add_n"):
            ra = r["release_add_mean"]
            run.log(f"      an extra start (idle/dispatch -> step 1, {r['release_add_n']} flips), mean exact change: "
                    + ", ".join(f"{k} {v:+.1f}" for k, v in ra.items()))
        run.save_series(**{f"p3_{pattern}_{label.split()[0]}_pred": pred, f"p3_{pattern}_{label.split()[0]}_act": act,
                           f"p3_{pattern}_{label.split()[0]}_rel": is_rel})
    return res


# ----------------------------------------------------------------------
# part 4: optimisation
# ----------------------------------------------------------------------
def make_exact_ev(pb: Problem, B: int):
    sp, fab = pb.spec, pb.fab
    s_open = pb.open_state(B)
    t, rel = pb.window_xs()
    pmk = jnp.asarray(production_by_slot(sp), jnp.float32)
    wc = jnp.asarray(sp.wip_cost, jnp.float32)

    def prof(s):
        f = lambda x: x.astype(jnp.float32)
        return (sp.revenue_per_lot * f(s.cum_ship) - (f(s.lots_in) * pmk).sum(axis=(1, 2))
                - sp.wip_holding * f(s.sum_wip) - f(s.sum_b) @ wc - sp.fg_holding * f(s.sum_fg)
                - sp.backorder * f(s.sum_late))
    p0 = prof(s_open)

    @jax.jit
    def ev(opts):                                                              # [Hw, B, M] -> [B]
        return prof(fab._scan_tape(s_open, (t, rel, opts), trace=False)) - p0
    return ev


def adam(pb, dfab, ev, theta0, steps, lr, clip, eval_every):
    b1, b2, eps = 0.9, 0.999, 1e-8
    s0 = dfab.from_exact(pb.open_state(theta0.shape[0]))
    rel = dfab.releases_for(None, pb.t_s)
    t0 = jnp.int32(pb.t_s)

    @jax.jit
    def upd(theta, m, v, k):
        _, g = dfab._value_and_grad(theta, rel, s0, t0)
        gn = jnp.sqrt((g * g).sum())
        g = g * jnp.minimum(1.0, clip / (gn + 1e-12))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        theta = theta + lr * (m / (1 - b1 ** k)) / (jnp.sqrt(v / (1 - b2 ** k)) + eps)
        return theta, m, v, gn

    theta, m, v = theta0, jnp.zeros_like(theta0), jnp.zeros_like(theta0)
    sel = dfab.decode(theta)
    f = np.asarray(ev(sel))
    best, best_sel = float(f.max()), sel[:, int(f.argmax())]
    hist, norms = [(0, best, float(f.mean()))], []
    for k in range(1, steps + 1):
        theta, m, v, gn = upd(theta, m, v, jnp.float32(k))
        norms.append(float(gn))
        if k % eval_every == 0 or k == steps:
            sel = dfab.decode(theta)
            f = np.asarray(ev(sel))
            if f.max() > best:
                best, best_sel = float(f.max()), sel[:, int(f.argmax())]
            hist.append((k, best, float(f.mean())))
    return np.asarray(best_sel), np.array(hist), np.array(norms)


def part4(pb: Problem, pattern: str, best_name: str, best_profit: float, args, run) -> Dict[str, Any]:
    from tensorfab.minifab.policies import make_rule
    sp = pb.spec
    B, Hw, M, O = args.batch, sp.H - pb.t_s, sp.M, sp.n_opts
    dfab = DiffMiniFab(sp, Relax(mode="st"))
    ev = make_exact_ev(pb, B)
    ev1 = make_exact_ev(pb, 1)
    rate = float(np.sum(sp.demand)) / (Hw / sp.shift_ticks)
    key = jax.random.PRNGKey(args.seed + 5)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    bias = jnp.asarray(idle_bias(sp, rate), jnp.float32)
    theta_cold = jax.random.normal(k1, (B, Hw, M, O)).at[..., 0].add(bias[None, None, :])
    _, tr = pb.run_rule(make_rule(sp, best_name), pb.open_state(1), trace=True)
    best_tape = np.asarray(tr.action)                                            # [Hw, 1, M]
    warm_tape = jnp.asarray(np.repeat(best_tape, B, axis=1))
    theta_warm = dfab.encode(warm_tape, 2.0) + 0.3 * jax.random.normal(k2, (B, Hw, M, O))
    check = float(np.asarray(ev1(jnp.asarray(best_tape)))[0])
    run.log(f"\n  {pattern}: best rule {best_name} ${best_profit:,.0f} (its tape replayed: ${check:,.0f});"
            f" batch {B}, {args.steps} Adam steps (cold lr {args.lr}, warm lr {args.warm_lr}),"
            f" hill-climb {3 * args.steps} iterations")
    res: Dict[str, Any] = {"best_rule": best_name, "best_profit": best_profit}
    for label, fn in (
        ("grad-cold", lambda: adam(pb, dfab, ev, theta_cold, args.steps, args.lr, args.clip, 10)),
        ("hc-cold", lambda: hill_climb(ev, dfab.decode(theta_cold), 3 * args.steps, k3, sp.n_valid_opts)),
        ("grad-warm", lambda: adam(pb, dfab, ev, theta_warm, args.steps, args.warm_lr, args.clip, 10)),
        ("hc-warm", lambda: hill_climb(ev, warm_tape, 3 * args.steps, k4, sp.n_valid_opts)),
    ):
        t0 = time.perf_counter()
        out = fn()
        wall = time.perf_counter() - t0
        if label.startswith("grad"):
            sel, hist, norms = out
            run.save_series(**{f"p4_{pattern}_{label}_hist": hist, f"p4_{pattern}_{label}_gnorm": norms})
            extra = f"; |g| {norms[0]:.3g} -> {norms[-1]:.3g}, best at step {int(hist[np.argmax(hist[:, 1]), 0])}"
        else:
            sel, extra = np.asarray(out), ""
        tm = exact_terms(pb, np.asarray(sel)[:, None, :])[:, 0]
        d = {k: float(v) for k, v in zip(TERMS + ("profit",), tm)}
        d["wall_s"] = round(wall, 1)
        res[label] = d
        run.log(f"    {label:<10} ${d['profit']:>9,.0f} ({d['profit'] - best_profit:>+8,.0f} vs best rule; "
                f"{wall:.0f}s{extra}); " + ", ".join(f"{k} {d[k]:,.0f}" for k in TERMS))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--patterns", nargs="+", default=list(PATTERNS))
    ap.add_argument("--warmup", type=int, default=14, help="warm-up (shifts) for parts 2-4")
    ap.add_argument("--flips", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--warm-lr", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with Run("minifab_demand_probe", params=vars(args).copy(),
             note="SimpleFab's demand problem on the Mini-Fab: warm-up length, rule baselines, and what the "
                  "straight-through gradient sees (pre-registered P1-P5, plan 2.7.2)") as run:
        run.log(device.describe())
        out: Dict[str, Any] = {}
        if 1 in args.parts:
            out["part1"] = part1(args, run)
        if {2, 3, 4} & set(args.parts):
            run.log(f"\n=== parts {sorted({2, 3, 4} & set(args.parts))}: warm-up {args.warmup} shifts ===")
        for pattern in args.patterns:
            if not {2, 3, 4} & set(args.parts):
                break
            pb = Problem(make_demand_config(pattern, warmup_shifts=args.warmup))
            p2 = part2(pb, pattern, run)
            out.setdefault("part2", {})[pattern] = {k: v for k, v in p2.items() if k != "rules"}
            best = p2["best"]
            if 3 in args.parts:
                out.setdefault("part3", {})[pattern] = part3(pb, pattern, best, args, run)
            if 4 in args.parts:
                out.setdefault("part4", {})[pattern] = part4(pb, pattern, best, p2["rules"][best]["profit"], args, run)
        run.set_metrics(**out)
        bits = []
        for pattern, rows in out.get("part1", {}).items():
            after = [r for r in rows if r["W"] >= 3]
            bits.append(f"{pattern} warm-up W>=3: median |dP| <= {max(r['median_rel_diff'] for r in after):.2%}, "
                        f"rank corr >= {min(r['rank_corr'] for r in after):.3f}")
        for pattern, p2 in out.get("part2", {}).items():
            bits.append(f"{pattern} best {p2['best']} vs Commander ${p2['commander']['profit']:,.0f}")
        for pattern, p4 in out.get("part4", {}).items():
            bits.append(f"{pattern} vs best rule: " + ", ".join(
                f"{k} {p4[k]['profit'] - p4['best_profit']:+,.0f}" for k in ("grad-cold", "hc-cold", "grad-warm", "hc-warm")))
        run.headline("; ".join(bits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
