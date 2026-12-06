"""
Verify the differentiable Mini-Fab is a faithful surrogate.

The yardstick is `TensorMiniFab`, itself proven exact against the reference
simulator (`verify_sim.py`, 39/39), so agreement here is agreement with the
reference by transitivity.

  D1  hard-mode forward == the exact tensor sim, tick by tick: buffers, lots
      inside each machine, outs and refused requests at every tick; register,
      job register, setup state, counters, PM bookkeeping and WIP-ticks at the
      end. Random tapes with random releases, and the decisions of the dispatch
      rules, across PM off/on and setups off.
  D2  straight-through forward == hard forward, to the bit, under random scores.
      Straight-through must not perturb the forward pass at all.
  D3  hard-mode gradient == 0 everywhere (the true dynamics are piecewise
      constant, which is why a surrogate exists); straight-through gradient
      finite and non-zero.
  D4  the gradient reaches every real option on every machine (both steps, every
      batch size) and gives padding options exactly zero. A relaxation that only
      learned "run something" would pass D1-D3 and still be useless.
  D6  planted errors in the differentiable tick are caught by D1.
  D7  demand mode: D1-D4 again from the warmed fab, and every cost term sends
      gradient to the decisions.
  D8  (--setup-grad only) the differentiable last step: forward identical to the
      default relaxation, to the bit, in every state field they share; the
      gradient differs from the default's (the new term is live) and is finite;
      on a line with no setups it equals the default's exactly.
  D9  (--setup-price X only) the training-only setup price: forward identical to
      the default relaxation in every shared state field and the profit; the
      differentiable setup count equals E's exact setup count in the window; the
      value returned with the gradient is the true profit; the gradient is finite
      and differs from the default's.

With --setup-grad every gate runs on `Relax(setup_grad=True)`, and D1 also checks
that the carried `last_soft` is exactly the one-hot of the exact `last`.

Diagnostic, not a gate:
  D5  single-decision flips: does the gradient predict the sign of the exact
      profit change? Straight-through is a surrogate, so this measures how
      informative it is, not whether it is right.

    python -m tensorfab.minifab.verify_diff                  # ~2 min on CPU
    python -m tensorfab.minifab.verify_diff --setup-grad     # the same gates on the new relaxation, plus D8
    python -m tensorfab.minifab.verify_diff --setup-price 4  # the same gates with the training-only price, plus D9
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from minifab.config import constant_rate_schedule, make_minifab_config  # noqa: E402
from tensorfab.minifab.diffsim import DiffMiniFab, DState, Relax  # noqa: E402
from tensorfab.minifab.policies import make_rule  # noqa: E402
from tensorfab.minifab.spec import MiniFabSpec, spec_from_config  # noqa: E402
from tensorfab.minifab.tensor_sim import TensorMiniFab, profit_breakdown  # noqa: E402

PASSED: List[bool] = []
WIP_LIMIT = 2 ** 24          # float32 holds integers exactly up to here
SETUP_GRAD = False           # --setup-grad: run every gate on Relax(setup_grad=True)
SETUP_PRICE = 0.0            # --setup-price X: run every gate on Relax(setup_price=X)


def R(mode: str) -> Relax:
    return Relax(mode=mode, setup_grad=SETUP_GRAD, setup_price=SETUP_PRICE)


def report(ok: bool, label: str, detail: str = "") -> bool:
    PASSED.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  —  {detail}" if detail else ""))
    return ok


# ----------------------------------------------------------------------
# tapes
# ----------------------------------------------------------------------
def random_options(spec: MiniFabSpec, H: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """[H, B, M] random option tapes, each row with its own idle probability."""
    opts = np.zeros((H, B, spec.M), dtype=np.int32)
    for j in range(B):
        p_idle = float(rng.choice([0.2, 0.5, 0.85]))
        for m in range(spec.M):
            draw = rng.integers(1, int(spec.n_valid_opts[m]), size=H)
            opts[:, j, m] = np.where(rng.random(H) < p_idle, 0, draw)
    return opts


def random_releases(H: int, B: int, shift_ticks: int, rng: np.random.Generator) -> np.ndarray:
    rel = np.zeros((H, B), dtype=np.int32)
    for j in range(B):
        if j % 4 == 3:
            rel[:, j] = rng.poisson(0.06, size=H)
        else:
            rate = float(rng.choice([2.0, 4.5, 6.18, 7.5, 10.0]))
            rel[:, j] = constant_rate_schedule(rate, H, shift_ticks)
    return rel


def rule_tapes(spec: MiniFabSpec, H: int, rates: List[float], names: List[str]):
    """Closed-loop decisions of the tensor dispatch rules, as [H, B, M] tapes."""
    fab = TensorMiniFab(spec)
    opts, rels = [], []
    for name in names:
        rule = make_rule(spec, name)
        fn = fab.compile_policy_rollout(rule, trace=True)
        for rate in rates:
            rel = np.asarray(constant_rate_schedule(rate, H, spec.shift_ticks), dtype=np.int32)
            xs = (jnp.arange(H, dtype=jnp.int32), jnp.asarray(rel))
            _, tr = fn(fab.init_state(1), rule.init(fab, 1), xs)
            opts.append(np.asarray(tr.action)[:, 0])
            rels.append(rel)
    return np.stack(opts, axis=1), np.stack(rels, axis=1)


# ----------------------------------------------------------------------
# D1: hard-mode forward against the exact tensor sim
# ----------------------------------------------------------------------
def mismatches(spec: MiniFabSpec, dfab: DiffMiniFab, opts: np.ndarray, rel: np.ndarray,
               s0=None, t0: int = 0) -> List[Optional[str]]:
    """Per-row first mismatch between the exact sim and `dfab` in hard mode, or None.
    `s0` (an exact FabState) and `t0` start both mid-run, as a planning window does."""
    fab = TensorMiniFab(spec)
    if s0 is None:
        ex_final, ex_tr = fab.rollout_tape(jnp.asarray(opts), jnp.asarray(rel), trace=True)
    else:
        xs = (t0 + jnp.arange(opts.shape[0], dtype=jnp.int32), jnp.asarray(rel), jnp.asarray(opts))
        ex_final, ex_tr = fab._scan_tape(s0, xs, trace=True)
    theta = dfab.encode(opts, scale=3.0)
    _, d_final, d_tr = dfab.rollout(theta, jnp.asarray(rel), trace=True,
                                    s0=None if s0 is None else dfab.from_exact(s0), t0=t0)

    ex = {k: np.asarray(v) for k, v in ex_final._asdict().items()}
    dx = {k: np.asarray(v) for k, v in d_final._asdict().items()}
    pairs = {
        "trace b": (np.asarray(ex_tr.b), np.asarray(d_tr.b)),
        "trace inside": (np.asarray(ex_tr.inside), np.asarray(d_tr.inside)),
        "trace outs": (np.asarray(ex_tr.outs), np.asarray(d_tr.outs)),
        "trace invalid": (np.asarray(ex_tr.n_invalid), np.asarray(d_tr.n_invalid)),
        "trace option": (np.asarray(ex_tr.action), np.asarray(d_tr.option)),
        "trace fg": (np.asarray(ex_tr.fg), np.asarray(d_tr.fg)),
        "trace backlog": (np.asarray(ex_tr.backlog), np.asarray(d_tr.backlog)),
        "trace shipped": (np.asarray(ex_tr.cum_ship), np.asarray(d_tr.cum_ship)),
    }
    out: List[Optional[str]] = []
    for j in range(opts.shape[1]):
        bad = None
        for name, (a, b) in pairs.items():
            if not np.array_equal(a[:, j], b[:, j]):
                t = int(np.argmax(np.any((a[:, j] != b[:, j]).reshape(a.shape[0], -1), axis=1)))
                bad = f"{name} differs first at tick {t}"
                break
        if bad is None:
            busy = (ex["reg"][j, :, :, 0, :].sum(axis=1) > 0)                 # [M, L]
            finals = {
                "reg": (ex["reg"][j, :, :, 0, :], dx["reg"][j]),
                "jobs (exactly one 1 per busy machine-slot, else 0)": (busy, dx["jobs"][j]),
                "pmreg": (ex["pmreg"][j], dx["pmreg"][j]),
            }
            for k in ("last", "last_pm", "pm_shift", "outs", "sum_wip", "runs", "lots_in",
                      "setups", "pm_jobs", "pm_violations", "n_invalid", "fg", "backlog",
                      "cum_ship", "sum_fg", "sum_late", "sum_b"):
                finals[k] = (ex[k][j], dx[k][j])
            if len(dfab._sg_m):                # the carried last STARTED step == the exact one, one-hot
                inflight = ex["reg"][j].sum(axis=(-2, -1)) > 0                    # [M, K]
                started = np.where(inflight.any(axis=-1), (inflight * np.arange(1, spec.n_slots + 1)).sum(axis=-1),
                                   ex["last"][j])
                finals["last_soft (one-hot of the last started step)"] = (
                    np.eye(spec.n_slots + 1)[started[dfab._sg_m]], dx["last_soft"][j])
            for name, (a, b) in finals.items():
                if not np.array_equal(np.asarray(a, np.float64), np.asarray(b, np.float64)):
                    bad = f"final {name} differs"
                    break
        if bad is None and ex["sum_wip"][j] >= WIP_LIMIT:
            bad = "WIP-ticks beyond float32's exact range; shorten the test"
        out.append(bad)
    return out


CONFIGS = [
    ("PM off, setups, cold start (default)", dict(pm=False)),
    ("PM on, setups, cold start", dict(pm=True)),
    ("PM off, no setups", dict(pm=False, setups=False, cold_start_setup=False)),
    ("PM on, no cold start, holding cost", dict(pm=True, cold_start_setup=False,
                                                wip_holding_per_lot_tick=0.02)),
]
RULES = ["lbfs", "fbfs", "lbfs-full", "fbfs-full", "lbfs-full-camp6", "lbfs-camp3"]


def gate_d1(shifts: int, n: int, seed: int) -> None:
    print(f"\nD1  hard-mode forward == exact tensor sim, tick by tick ({shifts} shifts)")
    rng = np.random.default_rng(seed)
    for label, kw in CONFIGS:
        cfg = make_minifab_config(horizon_shifts=shifts, **kw)
        sp = spec_from_config(cfg)
        dfab = DiffMiniFab(sp, R("hard"))
        opts = random_options(sp, sp.H, n, rng)
        rel = random_releases(sp.H, n, sp.shift_ticks, rng)
        bad = [m for m in mismatches(sp, dfab, opts, rel) if m]
        report(not bad, f"random tapes, {label}", f"{n - len(bad)}/{n} identical" + (f"; {bad[0]}" if bad else ""))

        ropts, rrel = rule_tapes(sp, sp.H, [3.0, 6.18, 8.0], RULES)
        bad = [m for m in mismatches(sp, dfab, ropts, rrel) if m]
        nr = ropts.shape[1]
        report(not bad, f"rule decisions, {label}",
               f"{nr - len(bad)}/{nr} identical ({len(RULES)} rules x 3 rates)" + (f"; {bad[0]}" if bad else ""))

        if kw.get("wip_holding_per_lot_tick"):
            fab = TensorMiniFab(sp)
            ex = profit_breakdown(sp, fab.rollout_tape(jnp.asarray(opts), jnp.asarray(rel)))["profit"]
            dp, _, _ = dfab.rollout(dfab.encode(opts, 3.0), jnp.asarray(rel))
            err = float(np.max(np.abs(np.asarray(dp, np.float64) - ex) / np.maximum(1.0, np.abs(ex))))
            report(err < 1e-5, f"in-graph profit == exact profit, {label}", f"max rel. error {err:.1e} (float32 prices)")


# ----------------------------------------------------------------------
# D2-D5 on the default configuration
# ----------------------------------------------------------------------
def default_setup(shifts: int, rate: float = 6.36, holding: float = 0.1):
    cfg = make_minifab_config(horizon_shifts=shifts, release_rate_per_shift=rate, pm=False,
                              wip_holding_per_lot_tick=holding)
    return cfg, spec_from_config(cfg)


def random_theta(spec: MiniFabSpec, B: int, H: int, key, idle_bias: float = 0.0) -> jnp.ndarray:
    th = jax.random.normal(key, (B, H, spec.M, spec.n_opts))
    return th.at[..., 0].add(idle_bias)


def gate_d2(shifts: int, seed: int) -> None:
    print(f"\nD2  straight-through forward == hard forward, to the bit ({shifts} shifts)")
    for pm in (False, True):
        cfg = make_minifab_config(horizon_shifts=shifts, release_rate_per_shift=6.36, pm=pm,
                                  wip_holding_per_lot_tick=0.1)
        sp = spec_from_config(cfg)
        hard, st = DiffMiniFab(sp, R("hard")), DiffMiniFab(sp, R("st"))
        keys = jax.random.split(jax.random.PRNGKey(seed), 3)
        thetas = [random_theta(sp, 8, sp.H, k, b) for k, b in zip(keys, (0.0, 1.0, 2.5))]
        worst = None
        for th in thetas:
            ph, fh, th_ = hard.rollout(th, trace=True)
            ps, fs, ts = st.rollout(th, trace=True)
            for name in DState._fields:
                if not np.array_equal(np.asarray(getattr(fh, name)), np.asarray(getattr(fs, name))):
                    worst = f"final {name}"
            for name in ("b", "inside", "outs", "n_invalid", "option"):
                if not np.array_equal(np.asarray(getattr(th_, name)), np.asarray(getattr(ts, name))):
                    worst = f"trace {name}"
            if not np.array_equal(np.asarray(ph), np.asarray(ps)):
                worst = "profit"
        report(worst is None, f"PM {'on' if pm else 'off'}: 24 random score tapes at three idle biases",
               "every state field, trace and profit identical" if worst is None else f"{worst} differs")


def gate_d3_d4(shifts: int, seed: int) -> Dict[str, Any]:
    print(f"\nD3  gradients: zero through the true dynamics, finite through the surrogate ({shifts} shifts)")
    cfg, sp = default_setup(shifts)
    th = random_theta(sp, 8, sp.H, jax.random.PRNGKey(seed + 1), 1.0)
    _, gh = DiffMiniFab(sp, R("hard")).value_and_grad(th)
    gh = np.asarray(gh)
    report(np.all(gh == 0.0), "hard-mode gradient is exactly zero", f"max |g| = {np.abs(gh).max():.1e}")

    _, g = DiffMiniFab(sp, R("st")).value_and_grad(th)
    g = np.asarray(g)
    finite = bool(np.all(np.isfinite(g)))
    norm = float(np.sqrt((g.astype(np.float64) ** 2).sum()))
    per_t = np.abs(g).sum(axis=(0, 2, 3))
    q1 = float(per_t[: sp.H // 4].sum() / max(per_t.sum(), 1e-30))
    report(finite and norm > 0, "straight-through gradient is finite and non-zero",
           f"|g| = {norm:.3g}, non-finite {int((~np.isfinite(g)).sum())}, first quarter of horizon holds {q1:.0%}")

    print("\nD4  the gradient reaches every real option, and only real options")
    absg = np.abs(g).sum(axis=(0, 1))                                       # [M, O]
    real = np.arange(sp.n_opts)[None, :] < sp.n_valid_opts[:, None]
    report(bool(np.all(absg[real] > 0)), "every real option on every machine has non-zero gradient",
           f"{int((absg[real] > 0).sum())}/{int(real.sum())} options")
    report(bool(np.all(absg[~real] == 0)), "padding options get exactly zero",
           f"max {absg[~real].max() if (~real).any() else 0:.1e} over {int((~real).sum())} padding options")
    rows = []
    for m, name in enumerate(sp.machines):
        cells = []
        for o in range(int(sp.n_valid_opts[m])):
            k = int(sp.opt_slot[m, o])
            lab = "idle" if k < 0 else f"S{int(sp.step_of[m, k]) + 1}x{int(sp.opt_lots[m, o])}"
            cells.append(f"{lab} {absg[m, o] / absg[m, :].sum():.0%}")
        rows.append(f"    {name}: " + ", ".join(cells))
    print("  gradient mass by option (share of |g| per machine):")
    print("\n".join(rows))
    return {"grad_norm": norm, "first_quarter": q1}


def diag_d5(shifts: int, seed: int, n: int = 4096) -> float:
    print(f"\nD5  diagnostic: does the gradient predict single-decision flips? ({n} flips, {shifts} shifts)")
    cfg, sp = default_setup(shifts)
    dfab = DiffMiniFab(sp, R("st"))
    fab = TensorMiniFab(sp)
    th = random_theta(sp, 1, sp.H, jax.random.PRNGKey(seed + 2), 1.0)
    _, g = dfab.value_and_grad(th)
    g = np.asarray(g)[0]                                                    # [H, M, O]
    base = np.asarray(dfab.decode(th))                                      # [H, 1, M]
    rng = np.random.default_rng(seed)
    flips = np.repeat(base, n, axis=1)
    pred = np.zeros(n)
    for j in range(n):
        t, m = int(rng.integers(sp.H)), int(rng.integers(sp.M))
        old = int(base[t, 0, m])
        new = int(rng.choice([o for o in range(int(sp.n_valid_opts[m])) if o != old]))
        flips[t, j, m] = new
        pred[j] = g[t, m, new] - g[t, m, old]
    p0 = profit_breakdown(sp, fab.rollout_tape(jnp.asarray(base)))["profit"][0]
    p = profit_breakdown(sp, fab.rollout_tape(jnp.asarray(flips)))["profit"]
    act = p - p0
    moved = np.abs(act) > 1e-9
    agree = float(np.mean(np.sign(pred[moved]) == np.sign(act[moved]))) if moved.any() else float("nan")
    worse = float(np.mean(act[moved] < 0)) if moved.any() else float("nan")
    print(f"  {int(moved.sum())}/{n} flips change the exact profit; the gradient's sign agrees on {agree:.0%} of those. "
          f"{worse:.0%} of them lower profit, so always guessing the majority sign scores {max(worse, 1 - worse):.0%}: "
          f"that, not 50%, is the bar")
    return agree


# ----------------------------------------------------------------------
# D6: planted errors
# ----------------------------------------------------------------------
class _StagesReversed(DiffMiniFab):
    """B and D start before A and C."""
    def __init__(self, spec, relax):
        super().__init__(spec, relax)
        self._stage_masks = self._stage_masks[::-1]


class _StrictLots(DiffMiniFab):
    """`b > lots` instead of `b >= lots`."""
    def gate_lots(self, have):
        return (have > self._opt_lots).astype(self.dtype)


class _JobsLinger(DiffMiniFab):
    """The job register is not cleared at completion."""
    def prepare(self, s, t, rel):
        jobs0 = s.jobs[..., 0]
        s = super().prepare(s, t, rel)
        return s._replace(jobs=s.jobs.at[..., 0].set(jobs0))


class _NoSetupMemory(DiffMiniFab):
    """`last` never updates, so E always pays the cold-start setup."""
    def prepare(self, s, t, rel):
        last = s.last
        return super().prepare(s, t, rel)._replace(last=last)


class _FreeIgnoresPM(DiffMiniFab):
    """A machine doing PM may start a run."""
    def occupied(self, s):
        return s.jobs.sum(axis=-1)


class _WipMissesInFlight(DiffMiniFab):
    """WIP-ticks count waiting lots only."""
    def accrue(self, s, t):
        return s._replace(sum_wip=s.sum_wip + s.b.sum(axis=-1))


def gate_d6(shifts: int, n: int, seed: int) -> None:
    print("\nD6  planted errors in the differentiable tick are caught by D1")
    rng = np.random.default_rng(seed + 7)
    code = [("twins start in the wrong order", _StagesReversed, False),
            ("lots gate uses > instead of >=", _StrictLots, False),
            ("job register not cleared at completion", _JobsLinger, False),
            ("setup state never updated", _NoSetupMemory, False),
            ("free gate ignores PM", _FreeIgnoresPM, True),
            ("WIP-ticks miss lots inside machines", _WipMissesInFlight, False)]
    caught = 0
    for label, cls, pm in code:
        cfg = make_minifab_config(horizon_shifts=shifts, pm=pm)
        sp = spec_from_config(cfg)
        opts = random_options(sp, sp.H, n, rng)
        rel = random_releases(sp.H, n, sp.shift_ticks, rng)
        hit = any(mismatches(sp, cls(sp, R("hard")), opts, rel))
        caught += hit
        print(f"    {'caught' if hit else 'MISSED'}: {label}")

    cfg = make_minifab_config(horizon_shifts=shifts, pm=False)
    sp = spec_from_config(cfg)
    occ = sp.occ.copy()
    occ[0, 1] -= 1
    setup = sp.setup.copy()
    setup[4] = 0
    import dataclasses
    for label, bad in (("A's step 5 one tick shorter", dataclasses.replace(sp, occ=occ)),
                       ("E's setups removed", dataclasses.replace(sp, setup=setup))):
        opts = random_options(sp, sp.H, n, rng)
        rel = random_releases(sp.H, n, sp.shift_ticks, rng)
        fab_ok = TensorMiniFab(sp)          # yardstick from the true spec
        ex_final, ex_tr = fab_ok.rollout_tape(jnp.asarray(opts), jnp.asarray(rel), trace=True)
        d = DiffMiniFab(bad, R("hard"))
        _, d_final, d_tr = d.rollout(d.encode(opts, 3.0), jnp.asarray(rel), trace=True)
        hit = not (np.array_equal(np.asarray(ex_tr.b), np.asarray(d_tr.b))
                   and np.array_equal(np.asarray(ex_final.sum_wip), np.asarray(d_final.sum_wip)))
        caught += hit
        print(f"    {'caught' if hit else 'MISSED'}: spec error, {label}")
    total = len(code) + 2
    report(caught == total, "planted errors caught", f"{caught}/{total}")


# ----------------------------------------------------------------------
# D7: demand mode (SimpleFab's ledger) — D1-D4 again, plus per-term gradients
# ----------------------------------------------------------------------
def gate_d7(seed: int) -> None:
    from minifab.config import make_demand_config
    from tensorfab.minifab.demand import Problem
    from tensorfab.minifab.verify_sim import demand_kwargs
    print("\nD7  demand mode: forward exact, straight-through exact, gradients through every cost term")
    rng = np.random.default_rng(seed + 7)
    bad, n = [], 0
    for pm in (False, True):
        for _ in range(3):
            H = 8 * 144
            cfg = make_minifab_config(horizon_shifts=8, pm=pm, **demand_kwargs(rng, H))
            sp = spec_from_config(cfg)
            opts = random_options(sp, H, 12, rng)
            rel = (rng.random((H, 12)) < 0.05).astype(np.int32) * rng.integers(1, 5, (H, 12)).astype(np.int32)
            bad += [m for m in mismatches(sp, DiffMiniFab(sp, R("hard")), opts, rel) if m]
            n += 12
    report(not bad, "hard forward == exact: random tapes, random demand/window/FG/prices",
           f"{n - len(bad)}/{n} identical" + (f"; {bad[0]}" if bad else ""))

    # rule decisions from the warmed fab at the window's opening tick
    bad, n = [], 0
    for pattern in ("UNIFORM", "ALTERNATING_92"):
        pb = Problem(make_demand_config(pattern, warmup_shifts=3))
        sp = pb.spec
        names = ["lbfs-full", "fbfs", "lbfs-mb3-L14-N18", "lbfs-mb3-L0-N18"]
        tapes = []
        for name in names:
            _, tr = pb.run_rule(make_rule(sp, name), pb.open_state(1), trace=True)
            tapes.append(np.asarray(tr.action)[:, 0])
        opts = np.stack(tapes, axis=1)
        rel = np.repeat(np.asarray(sp.releases)[pb.t_s:, None], len(names), axis=1)
        s_open = pb.open_state(len(names))
        dfab = DiffMiniFab(sp, R("hard"))
        bad += [m for m in mismatches(sp, dfab, opts, rel, s0=s_open, t0=pb.t_s) if m]
        n += len(names)
        fin = pb.run_tape(s_open, opts)
        ex = pb.score(s_open, fin)["profit"]
        dp, _, _ = dfab.rollout(dfab.encode(opts, 3.0), jnp.asarray(rel), s0=dfab.from_exact(s_open), t0=pb.t_s)
        d0 = dfab.profit(dfab.from_exact(s_open))
        err = float(np.max(np.abs(np.asarray(dp - d0, np.float64) - ex) / np.maximum(1.0, np.abs(ex))))
        report(err < 1e-5, f"{pattern}: in-graph window profit == exact window profit",
               f"max rel. error {err:.1e}; exact ${', $'.join(f'{x:,.0f}' for x in ex)}")
    report(not bad, "hard forward == exact from the warmed fab: push, gated and late rules, 2 patterns",
           f"{n - len(bad)}/{n} identical" + (f"; {bad[0]}" if bad else ""))

    pb = Problem(make_demand_config("ALTERNATING_92", warmup_shifts=3))
    sp = pb.spec
    Hw = sp.H - pb.t_s
    s0 = None
    hard, st = DiffMiniFab(sp, R("hard")), DiffMiniFab(sp, R("st"))
    s0 = st.from_exact(pb.open_state(8))
    th = random_theta(sp, 8, Hw, jax.random.PRNGKey(seed + 3), 1.5)
    ph, fh, _ = hard.rollout(th, s0=s0, t0=pb.t_s)
    ps, fs, _ = st.rollout(th, s0=s0, t0=pb.t_s)
    same = all(np.array_equal(np.asarray(getattr(fh, k)), np.asarray(getattr(fs, k))) for k in DState._fields)
    report(same and np.array_equal(np.asarray(ph), np.asarray(ps)),
           "straight-through forward == hard forward, to the bit, in demand mode", "every state field and profit")

    _, gh = hard.value_and_grad(th, s0=s0, t0=pb.t_s)
    _, g = st.value_and_grad(th, s0=s0, t0=pb.t_s)
    g = np.asarray(g)
    absg = np.abs(g).sum(axis=(0, 1))
    real = np.arange(sp.n_opts)[None, :] < sp.n_valid_opts[:, None]
    report(bool(np.all(np.asarray(gh) == 0)) and bool(np.all(np.isfinite(g))) and bool(np.all(absg[real] > 0))
           and bool(np.all(absg[~real] == 0)),
           "gradient: zero in hard mode; finite, on every real option and no padding, in ST mode",
           f"|g| {np.sqrt((g.astype(np.float64) ** 2).sum()):.3g}")

    # every cost term must send gradient to the decisions
    def term_grads(theta):
        def f(t):
            _, fin, _ = st._forward(t, st.releases_for(None, pb.t_s), s0, jnp.int32(pb.t_s))
            return st.terms(fin).sum(axis=0)
        return jax.jacrev(f)(theta)                                    # [5, B, Hw, M, O]
    J = np.asarray(term_grads(th))
    norms = np.sqrt((J.astype(np.float64) ** 2).sum(axis=(1, 2, 3, 4)))
    report(bool(np.all(norms > 0)) and bool(np.all(np.isfinite(J))),
           "every cost term (revenue, production, WIP, FG, backorder) has a finite, non-zero gradient",
           ", ".join(f"{k} {v:.3g}" for k, v in zip(DiffMiniFab.TERMS, norms)))


def gate_d8(seed: int) -> None:
    from minifab.config import make_demand_config
    from tensorfab.minifab.demand import Problem
    print("\nD8  setup_grad: forward identical to the default, gradient live and finite, a no-op without setups")
    pb = Problem(make_demand_config("ALTERNATING_92", warmup_shifts=3))
    sp = pb.spec
    Hw = sp.H - pb.t_s
    off, on = DiffMiniFab(sp, Relax(mode="st")), DiffMiniFab(sp, Relax(mode="st", setup_grad=True))
    report(list(on._sg_m) == [sp.machines.index("E")], "the setup-gradient machines are exactly those with setups",
           f"{[sp.machines[m] for m in on._sg_m]}")
    s_off, s_on = off.from_exact(pb.open_state(8)), on.from_exact(pb.open_state(8))
    th = random_theta(sp, 8, Hw, jax.random.PRNGKey(seed + 4), 1.5)
    p0, f0, t0 = off.rollout(th, s0=s_off, t0=pb.t_s, trace=True)
    p1, f1, t1 = on.rollout(th, s0=s_on, t0=pb.t_s, trace=True)
    shared = [k for k in DState._fields if k != "last_soft"]
    same = (all(np.array_equal(np.asarray(getattr(f0, k)), np.asarray(getattr(f1, k))) for k in shared)
            and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(t0, t1))
            and np.array_equal(np.asarray(p0), np.asarray(p1)))
    report(same, "forward: every shared state field, the trace and the profit identical to the default, to the bit",
           "8 random score tapes over the demand window")
    _, g0 = off.value_and_grad(th, s0=s_off, t0=pb.t_s)
    _, g1 = on.value_and_grad(th, s0=s_on, t0=pb.t_s)
    g0, g1 = np.asarray(g0, np.float64), np.asarray(g1, np.float64)
    rel = float(np.linalg.norm(g1 - g0) / max(np.linalg.norm(g0), 1e-30))
    report(bool(np.all(np.isfinite(g1))) and rel > 1e-6, "gradient: finite, and different from the default's",
           f"|g_on - g_off| / |g_off| = {rel:.3g}; |g_off| {np.linalg.norm(g0):.3g}, |g_on| {np.linalg.norm(g1):.3g}")

    cfg = make_minifab_config(horizon_shifts=10, pm=False, setups=False, cold_start_setup=False)
    sp2 = spec_from_config(cfg)
    a, b = DiffMiniFab(sp2, Relax(mode="st")), DiffMiniFab(sp2, Relax(mode="st", setup_grad=True))
    th2 = random_theta(sp2, 4, sp2.H, jax.random.PRNGKey(seed + 5), 1.0)
    _, ga = a.value_and_grad(th2)
    _, gb = b.value_and_grad(th2)
    report(len(b._sg_m) == 0 and np.array_equal(np.asarray(ga), np.asarray(gb)),
           "no setups: setup_grad leaves no machine and the gradient is identical", f"machines {list(b._sg_m)}")


def gate_d9(seed: int, price: float) -> None:
    from minifab.config import make_demand_config
    from tensorfab.minifab.demand import Problem
    print(f"\nD9  setup_price={price:g}: forward unchanged, exact setup count, true profit returned, gradient live")
    pb = Problem(make_demand_config("ALTERNATING_92", warmup_shifts=3))
    sp = pb.spec
    Hw = sp.H - pb.t_s
    E = sp.machines.index("E")
    off, on = DiffMiniFab(sp, Relax(mode="st")), DiffMiniFab(sp, Relax(mode="st", setup_price=price))
    s_off, s_on = off.from_exact(pb.open_state(8)), on.from_exact(pb.open_state(8))
    th = random_theta(sp, 8, Hw, jax.random.PRNGKey(seed + 6), 1.5)
    p0, f0, t0 = off.rollout(th, s0=s_off, t0=pb.t_s, trace=True)
    p1, f1, t1 = on.rollout(th, s0=s_on, t0=pb.t_s, trace=True)
    shared = [k for k in DState._fields if k not in ("last_soft", "setup_soft")]
    same = (all(np.array_equal(np.asarray(getattr(f0, k)), np.asarray(getattr(f1, k))) for k in shared)
            and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(t0, t1))
            and np.array_equal(np.asarray(p0), np.asarray(p1)))
    report(same, "forward: every shared state field, the trace and the profit identical to the default, to the bit",
           "8 random score tapes over the demand window")
    exact = np.asarray(f1.setups)[:, E] - np.asarray(s_on.setups)[:, E]
    report(np.array_equal(np.asarray(f1.setup_soft), exact), "the differentiable setup count equals E's setup count",
           f"window setups per row {exact.astype(int).tolist()}")
    v0, g0 = off.value_and_grad(th, s0=s_off, t0=pb.t_s)
    v1, g1 = on.value_and_grad(th, s0=s_on, t0=pb.t_s)
    g0, g1 = np.asarray(g0, np.float64), np.asarray(g1, np.float64)
    rel = float(np.linalg.norm(g1 - g0) / max(np.linalg.norm(g0), 1e-30))
    report(np.array_equal(np.asarray(v0), np.asarray(v1)), "the value returned with the gradient is the true profit",
           "identical to the default's")
    report(bool(np.all(np.isfinite(g1))) and rel > 1e-6, "gradient: finite, and different from the default's",
           f"|g_on - g_off| / |g_off| = {rel:.3g}")


def main() -> int:
    global SETUP_GRAD, SETUP_PRICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", type=int, default=20, help="horizon of the D1 tapes")
    ap.add_argument("--tapes", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setup-grad", action="store_true", help="run every gate on Relax(setup_grad=True), plus D8")
    ap.add_argument("--setup-price", type=float, default=0.0, help="run every gate with this training-only price, plus D9")
    args = ap.parse_args()
    SETUP_GRAD, SETUP_PRICE = args.setup_grad, args.setup_price
    print(device.describe())
    print(f"relaxation: setup_grad={SETUP_GRAD}, setup_price={SETUP_PRICE:g}")
    gate_d1(args.shifts, args.tapes, args.seed)
    gate_d2(10, args.seed)
    gate_d3_d4(10, args.seed)
    diag_d5(10, args.seed)
    gate_d6(5, 12, args.seed)
    gate_d7(args.seed)
    if SETUP_GRAD:
        gate_d8(args.seed)
    if SETUP_PRICE:
        gate_d9(args.seed, SETUP_PRICE)
    n_ok = sum(PASSED)
    print(f"\n{n_ok}/{len(PASSED)} gates passed")
    return 0 if n_ok == len(PASSED) else 1


if __name__ == "__main__":
    sys.exit(main())
