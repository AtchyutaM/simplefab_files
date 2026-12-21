"""
verify_learner — checks for the learner before any imitation or PPO run (publication plan §3.5.20, L1-L8).

  L1  observations   the in-loop observation == `AgentEnv.observe` (as the teacher logger recorded it) at every decision
                     of the checked months, exactly
  L2  teacher replay the in-loop rollout, given the teacher's logged choices, reproduces the logged months: number,
                     ticks and kinds of decisions, profit so far at each decision, and the month's profit (with
                     breakdowns, order changes, events, perturbed months)
  L3  reference      months the policy drives (sampling) replay in the reference simulator to $0.000001
  L4  A0 masks       the 768 probabilities sum to 1; every sampled rule is an A0 rule with tied heads equal; a non-A0
                     rule has probability 0; sampled, teacher-forced and enumerated log-probabilities agree
  L5  rewards        each month's interval rewards sum to its profit; no fab overflows the decision buffer
  L6  Adam, seeds    `adam_update` equals the formula on a fixed problem; the same key gives the same rollout
  L7  imitation fits on the checked months' decisions, the imitated agent's training regret falls below keeping the
                     rule in force
  L8  PPO learns     from a random start, on a few fixed months, the greedy agent's mean profit rises within 15 rounds

Also timed (exploratory, not a gate): the in-loop rollout's fab-ticks a second at the checked batch size.

    python -m tensorfab.minifab.verify_learner            # the PC's GPU: 8 months, rollout timed at 4,096 fabs
    python -m tensorfab.minifab.verify_learner --quick    # the Mac: 4 months, timed at 64 fabs
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab import agent_net as N  # noqa: E402
from tensorfab.minifab import imitation as IM  # noqa: E402
from tensorfab.minifab import loop_env as LE  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab import ppo as P  # noqa: E402
from tensorfab.minifab import teacher_log as TL  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402
from tensorfab.minifab.verify_env import TOL, Gates  # noqa: E402


def check_months(quick: bool):
    """Validation months at 90-100% load covering every condition (D1, D2, Q1, Q2, none)."""
    val = [m for m in M.validation_set() if 80 <= m.u <= 100]
    out = []
    for c in ("D1", "D2", "Q1", "Q2", "none"):                      # breakdowns first, so --quick has both kinds
        out += [m for m in val if m.cond == c][:1]
    extra = [m for m in val if m not in out]
    return (out + extra)[:4 if quick else 8]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="4 months, timing at 64 fabs (the Mac)")
    args = ap.parse_args()
    with Run("minifab_learner_gate", params=vars(args).copy(),
             note="checks L1-L8 for the learner (plan §3.5.20)") as run:
        g = Gates(run.log)
        env = AgentEnv("PEAK_120")
        lay = N.Layout(env.spec)
        sp = TL.Spaces(env)
        ms = check_months(args.quick)
        k = len(ms)
        scens = [m.scenario(env) for m in ms]
        run.log(f"  {k} validation months: " + ", ".join(f"{m.u:g}% {m.family} {m.cond}" for m in ms))
        base = TL.baselines_for(env, sp.a0, ms, k)
        F = [x["F_idx"] for x in base]
        pert = [i % 2 == 1 for i in range(k)]
        t0 = time.perf_counter()
        res = TL.log_batch(env, sp, scens, list(range(k)), F, F, pert, [m.seed for m in ms])
        run.log(f"  teacher logged ({sum(pert)} months perturbed) in {time.perf_counter() - t0:.0f} s")
        arr = res["arrays"]
        D = 192
        roll = LE.Rollout(env, lay, D)

        # L1, L2, L5 (teacher replay)
        script = np.zeros((k, D, lay.H), np.int32)
        for b in range(k):
            sel = np.flatnonzero(arr["month"] == b)
            script[b, :len(sel)] = lay.E[arr["applied"][sel]]
        r = roll.run(jnp.asarray(script), None, jax.random.PRNGKey(0), scens, LE.script_policy())
        o = r["out"]
        prof = roll.profits(r)
        n_ok = t_ok = kind_ok = obs_ok = True
        so_far_d, n_dec = 0.0, 0
        for b in range(k):
            sel = np.flatnonzero(arr["month"] == b)
            n = int(o.nd[b])
            n_dec += n
            if n != len(sel):
                n_ok = False
                continue
            t_ok &= np.array_equal(o.t[b, :n], arr["t"][sel])
            kind = o.flags[b, :n, 0].astype(int) + 2 * o.flags[b, :n, 1].astype(int)
            kind_ok &= np.array_equal(kind, arr["kind"][sel])
            obs_ok &= np.array_equal(o.obs[b, :n], arr["obs"][sel])
            at = np.array([roll.profit_at(r, o.acc[:, j])[b] for j in range(n)])
            so_far_d = max(so_far_d, float(np.abs(at - arr["so_far"][sel]).max()))
        dprof = float(np.abs(prof - np.array([x["profit"] for x in res["months"]])).max())
        g.check(f"L1 in-loop observations == env.observe at every decision ({n_dec} decisions)", n_ok and obs_ok,
                "identical" if obs_ok else "DIFFER")
        g.check(f"L2 teacher replay in the loop == the logged months ({k} months, {sum(pert)} perturbed)",
                n_ok and t_ok and kind_ok and so_far_d <= TOL and dprof <= TOL,
                f"decisions {'same' if n_ok else 'DIFFER'}, ticks {'same' if t_ok else 'DIFFER'}, kinds "
                f"{'same' if kind_ok else 'DIFFER'}; profit so far ${so_far_d:.1e}; month profit ${dprof:.1e}")
        rw = roll.rewards(r)
        d5a = float(np.abs(rw.sum(1) - prof).max())

        # L3, L5 (policy-driven months), L6 (same key, same rollout)
        params = N.init_params(jax.random.PRNGKey(3), lay)
        pol = LE.agent_policy(lay, "A0")
        ra = roll.run(params, None, jax.random.PRNGKey(5), scens, pol)
        rb = roll.run(params, None, jax.random.PRNGKey(5), scens, pol)
        pa = roll.profits(ra)
        refs = [abs(roll.reference_profit(ra, b) - pa[b]) for b in range(min(k, 3))]
        g.check(f"L3 policy-driven months replay in the reference simulator ({len(refs)} months)", max(refs) <= TOL,
                f"largest difference ${max(refs):.1e}")
        d5b = float(np.abs(roll.rewards(ra).sum(1) - pa).max())
        ovf = int(np.asarray(o.overflow).sum() + np.asarray(ra["out"].overflow).sum())
        g.check("L5 interval rewards sum to the month's profit; no decision-buffer overflow", max(d5a, d5b) <= TOL
                and ovf == 0, f"teacher replay ${d5a:.1e}, policy ${d5b:.1e}; overflow {ovf}; most decisions "
                              f"{int(max(o.nd.max(), ra['out'].nd.max()))} of {D}")

        # L4: masks
        pm = jax.tree_util.tree_map(lambda x: x * 30.0 if x.ndim == 3 else x, params)
        x = jax.random.normal(jax.random.PRNGKey(1), (32, lay.n_in))
        lp = N.logp_set(pm, lay, x, lay.E, "A0")
        s1 = float(jnp.abs(jax.nn.logsumexp(lp, axis=1)).max())
        a, lps, _ = N.sample(pm, lay, x, jax.random.PRNGKey(2), "A0")
        a = np.asarray(a)
        idx = {tuple(rw_): i for i, rw_ in enumerate(lay.E)}
        in0 = all(tuple(rw_) in idx for rw_ in a)
        tied = all((a[:, j] == a[:, lay.tie[j]]).all() for j in range(lay.H) if lay.tie[j] >= 0)
        ii = np.array([idx.get(tuple(rw_), 0) for rw_ in a])
        lptf, _, _ = N.logp(pm, lay, x, jnp.asarray(a), "A0")
        dlp = float(max(jnp.abs(lps - lp[np.arange(32), ii]).max(), jnp.abs(lptf - lp[np.arange(32), ii]).max()))
        bad = np.array(a)
        bad[:, 10] = 5                                       # a release quantity A0 does not allow
        lpb = float(N.logp(pm, lay, x, jnp.asarray(bad), "A0")[0].max())
        g.check("L4 A0 masks: 768 probabilities sum to 1, samples are A0 rules with tied heads equal, a non-A0 rule "
                "has probability 0, log-probabilities agree", s1 < 1e-5 and in0 and tied and lpb < -1e8 and dlp < 1e-4,
                f"|log sum| {s1:.1e}; samples in A0 {in0}; tied {tied}; non-A0 log-probability {lpb:.1e}; "
                f"largest log-probability difference {dlp:.1e}")

        # L6: Adam against the formula, and determinism
        p0 = {"w": jnp.array([1.0, -2.0, 0.5], jnp.float32)}
        st = N.adam_init(p0)
        w = np.array([1.0, -2.0, 0.5])
        m_ = np.zeros(3)
        v_ = np.zeros(3)
        dmax = 0.0
        for t in range(1, 4):
            gr = {"w": 2 * p0["w"] - 1.0}
            p0, st = N.adam_update(p0, gr, st, 0.1)
            gw = 2 * w - 1.0
            m_ = 0.9 * m_ + 0.1 * gw
            v_ = 0.999 * v_ + 0.001 * gw * gw
            w = w - 0.1 * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
            dmax = max(dmax, float(np.abs(np.asarray(p0["w"]) - w).max()))
        same = np.array_equal(ra["out"].a, rb["out"].a) and np.array_equal(pa, roll.profits(rb))
        g.check("L6 Adam equals its formula (3 steps); the same key gives the same rollout", dmax < 1e-5 and same,
                f"largest difference {dmax:.1e}; rollouts {'identical' if same else 'DIFFER'}")

        # L7: imitation fits the checked months' decisions
        d = IM.build(lay, arr, res["months"])
        allx = np.arange(len(d["x"]))
        tr = IM.train(lay, d, allx, allx, 10.0, epochs=100, batch=64, lr=1e-3, seed=0,
                      log=lambda s: None)
        e = tr["best"]["eval"]
        g.check(f"L7 imitation fits: training regret below keeping the rule ({len(allx)} decisions)",
                e["regret_mean"] < e["keep_mean"], f"regret mean ${e['regret_mean']:.2f} vs keep ${e['keep_mean']:.2f}; "
                                                   f"median ${e['regret_median']:.2f}")

        # L8: PPO learns from a random start on a few fixed months
        L = P.PPO(env, lay, N.init_params(jax.random.PRNGKey(7), lay),
                  N.Norm(mu=np.zeros(lay.n_in, np.float32), sd=np.ones(lay.n_in, np.float32)), lr=1e-3, ecoef=0.0,
                  epochs=4, minibatch=512)
        fixed = M.training_months(np.random.default_rng(11), 4)
        fsc = [mm.scenario(env) for mm in fixed]
        before = float(L.validate(fsc).mean())
        rng = np.random.default_rng(0)
        key = jax.random.PRNGKey(0)
        t8 = time.perf_counter()
        for rd in range(15):
            key, kk = jax.random.split(key)
            L.update(L.collect(fsc * 8, kk), rng, value_only=False)
        after = float(L.validate(fsc).mean())
        g.check("L8 PPO learns: greedy mean profit on 4 fixed months rises within 15 rounds from a random start",
                after > before, f"${before:,.0f} -> ${after:,.0f} ({time.perf_counter() - t8:.0f} s)")

        # timing (exploratory): the in-loop rollout at a fixed batch
        Bt = 64 if args.quick else 4096
        tm = M.training_months(np.random.default_rng(12), Bt)
        tsc = [mm.scenario(env) for mm in tm]
        es0 = roll.start(tsc)
        t1 = time.perf_counter()
        roll.run(params, None, jax.random.PRNGKey(9), tsc, pol, es0=es0)
        cold = time.perf_counter() - t1
        t1 = time.perf_counter()
        rr = roll.run(params, None, jax.random.PRNGKey(9), tsc, pol, es0=es0)
        warm = time.perf_counter() - t1
        ticks = Bt * (env.H - env.t_s)
        run.log(f"  timing: B={Bt}: cold {cold:.1f} s, warm {warm:.2f} s -> {ticks / warm / 1e6:.2f} million "
                f"fab-ticks a second; {int(np.asarray(rr['out'].nd).sum()):,} decisions")
        run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n,
                        timing={"B": Bt, "cold_s": round(cold, 2), "warm_s": round(warm, 3),
                                "fab_ticks_per_s": ticks / warm, "decisions": int(np.asarray(rr["out"].nd).sum()),
                                "params": N.n_params(params)})
        run.log(f"{g.ok}/{g.n} gates")
        run.headline(f"learner: {g.ok}/{g.n} gates" + ("" if g.ok == g.n else " — FAILURES") +
                     f"; in-loop rollout {ticks / warm / 1e6:.2f} M fab-ticks/s at B={Bt}")
    return 0 if g.ok == g.n else 1


if __name__ == "__main__":
    sys.exit(main())
