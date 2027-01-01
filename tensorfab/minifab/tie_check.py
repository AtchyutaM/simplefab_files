"""Where do an agent's two ways of running part, and is the card's arithmetic the cause? (control E-C2, after stage 7)

Stage 7 runs each agent twice on T1: step by step (the scored profit) and inside the compiled loop. Both should choose
the same rules; in one month of 198 they did not. This finds the decisions at which they part and how close the two best
rules were, in two settings:

  default   as stage 7 ran. On an RTX card JAX multiplies float32 matrices in a reduced-precision mode (TF32, inputs
            rounded to 10 bits), so the two ways, which use other batch sizes, can round differently.
  full      the same agent, with full float32 products (`jax.default_matmul_precision("highest")`).

The cause is confirmed if NO month parts in full precision, for every agent. It also prints what full precision does to
each agent's two dollar bars of G1 (a, b). That is information: the registered evaluation stays what it was. It scores no
rule. On a CPU both settings are full precision, so there it only tests the script.

    python -m tensorfab.minifab.tie_check --agent RUN [RUN ...]      # PPO run ids; the PC: the networks are there
    python -m tensorfab.minifab.tie_check --untrained                # anywhere: tests this script
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab import agent_net as N  # noqa: E402
from tensorfab.minifab import evaluate as EV  # noqa: E402
from tensorfab.minifab import loop_env as LE  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402
from tensorfab.minifab.baselines import SHIFT_EVENTS, TOL  # noqa: E402

NEAR = 1e-4      # counted as "close": the two best rules' log-probabilities are nearer than this


def walk(env, lay, scens, params, norm):
    """`evaluate.stepped` without the scoring: profits and, per month, (tick, rule, runner-up, margin)."""
    E = jnp.asarray(lay.E)
    top2 = jax.jit(lambda x: jax.lax.top_k(N.logp_set(params, lay, N.apply_norm(norm, x), E, "A0"), 2))
    choose = EV.greedy_fn(lay, params, norm)
    k = len(scens)
    es = env.reset(k, lay.a2, SHIFT_EVENTS, record=True, scenarios=list(scens))
    cur = np.broadcast_to(lay.placeholder, (k, lay.H)).copy()
    applied, seq = np.zeros(k, np.int64), [[] for _ in range(k)]
    while not es.done:
        due = np.flatnonzero(es.due)
        if len(due):
            x = np.asarray(lay.features(env.observe(es)[due], cur[due], np.full(len(due), (es.t - env.t_s) % env.S == 0),
                                        np.asarray(es.p.event)[due]))
            idx = np.asarray(choose(jnp.asarray(x))).astype(np.int64)
            lp, i2 = (np.asarray(v) for v in top2(jnp.asarray(x)))
            for j, b in enumerate(due):
                other = int(i2[j, 1]) if int(i2[j, 0]) == idx[j] else int(i2[j, 0])
                seq[b].append((int(es.t), int(idx[j]), other, float(lp[j, 0] - lp[j, 1])))
            cur[due], applied[due] = lay.E[idx], idx
        es, _ = env.step(es, lay.E[applied])
    return env.profit(es), seq


def part(env, lay, ms, scens, params, norm):
    """Both ways of running one agent: (stepped profits, loop profits, decisions, near-ties, the months that part)."""
    prof, seq = walk(env, lay, scens, params, norm)
    roll = LE.Rollout(env, lay)                        # a new one each time: it keeps its compiled loop
    res = roll.run(params, norm, jax.random.PRNGKey(0), scens, LE.agent_policy(lay, "A0", greedy=True))
    loop, o = roll.profits(res), res["out"]
    code = {tuple(r): i for i, r in enumerate(np.asarray(lay.E).tolist())}
    diff = []
    for b, m in enumerate(ms):
        inl = [(int(o.t[b, k]), code[tuple(np.asarray(o.a[b, k]).tolist())]) for k in range(int(o.nd[b]))]
        first = next((i for i, (x, y) in enumerate(zip(seq[b], inl)) if x[:2] != y), None)
        if first is None and len(seq[b]) == len(inl) and abs(prof[b] - loop[b]) <= TOL:
            continue
        r = {"pattern": m.pattern, "cond": m.cond, "seed": m.seed, "stepped": float(prof[b]), "loop": float(loop[b])}
        if first is not None:
            t, c, other, margin = seq[b][first]
            r.update(decision=first, tick=t, chose=c, loop_tick=inl[first][0], loop_chose=inl[first][1], runner_up=other, margin=margin)
        diff.append(r)
    return prof, loop, seq, sum(m < NEAR for s in seq for *_, m in s), diff


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", nargs="+", default=[], help="PPO run ids; each one's kept agent is used")
    ap.add_argument("--untrained", action="store_true", help="a network with random weights instead: a test of this script")
    a = ap.parse_args()
    if bool(a.agent) == a.untrained:
        ap.error("give --agent or --untrained")
    with Run("minifab_tie_check", params=vars(a).copy(), note="stage 7's control E-C2: where stepped and compiled choices part, in the "
             "card's default precision and in full float32") as run:
        env = AgentEnv("PEAK_120")
        lay = N.Layout(env.spec)
        ms = M.test_sets()["T1"]
        scens = [m.scenario(env) for m in ms]
        base = EV.baseline_rows()
        F = np.array([base[EV.key_of(m)]["F_actual"] for m in ms])
        brk = np.array([m.cond in ("D1", "D2") for m in ms])
        out = []
        for name in a.agent or ["untrained"]:
            if a.untrained:
                params = N.init_params(jax.random.PRNGKey(4), lay)
                norm = N.Norm(mu=np.zeros(lay.n_in, np.float32), sd=np.ones(lay.n_in, np.float32))
            else:
                params, norm, meta, path = EV.kept_agent(name)
                run.log(f"  agent {name}: {path} ({meta})")
            row, kept = {"agent": name}, {}
            for arm, prec in (("default", None), ("full", "highest")):
                with jax.default_matmul_precision(prec):
                    prof, loop, seq, close, diff = part(env, lay, ms, scens, params, norm)
                kept[arm] = prof, seq
                row[arm] = {"decisions": sum(len(s) for s in seq), "close_decisions": close, "parted": diff, "profits": [float(x) for x in prof],
                            "mean_gain_over_F": float((prof - F).mean()), "breakdown_gain_over_F": float((prof - F)[brk].mean())}
                run.log(f"    {arm:8s} {len(diff)} of {len(ms)} months part; over F: all ${row[arm]['mean_gain_over_F']:.2f}, breakdowns "
                        f"${row[arm]['breakdown_gain_over_F']:.2f}")
                for r in diff:
                    run.log(f"      {r}")
            (p0, s0), (p1, s1) = kept["default"], kept["full"]
            row["moved"] = [{"pattern": m.pattern, "cond": m.cond, "seed": m.seed, "default": float(p0[b]), "full": float(p1[b])}
                            for b, m in enumerate(ms) if [x[:2] for x in s0[b]] != [x[:2] for x in s1[b]]]
            run.log(f"    stepped, default against full: {len(row['moved'])} months have other choices {row['moved']}")
            out.append(row)
        ok = all(not r["full"]["parted"] for r in out)
        run.set_metrics(months=len(ms), decisions_closer_than=NEAR, agents=out, full_precision_agrees=ok, backend=jax.default_backend())
        run.headline(f"months that part, default: {[len(r['default']['parted']) for r in out]}, full precision: {[len(r['full']['parted']) for r in out]} "
                     f"of {len(ms)}; stepped months that full precision moves: {[len(r['moved']) for r in out]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
