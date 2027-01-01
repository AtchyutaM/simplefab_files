"""Where do an agent's two ways of running part? (after stage 7; control E-C2 found one month in 198)

Stage 7 runs each agent twice on T1: step by step (the scored profit) and inside the compiled loop. Both should choose
the same rules. They may part only where two rules are almost equally probable and the last digits of the arithmetic
decide. This finds the first decision at which a month's choices differ and prints how close the two best rules were.
It changes no result and scores no rule; one run takes a minute or two.

    python -m tensorfab.minifab.tie_check --agent 20261227-104630_minifab_ppo      # the PC: the networks are there
    python -m tensorfab.minifab.tie_check --untrained                              # anywhere: tests this script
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

NEAR = 1e-4      # a near-tie: the two best rules' log-probabilities are closer than this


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", help="a PPO run id; its kept agent is used")
    ap.add_argument("--untrained", action="store_true", help="a network with random weights instead: a test of this script")
    a = ap.parse_args()
    if bool(a.agent) == a.untrained:
        ap.error("give --agent or --untrained")
    with Run("minifab_tie_check", params=vars(a).copy(), note="stage 7's control E-C2: where stepped and compiled choices part") as run:
        env = AgentEnv("PEAK_120")
        lay = N.Layout(env.spec)
        if a.untrained:
            params = N.init_params(jax.random.PRNGKey(4), lay)
            norm = N.Norm(mu=np.zeros(lay.n_in, np.float32), sd=np.ones(lay.n_in, np.float32))
        else:
            params, norm, meta, path = EV.kept_agent(a.agent)
            run.log(f"  agent: {path} ({meta})")
        ms = M.test_sets()["T1"]
        scens = [m.scenario(env) for m in ms]
        prof, seq = walk(env, lay, scens, params, norm)
        roll = LE.Rollout(env, lay)
        res = roll.run(params, norm, jax.random.PRNGKey(0), scens, LE.agent_policy(lay, "A0", greedy=True))
        loop, o = roll.profits(res), res["out"]
        code = {tuple(r): i for i, r in enumerate(np.asarray(lay.E).tolist())}
        diff, close = [], sum(m < NEAR for s in seq for *_, m in s)
        for b, m in enumerate(ms):
            inl = [(int(o.t[b, k]), code[tuple(np.asarray(o.a[b, k]).tolist())]) for k in range(int(o.nd[b]))]
            first = next((i for i, (x, y) in enumerate(zip(seq[b], inl)) if x[:2] != y), None)
            if first is None and len(seq[b]) == len(inl) and abs(prof[b] - loop[b]) <= TOL:
                continue
            r = {"pattern": m.pattern, "cond": m.cond, "seed": m.seed, "stepped": float(prof[b]), "loop": float(loop[b]), "near_tie": False}
            if first is not None:
                t, c, other, margin = seq[b][first]
                r.update(decision=first, tick=t, chose=c, loop_tick=inl[first][0], loop_chose=inl[first][1], runner_up=other, margin=margin,
                         near_tie=bool(t == inl[first][0] and inl[first][1] == other and margin < NEAR))
            diff.append(r)
            run.log(f"    {r}")
        n = sum(len(s) for s in seq)
        ok = all(r["near_tie"] for r in diff)
        run.set_metrics(months=len(ms), decisions=n, decisions_closer_than=NEAR, close_decisions=close, parted=diff, all_near_ties=ok)
        run.headline(f"{len(diff)} of {len(ms)} months part" + (f", {'every one at a near-tie' if ok else 'NOT all at near-ties'}" if diff else "")
                     + f"; {close} of {n} decisions have the two best rules within {NEAR:g}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
