"""
ppo — stage 6 of the agent's training: PPO with the policy inside the compiled GPU loop (publication plan §3.5.20,
drafted 2026-12-21). Budgets, predictions and stop rules belong to the training pre-registration, not to this file.

Each round: B fresh months from the training stream (`months.training_months`, a fixed seed per training seed), run in
`loop_env.Rollout` with the policy sampling at A0; exact rewards ($ per interval, divided by $10,000); advantages by GAE
(lambda 0.95, no discount: the month's profit is the objective, and the month ends); then a few epochs of clipped PPO
(0.2) over minibatches, with a value loss and a small entropy bonus. The first `--value-rounds` rounds train the value
output only (an imitated policy starts good, its value output does not). Every `--val-every` rounds the greedy agent
(the most probable of the 768) runs on the 120 validation months; the best version is kept.

    python -m tensorfab.minifab.ppo --init <imitation run>/agent_tau10.npz --seed 0     # the PC
    python -m tensorfab.minifab.ppo --smoke                                             # tiny: plumbing, not a result
    python -m tensorfab.minifab.ppo --resume <cut-off run id>                           # continue from its last save

Save and resume (2026-12-26, after two machine faults): after every `--save-every` rounds the whole training state goes to
`state.npz` (network, Adam, random streams, history, best agent, hours used), written to a temporary file, flushed to disk
and swapped in, with the previous one kept as `state_prev.npz`. `--resume` opens a NEW run folder that continues from that
state with the cut-off run's own settings (other options are ignored) and names the run it continues. On the CPU a
resumed run ends exactly where an uninterrupted one does (`verify_resume.py`); GPU updates are not repeatable to the
last bit with or without a resume.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, Optional, Sequence

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab import agent_net as N  # noqa: E402
from tensorfab.minifab import imitation as IM  # noqa: E402
from tensorfab.minifab import loop_env as LE  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402

RSCALE = 10000.0                # rewards and the value output in $10,000 (as imitation.VSCALE)


class PPO:
    """The learner's state and its update."""

    def __init__(self, env: AgentEnv, lay: N.Layout, params, norm: N.Norm, D: int = 192, lr: float = 1e-4,
                 clip: float = 0.2, vcoef: float = 0.5, ecoef: float = 1e-3, lam: float = 0.95, epochs: int = 4,
                 minibatch: int = 4096, max_grad: float = 0.5, level: str = "A0"):
        self.env, self.lay, self.norm, self.level = env, lay, norm, level
        self.params, self.opt = params, N.adam_init(params)
        self.roll = LE.Rollout(env, lay, D)
        self.sample_pol = LE.agent_policy(lay, level)
        self.greedy_pol = LE.agent_policy(lay, level, greedy=True)
        self.lam, self.epochs, self.minibatch = lam, epochs, minibatch
        mu, sd = jnp.asarray(norm.mu), jnp.asarray(norm.sd)

        def loss(params, x, a, lp_old, adv, ret, value_only):
            lp, ent, v = N.logp(params, lay, (x - mu) / sd, a, level)
            ratio = jnp.exp(lp - lp_old)
            pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv).mean()
            vl = jnp.mean(jnp.square(v - ret))
            el = ent.mean()
            tot = jnp.where(value_only, vcoef * vl, pg + vcoef * vl - ecoef * el)
            kl = jnp.mean(lp_old - lp)
            frac = jnp.mean((jnp.abs(ratio - 1) > clip).astype(jnp.float32))
            return tot, (pg, vl, el, kl, frac)

        @jax.jit
        def step(params, opt, x, a, lp_old, adv, ret, value_only):
            (l, aux), g = jax.value_and_grad(loss, has_aux=True)(params, x, a, lp_old, adv, ret, value_only)
            params, opt = N.adam_update(params, g, opt, lr, clip=max_grad)
            return params, opt, aux
        self._step = step

    # -- one round -------------------------------------------------------------------------------------------------
    def collect(self, scens: Sequence, key) -> Dict[str, Any]:
        res = self.roll.run(self.params, self.norm, key, scens, self.sample_pol)
        o = res["out"]
        if int(np.asarray(o.overflow).sum()):
            raise RuntimeError(f"decision buffer overflow in {int((np.asarray(o.overflow) > 0).sum())} months")
        r = self.roll.rewards(res) / RSCALE                                         # [B, D]
        nd = np.asarray(o.nd)
        B, D = r.shape
        valid = np.arange(D)[None, :] < nd[:, None]
        v = np.where(valid, np.asarray(o.v, dtype=np.float64), 0.0)
        adv = np.zeros((B, D))
        last = np.zeros(B)
        for k in range(D - 1, -1, -1):                                             # GAE, no discount, V(end) = 0
            v_next = np.where(k + 1 < nd, v[:, k + 1] if k + 1 < D else 0.0, 0.0)
            delta = r[:, k] + v_next - v[:, k]
            last = np.where(valid[:, k], delta + self.lam * np.where(k + 1 < nd, last, 0.0), 0.0)
            adv[:, k] = last
        ret = adv + v
        x = np.asarray(self.lay.features(np.asarray(o.obs).reshape(B * D, -1), np.asarray(o.cur).reshape(B * D, -1),
                                         np.asarray(o.flags)[..., 0].reshape(-1), np.asarray(o.flags)[..., 1].reshape(-1)))
        sel = valid.reshape(-1)
        profits = self.roll.profits(res)
        return {"x": x[sel], "a": np.asarray(o.a).reshape(B * D, -1)[sel], "lp": np.asarray(o.logp).reshape(-1)[sel],
                "adv": adv.reshape(-1)[sel], "ret": ret.reshape(-1)[sel], "profit": profits,
                "decisions": int(nd.sum())}

    def update(self, batch: Dict[str, Any], rng: np.random.Generator, value_only: bool) -> Dict[str, float]:
        adv = batch["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(adv)
        mb = min(self.minibatch, n)                    # a small round (a smoke run, a check) is one minibatch
        stats = []
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, mb):
                j = np.sort(perm[i:i + mb])
                if len(j) < mb // 4:                   # drop a short tail minibatch
                    continue
                self.params, self.opt, aux = self._step(
                    self.params, self.opt, jnp.asarray(batch["x"][j]), jnp.asarray(batch["a"][j]),
                    jnp.asarray(batch["lp"][j], dtype=jnp.float32), jnp.asarray(adv[j], dtype=jnp.float32),
                    jnp.asarray(batch["ret"][j], dtype=jnp.float32), jnp.asarray(value_only))
                stats.append([float(x) for x in aux])
        s = np.mean(stats, axis=0) if stats else np.zeros(5)
        return dict(zip(("pg", "value_loss", "entropy", "kl", "clipped"), map(float, s)))

    def validate(self, scens: Sequence, chunk: int = 120) -> np.ndarray:
        out = []
        for i in range(0, len(scens), chunk):
            res = self.roll.run(self.params, self.norm, jax.random.PRNGKey(0), scens[i:i + chunk], self.greedy_pol)
            out.append(self.roll.profits(res))
        return np.concatenate(out)


# ---------------------------------------------------------------------------------------------------------------------
# save and resume
# ---------------------------------------------------------------------------------------------------------------------
def _swap_in(tmp, path) -> None:
    """Flush `tmp` to disk, then rename it over `path`: a crash leaves the old file or the new one, never half of one."""
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json(path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    _swap_in(tmp, path)


def save_state(d, params, opt: N.AdamState, norm: N.Norm, best_params, info: Dict[str, Any]) -> None:
    """`info`: everything that is not an array (JSON keeps floats and the generators' integers exactly)."""
    arr = {"norm_mu": norm.mu, "norm_sd": norm.sd, "adam_t": opt.t}
    for tag, tree in (("p", params), ("m", opt.m), ("v", opt.v), ("best", best_params)):
        arr.update({f"{tag}/{k}": x for k, x in tree.items()})
    tmp, path = d / "state_tmp.npz", d / "state.npz"
    np.savez(tmp, info=np.array(json.dumps(info)), **{k: np.asarray(x) for k, x in arr.items()})
    if path.exists():
        os.replace(path, d / "state_prev.npz")
    _swap_in(tmp, path)


def load_state(d) -> Dict[str, Any]:
    """The newest readable state in a run folder (every array's checksum is verified as it is read)."""
    errors = []
    for name in ("state.npz", "state_prev.npz"):
        try:
            with np.load(d / name, allow_pickle=False) as z:
                a = {k: z[k] for k in z.files}
            tree = lambda tag: {k[len(tag) + 1:]: jnp.asarray(x) for k, x in a.items() if k.startswith(tag + "/")}
            return {"params": tree("p"), "opt": N.AdamState(m=tree("m"), v=tree("v"), t=jnp.asarray(a["adam_t"])),
                    "norm": N.Norm(mu=a["norm_mu"], sd=a["norm_sd"]), "best_params": tree("best"),
                    "info": json.loads(str(a["info"])), "file": name}
        except Exception as e:                     # missing, truncated or corrupt: try the one before it
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError(f"no readable state in {d}: " + "; ".join(errors))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="imitation checkpoint (.npz); none = random start")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--B", type=int, default=4096, help="months per round")
    ap.add_argument("--rounds", type=int, default=None, help="default 200 (3 with --smoke)")
    ap.add_argument("--value-rounds", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ecoef", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--deadline", default="", help="stop rule: no round starts after this time (ISO)")
    ap.add_argument("--hours", type=float, default=0.0, help="stop rule: no round starts after this many hours of the run")
    ap.add_argument("--smoke", action="store_true", help="B=8, 3 rounds, 6 validation months: plumbing, not a result")
    ap.add_argument("--prereg", default="")
    ap.add_argument("--save-every", type=int, default=1, help="rounds between saves of the full state (0 = never)")
    ap.add_argument("--resume", default="", help="run id of a cut-off run: continue it with its own settings")
    args = ap.parse_args()
    if args.rounds is None:
        args.rounds = 3 if args.smoke else 200
    if args.smoke:
        args.B, args.value_rounds, args.val_every = 8, 1, 2
    st0 = None
    if args.resume:
        if (RUNS_DIR / args.resume / "metrics.json").exists() and \
                json.loads((RUNS_DIR / args.resume / "metrics.json").read_text()).get("status"):
            ap.error(f"{args.resume} ended by itself; only a cut-off run can be resumed")
        st0 = load_state(RUNS_DIR / args.resume)
        args = argparse.Namespace(**{**st0["info"]["args"], "resume": args.resume})
    name = "minifab_ppo_smoke" if args.smoke else "minifab_ppo"
    deadline = datetime.fromisoformat(args.deadline) if args.deadline else None
    with Run(name, params=vars(args).copy(), note="stage 6: PPO in the compiled loop (plan §3.5.20)") as run:
        env = AgentEnv("PEAK_120")
        lay = N.Layout(env.spec)
        write_json(run.dir / "params.json", vars(args))            # now, so that a cut-off run still says what it was
        if st0:
            params, norm = st0["params"], st0["norm"]
            run.log(f"  resumed: {args.resume}, after round {st0['info']['round']} ({st0['file']})")
        elif args.init:
            params, norm, meta = IM.load(args.init)
            run.log(f"  start: {args.init} ({meta})")
        else:
            params = N.init_params(jax.random.PRNGKey(args.seed), lay)
            norm = N.Norm(mu=np.zeros(lay.n_in, np.float32), sd=np.ones(lay.n_in, np.float32))
            run.log("  start: random")
        L = PPO(env, lay, params, norm, lr=args.lr, ecoef=args.ecoef, epochs=args.epochs, minibatch=args.minibatch)
        val = M.validation_set()
        if args.smoke:
            val = val[::20]
        vscens = [m.scenario(env) for m in val]
        stream = np.random.default_rng([20261221, args.seed])
        rng = np.random.default_rng([args.seed, 1])
        key = jax.random.PRNGKey(args.seed)
        if st0:
            i0 = st0["info"]
            L.opt = st0["opt"]
            stream.bit_generator.state, rng.bit_generator.state = i0["stream"], i0["rng"]
            key = jnp.asarray(np.array(i0["key"], dtype=np.uint32))
            hist, val0, used, segments = i0["history"], i0["val_round0"], i0["seconds"], i0["segments"]
            best = {"round": i0["best_round"], "val_mean": i0["best_val_mean"], "params": st0["best_params"]}
            if best["round"] > 0:                                  # the final run's folder holds the kept agent
                IM.save(run.dir / "agent_best.npz", best["params"], norm,
                        {"round": best["round"], "seed": args.seed, "init": args.init})
        else:
            hist, val0, used, segments = [], float(L.validate(vscens).mean()), 0.0, []
            best = {"round": 0, "val_mean": val0, "params": jax.device_get(L.params)}
            run.log(f"  round 0: validation mean ${val0:,.2f} (greedy)")
        segments = segments + [{"run": run.run_id, "from_round": len(hist) + 1}]
        t_start = time.perf_counter() - used                       # the hour budget counts the rounds that were kept

        def save():
            save_state(run.dir, L.params, L.opt, norm, best["params"], {
                "args": vars(args), "round": len(hist), "history": hist, "val_round0": val0, "segments": segments,
                "best_round": best["round"], "best_val_mean": best["val_mean"], "key": np.asarray(key).tolist(),
                "stream": stream.bit_generator.state, "rng": rng.bit_generator.state,
                "seconds": time.perf_counter() - t_start})
        if args.save_every:
            save()
        status = "complete"
        with LoadMonitor() as lm:
            for rd in range(len(hist) + 1, args.rounds + 1):
                if deadline is not None and datetime.now() > deadline:
                    status = f"stopped at the deadline before round {rd}"
                    break
                if args.hours > 0 and time.perf_counter() - t_start > 3600 * args.hours:
                    status = f"stopped at the {args.hours:g}-hour budget before round {rd}"
                    break
                t0 = time.perf_counter()
                months = M.training_months(stream, args.B)
                scens = [m.scenario(env) for m in months]
                t1 = time.perf_counter()
                key, k = jax.random.split(key)
                batch = L.collect(scens, k)
                t2 = time.perf_counter()
                st = L.update(batch, rng, rd <= args.value_rounds)
                t3 = time.perf_counter()
                row = {"round": rd, "train_mean": float(batch["profit"].mean()), "decisions": batch["decisions"],
                       **st, "s_months": round(t1 - t0, 2), "s_rollout": round(t2 - t1, 2), "s_update": round(t3 - t2, 2)}
                if rd % args.val_every == 0 or rd == args.rounds:
                    v = L.validate(vscens)
                    row["val_mean"] = float(v.mean())
                    if v.mean() > best["val_mean"]:
                        best = {"round": rd, "val_mean": float(v.mean()), "params": jax.device_get(L.params)}
                        IM.save(run.dir / "agent_best.npz", best["params"], norm,
                                {"round": rd, "seed": args.seed, "init": args.init})
                hist.append(row)
                run.log(f"  round {rd}: train ${row['train_mean']:,.0f}" +
                        (f", validation ${row['val_mean']:,.2f}" if "val_mean" in row else "") +
                        f"; kl {st['kl']:.4f} clipped {st['clipped']:.2f} entropy {st['entropy']:.2f}; "
                        f"{row['s_months']}+{row['s_rollout']}+{row['s_update']} s")
                write_json(run.dir / "partial.json", {"history": hist, "best_round": best["round"], "val_round0": val0,
                                                      "seed": args.seed, "segments": segments})
                if args.save_every and rd % args.save_every == 0:
                    save()
            load = lm.summary()
        IM.save(run.dir / "agent_last.npz", jax.device_get(L.params), norm, {"round": len(hist), "seed": args.seed})
        run.set_metrics(history=hist, status=status, best_round=best["round"], best_val_mean=best["val_mean"],
                        val_round0=val0, segments=segments, load=load, prereg=args.prereg)
        run.headline(f"PPO seed {args.seed}: {status}; validation ${val0:,.0f} -> best ${best['val_mean']:,.0f} "
                     f"(round {best['round']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
