"""
imitation — stage 5 of the agent's training: the agent learns to rank the 768 A0 rules as the teacher scores them
(publication plan §3.5.20, drafted 2026-12-21).

Data: the teacher log (stage 4, `teacher_log.py`): at every decision the 42 observations, the rule in force, the decision
kind, and the teacher's score of all 768 rules (the window profit if that rule were held to the month's end, no
foresight). The training months train (including the perturbed months' states off the teacher's path); the validation
months choose (temperature, epoch). No test month is in the log.

Loss at each decision: the cross-entropy between softmax(score / tau) and the policy's distribution over the 768,
computed exactly (`agent_net.imitation_loss`), so near-ties share probability; plus the value output fitted to the profit
still to come in the logged month ($10,000). Measured on the validation decisions: the regret of the policy's most
probable rule against the teacher's best, beside the regret of keeping the rule in force on the same decisions.

    python -m tensorfab.minifab.imitation --log-run <teacher log run id>     # the PC (shards stay there)
    python -m tensorfab.minifab.imitation --log-run <id> --smoke             # 2 shards, 1 epoch: plumbing, not a result
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tensorfab.logbook import RUNS_DIR, Run  # noqa: E402
from tensorfab.minifab import agent_net as N  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402

TAUS = (3.0, 10.0, 30.0)        # $ temperatures tried (plan §3.5.20); chosen by validation regret
EPOCHS = 20
BATCH = 256
LR = 3e-4
WV = 0.5                        # weight of the value loss
VSCALE = 10000.0                # value output in $10,000 (so its squared error is about 1, not about 100: at $1,000
                                # the value loss swamped the policy loss in the shared body; check L7, 2026-12-21)


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def load_log(run: str, shards: Optional[int] = None) -> Dict[str, Any]:
    """The teacher log's decisions (all shards, or the first `shards`) and its months, from the run folder."""
    d = RUNS_DIR / run
    m = json.loads((d / "metrics.json").read_text())
    keep = ("month", "k", "kind", "obs", "scores", "cur", "so_far")
    parts: Dict[str, List[np.ndarray]] = {x: [] for x in keep}
    files = [s["file"] for s in m["shards"]][:shards]
    for f in files:
        z = np.load(d / f)
        for x in keep:
            parts[x].append(z[x])
    arr = {x: np.concatenate(v) for x, v in parts.items()}
    return {"arrays": arr, "months": m["months"], "files": files}


def build(lay: N.Layout, arr: Dict[str, np.ndarray], months: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Inputs x [n, 95] (placeholder rule at each month's first decision), advantages adv [n, 768] (score - best, $,
    float32), value targets vt [n] ($10,000), the rule in force (A0 index) and each decision's month and set."""
    prof = {int(r["month"]): float(r["profit"]) for r in months}
    sets = {int(r["month"]): r.get("set", "train") for r in months}
    cur2 = np.where((np.asarray(arr["k"]) == 0)[:, None], lay.placeholder[None, :], lay.E[np.asarray(arr["cur"])])
    kind = np.asarray(arr["kind"])
    x = np.asarray(lay.features(arr["obs"], cur2, kind & 1, (kind >> 1) & 1))
    sc = np.asarray(arr["scores"], dtype=np.float64)
    adv = (sc - sc.max(axis=1, keepdims=True)).astype(np.float32)
    mon = np.asarray(arr["month"])
    vt = ((np.array([prof[int(i)] for i in mon]) - np.asarray(arr["so_far"])) / VSCALE).astype(np.float32)
    return {"x": x.astype(np.float32), "adv": adv, "vt": vt, "cur": np.asarray(arr["cur"]).astype(np.int64),
            "month": mon, "set": np.array([sets[int(i)] for i in mon])}


# ---------------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------------
def make_step(lay: N.Layout, tau: float, lr: float, wv: float = WV):
    def loss(params, x, adv, vt):
        l, (ce, vl, _) = N.imitation_loss(params, lay, x, adv, vt, tau, wv)
        return l, (ce, vl)

    @jax.jit
    def step(params, opt, x, adv, vt):
        (l, (ce, vl)), g = jax.value_and_grad(loss, has_aux=True)(params, x, adv, vt)
        params, opt = N.adam_update(params, g, opt, lr)
        return params, opt, l, ce, vl
    return step


def make_eval(lay: N.Layout, tau: float):
    @jax.jit
    def ev(params, x, adv, vt):
        l, (ce, vl, lp) = N.imitation_loss(params, lay, x, adv, vt, tau, WV)
        return N.greedy_regret(lp, adv), ce, vl
    return ev


def evaluate(lay: N.Layout, tau: float, params, norm: N.Norm, d: Dict[str, np.ndarray], idx: np.ndarray,
             batch: int = 512, ev=None) -> Dict[str, float]:
    """Greedy regret on decisions `idx`, beside keeping the rule in force on the same decisions."""
    ev = ev or make_eval(lay, tau)
    reg, ces, vls = [], [], []
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        r, ce, vl = ev(params, N.apply_norm(norm, jnp.asarray(d["x"][j])), jnp.asarray(d["adv"][j]),
                       jnp.asarray(d["vt"][j]))
        reg.append(np.asarray(r))
        ces.append(float(ce) * len(j))
        vls.append(float(vl) * len(j))
    reg = np.concatenate(reg) if reg else np.zeros(0)
    keep = -d["adv"][idx, d["cur"][idx]]
    return {"n": int(len(idx)), "regret_mean": float(reg.mean()), "regret_median": float(np.median(reg)),
            "regret_p90": float(np.quantile(reg, 0.9)), "keep_mean": float(keep.mean()),
            "keep_median": float(np.median(keep)), "keep_p90": float(np.quantile(keep, 0.9)),
            "ce": float(sum(ces) / max(len(idx), 1)), "value_mse": float(sum(vls) / max(len(idx), 1))}


def train(lay: N.Layout, d: Dict[str, np.ndarray], tr: np.ndarray, va: np.ndarray, tau: float, epochs: int = EPOCHS,
          batch: int = BATCH, lr: float = LR, seed: int = 0, log=print, norm: Optional[N.Norm] = None
          ) -> Dict[str, Any]:
    """Imitation at temperature `tau`; keeps the epoch with the lowest mean validation regret."""
    norm = norm or N.norm_from(d["x"][tr])
    params = N.init_params(jax.random.PRNGKey(seed), lay)
    opt = N.adam_init(params)
    step, ev = make_step(lay, tau, lr), make_eval(lay, tau)
    rng = np.random.default_rng(seed)
    hist, best = [], None
    for ep in range(epochs):
        t0 = time.perf_counter()
        perm = rng.permutation(tr)
        tl, n = 0.0, 0
        for i in range(0, len(perm) - batch + 1, batch):
            j = np.sort(perm[i:i + batch])
            params, opt, l, ce, vl = step(params, opt, N.apply_norm(norm, jnp.asarray(d["x"][j])),
                                          jnp.asarray(d["adv"][j]), jnp.asarray(d["vt"][j]))
            tl += float(l)
            n += 1
        e = evaluate(lay, tau, params, norm, d, va, ev=ev)
        e.update(epoch=ep + 1, train_loss=tl / max(n, 1), secs=round(time.perf_counter() - t0, 1))
        hist.append(e)
        log(f"    tau ${tau:g} epoch {ep + 1}: train loss {e['train_loss']:.4f}; validation regret mean "
            f"${e['regret_mean']:.2f} median ${e['regret_median']:.2f} p90 ${e['regret_p90']:.2f} (keep "
            f"${e['keep_mean']:.2f}); value mse {e['value_mse']:.3f}; {e['secs']} s")
        if best is None or e["regret_mean"] < best["eval"]["regret_mean"]:
            best = {"params": jax.device_get(params), "eval": e}
    return {"tau": tau, "norm": norm, "history": hist, "best": best}


def save(path, params, norm: N.Norm, meta: Dict[str, Any]):
    flat = {f"p_{k}": np.asarray(v) for k, v in params.items()}
    np.savez(path, **flat, norm_mu=np.asarray(norm.mu), norm_sd=np.asarray(norm.sd),
             meta=np.array(json.dumps(meta)))


def load(path):
    z = np.load(path, allow_pickle=False)
    params = {k[2:]: jnp.asarray(z[k]) for k in z.files if k.startswith("p_")}
    return params, N.Norm(mu=z["norm_mu"], sd=z["norm_sd"]), json.loads(str(z["meta"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-run", required=True, help="the teacher-log run whose shards are read")
    ap.add_argument("--taus", type=float, nargs="+", default=list(TAUS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="2 shards, 1 epoch, one tau: plumbing only, not a result")
    ap.add_argument("--prereg", default="")
    args = ap.parse_args()
    name = "minifab_imitation_smoke" if args.smoke else "minifab_imitation"
    with Run(name, params=vars(args).copy(), note="stage 5: imitation of the teacher log (plan §3.5.20)") as run:
        env = AgentEnv("PEAK_120")
        lay = N.Layout(env.spec)
        t0 = time.perf_counter()
        L = load_log(args.log_run, 2 if args.smoke else None)
        d = build(lay, L["arrays"], L["months"])
        tr, va = np.flatnonzero(d["set"] == "train"), np.flatnonzero(d["set"] == "val")
        if args.smoke and len(va) == 0:                  # the first shards hold no validation month
            va = tr[-500:]
            tr = tr[:-500]
        run.log(f"  data: {len(d['x']):,} decisions ({len(tr):,} training, {len(va):,} validation) from "
                f"{len(L['files'])} shards in {time.perf_counter() - t0:.0f} s; {N.n_params(N.init_params(jax.random.PRNGKey(0), lay)):,} parameters")
        norm = N.norm_from(d["x"][tr])
        results = []
        for tau in (args.taus[:1] if args.smoke else args.taus):
            r = train(lay, d, tr, va, tau, 1 if args.smoke else args.epochs, args.batch, args.lr, args.seed, run.log,
                      norm)
            save(run.dir / f"agent_tau{tau:g}.npz", r["best"]["params"], norm,
                 {"tau": tau, "epoch": r["best"]["eval"]["epoch"], "log_run": args.log_run})
            results.append({"tau": tau, "best": r["best"]["eval"], "history": r["history"]})
        win = min(results, key=lambda r: r["best"]["regret_mean"])
        run.set_metrics(results=results, chosen_tau=win["tau"], chosen=win["best"], n_train=int(len(tr)),
                        n_val=int(len(va)), log_run=args.log_run, prereg=args.prereg)
        run.headline(f"imitation: tau ${win['tau']:g} chosen; validation regret mean ${win['best']['regret_mean']:.2f} "
                     f"(keeping the rule ${win['best']['keep_mean']:.2f}), median ${win['best']['regret_median']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
