"""
evaluate — stage 7 of the agent's training: the trained agents on the test months, and gate G1's verdict
(publication plan §3.5.21; G1's bars set by the user 2026-12-21, before any imitation or PPO run).

For each kept agent (one per PPO seed: the run's `agent_best.npz`, or its starting agent if no later round beat round 0):
  T1   step by step through `AgentEnv` (shift starts and events, no thinking time). At every decision the agent takes its
       most probable of the 768 A0 rules, and all 768 are scored from its own state as the teacher scores them (no
       foresight): its regret = the best score minus its choice's; keeping's = the best minus the rule in force's (F at a
       month's first decision). Profit per month.
  T2-T4  profit per month, in the compiled loop (`loop_env`), the same greedy agent.
  decision time: one fab, the exact most probable of the 768, jitted, median over repeated calls on this machine.

G1 (all on T1, by the bars as set): (a) mean profit above F's; (b) on the 44 breakdown months, mean gain over F at least
80% of the stage 2 planner's (the stronger of K = 4 and 32, from its run); (c) mean regret per decision below keeping's
at the same decisions; (d) median decision time under 50 ms; (e) (a)-(d) hold for every seed. The verdict is computed
here; nothing is judged by hand.

Controls: E-C1 a sample of T1 months replays in the reference simulator; E-C2 T1 profit stepped == the compiled loop's
(same agent), reported month by month (a difference can only come from a near-tie between two rules' probabilities).

Amendment 2 (2026-12-31, before any trained agent ran on a test month): the agent's inputs `X_down_left` give the REAL time
until a repair ends, which the protocol (plan §3.5.5) does not allow. E-C3: each agent also runs on T1 with the EXPECTED
time left in those inputs (`expected_view`), everything else the same. G1 is computed as registered; a pass counts only
if (a), (b) and (c) also hold for every seed with the expected time. A registered fail stays a fail.

    python -m tensorfab.minifab.evaluate --agents <ppo run> <ppo run> <ppo run> --planner-run <stage 2 run>
    python -m tensorfab.minifab.evaluate --check      # checks V1-V5 on 2 T1 months (the Mac): logged, not a result
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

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
from tensorfab.minifab.baselines import EPS, SHIFT_EVENTS, TOL  # noqa: E402
from tensorfab.minifab.flexrule import nominal  # noqa: E402

BAR_B = 0.8
BAR_D_MS = 50.0
KEEP_MATTERS = 10.0      # $: "decisions where keeping loses more than $10", reported beside bar (c)


# ---------------------------------------------------------------------------------------------------------------------
# agents
# ---------------------------------------------------------------------------------------------------------------------
def kept_agent(run: str):
    """(params, norm, meta, path) of a PPO run's kept agent; its starting agent if no later round beat round 0."""
    d = RUNS_DIR / run
    path = d / "agent_best.npz"
    if not path.exists():
        init = json.loads((d / "params.json").read_text()).get("init")
        if not init:
            raise FileNotFoundError(f"{run}: no agent_best.npz and no --init recorded")
        path = Path(init)                                   # as given to ppo.py: relative to the repo root
        if not path.is_absolute():
            path = RUNS_DIR.parent.parent / path
    params, norm, meta = IM.load(path)
    return params, norm, meta, str(path)


def greedy_fn(lay: N.Layout, params, norm: N.Norm) -> Callable:
    """Jitted: inputs [B, 95] (raw) -> the most probable A0 rule's index [B]."""
    E = jnp.asarray(lay.E)

    @jax.jit
    def f(x):
        return jnp.argmax(N.logp_set(params, lay, N.apply_norm(norm, x), E, "A0"), axis=-1)
    return f


def agent_chooser(lay: N.Layout, params, norm: N.Norm) -> Callable:
    g = greedy_fn(lay, params, norm)
    return lambda x, scores, cur: np.asarray(g(jnp.asarray(x)))


def teacher_chooser(eps: float = EPS) -> Callable:
    """Stage 1's teacher, as a chooser (check V1): the best-scored rule unless the rule in force is within eps."""
    def ch(x, scores, cur):
        bi = np.argmax(scores, axis=1)
        keep = scores[np.arange(len(cur)), bi] <= scores[np.arange(len(cur)), cur] + eps
        return np.where(keep, cur, bi)
    return ch


# ---------------------------------------------------------------------------------------------------------------------
# step by step, with every decision scored
# ---------------------------------------------------------------------------------------------------------------------
def expected_view(env: AgentEnv, es):
    """The same state as the protocol lets the agent see it: a machine that is down comes back after its EXPECTED repair
    length (at the earliest next tick), the no-foresight methods' assumption. Only for `env.observe`; the fab runs on `es`."""
    return dataclasses.replace(es, p=nominal(es.p, env.exp_rep))


def stepped(env: AgentEnv, lay: N.Layout, scens: Sequence, F_idx: Sequence[int], chooser: Callable,
            ref_rows: Optional[set] = None, repair_end: str = "real") -> Dict[str, Any]:
    """Months in lockstep, decided by `chooser(x [n, 95], scores [n, 768], cur A0 [n]) -> A0 indices`. Returns per
    month profit and the per-decision regret, keeping's regret and choices. `repair_end`: what the inputs say about a
    machine that is down, its "real" end (as trained) or the "expected" one (amendment 2)."""
    if repair_end not in ("real", "expected"):
        raise ValueError(repair_end)
    k = len(scens)
    es = env.reset(k, lay.a2, SHIFT_EVENTS, record=True, scenarios=list(scens))
    cur0 = np.asarray(F_idx, dtype=np.int64).copy()          # keeping's reference (F at a month's first decision)
    cur2 = np.broadcast_to(lay.placeholder, (k, lay.H)).copy()  # the agent's input (placeholder at the first decision)
    applied = cur0.copy()
    rec: Dict[str, List] = {x: [] for x in ("month", "t", "regret", "keep", "choice", "cur", "kind")}
    seq: List[List] = [[] for _ in range(k)]
    while not es.done:
        due = np.flatnonzero(es.due)
        if len(due):
            obs = env.observe(es if repair_end == "real" else expected_view(env, es))[due]
            shift = np.full(len(due), (es.t - env.t_s) % env.S == 0)
            event = np.asarray(es.p.event)[due]
            x = np.asarray(lay.features(obs, cur2[due], shift, event))
            prof = env.score_rows(es, due, lay.E)                                 # [n, 768]
            idx = np.asarray(chooser(x, prof, cur0[due])).astype(np.int64)
            best = prof.max(axis=1)
            for j, b in enumerate(due):
                rec["month"].append(int(b))
                rec["t"].append(int(es.t))
                rec["regret"].append(float(best[j] - prof[j, idx[j]]))
                rec["keep"].append(float(best[j] - prof[j, cur0[b]]))
                rec["choice"].append(int(idx[j]))
                rec["cur"].append(int(cur0[b]))
                rec["kind"].append(int(shift[j]) + 2 * int(event[j]))
                seq[b].append((int(es.t), int(idx[j])))
            cur0[due] = idx
            cur2[due] = lay.E[idx]
            applied[due] = idx
        es, _ = env.step(es, lay.E[applied])
    prof = env.profit(es)
    ref = {b: env.reference_profit(es, b) for b in (ref_rows or set())}
    return {"profit": prof, "seq": seq, "ref": ref, **{x: np.asarray(v) for x, v in rec.items()}}


def in_loop(env: AgentEnv, lay: N.Layout, params, norm: N.Norm, scens: Sequence, chunk: int = 512) -> np.ndarray:
    roll = LE.Rollout(env, lay)
    pol = LE.agent_policy(lay, "A0", greedy=True)
    out = []
    for i in range(0, len(scens), chunk):
        res = roll.run(params, norm, jax.random.PRNGKey(0), scens[i:i + chunk], pol)
        if int(np.asarray(res["out"].overflow).sum()):
            raise RuntimeError("decision buffer overflow")
        out.append(roll.profits(res))
    return np.concatenate(out)


def decision_ms(lay: N.Layout, params, norm: N.Norm, xs: np.ndarray, reps: int = 200) -> Dict[str, Any]:
    """Median wall time of ONE decision (one fab: the exact most probable of the 768), jitted, after warm-up."""
    g = greedy_fn(lay, params, norm)
    xs = np.asarray(xs, dtype=np.float32)
    g(jnp.asarray(xs[:1])).block_until_ready()
    ts = []
    for i in range(reps):
        x = jnp.asarray(xs[i % len(xs)][None, :])
        t0 = time.perf_counter()
        g(x).block_until_ready()
        ts.append(1000 * (time.perf_counter() - t0))
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.quantile(ts, 0.9)), "reps": reps,
            "backend": jax.default_backend()}


# ---------------------------------------------------------------------------------------------------------------------
# G1
# ---------------------------------------------------------------------------------------------------------------------
def stats(v: np.ndarray) -> Dict[str, float]:
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()) if v.size else None,
            "median": float(np.median(v)) if v.size else None, "p90": float(np.quantile(v, 0.9)) if v.size else None}


def g1_seed(t1_rows: List[Dict[str, Any]], dec: Dict[str, np.ndarray], ms: Dict[str, Any], comp_gain: Optional[float]
            ) -> Dict[str, Any]:
    prof = np.array([r["agent"] for r in t1_rows])
    F = np.array([r["F"] for r in t1_rows])
    brk = np.array([r["cond"] in ("D1", "D2") for r in t1_rows])
    a = {"agent": float(prof.mean()), "F": float(F.mean()), "pass": bool(prof.mean() > F.mean())}
    g = float((prof[brk] - F[brk]).mean()) if brk.any() else None
    b = {"agent_gain": g, "planner_gain": comp_gain, "bar": BAR_B,
         "pass": (g is not None and comp_gain is not None and g >= BAR_B * comp_gain)}
    matters = dec["keep"] > KEEP_MATTERS
    c = {"regret": stats(dec["regret"]), "keep": stats(dec["keep"]),
         "matters": {"n": int(matters.sum()), "regret": stats(dec["regret"][matters]), "keep": stats(dec["keep"][matters])},
         "pass": bool(dec["regret"].mean() < dec["keep"].mean())}
    d = {**ms, "bar_ms": BAR_D_MS, "pass": bool(ms["median_ms"] < BAR_D_MS)}
    return {"a": a, "b": b, "c": c, "d": d, "pass": bool(a["pass"] and b["pass"] and c["pass"] and d["pass"])}


def baseline_rows() -> Dict[Any, Dict[str, Any]]:
    from tensorfab.minifab import experiment_register as ER
    rows = json.loads((RUNS_DIR / ER.BASELINES_RUN / "metrics.json").read_text())["rows"]
    return {(r["set"], r["pattern"] or tuple(r["weekly"]), r["cond"], r["seed"]): r for r in rows}


def key_of(m: M.Month):
    return (m.set, m.pattern or tuple(m.weekly), m.cond, m.seed)


# ---------------------------------------------------------------------------------------------------------------------
# checks (V1-V5) and the registered evaluation
# ---------------------------------------------------------------------------------------------------------------------
def check(run) -> bool:
    from tensorfab.minifab.verify_env import Gates
    g = Gates(run.log)
    env = AgentEnv("PEAK_120")
    lay = N.Layout(env.spec)
    bl = baseline_rows()
    t1 = [m for m in M.test_sets()["T1"] if m.cond in ("D1", "D2")][:2]
    base = [bl[key_of(m)] for m in t1]
    scens = [m.scenario(env) for m in t1]
    F = [b["F_idx"] for b in base]
    # V1: the teacher as a chooser reproduces stage 1's teacher, and its regret is at most eps
    r1 = stepped(env, lay, scens, F, teacher_chooser())
    d1 = float(max(abs(r1["profit"][i] - base[i]["T_profit"]) for i in range(len(t1))))
    same = all([[int(a), int(c)] for a, c in r1["seq"][i]] == base[i]["T_seq"] for i in range(len(t1)))
    g.check(f"V1 the teacher as a chooser == stage 1's teacher ({len(t1)} T1 months); its regret <= $0.01",
            d1 <= TOL and same and r1["regret"].max() <= EPS + 1e-9,
            f"profit difference ${d1:.1e}; choices {'identical' if same else 'DIFFER'}; largest regret "
            f"${r1['regret'].max():.4f}")
    # V2, V3: an agent (random start), stepped == in the loop; replay in the reference simulator
    params = N.init_params(jax.random.PRNGKey(4), lay)
    norm = N.Norm(mu=np.zeros(lay.n_in, np.float32), sd=np.ones(lay.n_in, np.float32))
    r2 = stepped(env, lay, scens, F, agent_chooser(lay, params, norm), ref_rows={0})
    lp = in_loop(env, lay, params, norm, scens)
    d2 = float(np.abs(lp - r2["profit"]).max())
    g.check(f"V2 an agent stepped == the same agent in the compiled loop ({len(t1)} months)", d2 <= TOL,
            f"largest difference ${d2:.1e}")
    d3 = abs(r2["ref"][0] - r2["profit"][0])
    g.check("V3 an agent's month replays in the reference simulator", d3 <= TOL, f"difference ${d3:.1e}")
    # V4: keeping's regret is computed from the rule in force (F first): a chooser that always keeps has regret == keep
    r4 = stepped(env, lay, scens[:1], F[:1], lambda x, s, c: c)
    d4 = float(np.abs(r4["regret"] - r4["keep"]).max())
    g.check("V4 a chooser that always keeps the rule in force has regret equal to keeping's", d4 == 0.0,
            f"largest difference ${d4:.1e}; mean keep ${r4['keep'].mean():.2f}")
    # V5 (amendment 2): with the expected repair end only the X_down_left inputs change, and to what the protocol allows,
    # worked out here from the real inputs and the months' scripts, not with `nominal`
    seen: Dict[str, List] = {"real": [], "expected": []}

    def watch(kind):
        t = teacher_chooser()

        def ch(x, scores, cur):
            seen[kind].append(np.asarray(x))
            return t(x, scores, cur)
        return ch
    runs = {k: stepped(env, lay, scens, F, watch(k), repair_end=k) for k in seen}
    X = {k: np.concatenate(v) for k, v in seen.items()}
    names = list(env.obs_names)
    col = [names.index(f"{m}_down_left") for m in env.machines]
    rest = [j for j in range(X["real"].shape[1]) if j not in col]
    mon, tt = runs["real"]["month"], runs["real"]["t"]
    want, n_down, first, ok5 = X["real"][:, col] * env.S, 0, {}, True
    left = np.rint(want).astype(int)
    for i, j in zip(*np.nonzero(left)):
        end = int(tt[i] + left[i, j])
        start = first.setdefault((int(mon[i]), int(j), end), int(tt[i]) - 1)      # a decision follows every failure at once
        ok5 &= (end - start) in np.asarray(scens[mon[i]].rep)[j]                  # the script's own repair length
        want[i, j] = max(start + int(env.exp_rep[j]), tt[i] + 1) - tt[i]
        n_down += 1
    d5 = float(np.abs(X["expected"][:, col] * env.S - want).max())
    moved = int((np.abs(X["expected"] - X["real"]).max(axis=1) > 1e-6).sum())
    g.check("V5 with the expected repair end, only the X_down_left inputs change, to the expected time left",
            bool(ok5) and d5 < 1e-3 and n_down > 0 and moved > 0 and np.array_equal(X["real"][:, rest], X["expected"][:, rest])
            and np.array_equal(runs["real"]["profit"], runs["expected"]["profit"]),
            f"{n_down} machine-down inputs in {len(tt)} decisions, {moved} decisions changed; largest error {d5:.1e} ticks")
    ms = decision_ms(lay, params, norm, np.zeros((4, lay.n_in), np.float32), reps=50)
    run.log(f"  decision time (this machine, {ms['backend']}): median {ms['median_ms']:.2f} ms")
    run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n, timing=ms)
    run.headline(f"evaluation checks: {g.ok}/{g.n}" + ("" if g.ok == g.n else " — FAILURES"))
    return g.ok == g.n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="*", default=[], help="PPO run ids, one per seed")
    ap.add_argument("--planner-run", help="stage 2's run (G1 (b)'s comparator)")
    ap.add_argument("--sets", nargs="+", default=["T1", "T2", "T3", "T4"])
    ap.add_argument("--ref-sample", type=int, default=6, help="T1 months per agent replayed in the reference simulator")
    ap.add_argument("--check", action="store_true", help="checks V1-V5 on 2 T1 months: not a result")
    ap.add_argument("--prereg", default="publication_plan.md §3.5.21")
    args = ap.parse_args()
    if args.check:
        with Run("minifab_evaluate_gate", params=vars(args).copy(), note="checks V1-V5 for the stage 7 evaluation") as run:
            return 0 if check(run) else 1
    if not args.agents or not args.planner_run:
        ap.error("--agents and --planner-run are required (or --check)")
    with Run("minifab_evaluate", params=vars(args).copy(),
             note="stage 7: the trained agents on the test months; gate G1 (plan §3.5.21)") as run:
        env = AgentEnv("PEAK_120")
        lay = N.Layout(env.spec)
        bl = baseline_rows()
        sets = M.test_sets()
        pm = json.loads((RUNS_DIR / args.planner_run / "metrics.json").read_text())
        comp = pm.get("g1b_comparator") or {}
        comp_gain = comp.get("mean_gain_over_F")
        run.log(f"  G1 (b) comparator: K = {comp.get('K')}, mean gain over F ${comp_gain}")
        t1 = sets["T1"]
        t1_base = [bl[key_of(m)] for m in t1]
        t1_scens = [m.scenario(env) for m in t1]
        rng = np.random.default_rng(7)
        refs = set(rng.choice(len(t1), size=min(args.ref_sample, len(t1)), replace=False).tolist())
        seeds = []
        with LoadMonitor() as lm:
            for run_id in args.agents:
                params, norm, meta, path = kept_agent(run_id)
                run.log(f"  agent {run_id}: {path} ({meta})")
                t0 = time.perf_counter()
                st = stepped(env, lay, t1_scens, [b["F_idx"] for b in t1_base], agent_chooser(lay, params, norm),
                             ref_rows=refs)
                loop = in_loop(env, lay, params, norm, t1_scens)
                rows = [{"pattern": m.pattern, "cond": m.cond, "seed": m.seed, "agent": float(st["profit"][i]),
                         "loop": float(loop[i]), "F": b["F_actual"], "teacher": b["T_profit"], "HF": b["HF_profit"]}
                        for i, (m, b) in enumerate(zip(t1, t1_base))]
                ctl = {"E-C1": {"n": len(st["ref"]), "worst": max(abs(v - st["profit"][i]) for i, v in st["ref"].items())},
                       "E-C2": {"n": len(t1), "same": int(sum(abs(r["agent"] - r["loop"]) <= TOL for r in rows))}}
                xs = np.asarray(lay.features(np.zeros((1, N.N_OBS), np.float32), lay.placeholder[None, :],
                                             np.ones(1), np.zeros(1)))
                ms = decision_ms(lay, params, norm, np.repeat(xs, 4, axis=0))
                dec = {x: st[x] for x in ("regret", "keep")}
                g1 = g1_seed(rows, dec, ms, comp_gain)
                # E-C3 (amendment 2): the same agent on T1, told only the expected repair end
                se = stepped(env, lay, t1_scens, [b["F_idx"] for b in t1_base], agent_chooser(lay, params, norm),
                             repair_end="expected")
                ge = g1_seed([{**r, "agent": float(p)} for r, p in zip(rows, se["profit"])],
                             {x: se[x] for x in ("regret", "keep")}, ms, comp_gain)
                ec3 = {"profit": [float(p) for p in se["profit"]], "g1": ge, "abc": bool(ge["a"]["pass"] and ge["b"]["pass"] and ge["c"]["pass"]),
                       "months_changed": int((np.abs(se["profit"] - st["profit"]) > TOL).sum()),
                       "profit_change": float((se["profit"] - st["profit"]).mean())}
                other = {}
                for s in [x for x in args.sets if x != "T1"]:
                    ms_ = sets[s]
                    pr = in_loop(env, lay, params, norm, [m.scenario(env) for m in ms_])
                    bs = [bl[key_of(m)] for m in ms_]
                    other[s] = {"n": len(ms_), "agent": float(pr.mean()), "F": float(np.mean([b["F_actual"] for b in bs])),
                                "teacher": float(np.mean([b["T_profit"] for b in bs])),
                                "beats_F": int(sum(p > b["F_actual"] for p, b in zip(pr, bs))),
                                "profits": [float(p) for p in pr]}
                seeds.append({"run": run_id, "agent_file": path, "meta": meta, "t1": rows, "controls": ctl, "g1": g1, "expected_repair_end": ec3,
                              "decisions": {x: [float(v) for v in st[x]] for x in ("regret", "keep")},
                              "other": other, "wall_s": round(time.perf_counter() - t0, 1)})
                run.log(f"    T1 mean ${g1['a']['agent']:,.2f} vs F ${g1['a']['F']:,.2f}; breakdown gain "
                        f"${g1['b']['agent_gain']:,.2f} vs planner ${comp_gain}; regret ${g1['c']['regret']['mean']:.2f} "
                        f"vs keep ${g1['c']['keep']['mean']:.2f}; {ms['median_ms']:.2f} ms; G1 for this seed: "
                        f"{'PASS' if g1['pass'] else 'FAIL'}; E-C1 {ctl['E-C1']['worst']:.1e}, E-C2 "
                        f"{ctl['E-C2']['same']}/{len(t1)}")
                run.log(f"    E-C3, told only the expected repair end: T1 mean ${ge['a']['agent']:,.2f} ({ec3['profit_change']:+,.2f}, {ec3['months_changed']} months "
                        f"changed); breakdown gain ${ge['b']['agent_gain']:,.2f}; regret ${ge['c']['regret']['mean']:.2f} vs keep ${ge['c']['keep']['mean']:.2f}; "
                        f"(a)-(c) {'hold' if ec3['abc'] else 'do not all hold'}")
                (run.dir / "partial.json").write_text(json.dumps({"seeds": seeds}))
            load = lm.summary()
        verdict = {"a": all(s["g1"]["a"]["pass"] for s in seeds), "b": all(s["g1"]["b"]["pass"] for s in seeds),
                   "c": all(s["g1"]["c"]["pass"] for s in seeds), "d": all(s["g1"]["d"]["pass"] for s in seeds)}
        verdict["e"] = len(seeds) >= 3 and all(s["g1"]["pass"] for s in seeds)
        verdict["G1_as_registered"] = bool(verdict["e"])
        verdict["expected_repair_end_abc"] = all(s["expected_repair_end"]["abc"] for s in seeds)        # amendment 2
        verdict["G1"] = bool(verdict["G1_as_registered"] and verdict["expected_repair_end_abc"])
        run.set_metrics(seeds=seeds, verdict=verdict, comparator=comp, planner_run=args.planner_run, load=load,
                        prereg=args.prereg)
        run.headline(f"G1: {'PASS' if verdict['G1'] else 'FAIL'} — " +
                     ", ".join(f"({k}) {'pass' if verdict[k] else 'fail'}" for k in "abcde")
                     + f"; (a)-(c) with the expected repair end: {'pass' if verdict['expected_repair_end_abc'] else 'fail'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
