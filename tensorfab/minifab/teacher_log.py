"""
teacher_log — stage 4 of the agent's training: the teacher's scores at every decision of many training months, the data
the agent imitates (publication plan §3.5.16, approved by the user 2026-12-20).

The teacher is stage 1's (`baselines.teacher`), unchanged: rolling re-selection over level A0's 768 rules at every shift
start and right after every event, no foresight (future failures removed, current repairs at their expected length,
orders and book as known then), switching only if the best beats the rule in force by more than $0.01, starting from F
(the best fixed rule on the month's known orders); no thinking time.

The fab runs in level A2's representation (`choices.preset(spec, "A2")`, plan §3.5.17): every A0 rule is an A2 rule
with tied heads (one priority for all five machines, one minimum batch for both furnaces, campaign off or 6, release
quantity off), so the agent, built with A2's heads, reads every logged choice directly. At each decision, besides the
768 A0 rules, the logger scores every rule that differs from the rule in force in exactly ONE A2 head and lies outside
A0 (25 of them: one machine's priority flipped, one furnace's minimum batch changed, campaign 3/9/12, look-ahead 4/10,
release quantity 0-10), in the same scoring call.

Which states get logged: the 120 validation months follow the teacher exactly (and get F and the hindsight rule HF, so
the validation set has its baselines); of the training months (`months.training_months(default_rng(seed), n)`), every
third (3rd, 6th, ...) follows a PERTURBED teacher: at each decision, with probability `rho`, one of A0's five heads of
the teacher's choice, picked at random, is changed to another of its options at random, and the fab runs that. The
perturbation's randomness is seeded from the month's seed. The teacher's scores are logged at every state either way.
No test month is ever logged.

Stored per decision (shards of `shard_batches` x `chunk` months, compressed .npz, git-ignored; their SHA-256 in
metrics.json): month, tick, decision number, kind (1 shift start, 2 event, 3 both), the 42 observations before the
choice, the 768 scores (float64 $: the window profit if that rule were held from now to the month's end), the A2 changes
(as A2 actions) and their scores, the rule in force / the teacher's / the applied (A0 indices), whether perturbed, the
profit so far, and per-decision spread statistics (for G1's bar (c)). Per month (metrics.json): the month, F and HF
(index, profit on known and actual orders), the final profit, decisions, switches, perturbed or not.

    python -m tensorfab.minifab.teacher_log                       # the registered run (PC GPU, after the checks)
    python -m tensorfab.minifab.teacher_log --smoke               # one batch of 2 months: plumbing, not a result
    python -m tensorfab.minifab.teacher_log --summarize <run id>  # recompute the summary from a run's shards

Checks: `python -m tensorfab.minifab.verify_teacher_log` (TL1-TL10).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv, Timing  # noqa: E402
from tensorfab.minifab.baselines import EPS, SHIFT_EVENTS, fixed_table, known_key  # noqa: E402
from tensorfab.minifab.choices import ChoiceSpace, preset  # noqa: E402

SEED = 20261220                 # the training months' generator seed (plan §3.5.16)
N_TRAIN = 3000
CHUNK = 13                      # months in lockstep: 13 x (768 + 25) = 10,309 fabs per scoring call
SHARD_BATCHES = 10              # batches per shard: 130 months
PERTURB_EVERY = 3               # every third training month follows the perturbed teacher
RHO = 0.25                      # probability, per decision, that a perturbed month's choice is changed
TAUS = (10.0, 100.0)            # $ temperatures of the factored pick (summary)
WITHIN = (1.0, 10.0, 100.0)     # $ distances from the best (summary)
DEADLINE = "2026-12-22T08:00"   # stop rule (plan §3.5.16): shards finished by then are the data


# ---------------------------------------------------------------------------------------------------------------------
# A0 inside A2
# ---------------------------------------------------------------------------------------------------------------------
def embed_table(a0: ChoiceSpace, a2: ChoiceSpace) -> np.ndarray:
    """[n_A0, n_heads_A2]: each A0 rule as an A2 action (each A2 head takes the value of A0's head for its setting, or
    A0's fixed value for a setting A0 does not choose)."""
    A = a0.all_actions()
    by_setting = {h.setting: j for j, h in enumerate(a0.heads)}
    fixed = a0.fixed()
    out = np.zeros((len(A), a2.n_heads), dtype=np.int32)
    for k, h in enumerate(a2.heads):
        if h.setting in by_setting:
            j = by_setting[h.setting]
            vals = [a0.heads[j].options[i] for i in A[:, j]]
        else:
            vals = [fixed[h.setting]] * len(A)
        out[:, k] = [h.options.index(v) for v in vals]
    return out


class Spaces:
    """A0 (the teacher's 768), A2 (the agent's heads) and the map between them."""

    def __init__(self, env: AgentEnv):
        self.a0, self.a2 = preset(env.spec, "A0"), preset(env.spec, "A2")
        self.A0 = self.a0.all_actions()
        self.E = embed_table(self.a0, self.a2)
        self.a0_index = {tuple(int(x) for x in a): i for i, a in enumerate(self.A0)}
        self.in_a0 = {tuple(int(x) for x in e) for e in self.E}
        self.sizes0, self.sizes2 = self.a0.sizes, self.a2.sizes

    def changes(self, cur2: np.ndarray) -> np.ndarray:
        """Every A2 action that differs from `cur2` in exactly one head and is not an A0 rule, in head-then-option
        order. 25 for any A0 rule."""
        out = []
        for j, n in enumerate(self.sizes2):
            for o in range(n):
                if o == cur2[j]:
                    continue
                c = cur2.copy()
                c[j] = o
                if tuple(int(x) for x in c) not in self.in_a0:
                    out.append(c)
        return np.asarray(out, dtype=np.int32)

    def perturb(self, i0: int, rng: np.random.Generator) -> int:
        """A0 rule `i0` with one of its heads, picked at random, changed to another option at random."""
        a = self.A0[i0].copy()
        h = int(rng.integers(len(self.sizes0)))
        opts = [o for o in range(self.sizes0[h]) if o != a[h]]
        a[h] = opts[int(rng.integers(len(opts)))]
        return self.a0_index[tuple(int(x) for x in a)]


# ---------------------------------------------------------------------------------------------------------------------
# spread statistics of one decision's 768 scores (the evidence for G1's bar (c))
# ---------------------------------------------------------------------------------------------------------------------
def spread(sp: Spaces, s768: np.ndarray, cur: int, f_idx: int, ch: np.ndarray) -> Dict[str, float]:
    best = float(s768.max())
    srt = np.sort(s768)
    st = {"best": best, "regret_keep": best - float(s768[cur]), "regret_F": best - float(s768[f_idx]),
          "regret_random": best - float(s768.mean()), "gap_second": best - float(srt[-2])}
    for w in WITHIN:
        st[f"within_{w:g}"] = float((s768 >= best - w).sum())
    for tau in TAUS:
        z = np.exp((s768 - best) / tau)
        p = z / z.sum()
        pick = tuple(int(np.bincount(sp.A0[:, j], weights=p, minlength=n).argmax()) for j, n in enumerate(sp.sizes0))
        st[f"regret_factored_{tau:g}"] = best - float(s768[sp.a0_index[pick]])
    st["a2_room"] = float(ch.max()) - best if len(ch) else 0.0          # > 0: one A2-only change beats every A0 rule
    st["a2_best_change"] = float(np.argmax(ch)) if len(ch) else -1.0
    return st


STAT_KEYS = (["best", "regret_keep", "regret_F", "regret_random", "gap_second"] + [f"within_{w:g}" for w in WITHIN]
             + [f"regret_factored_{t:g}" for t in TAUS] + ["a2_room", "a2_best_change"])


# ---------------------------------------------------------------------------------------------------------------------
# the logger
# ---------------------------------------------------------------------------------------------------------------------
def log_batch(env: AgentEnv, sp: Spaces, scens: Sequence, month_ids: Sequence[int], start: Sequence[int],
              f_idx: Sequence[int], perturbed: Sequence[bool], seeds: Sequence[int], rho: float = RHO, eps: float = EPS,
              record: bool = False, ref_rows: Optional[set] = None,
              check: Optional[Callable] = None) -> Dict[str, Any]:
    """Months in lockstep, each from its `start` A0 rule. Returns the per-decision arrays and per-month results."""
    k = len(scens)
    es = env.reset(k, sp.a2, SHIFT_EVENTS, record=record, scenarios=list(scens))
    cur = np.asarray(start, dtype=np.int64).copy()
    rngs = [np.random.default_rng([SEED, 7, int(s)]) for s in seeds]
    nd, sw = np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.int64)
    rec: Dict[str, List] = {x: [] for x in ("month", "t", "k", "kind", "obs", "scores", "changes", "change_scores",
                                            "cur", "teacher", "applied", "perturbed", "so_far")}
    stats: Dict[str, List[float]] = {x: [] for x in STAT_KEYS}
    t0, calls, dec_s = time.perf_counter(), 0, 0.0
    while not es.done:
        due = np.flatnonzero(es.due)
        if len(due):
            obs = env.observe(es)[due]
            so_far = env.profit(es)[due]
            event = np.asarray(es.p.event)[due]
            shift = (es.t - env.t_s) % env.S == 0
            chs = [sp.changes(sp.E[cur[b]]) for b in due]
            nch = len(chs[0])
            assert all(len(c) == nch for c in chs), "every rule in force is an A0 rule, so each has the same changes"
            acts = np.concatenate([np.broadcast_to(sp.E, (len(due),) + sp.E.shape), np.stack(chs)], axis=1)
            t1 = time.perf_counter()
            prof = env.score_rows(es, due, acts)
            dec_s += time.perf_counter() - t1
            calls += 1
            if check is not None:
                check(es, due, acts, prof)
            for j, b in enumerate(due):
                s768, sch = prof[j, :len(sp.E)], prof[j, len(sp.E):]
                ci = int(cur[b])
                bi = int(np.argmax(s768))
                teacher = bi if s768[bi] > s768[ci] + eps else ci
                applied, pert = teacher, False
                if perturbed[b] and rngs[b].random() < rho:
                    applied, pert = sp.perturb(teacher, rngs[b]), True
                st = spread(sp, s768, ci, int(f_idx[b]), sch)
                for x in STAT_KEYS:
                    stats[x].append(st[x])
                for x, v in (("month", month_ids[b]), ("t", es.t), ("k", nd[b]), ("kind", int(shift) + 2 * int(event[j])),
                             ("obs", obs[j]), ("scores", s768), ("changes", chs[j]), ("change_scores", sch),
                             ("cur", ci), ("teacher", teacher), ("applied", applied), ("perturbed", pert),
                             ("so_far", so_far[j])):
                    rec[x].append(v)
                sw[b] += int(applied != ci)
                nd[b] += 1
                cur[b] = applied
        es, _ = env.step(es, sp.E[cur])
    final = env.profit(es)
    ref = {b: env.reference_profit(es, b) for b in (ref_rows or set())}
    arrays = {"month": np.asarray(rec["month"], np.int32), "t": np.asarray(rec["t"], np.int32),
              "k": np.asarray(rec["k"], np.int16), "kind": np.asarray(rec["kind"], np.int8),
              "obs": np.asarray(rec["obs"], np.float32), "scores": np.asarray(rec["scores"], np.float64),
              "changes": np.asarray(rec["changes"], np.int8), "change_scores": np.asarray(rec["change_scores"], np.float64),
              "cur": np.asarray(rec["cur"], np.int16), "teacher": np.asarray(rec["teacher"], np.int16),
              "applied": np.asarray(rec["applied"], np.int16), "perturbed": np.asarray(rec["perturbed"], bool),
              "so_far": np.asarray(rec["so_far"], np.float64),
              **{f"stat_{x}": np.asarray(v, np.float64) for x, v in stats.items()}}
    months = [{"month": int(month_ids[b]), "profit": float(final[b]), "decisions": int(nd[b]), "switches": int(sw[b]),
               "perturbed_month": bool(perturbed[b]), "ref": ref.get(b)} for b in range(k)]
    return {"arrays": arrays, "months": months, "es": es, "wall_s": time.perf_counter() - t0, "calls": calls,
            "decision_s": dec_s}


def month_row(m: M.Month, i: int) -> Dict[str, Any]:
    return {"month": i, "set": m.set, "u": m.u, "family": m.family, "setting": m.setting, "weekly": list(m.weekly),
            "cond": m.cond, "seed": m.seed}


def baselines_for(env: AgentEnv, a0: ChoiceSpace, months: Sequence[M.Month], chunk: int) -> List[Dict[str, Any]]:
    """F (best A0 rule on known orders, no disruption) and HF (best A0 rule held on the actual month), as stage 1."""
    keys = list(dict.fromkeys(known_key(m) for m in months))
    known = [env.scenario(kk if isinstance(kk, str) else list(kk), "none", 0) for kk in keys]
    tk = dict(zip(keys, fixed_table(env, a0, known, chunk)))
    ta = fixed_table(env, a0, [m.scenario(env) for m in months], chunk)
    out = []
    for j, m in enumerate(months):
        fk = tk[known_key(m)]
        f, h = int(np.argmax(fk)), int(np.argmax(ta[j]))
        out.append({"F_idx": f, "F_known": float(fk[f]), "F_actual": float(ta[j][f]), "HF_idx": h,
                    "HF_profit": float(ta[j][h])})
    return out


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def plan_months(n_train: int, seed: int = SEED, with_val: bool = True):
    """The logged months in order: the 120 validation months, then the training stream. (month, perturbed) pairs."""
    out = [(m, False) for m in (M.validation_set() if with_val else [])]
    out += [(m, (i + 1) % PERTURB_EVERY == 0) for i, m in enumerate(M.training_months(np.random.default_rng(seed), n_train))]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# summary (descriptive, not pass or fail)
# ---------------------------------------------------------------------------------------------------------------------
BANDS = ((30, 48), (50, 68), (70, 88), (90, 108), (110, 120))


def summarize(run_dir, log=print) -> Dict[str, Any]:
    """Spread of the teacher's scores per decision, from the shards: the evidence for G1's bar (c)."""
    from pathlib import Path
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "partial.json").read_text())
    months = {m["month"]: m for m in meta["months"]}
    cols = ["month", "kind", "t", "perturbed"] + [f"stat_{x}" for x in STAT_KEYS]
    parts = {c: [] for c in cols}
    for sh in meta["shards"]:
        with np.load(run_dir / sh["file"]) as z:
            for c in cols:
                parts[c].append(z[c])
    d = {c: np.concatenate(v) if v else np.zeros(0) for c, v in parts.items()}
    S, t_s, H = meta["shift_ticks"], meta["t_s"], meta["H"]
    mrow = [months[int(i)] for i in d["month"]]
    clean = np.array([(not r["perturbed_month"]) and r["set"] == "train" for r in mrow], bool)
    cond = np.array([r["cond"] for r in mrow])
    u = np.array([r["u"] for r in mrow])
    week = np.minimum((d["t"] - t_s) // (14 * S), 3) + 1
    keys = ["regret_keep", "regret_F", "regret_random", "gap_second"] + [f"within_{w:g}" for w in WITHIN] + \
           [f"regret_factored_{t:g}" for t in TAUS] + ["a2_room"]

    def agg(mask):
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        out = {"n": n}
        for x in keys:
            v = d[f"stat_{x}"][mask]
            out[x] = {"mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
        room = d["stat_a2_room"][mask]
        out["a2_share_gain_over_1"] = float((room > 1.0).mean())
        return out

    res = {"decisions": int(len(d["month"])), "clean_decisions": int(clean.sum()), "all": agg(clean),
           "by_cond": {c: agg(clean & (cond == c)) for c in M.CONDS},
           "by_band": {f"{lo}-{hi}%": agg(clean & (u >= lo) & (u <= hi)) for lo, hi in BANDS},
           "by_kind": {"shift": agg(clean & (d["kind"] == 1)), "event": agg(clean & (d["kind"] == 2)),
                       "both": agg(clean & (d["kind"] == 3))},
           "by_week": {f"week {w}": agg(clean & (week == w)) for w in (1, 2, 3, 4)}}
    # which A2 head's change is best, where a change beats every A0 rule by more than $1
    sp_heads = meta["a2_heads"]
    win = clean & (d["stat_a2_room"] > 1.0)
    if win.any():
        idx = d["stat_a2_best_change"][win].astype(int)
        # the change list is the same per A0 rule in force: rebuild its head labels from the first shard
        with np.load(run_dir / meta["shards"][0]["file"]) as z:
            ch0, cur0 = z["changes"], z["cur"]
        res["a2_best_change_heads"] = {}
        sample = ch0[0]
        base = np.asarray(meta["embed"])[int(cur0[0])]
        lab = [sp_heads[int(np.flatnonzero(c != base)[0])] for c in sample]
        for i in idx:
            res["a2_best_change_heads"][lab[i]] = res["a2_best_change_heads"].get(lab[i], 0) + 1
    a = res["all"]
    if a.get("n"):
        log(f"  summary over {a['n']:,} clean decisions: regret of keeping the rule in force mean "
            f"${a['regret_keep']['mean']:.2f}; of F ${a['regret_F']['mean']:.2f}; of a random rule "
            f"${a['regret_random']['mean']:.2f}; best - second ${a['gap_second']['mean']:.2f}; factored pick "
            + ", ".join(f"tau ${t:g} ${a[f'regret_factored_{t:g}']['mean']:.2f}" for t in TAUS)
            + f"; an A2-only change beats every A0 rule by > $1 at {100 * a['a2_share_gain_over_1']:.1f}% of decisions")
    return res


# ---------------------------------------------------------------------------------------------------------------------
def run_log(run: Run, env: AgentEnv, plan, chunk: int, shard_batches: int, rho: float, deadline: datetime,
            record: bool = False, log=print) -> Dict[str, Any]:
    sp = Spaces(env)
    shards, months_out, status = [], [], "complete"
    per_shard = chunk * shard_batches
    meta_static = {"shift_ticks": int(env.S), "t_s": int(env.t_s), "H": int(env.H),
                   "a2_heads": [h.label for h in sp.a2.heads], "a2_options": [list(h.options) for h in sp.a2.heads],
                   "a0_heads": [h.label for h in sp.a0.heads], "embed": sp.E.tolist(), "obs_names": env._obs_names()}
    for s0 in range(0, len(plan), per_shard):
        if datetime.now() > deadline:
            status = f"partial: stopped before month {s0} (deadline {deadline.isoformat()})"
            log(f"  deadline passed: {status}")
            break
        part = plan[s0:s0 + per_shard]
        t0 = time.perf_counter()
        base = baselines_for(env, sp.a0, [m for m, _ in part], chunk)
        t_base = time.perf_counter() - t0
        pieces = []
        for b0 in range(0, len(part), chunk):
            grp = part[b0:b0 + chunk]
            ids = list(range(s0 + b0, s0 + b0 + len(grp)))
            bl = base[b0:b0 + len(grp)]
            res = log_batch(env, sp, [m.scenario(env) for m, _ in grp], ids, [x["F_idx"] for x in bl],
                            [x["F_idx"] for x in bl], [p for _, p in grp], [m.seed for m, _ in grp], rho,
                            record=record)
            pieces.append(res["arrays"])
            for (m, p), x, r in zip(grp, bl, res["months"]):
                months_out.append({**month_row(m, r["month"]), **x, **r, "batch_wall_s": round(res["wall_s"], 2),
                                   "batch_calls": res["calls"], "batch_decision_s": round(res["decision_s"], 2)})
        arrays = {kk: np.concatenate([p[kk] for p in pieces]) for kk in pieces[0]}
        name = f"shard_{len(shards):04d}.npz"
        np.savez_compressed(run.dir / name, **arrays)
        shards.append({"file": name, "months": [s0, s0 + len(part) - 1], "decisions": int(len(arrays["month"])),
                       "sha256": sha256(run.dir / name), "bytes": (run.dir / name).stat().st_size})
        dt = time.perf_counter() - t0
        log(f"  shard {len(shards) - 1}: months {s0}-{s0 + len(part) - 1}, {len(arrays['month']):,} decisions, "
            f"{dt:.0f} s ({t_base:.0f} s of it F and HF; {dt / len(part):.1f} s a month)")
        (run.dir / "partial.json").write_text(json.dumps({**meta_static, "shards": shards, "months": months_out,
                                                          "status": f"after shard {len(shards) - 1}"}))
    (run.dir / "partial.json").write_text(json.dumps({**meta_static, "shards": shards, "months": months_out,
                                                      "status": status}))
    return {"shards": shards, "months": months_out, "status": status, **meta_static}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=N_TRAIN, help="training months after the 120 validation months")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--shard-batches", type=int, default=SHARD_BATCHES)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--deadline", default=DEADLINE, help="stop rule: the shards finished by then are the data")
    ap.add_argument("--smoke", action="store_true", help="2 validation + 1 training month: plumbing only, not a result")
    ap.add_argument("--summarize", default="", help="recompute the summary of an existing run from its shards")
    ap.add_argument("--prereg", default="publication_plan.md §3.5.16")
    args = ap.parse_args()
    if args.summarize:
        res = summarize(RUNS_DIR / args.summarize)
        print(json.dumps(res["all"], indent=1))
        return 0
    name = "minifab_teacher_log_smoke" if args.smoke else "minifab_teacher_log"
    with Run(name, params=dict(vars(args), perturb_every=PERTURB_EVERY, taus=TAUS, within=WITHIN, eps=EPS),
             note="stage 4: the teacher's scores at every decision of training months (plan §3.5.16)") as run:
        env = AgentEnv("PEAK_120")
        if args.smoke:      # two validation months and the third training month (perturbed): one batch, one shard
            plan = plan_months(0, args.seed)[:2] + plan_months(3, args.seed, with_val=False)[2:3]
            chunk, sb = 3, 1
        else:
            plan, chunk, sb = plan_months(args.train, args.seed), args.chunk, args.shard_batches
        run.log(f"  {len(plan)} months ({sum(m.set == 'val' for m, _ in plan)} validation, "
                f"{sum(p for _, p in plan)} perturbed), {chunk} a batch, {chunk * sb} a shard")
        with LoadMonitor() as lm:
            out = run_log(run, env, plan, chunk, sb, args.rho, datetime.fromisoformat(args.deadline), log=run.log)
        summ = summarize(run.dir, run.log) if out["shards"] else {}
        val = [m for m in out["months"] if m["set"] == "val"]
        vsum = ({"n": len(val), "F": float(np.mean([m["F_actual"] for m in val])),
                 "HF": float(np.mean([m["HF_profit"] for m in val])),
                 "teacher": float(np.mean([m["profit"] for m in val])),
                 "teacher_beats_F": int(sum(m["profit"] > m["F_actual"] for m in val))} if val else {})
        if vsum:
            run.log(f"  validation months: F ${vsum['F']:,.0f}, HF ${vsum['HF']:,.0f}, teacher ${vsum['teacher']:,.0f}; "
                    f"teacher > F in {vsum['teacher_beats_F']} of {vsum['n']}")
        n_dec = sum(s["decisions"] for s in out["shards"])
        run.set_metrics(status=out["status"], shards=out["shards"], months=out["months"], summary=summ,
                        validation=vsum, decisions=n_dec, load=lm.summary(), prereg=args.prereg,
                        spaces={k: out[k] for k in ("a2_heads", "a2_options", "a0_heads", "embed", "obs_names")})
        run.headline(f"teacher log: {len(out['months'])} months, {n_dec:,} decisions, {len(out['shards'])} shards "
                     f"({out['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
