"""
a2_grid_probe — which look-ahead and WIP-cap values A2 adds at the release point, and how release quotas do
(publication plan §3.5.17; rule written before this probe ran).

On training months only (`months.training_months(default_rng(20261221), 200)`: seeds >= 10,000, never a validation or
test month), each on its KNOWN orders without disruptions, whole-month fixed rules:
  (1) the 768 A0 rules;
  (2) with the month's best A0 dispatch (priority, minimum batch, campaign) fixed: every look-ahead x WIP cap pair on
      A0's grids plus the candidates (15 x 16 = 240);
  (3) with the same dispatch: release quantity (off, 0-10) x A0's 64 gates (768).
Controls (exact to 1e-6 $): P1 table (2) restricted to A0's grids equals table (1) for that dispatch; P2 table (3) with
the quota off equals table (1) for that dispatch.

Rule (§3.5.17): greedy forward selection from A0's grids over the candidate values of either grid; add the value that
most raises the mean over months of each month's best profit in (2); stop when that best addition raises the mean by
less than $5 a month AND by less than $20 a month in every load band. Release quantity: off + 0-10, extended to 12 if
the best rule in (3) has quota 10 in more than 5% of months.

    python -m tensorfab.minifab.a2_grid_probe            # the registered probe (Mac)
    python -m tensorfab.minifab.a2_grid_probe --smoke    # 2 months: plumbing only, not a result
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from tensorfab import device

device.configure()

from tensorfab.logbook import LoadMonitor, Run  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402
from tensorfab.minifab.baselines import fixed_table  # noqa: E402
from tensorfab.minifab.choices import CAPS, LOOK_SHIFTS, ChoiceSpace, Knob, preset  # noqa: E402

SEED = 20261221
N_MONTHS = 200
L_CAND = (1, 2, 4, 5, 10, 35, 49)                 # look-ahead candidates, shifts
N_CAND = (3, 4, 5, 8, 10, 21, 30, 48)             # WIP-cap candidates, lots
QTY = (None,) + tuple(range(11))                  # release quantity: off, 0..10 lots a shift
BANDS = ((30, 48), (50, 68), (70, 88), (90, 108), (110, 120))
STOP_MEAN, STOP_BAND, Q_TOP_SHARE = 5.0, 20.0, 0.05
TOL = 1e-6


def _key(v):
    return -1 if v is None else v


L_ALL = tuple(sorted(set(LOOK_SHIFTS) | set(L_CAND), key=_key))
N_ALL = tuple(sorted(set(CAPS) | set(N_CAND), key=_key))


def band_of(u: float) -> int:
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= u <= hi:
            return i
    raise ValueError(u)


def band_name(i: int) -> str:
    return f"{BANDS[i][0]}-{BANDS[i][1]}%"


def greedy(tab: np.ndarray, bands: np.ndarray, log=print) -> Dict[str, Any]:
    """Forward selection over candidate values. tab [n, len(L_ALL), len(N_ALL)] whole-month profits."""
    selL = {i for i, v in enumerate(L_ALL) if v in LOOK_SHIFTS}
    selN = {j for j, v in enumerate(N_ALL) if v in CAPS}
    cands = [("lookahead", i) for i, v in enumerate(L_ALL) if v not in LOOK_SHIFTS] + \
            [("wip_cap", j) for j, v in enumerate(N_ALL) if v not in CAPS]

    def best(sl, sn):
        return tab[:, sorted(sl)][:, :, sorted(sn)].reshape(tab.shape[0], -1).max(axis=1)

    cur = best(selL, selN)
    full = best(set(range(len(L_ALL))), set(range(len(N_ALL))))
    steps: List[Dict[str, Any]] = []
    while cands:
        rows = []
        for kind, idx in cands:
            sl, sn = (selL | {idx}, selN) if kind == "lookahead" else (selL, selN | {idx})
            g = best(sl, sn) - cur
            bm = [float(g[bands == b].mean()) if (bands == b).any() else 0.0 for b in range(len(BANDS))]
            rows.append({"setting": kind, "value": (L_ALL if kind == "lookahead" else N_ALL)[idx], "idx": idx,
                         "mean_gain": float(g.mean()), "band_gain": bm})
        rows.sort(key=lambda r: -r["mean_gain"])
        top = rows[0]
        add = top["mean_gain"] >= STOP_MEAN or max(top["band_gain"]) >= STOP_BAND
        steps.append({"candidates": rows, "added": top if add else None})
        log(f"    best addition {top['setting']}={top['value']}: mean +${top['mean_gain']:.2f}, bands "
            + ", ".join(f"{band_name(b)} +${x:.2f}" for b, x in enumerate(top["band_gain"]))
            + ("  -> ADD" if add else "  -> stop"))
        if not add:
            break
        if top["setting"] == "lookahead":
            selL.add(top["idx"])
        else:
            selN.add(top["idx"])
        cands.remove((top["setting"], top["idx"]))
        cur = best(selL, selN)
    return {"lookahead": [L_ALL[i] for i in sorted(selL)], "wip_cap": [N_ALL[j] for j in sorted(selN)],
            "steps": steps, "gap_to_full_mean": float((full - cur).mean()),
            "gap_to_full_band": [float((full - cur)[bands == b].mean()) if (bands == b).any() else 0.0
                                 for b in range(len(BANDS))]}


def run_probe(env: AgentEnv, months: Sequence[M.Month], log=print) -> Dict[str, Any]:
    a0 = preset(env.spec, "A0")
    A0 = a0.all_actions()
    scens = [env.scenario(list(m.weekly), "none", m.seed) for m in months]
    n = len(months)
    t0 = time.perf_counter()
    tab0 = fixed_table(env, a0, scens, 13)                                          # [n, 768]
    log(f"  (1) A0 tables: {n} months in {time.perf_counter() - t0:.0f} s")
    best0 = tab0.argmax(axis=1)
    disp = [tuple(int(x) for x in A0[b][:3]) for b in best0]                       # option indices of the 3 dispatch heads
    groups: Dict[Tuple[int, int, int], List[int]] = {}
    for i, d in enumerate(disp):
        groups.setdefault(d, []).append(i)
    heads = a0.heads
    tabG = np.zeros((n, len(L_ALL), len(N_ALL)))
    tabQ = np.zeros((n, len(LOOK_SHIFTS), len(CAPS), len(QTY)))
    p1 = p2 = 0.0
    t0 = time.perf_counter()
    for d, idx in groups.items():
        base = {"priority": heads[0].options[d[0]], "min_batch": heads[1].options[d[1]],
                "campaign": heads[2].options[d[2]]}
        sg = [scens[i] for i in idx]
        g = fixed_table(env, ChoiceSpace(env.spec, [Knob("lookahead", L_ALL), Knob("wip_cap", N_ALL)], base=base),
                        sg, 40).reshape(len(idx), len(L_ALL), len(N_ALL))
        q = fixed_table(env, ChoiceSpace(env.spec, [Knob("lookahead", LOOK_SHIFTS), Knob("wip_cap", CAPS),
                                                    Knob("release_qty", QTY)], base=base),
                        sg, 13).reshape(len(idx), len(LOOK_SHIFTS), len(CAPS), len(QTY))
        tabG[idx], tabQ[idx] = g, q
        # A0's 64 gates with this dispatch, in A0's order (lookahead slowest, then wip cap)
        sel = np.flatnonzero((A0[:, :3] == np.array(d)).all(axis=1))
        ref = tab0[np.ix_(idx, sel)].reshape(len(idx), len(LOOK_SHIFTS), len(CAPS))
        li = [L_ALL.index(v) for v in LOOK_SHIFTS]
        ni = [N_ALL.index(v) for v in CAPS]
        p1 = max(p1, float(np.abs(g[:, li][:, :, ni] - ref).max()))
        p2 = max(p2, float(np.abs(q[:, :, :, 0] - ref).max()))
    log(f"  (2)+(3) gate and quota tables: {len(groups)} dispatch groups in {time.perf_counter() - t0:.0f} s")
    controls = {"P1_gate_grid_vs_A0": p1, "P2_quota_off_vs_A0": p2, "pass": p1 <= TOL and p2 <= TOL}
    log(f"  P1 fine-grid table on A0's grids == A0 table: largest difference ${p1:.1e}")
    log(f"  P2 quota-off table == A0 table: largest difference ${p2:.1e}")

    bands = np.array([band_of(m.u) for m in months])
    sel = greedy(tabG, bands, log)

    # quotas: best with quota vs best gate alone (quota off), same dispatch
    flatQ = tabQ.reshape(n, -1)
    bq = flatQ.argmax(axis=1)
    li_, ni_, qi_ = np.unravel_index(bq, tabQ.shape[1:])
    off = tabQ[:, :, :, 0].reshape(n, -1).max(axis=1)
    gainQ = flatQ.max(axis=1) - off
    best_q = [QTY[i] for i in qi_]
    q_top = float(np.mean([v == 10 for v in best_q]))
    quota = {"by_band": [{"band": band_name(b), "n": int((bands == b).sum()),
                          "mean_gain": float(gainQ[bands == b].mean()) if (bands == b).any() else 0.0,
                          "share_gain_over_1": float((gainQ[bands == b] > 1.0).mean()) if (bands == b).any() else 0.0}
                         for b in range(len(BANDS))],
             "mean_gain": float(gainQ.mean()), "best_q_counts": {str(v): int(sum(x == v for x in best_q)) for v in QTY},
             "share_best_q_10": q_top, "extend_to_12": q_top > Q_TOP_SHARE}
    log(f"  quota: mean gain over the best gate alone ${quota['mean_gain']:.2f}; best quota 10 in "
        f"{100 * q_top:.1f}% of months -> {'extend to 12' if quota['extend_to_12'] else 'grid stays 0-10'}")

    gi = tabG.reshape(n, -1).argmax(axis=1)
    gl, gn = np.unravel_index(gi, tabG.shape[1:])
    edges = {"lookahead_at_49": float(np.mean([L_ALL[i] == 49 for i in gl])),
             "wip_cap_at_48": float(np.mean([N_ALL[j] == 48 for j in gn])),
             "wip_cap_at_3": float(np.mean([N_ALL[j] == 3 for j in gn]))}
    rows = []
    for i, m in enumerate(months):
        rows.append({"u": m.u, "family": m.family, "setting": m.setting, "seed": m.seed, "weekly": list(m.weekly),
                     "band": band_name(int(bands[i])), "A0_best": int(best0[i]), "A0_profit": float(tab0[i, best0[i]]),
                     "fine_best": [L_ALL[gl[i]], N_ALL[gn[i]]], "fine_profit": float(tabG[i, gl[i], gn[i]]),
                     "quota_best": [LOOK_SHIFTS[li_[i]], CAPS[ni_[i]], QTY[qi_[i]]],
                     "quota_profit": float(flatQ[i, bq[i]]), "quota_off_profit": float(off[i])})
    return {"rows": rows, "controls": controls, "selection": sel, "quota": quota, "edges": edges,
            "grids": {"L_ALL": list(L_ALL), "N_ALL": list(N_ALL), "QTY": list(QTY)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=N_MONTHS)
    ap.add_argument("--smoke", action="store_true", help="2 months: plumbing only, not a result")
    ap.add_argument("--prereg", default="publication_plan.md §3.5.17")
    args = ap.parse_args()
    n = 2 if args.smoke else args.months
    name = "minifab_a2_grid_probe_smoke" if args.smoke else "minifab_a2_grid_probe"
    with Run(name, params=dict(vars(args), seed=SEED, n=n, L_CAND=L_CAND, N_CAND=N_CAND, QTY=QTY,
                               stop_mean=STOP_MEAN, stop_band=STOP_BAND),
             note="A2's release settings: look-ahead / WIP-cap values to add, release quotas (plan §3.5.17)") as run:
        env = AgentEnv("PEAK_120")
        months = M.training_months(np.random.default_rng(SEED), n)
        with LoadMonitor() as lm:
            res = run_probe(env, months, run.log)
        sel = res["selection"]
        run.set_metrics(**res, load=lm.summary(), prereg=args.prereg)
        run.headline(f"A2 grid probe: {n} training months; controls {'pass' if res['controls']['pass'] else 'FAIL'}; "
                     f"look-ahead {sel['lookahead']}; WIP cap {sel['wip_cap']}; quota grid "
                     f"{'0-12' if res['quota']['extend_to_12'] else '0-10'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
