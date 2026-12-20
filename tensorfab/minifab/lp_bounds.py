"""
lp_bounds — the LP bound of every test month's order profile (publication plan §3.5.15: stage 1's normalisation).

The bound is the LP relaxation of the CP-SAT window model of the month's KNOWN orders without disruptions, from the
fixed warm-up — built exactly as phase RO built its bounds (`cpsat.open_window`, `cpsat.WindowModel`, HiGHS interior
point without crossover). Months that differ only in their disruption share one profile (T2 81, T3 60, T4 18); the
11 test patterns already have phase RO's bounds, and two of them are re-solved first as a control (they must agree).
LP runs are run alone (HANDOFF.md).

    python -m tensorfab.minifab.lp_bounds                      # control + T2, T3, T4 (logged; about 12 h, alone)
    python -m tensorfab.minifab.lp_bounds --smoke              # one profile, plumbing only
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from tensorfab import device

device.configure()

from minifab import cpsat  # noqa: E402
from tensorfab.logbook import RUNS_DIR, LoadMonitor, Run  # noqa: E402
from tensorfab.minifab import months as M  # noqa: E402
from tensorfab.minifab.agent_env import AgentEnv  # noqa: E402
from tensorfab.minifab.step0 import RO_RUN  # noqa: E402

LP_NOX = {"solver": "HIGHS_LP", "params": "solver=ipm\nrun_crossover=off"}     # as the campaign's S steps (phase RO)
CONTROL = ("PEAK_120", "SHAPE_PPLL")
CONTROL_TOL = 0.01                                                              # dollars


def profiles(sets):
    ts = M.test_sets()
    seen, out = set(), []
    for k in sets:
        for m in ts[k]:
            key = m.pattern or tuple(m.weekly)
            if key not in seen:
                seen.add(key)
                out.append((k, m))
    return out


def solve(env: AgentEnv, m: M.Month):
    cfg = env.cfg_for(env.scenario(m.pattern if m.pattern else list(m.weekly), "none", 0))
    w, _ = cpsat.open_window(cfg)
    t0 = time.perf_counter()
    model = cpsat.WindowModel(w)
    build = time.perf_counter() - t0
    lp = cpsat.lp_bound(model, solver=LP_NOX["solver"], params=LP_NOX["params"])
    return {"status": lp["status"], "bound": lp["bound"], "wall": round(lp["wall"], 1), "build_s": round(build, 1),
            "variables": lp["variables"], "constraints": lp["constraints"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["T2", "T3", "T4"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    name = "minifab_lp_bounds_smoke" if args.smoke else "minifab_lp_bounds"
    with Run(name, params={**vars(args), **LP_NOX},
             note="LP bounds of the test months' order profiles (plan §3.5.15), with a control against phase RO") as run:
        env = AgentEnv("PEAK_120")
        ro = json.loads((RUNS_DIR / RO_RUN / "metrics.json").read_text())["patterns"]
        rows, ctl = [], []
        with LoadMonitor() as lm:
            for P in (CONTROL[:1] if args.smoke else CONTROL):
                r = solve(env, M.named("control", P, "none", 0))
                d = abs(r["bound"] - ro[P]["lp"])
                ctl.append({"pattern": P, **r, "ro_lp": ro[P]["lp"], "diff": d})
                run.log(f"  control {P}: {r['status']} ${r['bound']:,.4f} vs phase RO ${ro[P]['lp']:,.4f} "
                        f"(difference ${d:.2e}) in {r['wall']:.0f} s")
            ok = all(c["status"] == "OPTIMAL" and c["diff"] <= CONTROL_TOL for c in ctl)
            if not ok:
                run.log("  CONTROL FAILED: stopping before the test months")
            todo = profiles(args.sets)[:1] if args.smoke else profiles(args.sets)
            for j, (k, m) in enumerate(todo if ok else []):
                r = solve(env, m)
                rows.append({"set": k, "u": m.u, "family": m.family, "setting": m.setting, "weekly": list(m.weekly), **r})
                run.log(f"  [{j + 1}/{len(todo)}] {k} u={m.u:g}% {m.family} {m.setting} {list(m.weekly)}: "
                        f"{r['status']} ${r['bound']:,.2f} in {r['wall']:.0f} s")
                (run.dir / "partial.json").write_text(json.dumps({"control": ctl, "rows": rows}))
        bad = [r for r in rows if r["status"] != "OPTIMAL"]
        run.set_metrics(control=ctl, control_ok=ok, rows=rows, not_optimal=len(bad), load=lm.summary())
        run.headline(f"LP bounds: control {'pass' if ok else 'FAIL'}; {len(rows)} profiles, "
                     f"{len(rows) - len(bad)} optimal" + (f", {len(bad)} NOT optimal" if bad else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
