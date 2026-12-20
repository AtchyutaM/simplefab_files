"""
gates — run every Mini-Fab verification suite and log the outcome as one run,
so a write-up can cite gate counts from a logged run instead of from memory.

    reference sim         python -m minifab.verify
    tensor exact sim      python -m tensorfab.minifab.verify_sim
    differentiable sim    python -m tensorfab.minifab.verify_diff
    ... with setup_grad   python -m tensorfab.minifab.verify_diff --setup-grad
    ... with setup_price  python -m tensorfab.minifab.verify_diff --setup-price 4
    release quota         python -m tensorfab.minifab.verify_quota
    CP-SAT window model   python -m minifab.verify_cpsat
    agent environment     python -m tensorfab.minifab.verify_env

    python -m tensorfab.minifab.gates            # full suites (~15 min)
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time

from tensorfab.logbook import Run

SUITES = [("reference sim", "minifab.verify", []), ("tensor exact sim", "tensorfab.minifab.verify_sim", []),
          ("differentiable sim", "tensorfab.minifab.verify_diff", []),
          ("diff sim, setup_grad", "tensorfab.minifab.verify_diff", ["--setup-grad"]),
          ("diff sim, setup_price", "tensorfab.minifab.verify_diff", ["--setup-price", "4"]),
          ("release quota", "tensorfab.minifab.verify_quota", []),
          ("CP-SAT window model", "minifab.verify_cpsat", []),
          ("agent environment", "tensorfab.minifab.verify_env", []),
          ("training and test months", "tensorfab.minifab.verify_months", []),
          ("batched baselines", "tensorfab.minifab.verify_baselines", []),
          ("teacher logging", "tensorfab.minifab.verify_teacher_log", ["--quick"])]
COUNT = re.compile(r"(\d+)/(\d+) gates")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="pass --quick to the suites that take it")
    ap.add_argument("--only", nargs="+", help="run only these suites (labels as in SUITES)")
    args = ap.parse_args()
    with Run("minifab_gates", params=vars(args).copy(), note="Every Mini-Fab verification suite, outputs kept") as run:
        res = {}
        for label, mod, extra in SUITES:
            if args.only and label not in args.only:
                continue
            cmd = [sys.executable, "-u", "-m", mod] + extra + (["--quick"] if args.quick and mod != "tensorfab.minifab.verify_diff" else [])
            t0 = time.perf_counter()
            p = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.perf_counter() - t0
            out = p.stdout + p.stderr
            (run.dir / f"{mod.replace('.', '_')}{''.join(e.replace('-', '_') for e in extra)}.txt").write_text(out)
            hits = COUNT.findall(out)
            passed, total = (int(hits[-1][0]), int(hits[-1][1])) if hits else (0, 0)
            ok = p.returncode == 0 and total > 0 and passed == total
            res[label] = {"module": mod, "passed": passed, "total": total, "ok": ok, "returncode": p.returncode,
                          "wall_s": round(wall, 1)}
            run.log(f"  {label:<22} {passed}/{total} {'PASS' if ok else 'FAIL'}  ({wall:.0f}s, python -m {mod})")
        run.set_metrics(suites=res, all_ok=all(r["ok"] for r in res.values()))
        run.headline("; ".join(f"{k} {v['passed']}/{v['total']}" for k, v in res.items())
                     + ("" if all(r["ok"] for r in res.values()) else " — FAILURES"))
    return 0 if all(r["ok"] for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
