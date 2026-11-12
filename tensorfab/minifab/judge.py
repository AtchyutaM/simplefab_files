"""
The judged score: how every Mini-Fab schedule is scored from now on.

Agreed with the user 2026-11-11 (plan §2.7.1): run 300 shifts from an empty fab
(PM off for development), discard shifts 0-20 as warm-up, score shifts 20-295,
and run shifts 295-300 unscored. Every schedule is replayed through the EXACT
integer sim (`TensorMiniFab`); nothing here touches the surrogate.

Reported, per schedule:
  keeps up        lots out in the window >= 99% of lots released in it
  throughput      lots out per shift in the window              ([T97] metric 1)
  TPT             window lot-ticks / window outs (Little), ticks
  T               [T97]'s normalised TPT: TPT x 5 min / 845 min - 1   (metric 2)
  lot-ticks       holding in the window; with fixed releases this alone ranks
                  the schedules that keep up (cost_probe, run 20261111-150124)
  $               $100 per lot out - $0.10 per lot-tick, window only (reporting)

    python -m tensorfab.minifab.judge <run dir> [<run dir> ...]   # every schedules_r*.npz
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from tensorfab import device

device.configure()

import jax.numpy as jnp  # noqa: E402

from minifab.config import make_minifab_config  # noqa: E402
from tensorfab.minifab.spec import spec_from_config  # noqa: E402
from tensorfab.minifab.tensor_sim import TensorMiniFab  # noqa: E402

SHIFTS, WARM, END = 300, 20, 295
RAW_MIN = 845.0          # single-lot flow, minutes (setups excluded), [T97]
REVENUE, HOLDING = 100.0, 0.1


TICK_MIN = float(make_minifab_config(horizon_shifts=1, pm=False)["tick_minutes"])


def judging_spec(rate: float):
    cfg = make_minifab_config(horizon_shifts=SHIFTS, release_rate_per_shift=rate, pm=False,
                              revenue_per_lot=REVENUE, wip_holding_per_lot_tick=HOLDING)
    return spec_from_config(cfg)


def judge(sp, tapes) -> dict:
    """tapes [H, B, M] option indices over the full judging run -> {metric: [B]}."""
    tapes = jnp.asarray(tapes, dtype=jnp.int32)
    S = sp.shift_ticks
    if tapes.shape[0] != SHIFTS * S:
        raise ValueError(f"tape has {tapes.shape[0]} ticks; the judging run is {SHIFTS * S}")
    fab = TensorMiniFab(sp)
    lo, hi = fab.rollout_tape(tapes[:WARM * S]), fab.rollout_tape(tapes[:END * S])
    outs = np.asarray(hi.outs, np.int64) - np.asarray(lo.outs, np.int64)
    lt = np.asarray(hi.sum_wip, np.int64) - np.asarray(lo.sum_wip, np.int64)
    released = int(np.asarray(sp.releases)[WARM * S:END * S].sum())
    tpt = lt / np.maximum(outs, 1)
    return {"keeps_up": outs >= 0.99 * released, "released": np.full(outs.shape, released),
            "outs": outs, "throughput": outs / (END - WARM), "tpt_ticks": tpt,
            "T": tpt * TICK_MIN / RAW_MIN - 1.0, "lot_ticks": lt,
            "dollars": REVENUE * outs - HOLDING * lt}


def line(name: str, r: dict, j: int = 0) -> str:
    return (f"{name:<28}{'yes' if r['keeps_up'][j] else 'NO':>6}{r['throughput'][j]:>9.3f}"
            f"{r['tpt_ticks'][j]:>9.1f}{r['T'][j]:>8.3f}{r['lot_ticks'][j]:>12,}{r['dollars'][j]:>12,.0f}")


HEADER = (f"{'schedule':<28}{'keeps':>6}{'lots/':>9}{'TPT':>9}{'T':>8}{'lot-ticks':>12}{'$':>12}\n"
          f"{'':<28}{'up':>6}{'shift':>9}{'ticks':>9}{'[T97]':>8}{'':>12}{'(report)':>12}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    for d in args.runs:
        for f in sorted(d.glob("schedules_r*.npz")):
            rate = float(re.match(r"schedules_r(.+)\.npz", f.name).group(1))
            sp = judging_spec(rate)
            z = np.load(f)
            print(f"\n{d.name}  release {rate} lots/shift, shifts {WARM}-{END} of {SHIFTS}")
            print(HEADER)
            for k in z.files:
                print(line(k, judge(sp, z[k][:, None, :])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
