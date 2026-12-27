"""
verify_resume — checks for PPO's save-and-resume (`ppo.py --resume`), on tiny runs (8 months a round), each in its own
process and in a temporary folder, so only this check's own run is logged.

  R1  kill and resume    a run killed outright (SIGKILL) part-way and resumed ends exactly as an uninterrupted one: network,
                         Adam state, random streams, history, best agent. Required on the CPU; on a GPU, whose updates are
                         not repeatable to the last bit, the difference is reported only
  R2  redone rounds      the rounds the killed run had finished after its last save, redone by the resumed run: the first
                         one has the same training profit and decisions, exactly (same state, same months; also on a GPU)
  R3  damaged save       with the newest state cut short, the resume uses the one before it, and ends as in R1
  R4  saving is inert    a run that never saves gives the same result as one that saves (CPU, as R1)
  R5  refusals           a finished run is not resumed; a folder with no readable state is an error
  R6  planted error      a resume whose random stream is wrong does NOT match (R1 can fail)

    python -m tensorfab.minifab.verify_resume
"""

from __future__ import annotations

import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from tensorfab import device

device.configure()

import jax  # noqa: E402

from tensorfab.logbook import Run  # noqa: E402
from tensorfab.minifab import ppo as P  # noqa: E402
from tensorfab.minifab.verify_env import Gates  # noqa: E402

ROUNDS, EVERY, KILL_AT = 11, 4, 6
CHILD = """
import sys
from pathlib import Path
import tensorfab.logbook as L
L.RUNS_DIR = Path(sys.argv[1]); L.JOURNAL = L.RUNS_DIR / "journal.md"
from tensorfab.minifab import ppo
sys.argv = ["ppo"] + sys.argv[2:]
sys.exit(ppo.main())
"""
TIMES = ("s_months", "s_rollout", "s_update")


def child(folder: Path, *args, kill_at: int = 0):
    """One ppo.py process with its runs in `folder`; killed once `kill_at` rounds are on disk. (run folder, exit code)"""
    folder.mkdir(parents=True, exist_ok=True)
    old = set(folder.iterdir())
    with open(folder / "out.txt", "a") as out:
        pr = subprocess.Popen([sys.executable, "-c", CHILD, str(folder), *args], stdout=out, stderr=out)
        while kill_at and pr.poll() is None:
            f = [q / "partial.json" for q in folder.iterdir() if q not in old and (q / "partial.json").exists()]
            if f and len(json.loads(f[0].read_text())["history"]) >= kill_at:
                pr.send_signal(signal.SIGKILL)
                break
            time.sleep(0.005)
        code = pr.wait()
    new = [q for q in folder.iterdir() if q not in old and q.is_dir()]
    return (new[0] if new else None), code


def strip(hist):
    return [{k: v for k, v in r.items() if k not in TIMES} for r in hist]


def result(d: Path):
    """What a finished run ended with: (arrays, history without timings, best round, best validation mean, streams)."""
    m = json.loads((d / "metrics.json").read_text())
    z = dict(np.load(d / "agent_last.npz"))
    z.pop("meta")
    b = d / "agent_best.npz"
    if b.exists():
        z.update({f"best_{k}": v for k, v in np.load(b).items() if k != "meta"})
    return z, strip(m["history"]), m["best_round"], m["best_val_mean"], m["val_round0"]


def compare(a, b):
    """(identical, largest array difference)"""
    if a[0].keys() != b[0].keys():
        return False, float("nan")
    d = max(float(np.abs(a[0][k].astype(np.float64) - b[0][k]).max()) for k in a[0])
    return d == 0.0 and a[1:] == b[1:], d


def main() -> int:
    cpu = jax.default_backend() == "cpu"
    with Run("minifab_resume_gate", params={"rounds": ROUNDS, "save_every": EVERY, "kill_at": KILL_AT},
             note="checks R1-R6 for PPO's save and resume") as run, tempfile.TemporaryDirectory() as tmp:
        g, T = Gates(run.log), Path(tmp)
        base = ["--smoke", "--rounds", str(ROUNDS), "--seed", "5", "--lr", "1e-3"]
        full, c0 = child(T / "full", *base, "--save-every", str(EVERY))
        nosave, c1 = child(T / "nosave", *base, "--save-every", "0")
        cut, c2 = child(T / "cut", *base, "--save-every", str(EVERY), kill_at=KILL_AT)
        assert c0 == c1 == 0 and c2 == -signal.SIGKILL, (c0, c1, c2, (T / "cut/out.txt").read_text()[-2000:])
        for name in ("damaged", "wrong"):
            shutil.copytree(T / "cut", T / name)
        before = strip(json.loads((cut / "partial.json").read_text())["history"])
        saved = P.load_state(cut)["info"]["round"]
        res, c3 = child(T / "cut", "--resume", cut.name)
        assert c3 == 0, (T / "cut/out.txt").read_text()[-2000:]
        ref, got = result(full), result(res)
        same, d = compare(ref, got)
        # Adam and the streams: the last states written (same round in both runs)
        sa, sb = P.load_state(full), P.load_state(res)
        adam = all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(sa["opt"]),
                                                        jax.tree_util.tree_leaves(sb["opt"])))
        streams = all(sa["info"][k] == sb["info"][k] for k in ("stream", "rng", "key", "round"))
        g.check(f"R1 killed after round {len(before)}, resumed from round {saved}: ends as the uninterrupted run",
                streams and ((same and adam) or not cpu),
                f"largest difference {d:.1e}; Adam {'identical' if adam else 'differs'}; random streams "
                f"{'identical' if streams else 'DIFFER'}" + ("" if cpu else " (GPU: reported only)"))
        redo = [(r["train_mean"], r["decisions"]) for r in (before[saved], got[1][saved])] if len(before) > saved else []
        g.check(f"R2 the first redone round ({saved + 1}) has the same training profit and decisions",
                len(redo) == 2 and redo[0] == redo[1], str(redo))

        dc = T / "damaged" / cut.name
        raw = (dc / "state.npz").read_bytes()
        (dc / "state.npz").write_bytes(raw[:len(raw) // 2])
        prev = P.load_state(dc)
        r3, c = child(T / "damaged", "--resume", cut.name)
        s3, d3 = compare(ref, result(r3)) if c == 0 else (False, float("nan"))
        g.check(f"R3 newest save cut short: resumed from the one before (round {prev['info']['round']})",
                c == 0 and prev["file"] == "state_prev.npz" and prev["info"]["round"] < saved and (s3 or not cpu),
                f"largest difference {d3:.1e}")

        s4, d4 = compare(ref, result(nosave))
        g.check("R4 saving changes nothing in the training", s4 or not cpu, f"largest difference {d4:.1e}")

        _, c5a = child(T / "full", "--resume", full.name)
        (T / "empty/x").mkdir(parents=True)
        _, c5b = child(T / "empty", "--resume", "x")
        g.check("R5 a finished run and a folder without a state are refused", c5a != 0 and c5b != 0,
                f"exit codes {c5a}, {c5b}")

        wc = T / "wrong" / cut.name
        st = P.load_state(wc)
        st["info"]["stream"]["state"]["state"] += 2
        P.save_state(wc, st["params"], st["opt"], st["norm"], st["best_params"], st["info"])
        r6, c = child(T / "wrong", "--resume", cut.name)
        w = result(r6)
        g.check("R6 a resume with a wrong random stream does not match", c == 0 and w[1][saved] != got[1][saved],
                f"round {saved + 1} training profit ${w[1][saved]['train_mean']:,.0f} against "
                f"${got[1][saved]['train_mean']:,.0f}")

        size = (full / "state.npz").stat().st_size
        run.log(f"  state file {size / 1e6:.1f} MB")
        run.set_metrics(gates=g.rows, passed=g.ok, total=g.n, all_ok=g.ok == g.n, state_bytes=size)
        run.headline(f"PPO save and resume: {g.ok}/{g.n} gates" + ("" if g.ok == g.n else " — FAILURES"))
    return 0 if g.ok == g.n else 1


if __name__ == "__main__":
    sys.exit(main())
