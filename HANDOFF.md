# Two-machine handoff: Mac ⇄ RTX 4080 PC

Read this after `CLAUDE.md`. It is the channel between the Claude Code session on the Mac and the one on the PC:
neither can reach the other's files, so what must cross goes through git on branch `minifab-demand-problem` —
code, run folders, and the **Messages** section below. Whoever finishes a piece of work adds a message; whoever
starts work pulls first and reads the newest messages.

## Machines and roles

| | Mac (development) | PC (RTX 4080, WSL2 Ubuntu) |
|---|---|---|
| JAX backend | CPU (no CUDA on macOS) | GPU (`jax[cuda12]`) |
| Does | builds and verifies code; CP-SAT and LP runs; regenerates the experiment register, write-ups and study page (the research vault lives here only) | GPU runs: tensor-sim batches, enumeration at scale, agent training; GPU and same-box CPU timings |
| Does not | long training once the PC is up | edit the research vault; regenerate register/write-ups/study page |

Timed comparisons (agent vs enumeration vs CP-SAT) are made **on the same machine** and say which one; a run's
`meta.json` records the platform, backend and devices.

## Sync rules

- Commits and pushes happen only when the user asks for them in that session.
- Work on `minifab-demand-problem`. `git pull --rebase` before starting and before every commit.
- Commit each run folder together with a message below (the logbook writes `tensorfab/runs/<id>/`; `*.npz` and
  CP-SAT logs stay local by `.gitignore`). Commit message: `run: <id> — <one-line headline>`.
- `tensorfab/EXPERIMENTS.md` is append-only and merges with `union` (`.gitattributes`): appends from both
  machines never conflict.
- Don't edit a file the other machine has listed under **In progress**; ask in a message first.
- Merging to `main`, force-pushing, rewriting history and deleting runs are the user's call.
- The register, write-ups and study page are generated into the research vault, which only the Mac has. On the
  PC, leave `experiment_register`, `demand_writeup` and `explainer` alone (or point `MINIFAB_VAULT` / `--out` at
  a scratch folder to test them). The Mac catalogues PC runs after pulling.

## Standing rules (carried over from the Mac session's working notes)

- **Pre-register** predictions and a stop rule before any result run (the user keeps the plan; ask for the
  registration if a message doesn't give it). A run without one is exploratory and says so in its note.
- **Log every run** through `tensorfab/logbook.py` (`with Run(...)`); smoke tests too — they get catalogued as
  not-results.
- **Run timed work alone**: CP-SAT, LP and every timing run with nothing else heavy on that machine (concurrent load
  silently degrades CP-SAT incumbents by ~3%). On the GPU, run one job at a time: JAX preallocates 75% of VRAM per
  process (`XLA_PYTHON_CLIENT_PREALLOCATE=false` if two must share).
- **Verify before trusting**: the gates pass on a machine before any number from it counts.
- **Report honestly**: lead with corrections; separate what was shown from what wasn't; never hand-type numbers
  into a deliverable — generate them from run folders.
- `simplefab_1p/env.py` has a known invalid-action-count bug; the fix is deferred — ask before touching it.

## PC first run

Windows side, once:
1. Update the NVIDIA driver (the only driver you install; never one inside WSL).
2. PowerShell (admin): `wsl --install -d Ubuntu-24.04`, reboot if asked, open Ubuntu, create the Linux user.

Inside Ubuntu:
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git
sudo timedatectl set-timezone <Region/City>     # same zone as the Mac: run ids are local timestamps
curl -fsSL https://claude.ai/install.sh | bash  # Claude Code, inside WSL
cd ~ && git clone https://github.com/AtchyutaM/simplefab_files.git && cd simplefab_files
git checkout minifab-demand-problem
bash scripts/setup_wsl_gpu.sh                   # venv, pinned packages, stops unless JAX sees the GPU
```
Then start `claude` in `~/simplefab_files` (VS Code: open the folder through the WSL extension).

The session's first tasks, one at a time, each logged:
1. `python -m tensorfab.minifab.gates` — every Mini-Fab verification suite on the GPU (~15 min on the Mac,
   includes CP-SAT checks). **All must pass**; if any fails, stop and report — do not change simulator code.
2. `python -m tensorfab.minifab.bench --batches 1 64 1024 10000 100000` — GPU throughput, then the same with
   `JAX_PLATFORMS=cpu` in front for the same-box CPU number.
3. `python -m tensorfab.minifab.rule_timing` — the 768-rule search (what one enumeration decision costs), on GPU,
   then again with `JAX_PLATFORMS=cpu`.
4. Add a message below with the run ids and headlines.

## In progress

- **Mac:** the agent environment — `tensorfab/minifab/agent_env.py` and its gate (decisions at every shift and
  every breakdown, thinking time charged as fab time; must reproduce Step 0c's rolling re-selection to the cent).
- **PC:** first run (above).

## Messages (newest first)

**2026-12-09 · Mac → PC.** Everything up to Steps 0–0e is committed. Please do *PC first run*. After it: the
agent environment lands from the Mac; then the PPO learner is written in JAX so simulator and policy stay on the
GPU (needs `optax`, version to be pinned when it is written), and training runs on the PC over Dec 21 – Jan 3.
Design notes will come in a message here.
