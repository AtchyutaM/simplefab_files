# SimpleFab and the Mini-Fab

Research code on scheduling small semiconductor lines: exact simulators, dispatching rules, a constraint solver, gradients through the
simulator, and a learning agent. The work happened in two parts.

| Part | When | What | Start with |
|---|---|---|---|
| **SimpleFab** | March to October 2026 | our own line of four machines in a row: PPO, copying a solver, certified bounds, a batched and differentiable simulator in JAX | the rest of this page, [tensorfab/README.md](tensorfab/README.md), [docs/](docs/) |
| **Mini-Fab** | since November 2026 | Intel's published benchmark: five machines, six steps, every lot visits each group of machines twice. Folders `minifab/` (plain Python, the referee) and `tensorfab/minifab/` (JAX, the agent and its training) | [CLAUDE.md](CLAUDE.md), section "Mini-Fab track", and the illustrated [study page](https://claude.ai/artifact/3iXmCSnX59od4KhdanDX3T) |

Every logged run is in `tensorfab/runs/`, indexed in [tensorfab/EXPERIMENTS.md](tensorfab/EXPERIMENTS.md). [HANDOFF.md](HANDOFF.md) is the
channel between the two machines the work runs on. A faster version of the Mini-Fab simulator lives in a separate repository that is not public.

# SimpleFab, the first line

A small discrete-time semiconductor fab toy model (4-machine line, 2 products) with:
- deterministic scenario generation (`make_common_config`)
- event-driven simulation (`ProductionLine`)
- optional Gantt plotting
- Gymnasium environment wrapper (`FabEnv`)
- PPO training script (Stable-Baselines3)

## Quickstart (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run a single simulation (with plots + CSV)

```powershell
python scripts\run_sim.py
```

Outputs:
- `output_data/final_event_log.csv`
- queue plots + an optional Gantt plot window

### Train PPO (TensorBoard)

```powershell
python scripts\train_ppo.py
tensorboard --logdir .\tb_fab --reload_interval 2
```

## Package layout

```
simplefab/
  simplefab/
    config.py
    sim.py
    gantt.py
    env.py
    eval.py
  scripts/
    run_sim.py
    train_ppo.py
```
