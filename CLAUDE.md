# SimpleFab RL Project

**Two parts.** The active work is the **Mini-Fab track** (section below, since November 2026). The sections before it describe the older **SimpleFab** line, whose
results are final; its "Next Steps" were overtaken by the move to the Mini-Fab.

## Overview
RL agent for scheduling a single-product, 4-machine serial production line (semiconductor fab).
Uses Masked PPO (sb3-contrib) to learn production scheduling that maximizes profit under inventory, WIP, and backorder costs.

## Architecture
- **Simulation**: `simplefab_1p/sim.py` — Discrete-time ProductionLine with 4 machines: M0 (batch/16 ticks) → M1 (single/2 ticks) → M2 (batch/16 ticks) → M3 (single/2 ticks). Batch size = 4.
- **Environment**: `simplefab_1p/env.py` — Gymnasium wrapper. 18-dim obs, MultiDiscrete([2,2,2,2]) actions, action masking, potential-based reward shaping, pipeline nudge penalty.
- **Config**: `simplefab_1p/config.py` — Central config generator. Modes: UNIFORM, ALTERNATING, ALTERNATING_50.
- **Training**: `scripts_1p/train_ppo.py` — PPO training with `--mode` and `--pretrained` CLI args. Auto-launches TensorBoard.
- **Reports**: `scripts_1p/generate_dashboards_compare.py` — Generates dashboards and HTML comparison reports with `--exp-name`, `--mode`, `--prev-model` args.

## Current Parameters (as of latest commit)
- **WIP costs**: Q0=$0.00, Q1=$0.0025, Q2=$0.005, Q3=$0.0075 per unit per tick (linear to `WIP_MAX = 0.0075`
  in `simplefab_1p/config.py`, since `a0c63ec`, 2026-08-23). The results table below predates that commit and used
  the earlier 0.005 / 0.01 / 0.015.
- **FG holding**: $0.04/unit/tick
- **Backorder**: $0.15/unit/tick
- **Revenue**: $80/unit, Production cost: $24/unit ($8+$4+$8+$4)
- **Shaping**: w_backlog=1.0, w_wip=0.0, w_finished=0.5, beta=0.5, gamma=0.999
- **Pipeline nudge**: -5.0 (in env.py, applied when M0 idles during critical lead time)
- **Training**: 8M steps, 8 envs, n_steps=2688, batch_size=672, ent_coef=0.05, lr=3e-4
- **Evaluation**: Temperature-scaled sampling T=0.7, best of 20 episodes

## Running Experiments

```bash
# Train (mode: UNIFORM, ALTERNATING, ALTERNATING_50)
python scripts_1p/train_ppo.py --mode UNIFORM

# Generate comparison report
python scripts_1p/generate_dashboards_compare.py --exp-name <name> --mode <mode> [--prev-model <path>]

# TensorBoard
python -m tensorboard.main --logdir ./tb_fab_1p --reload_interval 2
```

## Experiment Results Summary

| Experiment | Demand Pattern | Util | Agent Profit | Commander | Theoretical Max | % of Max |
|------------|---------------|------|-------------|-----------|-----------------|----------|
| Uniform 50% (with WIP) | [84,84,84,84]=336 | 50% | $17,607 | -$159 | $18,786 | 93.7% |
| Alternating 50% | [56,56,112,112]=336 | 50% | $16,337 | -$2,813 | $18,786 | 87.0% |
| Alternating 89% | [80,80,220,220]=600 | 89% | $29,965 | $29,480 | $33,546 | 89.3% |

## Key Findings
1. Agent's advantage grows with excess capacity (low utilization) — at 50% util agent wins by $17K+, at 89% by only ~$500
2. Temperature-scaled evaluation (T=0.7) recovers 5-8% over deterministic argmax
3. Progressive WIP costs prevent WIP parking behavior but need careful nudge tuning
4. Nudge=-5.0 works for high-util, nudge=-3.5 was too weak at 89% causing under-production

## Next Steps (planned in spring 2026; 1 and 2 were done, 3 did not come true: see docs/why_bc_isnt_optimal.md)
1. **LP/MIP optimal solution**: Formulate the scheduling problem as MIP using OR-Tools, solve for provably optimal schedules
2. **Behavioral Cloning from MIP**: Use optimal trajectories as BC pretraining, then fine-tune with PPO (--pretrained pipeline exists)
3. This is expected to close the remaining 7-13% gap to theoretical maximum

## tensorfab — JAX tensor simulator (Phase 1 complete)
`tensorfab/` holds a batched, differentiable JAX reimplementation of the line — the same
dynamics as `sim.py`, rewritten as array arithmetic so thousands of trajectories run in
lockstep and autodiff can trace decisions → profit. It is self-contained and imports no
torch/sb3; the existing PPO/BC/MILP pipeline is untouched.

**Read [`tensorfab/README.md`](tensorfab/README.md) first** — it is the full pickup document
(design decisions, the tick contract, results, macOS caveat, Windows/WSL2+CUDA port guide,
and the Phase 2a/2b plan). Rationale and literature review are in
[`docs/tensorized_line_report.md`](docs/tensorized_line_report.md).

Phase 1 status: verified exact against `sim.py` (28 trajectories × 2688 ticks, all integer
state identical, profit to ~1e-9), and 193× the Python sim on XLA CPU alone (59.9M
steps/sec at B=10,000 vs 309K baseline). GPU numbers still pending the NVIDIA box.

```bash
python -m tensorfab.device          # confirm backend before trusting any number
python -m tensorfab.verify --all-modes
python -m tensorfab.bench --batches 1 64 1024 10000
```

## Mini-Fab track (active since Nov 2026)
Intel's Mini-Fab benchmark (Kempf, Tier 1: one product, 5 machines, 6-step re-entrant route, E's 10-min step
setups) running SimpleFab's 4-week demand problem. Code: `minifab/` (reference simulator, CP-SAT model, LP bound) and
`tensorfab/minifab/` (exact tensor sim, differentiable sim `diffsim.py`, rules `policies.py`, release-plan rule
`release.py`, campaign runner `campaign.py`). Plan, register and narrative live in the research vault
(`Research/RL project/MiniFab/`: `publication_plan.md`, "Mini-Fab experiment register", "Demand problem write-up");
the illustrated overview page is generated by `tensorfab/minifab/explainer.py`.

Where it stands: the gradient beats the best dispatching rule only where much stock must be built ahead (2 of 11
demand patterns); its fixed timetable over-switches litho and breaks when timing shifts, and two set-up fixes failed
their gates (phases SG, SP). Phase RQ (a rule dispatches, the gradient plans releases per shift) is built and
verified; after a mis-designed first check, the fair re-test passed for the differentiable rule's slope, and the
optimisation test (phase RO, `release_opt.py`) found the release-plan gradient and an exact local search complementary:
together they beat 30 minutes of CP-SAT from the rule on most patterns in a few minutes (one seed so far). That was November, with every order known and nothing breaking down.

**Since December (as of 2026-12-31)** the question is how to run the fab when machines fail and orders change. Re-choosing the rule at every shift and event ("the teacher") beats the best
fixed rule in most of the 855 test months. An agent learned from that teacher by imitation, then PPO (three registered seeds); it **failed gate G1** on 2026-12-31 (bars fixed
2026-12-21): one of three seeds reached the bar under breakdowns, every seed had to (register §5.35). What the paper leads with is the user's choice, by about 2027-01-07. The plan's "dial A" (more choices make enumeration too slow) no longer holds on this fab: the optimised simulator scores all of A2 in about half a second.
Current numbers are always in the register, never here. Illustrated overview (public: anyone with the link):
https://claude.ai/artifact/3iXmCSnX59od4KhdanDX3T

```bash
python -m tensorfab.minifab.gates                          # every verification suite, logged
python -m tensorfab.minifab.campaign --list --phase SPC    # a phase's steps; --execute runs them alone, with a ledger
python -m tensorfab.minifab.experiment_register            # regenerate the register (every run must be catalogued)
python -m tensorfab.minifab.explainer --out page.html      # regenerate the illustrated overview
```
**Agent environment (2026-12-09):** `tensorfab/minifab/choices.py` (what the agent chooses — six rule settings, each
fixed or a knob with options and a scope: whole fab, tool group or machine; presets A0/A1/A2/B/release_only/
dispatch_only), `flexrule.py` (one rule whose settings are data per row and machine, plus its reference twin),
`agent_env.py` (`AgentEnv` + `Timing`: decide every n-th shift and/or after events, thinking time charged as fab time,
exact profit reward, enumeration scoring, reference replay). Gates: `python -m tensorfab.minifab.verify_env`.
Explained in the doc generated by `tensorfab/minifab/env_doc.py`.
**Demand per fab (2026-12-19):** each row of a batch can run its own scenario (orders, order book, announcement,
disruptions, warm-up): `env.scenario(pattern_or_weekly_list, cond, seed)`, `env.reset(..., scenarios=[...])`;
`tensor_sim.RowDemand` / `flexrule.RowBook` carry it (None = the old shared path). Gates E10-E14.
**GPU under WSL2:** set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (default preallocation fails above ~4 GiB).
**Training and test months (2026-12-19):** `tensorfab/minifab/months.py` — load (30-120% of 372 lots a month) x
shape families; single spike held out; fixed validation/test sets. Gates: `python -m tensorfab.minifab.verify_months`.
**Yardsticks for the agent (2026-12-19 to 21):** `baselines.py` (stage 1: F, hindsight rule, teacher on every test
month; gates `verify_baselines`), `lp_bounds.py`, `teacher_log.py` (stage 4: the teacher's score for every choice at
every decision; shards stay on the PC; gates `verify_teacher_log` TL1-TL10), `cpsat_sample.py` (stage 3, run alone).
`progress.py` holds the one step list behind the progress charts; the private documents add steps from the other repository.
**Stage 2 and the learner (2026-12-21):** `sampled_planner.py` (stage 2, gates `verify_planner` P1-P7); `agent_net.py`
(network, A0 masks, Adam by hand), `loop_env.py` (policy inside the compiled tick loop, exact rewards), `imitation.py`,
`ppo.py`; gates `verify_learner` L1-L8 (also times the in-loop rollout); `evaluate.py` (stage 7: agents on the test
months, regret per decision from the agent's own states, G1's verdict; checks `evaluate --check` V1-V5); `tie_check.py` (where an
agent's two ways of running part; needs the PC's networks).
`ppo.py` saves its full state every round; `--resume <run id>` continues a cut-off run (gates `verify_resume` R1-R6).
Working rules: pre-register predictions and stop rules before a run; log every run via `tensorfab/logbook.py`; run
CP-SAT, LP and timing runs alone; never hand-type numbers into deliverables.

## The optimised simulator is in another repository (2026-12-27)
`/Users/mab/Documents/minifab_metal` on the Mac (on GitHub since the same day, private) holds a third, much faster version of the Mini-Fab simulator: one C
source for the Mac's GPU, CPU threads and NVIDIA (never run there yet). **It is private, this repository is public:** nothing from it but the fact that it exists, its
equality with the other two and its scoring times goes in here or on the study page (`explainer.py` refuses to write the page if a private card gets in). It also holds copies of `minifab/`, `tensorfab/minifab/` and every
Mini-Fab run, so it works without this repository. Its `docs/TWO_REPOS.md` says how the two differ.
- The PC's registered training and its evaluation are committed (2026-12-31); until the user decides where the code lives from now on, `minifab/` and `tensorfab/` are changed **here**. After such a
  change, run there: `python -m tools.copies pull`, then `python -m checks.in_sync` (compares all three simulators, about 5 minutes).
- A feature is finished when the versions that should have it do, and the table `FEATURES.md` there says so.
- SimpleFab (`simplefab_1p/`, `scripts_1p/`) exists only here.

## Two machines (since 2026-12-09)
Code is developed on a Mac (JAX on CPU); GPU runs and agent training happen on an RTX 4080 PC under WSL2
(`requirements-gpu.txt`, `scripts/setup_wsl_gpu.sh`). The sessions on the two machines talk through git:
**read [`HANDOFF.md`](HANDOFF.md)** for roles, sync rules, the PC's first-run checklist, files in progress and the
latest messages. The research vault exists on the Mac only.

## Saved Models
- `output_data_1p/models/ppo_fab_1p_policy.zip` — Latest trained model (Alternating 89%)
- `output_data_1p/models/ppo_fab_1p_policy_no_wip_cost.zip` — Uniform 50% model without WIP costs
- Checkpoints in `output_data_1p/models/ppo_fab_1p_checkpoint_*_steps.zip` (from latest run only)

## Reports
All HTML reports in `output_data_1p/reports/`:
- `uniform_50pct_comparison_report.html` — Original uniform experiment (no WIP costs)
- `uniform_50pct_wip_comparison_report.html` — Uniform with WIP costs
- `alternating_50pct_wip_comparison_report.html` — Alternating 50% util
- `alternating_89pct_wip_comparison_report.html` — Alternating 89% util

## Setup
```bash
# Python 3.12, dependencies in .venv
python -m venv .venv
source .venv/bin/activate
pip install sb3-contrib stable-baselines3 gymnasium numpy pandas matplotlib tensorboard
```
