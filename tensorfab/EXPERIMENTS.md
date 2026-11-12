# tensorfab experiment log

Auto-appended by `tensorfab/logbook.py`. One row per run; full detail in
`tensorfab/runs/<run-id>/` (env capture, params, transcript, metrics, series).
Newest rows at the bottom. Interpretation lives in `tensorfab/README.md` §4-4B.

## Reading this log

- `20260802-082534_openloop_spike` — smoke test, H=336 only, tiny budget. Ignore.
- `20260802-082653_openloop_spike` — **the BPTT depth sweep.** H in
  {336, 672, 1344, 2688} on the self-similar UNIFORM family. Established that
  gradients survive 2688 steps with zero non-finite values and that credit
  assignment reaches the full horizon. Also established that this problem family
  is too easy to discriminate between optimisers (random search lands within 0.3%
  of everything), which is why the next run switched problems.
- `20260802-083703_openloop_spike` — **the method comparison**, on the hard bursty
  ALTERNATING_92 problem where the commander sits 6% below the MILP. Gradient
  reached 98.7% of the MILP optimum and beat hill-climbing by 0.28%.
- `20260802-085128_bench_env` — throughput of the tensorized env wrapper.

## Reproducing

```bash
python -m tensorfab.spike_openloop --milp --milp-seconds 90
python -m tensorfab.spike_openloop --problem ALTERNATING_92 --horizons 2688 \
    --steps 600 --batch 64 --milp --milp-seconds 180
python -m tensorfab.bench_env
```

Runs are seeded (`--seed`, default 0) and the seed is recorded in `params.json`.
`meta.json` records the git commit and whether the tree was dirty — every run so
far is `1413848+dirty`, since `tensorfab/` is not yet committed.

| run id | experiment | headline | wall s | backend | commit |
|---|---|---|---|---|---|
| `20260802-082534_openloop_spike` | openloop_spike | gradient WINS vs zeroth-order (1/1 horizons); beats commander 1/1; credit reach 89% of horizon | 2 | cpu | 1413848+dirty |
| `20260802-082653_openloop_spike` | openloop_spike | gradient LOSES vs zeroth-order (2/4 horizons); beats commander 4/4; credit reach 94% of horizon | 440 | cpu | 1413848+dirty |
| `20260802-083703_openloop_spike` | openloop_spike | gradient WINS vs zeroth-order (1/1 horizons); beats commander 1/1; credit reach 96% of horizon | 241 | cpu | 1413848+dirty |
| `20260802-085128_bench_env` | bench_env | tensor env peak 17,552,338 steps/s at B=4096 (308x FabEnv's 56,980) | 5 | cpu | 1413848+dirty |
| `20260802-092504_compare_patterns` | compare_patterns | FAILED: TypeError | 990 | cpu | 1413848+dirty |
| `20260802-100336_eval_ppo_patterns` | eval_ppo_patterns | PPO retrained on 3 patterns; temperature sampling adds $1,060 on average over argmax | 62 | cpu | 1413848+dirty |
| `20260802-094439_compare_patterns` | compare_patterns | grad-st beats hillclimb on 4/4 patterns (margin $213 to $15,727); mean 95.3% of CP-SAT dual bound; CP-SAT failed to converge on 0/4 | 2686 | cpu | 1413848+dirty |
| `20260812-114513_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $14,139 to $14,139); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 41 | cpu | 0da7577+dirty |
| `20260812-114555_compare_patterns` | compare_patterns | FAILED: TypeError | 0 | cpu | 0da7577+dirty |
| `20260812-114556_compare_patterns` | compare_patterns | FAILED: TypeError | 0 | cpu | 0da7577+dirty |
| `20260812-114634_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $14,139 to $14,139); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 41 | cpu | 0da7577+dirty |
| `20260812-114716_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $12,877 to $12,877); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 83 | cpu | 0da7577+dirty |
| `20260812-114840_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $12,019 to $12,019); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 128 | cpu | 0da7577+dirty |
| `20260812-123613_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $70 to $70); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 3 | cpu | 0da7577+dirty |
| `20260812-123541_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-18 to $-18); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 58 | cpu | 0da7577+dirty |
| `20260812-123637_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-18 to $-18); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 60 | cpu | 0da7577+dirty |
| `20260812-123640_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-751 to $-751); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 107 | cpu | 0da7577+dirty |
| `20260812-123737_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-751 to $-751); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 108 | cpu | 0da7577+dirty |
| `20260812-123828_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-1,078 to $-1,078); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 160 | cpu | 0da7577+dirty |
| `20260812-123926_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-1,078 to $-1,078); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 159 | cpu | 0da7577+dirty |
| `20260812-125719_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-1,106 to $-1,106); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 154 | cpu | 0da7577+dirty |
| `20260812-125954_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-1,076 to $-1,076); mean nan% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 152 | cpu | 0da7577+dirty |
| `20260812-120047_long_milp_depth` | long_milp_depth | CP-SAT vs depth: M=4 inc $18,993 bound $19,003 gap 0.1% \| M=8 inc $18,840 bound $19,003 gap 0.9% \| M=12 inc $18,934 bound $19,008 gap 0.4% | 5402 | cpu | 0da7577+dirty |
| `20260906-180010_twoprod_compare` | twoprod_compare | grad-st beats zeroth-order on 0/1 mixes (margin $-631 to $-631) | 3 | cpu | fda76ea+dirty |
| `20260906-180113_twoprod_compare` | twoprod_compare | grad-st beats zeroth-order on 3/3 mixes (margin $666 to $2,125) | 242 | cpu | fb63529+dirty |
| `20260906-180516_twoprod_compare` | twoprod_compare | grad-st beats zeroth-order on 3/3 mixes (margin $967 to $2,664) | 243 | cpu | fb63529+dirty |
| `20260906-190453_twoprod_long_milp` | twoprod_long_milp | 2-product CP-SAT at 1800s: gaps 3.27% / 1.76% / 1.44%; proven optimal 0/3 | 4343 | cpu | 88ead65+dirty |
| `20260913-085831_twoprod_converge` | twoprod_converge | util 60%: profit $19,773 -> $20,016 -> $20,140; stranded 128 -> 128 -> 128 | 397 | cpu | 181364b+dirty |
| `20260913-091745_twoprod_tau` | twoprod_tau | util 60%: released 464 -> 468 -> 512 -> 508 -> 504 as tau_q 4 -> 1 -> 0.25 -> 0.1 -> 0.05 | 172 | cpu | 181364b+dirty |
| `20260913-092131_twoprod_init` | twoprod_init | util 60%: profit $19,773 -> $20,297 -> $21,449 -> $20,532 -> $-17,194 as idle bias 0 -> 1 -> 2 -> 3 -> 4 | 172 | cpu | 181364b+dirty |
| `20260913-092443_twoprod_init` | twoprod_init | util 50%: profit $15,638 -> $16,364 -> $18,037 -> $17,606 as idle bias 0 -> 1 -> 2 -> 3 | 549 | cpu | 181364b+dirty |
| `20261004-085535_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $14,139 to $14,139); mean 94.1% of CP-SAT dual bound; CP-SAT failed to converge on 1/1 | 221 | cpu | 181364b+dirty |
| `20261004-085917_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $11,882 to $11,882); mean 90.9% of CP-SAT dual bound; CP-SAT failed to converge on 1/1 | 260 | cpu | 181364b+dirty |
| `20261004-090338_compare_patterns` | compare_patterns | grad-st beats hillclimb on 1/1 patterns (margin $11,456 to $11,456); mean 93.4% of CP-SAT dual bound; CP-SAT failed to converge on 1/1 | 323 | cpu | 181364b+dirty |
| `20261004-090901_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-18 to $-18); mean 99.6% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 222 | cpu | 181364b+dirty |
| `20261004-091244_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-578 to $-578); mean 97.1% of CP-SAT dual bound; CP-SAT failed to converge on 0/1 | 259 | cpu | 181364b+dirty |
| `20261004-091704_compare_patterns` | compare_patterns | grad-st beats hillclimb on 0/1 patterns (margin $-1,095 to $-1,095); mean 90.5% of CP-SAT dual bound; CP-SAT failed to converge on 1/1 | 323 | cpu | 181364b+dirty |
| `20261107-121644_minifab_speed_study` | minifab_speed_study | Mini-Fab tick: baseline peak 3.2M row-ticks/s (18x ref); gradient-safe peak 5.9M (34x); exact-only peak 12.7M (72x, countdown) | 605 | cpu | c72c21a+dirty |
| `20261107-123155_minifab_speed_study` | minifab_speed_study | Mini-Fab tick: baseline 3.2M row-ticks/s (18x ref); best gradient-safe 5.9M (split, 33x); best exact-only 12.8M (countdown, 71x) | 1265 | cpu | c72c21a+dirty |
| `20261107-182119_minifab_scaling_probe` | minifab_scaling_probe | reg 64->512: tensor B=1024 3.18M -> 0.59M row-ticks/s (14x -> 2.6x ref); reference unaffected; padding exact=True | 94 | cpu | c72c21a+dirty |
| `20261108-092306_minifab_gradst` | minifab_gradst | K1 n/a, K2 FAIL; gradient vs best rule (6.36: cold -1,049 warm +0) | 25 | cpu | caff803+dirty |
| `20261108-092340_minifab_gradst` | minifab_gradst | K1 FAIL, K2 PASS; gradient vs best rule (3.0: cold +52 warm +0, 5.0: cold -160 warm +18, 6.36: cold -491 warm +14) | 1459 | cpu | caff803+dirty |
| `20261108-094906_minifab_gradst` | minifab_gradst | post-hoc diagnostic, not pre-registered (warm lr 0.01, grad-warm, hc-warm): 5.0: grad-warm +5, hc-warm +1; 6.36: grad-warm +100, hc-warm +109 vs best rule | 251 | cpu | caff803+dirty |
| `20261108-095317_minifab_gradst` | minifab_gradst | post-hoc diagnostic, not pre-registered (warm lr 0.003, grad-warm, hc-warm): 5.0: grad-warm +0, hc-warm +1; 6.36: grad-warm +100, hc-warm +109 vs best rule | 256 | cpu | caff803+dirty |
| `20261108-104936_minifab_objective_probe` | minifab_objective_probe | objective = finished lots x (revenue + h x ticks to spare) - const; h=0.0: grad-cold -100 vs best rule; h=0.02: grad-cold -178 vs best rule; h=0.05: grad-cold -295 vs best rule; h=0.1: grad-cold -491 vs best rule; h=0.2: grad-cold -881 vs best rule at 6.36; gradient in final stretch 2.7% -> 1.7% with a terminal value | 23 | cpu | caff803+dirty |
| `20261108-175453_minifab_horizon_probe` | minifab_horizon_probe | FAILED: TypeError | 0 | cpu | caff803+dirty |
| `20261108-175502_minifab_horizon_probe` | minifab_horizon_probe | raw flow 169 ticks; steady TPT (best rule) 3.0: 219, 4.0: 209, 5.0: 242, 5.5: 235, 6.0: 239, 6.36: 256, 6.5: 260, 6.64: 305 ticks; warm-up (best rule) 3.0: 3.2, 4.0: 2.3, 5.0: 22.1, 5.5: 2.6, 6.0: 2.9, 6.36: 3.9, 6.5: 4.6, 6.64: 13.7 shifts; checks pass | 238 | cpu | caff803+dirty |
| `20261108-180035_minifab_horizon_probe` | minifab_horizon_probe | raw flow 169 ticks; steady TPT (best rule) 3.0: 219, 4.0: 209, 5.0: 242, 5.5: 235, 6.0: 239, 6.36: 256, 6.5: 260, 6.64: 305 ticks; warm-up (best rule) 3.0: 3.2, 4.0: 2.3, 5.0: 22.1, 5.5: 2.6, 6.0: 2.9, 6.36: 3.9, 6.5: 4.6, 6.64: 13.7 shifts; checks pass | 238 | cpu | caff803+dirty |
| `20261111-090736_minifab_long_horizon_probe` | minifab_long_horizon_probe | 300-shift gradient: 1.5s, 1.7 GB at batch 8 remat=0; D5 agreement 10/random scores 65%, 10/Commander tape 90%, 300/random scores 67%, 300/Commander tape 100% | 203 | cpu | caff803+dirty |
| `20261111-091121_minifab_long_horizon_probe` | minifab_long_horizon_probe | 300-shift gradient: not run; D5 agreement 10/random scores 65%, 10/Commander tape 90%, 300/random scores 67%, 300/Commander tape 100% | 95 | cpu | caff803+dirty |
| `20261111-091353_minifab_long_horizon_probe` | minifab_long_horizon_probe | 300-shift gradient: not run; D5 agreement 10/random scores 71%, 10/Commander tape 91%, 300/random scores 74%, 300/Commander tape 100% | 442 | cpu | caff803+dirty |
| `20261111-150050_minifab_cost_probe` | minifab_cost_probe | SMOKE TEST (one rate, 64 flips; superseded by 20261111-150124, do not cite) 6.36: production spread 1.02%, A/B runs 13%, E setups 42%; random scores: phantom share production 100%, outs grad in last tenth 5%; Commander tape: phantom share production 0%, outs grad in last tenth 100% | 18 | cpu | caff803+dirty |
| `20261111-150124_minifab_cost_probe` | minifab_cost_probe | 5.0: production spread 0.06%, A/B runs 35%, E setups 107%; 6.0: production spread 0.88%, A/B runs 19%, E setups 40%; 6.36: production spread 1.02%, A/B runs 13%, E setups 42%; 6.5: production spread 0.68%, A/B runs 11%, E setups 63%; random scores: phantom share production 9%, outs grad in last tenth 5%; Commander tape: phantom share production 15%, outs grad in last tenth 100% | 480 | cpu | caff803+dirty |
| `20261111-151130_minifab_gradst` | minifab_gradst | post-hoc diagnostic, not pre-registered (warm lr 0.1, grad-cold): 6.36: grad-cold -843,140 vs best rule | 926 | cpu | caff803+dirty |
| `20261111-151124_minifab_gradst` | minifab_gradst | post-hoc diagnostic, not pre-registered (warm lr 0.1, grad-cold): 6.36: grad-cold -860,579 vs best rule | 934 | cpu | caff803+dirty |
| `20261111-184853_minifab_demand_probe` | minifab_demand_probe | UNIFORM warm-up W>=3: median \|dP\| <= 0.70%, rank corr >= 0.701; ALTERNATING_92 warm-up W>=3: median \|dP\| <= 0.80%, rank corr >= 0.924 | 43 | cpu | caff803+dirty |
| `20261111-185021_minifab_demand_probe` | minifab_demand_probe | UNIFORM best lbfs-mb1-L0-N15 vs Commander $17,636; ALTERNATING_92 best fbfs-mb2-camp6-L14 vs Commander $16,401; UNIFORM vs best rule: grad-cold -664, hc-cold -3,464, grad-warm +0, hc-warm +2; ALTERNATING_92 vs best rule: grad-cold +523, hc-cold -2,352, grad-warm +71, hc-warm +54 | 624 | cpu | caff803+dirty |
| `20261111-190128_minifab_demand_check` | minifab_demand_check | ALTERNATING_92: cold gradient vs best rule fbfs-mb2-camp6-L14 $18,075: +523, +288, +323 over seeds [0, 1, 2]; reference sim agrees: True | 272 | cpu | caff803+dirty |
| `20261111-210427_minifab_demand_robust` | minifab_demand_robust | UNIFORM_50: beats best rule 0/1, median -1,663; reference sim agrees: True; all under ceiling: True | 8 | cpu | caff803+dirty |
| `20261111-210441_minifab_demand_robust` | minifab_demand_robust | [ID COLLISION: this directory holds the UNIFORM run; full log in its collided_logs/; re-run identically as `20261111-211520_minifab_demand_robust`] ALTERNATING_92: beats best rule 6/6, median +359; reference sim agrees: True; all under ceiling: True | 582 | cpu | caff803+dirty |
| `20261111-210441_minifab_demand_robust` | minifab_demand_robust | [ID COLLISION: this directory holds the UNIFORM run; full log in its collided_logs/; re-run identically as `20261111-211520_minifab_demand_robust-3`] UNIFORM_50: beats best rule 0/6, median -72; reference sim agrees: True; all under ceiling: True | 583 | cpu | caff803+dirty |
| `20261111-210441_minifab_demand_robust` | minifab_demand_robust | [ID COLLISION: this directory holds the UNIFORM run; full log in its collided_logs/; re-run identically as `20261111-211520_minifab_demand_robust-2`] ALTERNATING_50: beats best rule 0/6, median -117; reference sim agrees: True; all under ceiling: True | 585 | cpu | caff803+dirty |
| `20261111-210441_minifab_demand_robust` | minifab_demand_robust | UNIFORM: beats best rule 0/6, median -601; reference sim agrees: True; all under ceiling: True | 587 | cpu | caff803+dirty |
| `20261111-211520_minifab_demand_robust-2` | minifab_demand_robust | ALTERNATING_50: beats best rule 0/6, median -117; reference sim agrees: True; all under ceiling: True | 566 | cpu | caff803+dirty |
| `20261111-211520_minifab_demand_robust` | minifab_demand_robust | ALTERNATING_92: beats best rule 6/6, median +359; reference sim agrees: True; all under ceiling: True | 567 | cpu | caff803+dirty |
| `20261111-211520_minifab_demand_robust-3` | minifab_demand_robust | UNIFORM_50: beats best rule 0/6, median -72; reference sim agrees: True; all under ceiling: True | 567 | cpu | caff803+dirty |
| `20261111-212501_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=14, 600s, hint best-rule: CP-SAT $18,170 (bound $22,214, gap 18.20%); gradient best $18,598 (96.0% of bound), best rule $18,075 (93.3%); CP-SAT beats gradient at Nones; sims agree True | 618 | cpu | caff803+dirty |
| `20261111-214654_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=14: LP bound (HIGHS_LP) n/a vs ceiling $19,365; gradient best $18,598 = 96.0% of the upper bound, best rule 93.3% | 1838 | cpu | caff803+dirty |
| `20261111-221809_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=14: LP bound (HIGHS_LP) $19,245 vs ceiling $19,365; gradient best $18,598 = 96.6% of the upper bound, best rule 93.9% | 294 | cpu | caff803+dirty |
| `20261111-222322_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=14, 600s, hint gradient: CP-SAT $18,747 (bound $21,164, gap 11.42%); gradient best $18,598 (96.0% of bound), best rule $18,075 (93.3%); CP-SAT beats gradient at 7s; sims agree True | 618 | cpu | caff803+dirty |
| `20261111-223341_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=14, 1800s, hint best-rule: CP-SAT $18,342 (bound $19,409, gap 5.50%); gradient best $18,598 (96.0% of bound), best rule $18,075 (93.3%); CP-SAT beats gradient at Nones; sims agree True | 1818 | cpu | caff803+dirty |
| `20261111-233945_minifab_demand_load` | minifab_demand_load | UNIFORM best rule: E busy 84%/93%/93%/93%; ALTERNATING_92 best rule: E busy 91%/97%/100%/62%; UNIFORM_50 best rule: E busy 46%/51%/51%/51%; ALTERNATING_50 best rule: E busy 27%/34%/69%/69% | 1 | cpu | caff803+dirty |
| `20261112-000030_minifab_demand_check` | minifab_demand_check | **SMOKE TEST (2 Adam steps), not a result.** ALTERNATING_92: cold gradient vs best rule fbfs-mb1-camp6-L14 $18,104: -3,072 over seeds [0]; reference sim agrees: True | 8 | cpu | caff803+dirty |
| `20261112-000038_minifab_demand_cpsat` | minifab_demand_cpsat | **SMOKE TEST (5 s budget), not a result.** CP-SAT found no schedule (UNKNOWN) | 18 | cpu | caff803+dirty |
| `20261112-000131_minifab_demand_check` | minifab_demand_check | ALTERNATING_92: cold gradient vs best rule fbfs-mb1-camp6-L14 $18,104: +407, +395, +431 over seeds [0, 1, 2]; reference sim agrees: True | 273 | cpu | caff803+dirty |
| `20261112-000604_minifab_demand_check` | minifab_demand_check | ALTERNATING_92: cold gradient vs best rule fbfs-mb1-camp6-L14 $18,088: +324, +101, +263 over seeds [0, 1, 2]; reference sim agrees: True | 273 | cpu | caff803+dirty |
| `20261112-001037_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=7, 1800s, hint best-rule: CP-SAT $18,387 (bound $19,499, gap 5.71%); gradient best $18,536 (96.0% of bound), best rule $18,104 (93.8%); CP-SAT beats gradient at Nones; sims agree True | 2173 | cpu | caff803+dirty |
| `20261112-004651_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=7, 600s, hint gradient: CP-SAT $18,675 (bound $19,468, gap 4.07%); gradient best $18,536 (95.4% of bound), best rule $18,104 (93.2%); CP-SAT beats gradient at 7s; sims agree True | 618 | cpu | caff803+dirty |
| `20261112-005710_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=10, 1800s, hint best-rule: CP-SAT $18,362 (bound $20,180, gap 9.01%); gradient best $18,412 (95.5% of bound), best rule $18,088 (93.8%); CP-SAT beats gradient at Nones; sims agree True | 2174 | cpu | caff803+dirty |
| `20261112-013325_minifab_demand_cpsat` | minifab_demand_cpsat | ALTERNATING_92 W=10, 600s, hint gradient: CP-SAT $18,606 (bound $21,522, gap 13.55%); gradient best $18,412 (94.9% of bound), best rule $18,088 (93.2%); CP-SAT beats gradient at 7s; sims agree True | 618 | cpu | caff803+dirty |
| `20261112-014452_minifab_gates` | minifab_gates | reference sim 54/54; tensor exact sim 47/47; differentiable sim 23/23; CP-SAT window model 114/114 | 495 | cpu | caff803+dirty |
| `20261112-015333_minifab_demand_check` | minifab_demand_check | ALTERNATING_92: cold gradient vs best rule fbfs-mb2-camp6-L14 $18,075: +523, +288, +323 over seeds [0, 1, 2]; reference sim agrees: True | 274 | cpu | caff803+dirty |
| `20261112-015807_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=14 rolling 14+14 shifts, 1800s, 8w: $18,332 (95.3% of bound); vs gradient best -265; vs best rule +257; agree True; load 8.87 | 1821 | cpu | caff803+dirty |
| `20261112-022829_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=14 rolling 14+28 shifts, 1800s, 8w: $18,226 (94.7% of bound); vs gradient best -371; vs best rule +151; agree True; load 9.01 | 1828 | cpu | caff803+dirty |
| `20261112-025858_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=14 rolling 7+28 shifts, 1800s, 8w: $18,220 (94.7% of bound); vs gradient best -377; vs best rule +145; agree True; load 8.94 | 1835 | cpu | caff803+dirty |
| `20261112-033200_minifab_lp_probe` | minifab_lp_probe | **SMOKE TEST (300-tick window; ceiling comparison meaningless; ran ~3 s beside rolling run s2_w16), not a result.** ALTERNATING_92 W=14: ceiling − LP = $17,986.18 = revenue_short $25,691.43, production_over_floor $-7,707.43, holding_wip_plus_fg $2.18, backorder $0.00 | 3 | cpu | caff803+dirty |
| `20261112-032948_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=14 rolling 14+14 shifts, 1800s, 16w: $18,244 (94.8% of bound); vs gradient best -354; vs best rule +169; agree True; load 16.79 | 1819 | cpu | caff803+dirty |
| `20261112-040008_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=14 rolling 14+14 shifts, 1800s, 8w linearization_level: 2: $18,323 (95.2% of bound); vs gradient best -275; vs best rule +248; agree True; load 9.37 | 1817 | cpu | caff803+dirty |
| `20261112-043026_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=14 rolling 14+14 shifts, 90s, 8w: $17,960 (93.3% of bound); vs gradient best -637; vs best rule -115; agree True; load 8.11 | 107 | cpu | caff803+dirty |
| `20261112-043214_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=14 rolling 14+14 shifts, 600s, 8w: $18,127 (94.2% of bound); vs gradient best -470; vs best rule +52; agree True; load 8.73 | 621 | cpu | caff803+dirty |
| `20261112-044235_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=7 rolling 14+14 shifts, 1800s, 8w: $16,053 (83.1% of bound); vs gradient best -2,483; vs best rule -2,051; agree True; load 9.02 | 1820 | cpu | caff803+dirty |
| `20261112-051256_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=10 rolling 14+14 shifts, 1800s, 8w: $16,097 (83.5% of bound); vs gradient best -2,315; vs best rule -1,991; agree True; load 8.96 | 1818 | cpu | caff803+dirty |
| `20261112-054715_minifab_lp_probe` | minifab_lp_probe | ALTERNATING_92 W=14: ceiling − LP = $119.68 = revenue_short $0.00, production_over_floor $-0.00, holding_wip_plus_fg $119.68, backorder $0.00 | 276 | cpu | caff803+dirty |
| `20261112-055151_minifab_lp_probe` | minifab_lp_probe | ALTERNATING_92 W=10: ceiling − LP = $119.70 = revenue_short $0.00, production_over_floor $-0.00, holding_wip_plus_fg $119.70, backorder $0.00 | 362 | cpu | caff803+dirty |
| `20261112-055754_minifab_lp_probe` | minifab_lp_probe | ALTERNATING_92 W=7: ceiling − LP = $119.73 = revenue_short $0.00, production_over_floor $0.00, holding_wip_plus_fg $119.73, backorder $0.00 | 354 | cpu | caff803+dirty |
| `20261112-060348_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=7 rolling 14+28 shifts, 1800s, 8w: $18,252 (94.5% of bound); vs gradient best -284; vs best rule +148; agree True; load 8.78 | 1826 | cpu | caff803+dirty |
| `20261112-063416_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=10 rolling 14+28 shifts, 1800s, 8w: $18,231 (94.5% of bound); vs gradient best -181; vs best rule +143; agree True; load 9.14 | 1827 | cpu | caff803+dirty |
| `20261112-070444_minifab_demand_rolling` | minifab_demand_rolling | ALTERNATING_92 W=7 rolling 14+14 shifts, 600s, 8w: $18,169 (94.1% of bound); vs gradient best -367; vs best rule +64; agree True; load 8.75 | 618 | cpu | caff803+dirty |
| `20261112-071521_minifab_rolling_anatomy` | minifab_rolling_anatomy | 12 rolling schedules replayed (0 mismatches); references at W = 7, 10, 14 | 2 | cpu | caff803+dirty |
| `20261112-105527_minifab_demand_check` | minifab_demand_check | PEAK_145: cold gradient vs best rule fbfs-mb1-camp6-L14-N36 $17,767: -3,471, -3,752 over seeds [0, 1]; reference sim agrees: True | 9 | cpu | caff803+dirty |
| `20261112-105537_minifab_demand_cpsat` | minifab_demand_cpsat | CP-SAT found no schedule (UNKNOWN) | 20 | cpu | caff803+dirty |
| `20261112-105558_minifab_demand_check` | minifab_demand_check | SHAPE_PPLL: cold gradient vs best rule fbfs-mb3-camp6-L0-N18 $16,657: -16,825, -18,232 over seeds [0, 1]; reference sim agrees: True | 10 | cpu | caff803+dirty |
| `20261112-105608_minifab_demand_cpsat` | minifab_demand_cpsat | CP-SAT found no schedule (UNKNOWN) | 20 | cpu | caff803+dirty |
| `20261112-105651_minifab_demand_cpsat` | minifab_demand_cpsat | PEAK_145 W=14, 60s, hint best-rule: CP-SAT $17,770 (bound $22,786, gap 22.01%); gradient best $14,296 (73.8% of bound), best rule $17,767 (91.7%); CP-SAT beats gradient best at 6s; sims agree True | 76 | cpu | caff803+dirty |
| `20261112-105808_minifab_demand_cpsat` | minifab_demand_cpsat | SHAPE_PPLL W=14, 60s, hint best-rule: CP-SAT $16,659 (bound $23,197, gap 28.19%); gradient best $-169 (-0.9% of bound), best rule $16,657 (86.0%); CP-SAT beats gradient best at 6s; sims agree True | 75 | cpu | caff803+dirty |
| `20261112-110433_minifab_campaign_check` | minifab_campaign_check | campaign check PASSED: random draws reproduce True; one opening state for 11 patterns True; earlier runs as expected True | 3 | cpu | caff803+dirty |
| `20261112-110121_minifab_demand_check` | minifab_demand_check | ALTERNATING_92: cold gradient vs best rule fbfs-mb2-camp6-L14 $18,075: +523, +288, +323, +542, +383, +490, +106, +495, +426, +320 over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; reference sim agrees: True | 884 | cpu | caff803+dirty |
