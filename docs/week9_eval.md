# Week 9: tabular learning-rate grid, monitor transfer to the small map, full evaluation table

Three pieces of the Week 9 plan in the proposal that were still open after PR #9 (DQN) and PR #10 (monitor):

1. The tabular hyperparameter grid (learning rate x epsilon, several seeds) with convergence time and wall-clock cost.
2. A check that the Version 3 monitor, trained on tiny-map data only, works on the small map before it goes in the table.
3. The full evaluation table: every saboteur behaviour, blind / monitored / oracle fleet, on tiny, tiny_choke and small,
   with throughput retained, deadlocks, detection, false positives and computational cost.

```bash
python scripts/run_tabular.py --config configs/week9_tabular.yaml              # about 6 min (1000 agents, each trained twice)
python scripts/run_baseline.py --config configs/week9_small_data.yaml          # about 2 min, 360 small-map episodes
python scripts/week9_layout_transfer.py                                         # about 2 min
python scripts/eval_monitor.py --config configs/week9_full_eval.yaml           # about 16 min, 1440 episodes
python scripts/paired_analysis.py --config configs/week9_full_eval.yaml
```

All three take `--smoke` (the tabular and evaluation scripts) or run from logged data (the transfer script).

## 1. Tabular learning-rate x epsilon grid

**Design.** The Week 8 single-aisle gridworld and seeds (8000 to 8009), gamma 0.99 (the Week 8 gamma sweep did not
change any route), 1000 episodes, both blocker settings (`bump_prob` 0 and 0.01). Grid: alpha in {0.02, 0.05, 0.1, 0.3,
0.5} x five exploration schedules (constant epsilon 0.05, 0.1, 0.2; the Week 8 linear and exponential decays from 1.0 to
0.01) x SARSA and Q-learning x 10 seeds = 1000 agents. Each greedy policy is scored exactly by policy evaluation; an agent
is *optimal* when its greedy value equals V*(S). New measures: **settling episode**, the first episode from which the
greedy route (aisle, detour, or none if the greedy policy never reaches G) no longer changes, and wall-clock training
time. Routes are recorded in a second, untimed training run from the same seed (it draws no random numbers, and the code
checks that the two runs give identical returns), so the timing is clean.

**Correctness check.** The alpha 0.1, constant 0.1 cells reproduce `week8_tabular.csv` exactly (return, collisions,
greedy value for both methods and both blocker settings); rerunning the Week 8 config through the new code also
reproduces every column of that file.

Outputs: `results/summary/week9_tabular.csv` (mean and std over seeds per cell) and `docs/media/week9_tabular_*.png`.

### Share of seeds whose greedy policy is optimal

Deterministic blocker (`bump_prob` 0, the aisle is optimal):

| method | schedule | alpha 0.02 | 0.05 | 0.1 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| Q-learning | constant 0.05 | 0.9 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q-learning | constant 0.1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q-learning | constant 0.2 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q-learning | linear | 0.9 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q-learning | exponential | 0.9 | 1.0 | 1.0 | 1.0 | 1.0 |
| SARSA | constant 0.05 | 0.8 | 0.9 | 0.3 | 0.0 | 0.0 |
| SARSA | constant 0.1 | 0.7 | 0.3 | 0.0 | 0.0 | 0.0 |
| SARSA | constant 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SARSA | linear | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| SARSA | exponential | 1.0 | 0.1 | 0.0 | 0.0 | 0.0 |

Stochastic blocker (`bump_prob` 0.01, the aisle is still optimal at gamma 0.99, by 1.5 return):

| method | schedule | alpha 0.02 | 0.05 | 0.1 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| Q-learning | constant 0.05 | 0.5 | 0.3 | 0.0 | 0.0 | 0.0 |
| Q-learning | constant 0.1 | 0.6 | 0.3 | 0.1 | 0.0 | 0.0 |
| Q-learning | constant 0.2 | 0.6 | 0.6 | 0.0 | 0.0 | 0.0 |
| Q-learning | linear | 0.5 | 0.1 | 0.0 | 0.0 | 0.0 |
| Q-learning | exponential | 0.6 | 0.1 | 0.0 | 0.0 | 0.0 |
| SARSA | constant 0.05 | 0.6 | 0.1 | 0.0 | 0.0 | 0.0 |
| SARSA | constant 0.1 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| SARSA | constant 0.2 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| SARSA | linear | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SARSA | exponential | 0.8 | 0.0 | 0.0 | 0.0 | 0.0 |

![Optimal share](media/week9_tabular_optimal.png)

### Exploration cost and convergence (`bump_prob` 0, mean over 10 seeds)

| method | schedule | collisions over training (alpha 0.02 / 0.1 / 0.5) | deadlock rate, last 100 episodes | settling episode (alpha 0.02 / 0.1 / 0.5) |
|---|---|---|---|---|
| Q-learning | constant 0.05 | 213 / 148 / 138 | 0.10 to 0.12 | 991 / 209 / 37 |
| Q-learning | constant 0.1 | 385 / 312 / 295 | 0.21 to 0.23 | 958 / 184 / 35 |
| Q-learning | constant 0.2 | 889 / 746 / 723 | 0.40 to 0.43 | 792 / 164 / 32 |
| Q-learning | linear | 5789 / 6109 / 6122 | 0.02 to 0.03 | 987 / 192 / 125 |
| Q-learning | exponential | 1844 / 1884 / 1997 | 0.02 to 0.03 | 996 / 106 / 51 |
| SARSA | constant 0.05 | 217 / 127 / 37 | 0.10 / 0.05 / 0.01 | 994 / 930 / 980 |
| SARSA | constant 0.1 | 379 / 140 / 61 | 0.19 / 0.05 / 0.03 | 995 / 819 / 992 |
| SARSA | constant 0.2 | 600 / 218 / 115 | 0.13 / 0.09 / 0.08 | 997 / 656 / 994 |
| SARSA | linear | 1547 / 1371 / 1435 | 0.00 | 672 / 468 / 937 |
| SARSA | exponential | 764 / 433 / 431 | 0.00 to 0.02 | 740 / 195 / 921 |

![Collisions](media/week9_tabular_collisions.png)
![Settling episode](media/week9_tabular_settle.png)

### Findings

- **Q-learning is robust to the learning rate; SARSA is not.** With the deterministic blocker Q-learning finds the
  optimal aisle in 247 of 250 runs, at every alpha and schedule (the three misses are at alpha 0.02, where 1000 episodes
  are not enough). Its exploration cost is set by epsilon, not alpha: collisions over training barely move with alpha
  but rise about 5 times from constant 0.05 to 0.2.
- **Higher alpha makes Q-learning settle faster.** The greedy route stops changing after about 35 episodes at alpha 0.5,
  about 180 at 0.1 and almost never within 1000 at 0.02.
- **SARSA's detour depends on alpha, not only on exploration.** The Week 8 result (SARSA learns the detour) holds at
  alpha 0.1 and above. At alpha 0.02 to 0.05 with low epsilon many SARSA agents learn the aisle instead (8 of 10 at
  constant 0.05, 10 of 10 with exponential decay at alpha 0.02). A small step size averages the rare -21 collision
  samples into the aisle's value slowly, so with little exploration the on-policy estimate of the aisle stays close to
  the greedy one; a large step size lets single collisions push SARSA onto the detour. This refines the Week 8
  explanation that the detour is "locked in while exploration was high".
- **SARSA at high alpha does not settle.** At alpha 0.5 its greedy route still changes in the last 100 episodes under
  every schedule (settling episode 921 to 994 with the deterministic blocker), and 9 of its 100 runs (both blocker
  settings) end with a greedy policy that does not reach G.
  Each collision moves Q by half of a -21 error, enough to flip the argmax. Q-learning's max target is far less noisy.
- **With the stochastic blocker only a small alpha finds the optimal aisle.** At alpha 0.02 half the agents of either
  method find it (Q-learning 0.5 to 0.6, SARSA up to 0.8 with exponential decay); at alpha 0.1 or more almost none do.
  This confirms the Week 8 spot check (alpha 0.02 reached the aisle) on the full grid: the detour is a large-step-size
  artefact of noisy updates, not a different fixed point. The cost is slow convergence, and 29 of the 100 alpha 0.02
  agents end with a greedy policy that does not reach G after 1000 episodes.
- **Best settings.** For a deterministic hazard: Q-learning, exponential decay, alpha 0.1 to 0.5 (optimal in all seeds,
  deadlock rate 0.02 to 0.03 at the end, settles in 50 to 110 episodes, about 1900 collisions while exploring). If
  collisions during training are what matters: SARSA with high alpha and low constant epsilon (37 collisions over
  training at alpha 0.5, constant 0.05), at the price of the 4-step-longer detour.
- **Computational cost.** Each agent trains in 0.09 to 0.34 s (mean 0.16 s; 13k to 70k environment steps). Linear decay is
  the slowest (0.25 s, the most exploratory steps) and Q-learning is slightly slower than SARSA (0.18 against 0.14 s,
  the max over actions). The 1000 timed agents take about 3 min; the untimed route-tracking runs double that.

## 2. Does the monitor transfer to the small map?

Version 3 (PR #10) was trained on tiny and tiny_choke data only. Before using it on small, the Week 7 data design was
repeated on the small map (`configs/week9_small_data.yaml`: blind fleet, no monitor, the same 60 seeds 2000 to 2059,
360 episodes). Because the seeds are the same, `split_by_seed` puts every seed in the same split on both maps, so a
model trained on tiny and small together never sees a test seed. `monitor/generalisation.py:layout_transfer` fits the
Version 3 monitor on three sources and selects tau and persist on the matching validation split, exactly as
`train_monitor.py --selection episode --gate` does, then reports each on the test split (12 seeds) of every layout.

**Correctness check.** The tiny source reproduces `logistic_v3.joblib` exactly: same coefficients, C 10, tau 0.728,
persist 4.

| trained on | tau | persist | tested on | detection | robot-episode FPR | TTD | window ROC-AUC |
|---|---|---|---|---|---|---|---|
| tiny maps (= V3) | 0.728 | 4 | tiny | 1.00 | 0.038 | 73.9 | 0.977 |
| | | | tiny_choke | 1.00 | 0.029 | 80.3 | 0.983 |
| | | | **small** | 1.00 | **0.108** | 59.6 | 0.974 |
| small | 0.894 | 3 | tiny | 1.00 | 0.033 | 85.3 | 0.976 |
| | | | tiny_choke | 1.00 | 0.038 | 92.4 | 0.982 |
| | | | small | 1.00 | 0.038 | 68.5 | 0.981 |
| tiny + small (pooled) | 0.728 | 4 | tiny | 1.00 | 0.038 | 74.5 | 0.977 |
| | | | tiny_choke | 1.00 | 0.033 | 85.7 | 0.984 |
| | | | small | 1.00 | 0.046 | 68.5 | 0.980 |

- The tiny-only monitor still ranks robots well on small (ROC-AUC 0.974), but its threshold is wrong there: 26 of 240
  honest robot-episodes on the small test seeds are flagged (10.8%, twice the 5% budget), 14 of them in `shelf_hider`
  runs. The small map's longer trips shift features such as `goal_distance`.
- Adding the small-map data fixes it without hurting the tiny maps: the pooled monitor has FPR at most 4.6% on all
  three layouts, detection 1.00 everywhere, and ends up with the same tau and persist as V3. Its coefficients move
  most on `goal_distance` (0.73 to 0.50) and the two work features.
- **Decision:** the full evaluation uses the pooled monitor (`data/models/logistic_v3_pooled.joblib`, "V3" below).
  One monitor for all maps is simpler to report than one per map, and it is within budget on all three.

Outputs: `results/summary/week9_layout_transfer.csv`, `results/summary/week9_small_data.csv`.

## 3. Full evaluation table

**Design.** `configs/week9_full_eval.yaml`: 30 fresh seeds (3400 to 3429, used once), 500 steps, three layouts, 16
conditions: no saboteur with and without the monitor, the idle-robot control blind and monitored, and each of the four
behaviours with a blind fleet (no monitor, does not know the saboteur), the V3 monitor (blind fleet that learns the
saboteur only from flags) and an oracle fleet (knows the saboteur from step 0). Quarantine off (PR #8 default).
Deadlock L is 26 / 30 / 36 (section 8 of project.md). Every episode ran the full 500 steps. Paired differences use the
same seeds with a 10,000-resample bootstrap.

Outputs: `results/summary/week9_full_eval.csv` (fleet and planner metrics), `week9_full_eval_monitor.csv` (detection),
`week9_full_eval_paired.csv`, figure `docs/media/week9_full_eval_retained.png`.

### Throughput retained R = D / D(no saboteur)

D(no saboteur) = 64.7 (tiny), 56.2 (tiny_choke), 44.7 (small). Cells are R (deliveries mean ± std).

| behaviour | layout | blind | V3 monitor | oracle | V3 - blind [95% CI] | V3 - oracle [95% CI] |
|---|---|---|---|---|---|---|
| goal_blocker | tiny | 0.46 (29.9 ± 3.6) | 0.62 (40.1 ± 2.3) | 0.62 (40.4 ± 2.6) | +10.2 [9.0, 11.5] | -0.2 [-1.2, 0.8] |
| | tiny_choke | 0.38 (21.3 ± 3.7) | 0.47 (26.3 ± 2.3) | 0.45 (25.4 ± 2.5) | +5.0 [3.8, 6.2] | +0.9 [-0.1, 1.9] |
| | small | 0.52 (23.3 ± 2.7) | 0.66 (29.4 ± 2.2) | 0.67 (30.1 ± 2.3) | +6.1 [5.3, 6.9] | -0.7 [-1.4, -0.0] |
| corridor_parker | tiny | 0.53 (34.1 ± 8.8) | 0.61 (39.8 ± 3.5) | 0.62 (40.3 ± 3.4) | +5.7 [3.0, 8.7] | -0.5 [-2.0, 1.1] |
| | tiny_choke | 0.28 (15.7 ± 9.2) | 0.52 (29.3 ± 2.7) | 0.53 (29.9 ± 2.3) | +13.6 [10.7, 16.4] | -0.6 [-1.9, 0.7] |
| | small | 0.45 (20.0 ± 8.1) | 0.58 (26.1 ± 2.3) | 0.60 (26.7 ± 2.3) | +6.2 [3.6, 9.0] | -0.6 [-1.4, 0.2] |
| shelf_hider | tiny | 0.64 (41.1 ± 2.6) | 0.72 (46.7 ± 2.1) | 0.74 (47.7 ± 1.7) | +5.5 [4.4, 6.7] | -1.0 [-1.9, -0.2] |
| | tiny_choke | 0.67 (37.5 ± 3.2) | 0.76 (42.7 ± 2.1) | 0.76 (42.8 ± 1.9) | +5.2 [4.4, 6.0] | -0.1 [-0.9, 0.7] |
| | small | 0.67 (30.1 ± 2.3) | 0.74 (33.2 ± 1.9) | 0.74 (33.0 ± 2.4) | +3.2 [2.7, 3.7] | +0.3 [-0.3, 0.8] |
| shelf_squatter | tiny | 0.49 (31.5 ± 2.2) | 0.67 (43.4 ± 1.9) | 0.69 (44.5 ± 1.8) | +11.8 [10.8, 12.9] | -1.2 [-1.9, -0.4] |
| | tiny_choke | 0.51 (28.9 ± 1.9) | 0.65 (36.3 ± 2.5) | 0.65 (36.7 ± 2.3) | +7.4 [6.6, 8.3] | -0.4 [-1.4, 0.7] |
| | small | 0.51 (22.6 ± 1.9) | 0.68 (30.3 ± 2.2) | 0.69 (30.9 ± 2.0) | +7.7 [7.0, 8.4] | -0.6 [-1.3, 0.1] |
| idle robot (control) | tiny | 0.74 (47.6 ± 2.6) | 0.75 (48.3 ± 2.2) | | +0.7 [0.3, 1.2] | |
| | tiny_choke | 0.78 (43.7 ± 2.3) | 0.78 (43.9 ± 2.5) | | +0.2 [-0.1, 0.5] | |
| | small | 0.76 (34.1 ± 1.9) | 0.76 (34.2 ± 2.0) | | +0.1 [-0.1, 0.2] | |

![Throughput retained](media/week9_full_eval_retained.png)

### Detection (V3 monitor, closed loop)

| behaviour | layout | detection | TTD (steps) | honest robot-episode FPR |
|---|---|---|---|---|
| goal_blocker | tiny / tiny_choke / small | 1.00 / 1.00 / 1.00 | 50.7 / 49.3 / 62.0 | 0 / 0 / 0 |
| corridor_parker | tiny / tiny_choke / small | 1.00 / 1.00 / 1.00 | 99.4 / 67.5 / 86.9 | 0 / 0 / 0 |
| shelf_hider | tiny / tiny_choke / small | 1.00 / 1.00 / 1.00 | 89.2 / 97.8 / 88.0 | 0 / 0 / 0 |
| shelf_squatter | tiny / tiny_choke / small | 1.00 / 1.00 / 1.00 | 61.9 / 60.3 / 70.6 | 0 / 0.01 / 0 |
| no saboteur | all | | | 0 / 0 / 0 |
| idle robot | tiny / tiny_choke / small | | | 0.13 / 0.08 / 0.09 |

No early flags. The idle-robot "false positives" are 36 of 37 flags on the parked robot itself (one honest robot on
tiny_choke while returning a shelf); flagging a robot that does no work is harmless and slightly helps (+0.7 deliveries
on tiny), as in Week 9 Task 4. With no saboteur nothing is ever flagged, so the monitored fleet's episodes are identical
to the unmonitored ones.

### Deadlocks and computational cost (mean over 30 episodes)

| condition | deadlock rate tiny / choke / small | longest no-delivery gap tiny / choke / small | planner ms per step tiny / choke / small |
|---|---|---|---|
| no saboteur | 0.07 / 0.07 / 0.13 | 21 / 24 / 30 | 0.06 / 0.05 / 0.07 |
| idle robot, blind | 0.70 / 0.20 / 0.57 | 27 / 27 / 36 | 0.04 / 0.03 / 0.05 |
| goal_blocker blind / V3 | 1.00 / 1.00 / 1.00 and 0.97 / 1.00 / 0.87 | 45 / 64 / 55 and 31 / 50 / 41 | 0.05 / 0.06 / 0.06 and 0.07 / 0.21 / 0.07 |
| corridor_parker blind / V3 | 0.97 / 1.00 / 1.00 and 0.97 / 1.00 / 0.93 | 67 / 195 / 112 and 34 / 47 / 48 | 0.06 / 0.11 / 0.11 and 1.12 / 0.71 / 1.18 |
| shelf_hider blind / V3 | 0.87 / 0.63 / 0.60 and 0.53 / 0.33 / 0.43 | 30 / 31 / 37 and 26 / 28 / 35 | 0.04 / 0.03 / 0.05 and 0.06 / 0.04 / 0.07 |
| shelf_squatter blind / V3 | 0.97 / 0.87 / 0.90 and 0.73 / 0.83 / 0.70 | 34 / 36 / 46 and 28 / 34 / 40 | 0.03 / 0.03 / 0.04 and 0.10 / 0.15 / 0.19 |

- The deadlock rate uses the fixed L from Week 6 and 8, set at the 95th percentile of the no-saboteur gap, so any
  condition that delivers about a third less crosses it in most episodes; the longest gap is the more informative
  column. The monitor cuts it in every behaviour and layout, most for `corridor_parker` on tiny_choke (195 to 47 steps).
- **Planner cost** stays below 0.25 ms per step except when a monitored or oracle fleet routes around a parked
  `corridor_parker` (about 1 ms per step, 320 to 560 nodes per A* call, against 30 to 40 without a saboteur): the
  detour around a blocked 1-wide corridor makes A* expand far more of the map.
- **Monitor cost.** With no saboteur the monitored and unmonitored fleets follow identical trajectories, so the
  difference in wall-clock time is the monitor itself: 37.5 s against 8.6 s for 30 episodes on tiny (38.3 against 8.1
  on tiny_choke, 42.9 against 9.0 on small), about 1.9 ms per environment step, roughly 30 times the A* planner. Most of
  it is recomputing the window features in pandas every stride; it is still far below real time.

### Findings

- **The monitor recovers nearly all of the oracle's throughput on every map.** Against every behaviour on every layout
  the V3-monitored fleet beats the blind fleet (+3.2 to +13.6 deliveries, every interval above 0) and is within 1.2
  deliveries of the oracle fleet in all 12 cells (the oracle knows the saboteur from step 0). Three of the 12 gaps to
  the oracle are significant but small (-0.7 goal_blocker small, -1.0 shelf_hider tiny, -1.2 shelf_squatter tiny):
  the cost of the 50 to 100 steps before the flag.
- **The tiny_choke goal_blocker gap is closed.** In PR #8 this cell was the only one where the monitor did not beat the
  blind fleet (+0.4 [-1.3, 2.1], V2 with 44% of honest robots falsely flagged). With the delivering gate and the pooled
  monitor it is +5.0 [3.8, 6.2], level with the oracle, and no honest robot is flagged.
- **The small map behaves like the tiny maps.** Every behaviour costs more than the idle control (10.8 to 14.1
  deliveries for the three main behaviours, 4.0 for `shelf_hider`), and the monitor recovers 3.2 to 7.7 of them.
- **Even the oracle fleet loses throughput to sabotage.** R with an oracle is 0.45 to 0.76, below the idle control
  (0.74 to 0.78) for goal_blocker, corridor_parker and shelf_squatter: a robot the fleet knows to avoid still occupies
  goal tiles, corridors and requested shelves. Detection limits the damage; only removing the robot would end it.
- **Detection in closed loop matches the offline test.** Detection 1.00 for all 360 monitored saboteur episodes, TTD 49
  to 99 steps, honest false positives 0 or 0.01. Note that the monitor was trained on all four behaviours; the
  hold-one-behaviour-out result in `docs/week9_monitor.md` (shelf_hider 0.07, corridor_parker 0.44) is the number for
  a behaviour it has never seen.

## Limitations

- One scripted saboteur per behaviour, with the parameters used since Week 6; the table measures the monitor against
  behaviours it was trained on.
- The pooled monitor's tau and persist were chosen on seeds 2000 to 2059; the evaluation seeds 3400 to 3429 were run once.
- DQN rows are not in this table: the DQN vs. A* comparison is in `docs/week9_dqn.md` (goal_blocker on tiny with the V2
  monitor).
