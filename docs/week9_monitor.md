# Week 9: monitor selection, local search and generalisation

Planned by Nathan (feature ablation, hill climbing vs. simulated annealing, hold-one-behaviour-out); code fixed and runs
completed on `fix/week9-monitor`. Tasks 1 to 3 use only the logged Week 7 data (`data/episodes/week7_data__*`, 720
episodes, seeds 2000-2059, blind fleet, no monitor), so they need no new simulation. Every monitor is selected as
Version 2 was: logistic regression fitted on the training seeds, tau (a quantile of the validation scores) and
`persist` chosen on validation as the highest detection rate with a robot-episode FPR of at most 5%, test split
reported once. Split seeds 0, 1 and 2 re-shuffle the same 60 episode seeds into 36/12/12; split 0 is the Version 2
split. Numbers are mean (std) over the three splits; the splits share episodes, so the std is a rough guide, not an
independent interval.

```
python scripts/week9_monitor.py --config configs/week9_monitor.yaml          # about 25 min, window tables cached in data/windows/
python scripts/week9_monitor.py --smoke                                      # about 1 min
```

Outputs in `results/summary/week9_monitor_*.csv`. Code: `monitor/ablation.py`, `monitor/search.py`,
`monitor/generalisation.py`; tests in `tests/test_monitor_week9.py`.

**Correctness check.** The `full`, split 0 row of `week9_monitor_ablation.csv` reproduces `week7_monitor_v2.csv` exactly:
tau 0.860, persist 4, window ROC-AUC 0.978, detection 1.00, FPR 0.042, TTD 91.7.

## Task 1: feature ablation and window length

Hypothesis: the monitor mostly detects "this robot is not doing delivery work". The work features are `deliveries` and
`unrequested_carried`.

| Feature set (window 20) | Features | Test detection | Test FPR | Test TTD | Window ROC-AUC |
|---|---|---|---|---|---|
| full (Version 2) | 12 | 0.997 (0.006) | 0.047 (0.010) | 89.8 (2.3) | 0.977 |
| drop_work_features | 10 | 0.990 (0.010) | 0.043 (0.005) | 102.3 (6.8) | 0.949 |
| only_work_features | 2 | 0.000 | 0.000 | 494.5 | 0.864 |
| no_aisle_blocking | 11 | 0.802 (0.018) | 0.049 (0.004) | 219.4 (19.6) | 0.933 |
| no_next_to_stalled | 11 | 0.997 (0.006) | 0.048 (0.004) | 115.6 (12.4) | 0.972 |
| no_unrequested_carried | 11 | 0.993 (0.006) | 0.040 (0.007) | 107.9 (4.1) | 0.962 |
| only_interaction (next_to_stalled, aisle_blocking) | 2 | 0.906 (0.000) | 0.057 (0.007) | 169.8 (13.3) | 0.871 |
| only_position / only_activity / only_path | 3-4 | 0.30 / 0.08 / 0.08 | under 0.05 | over 400 | 0.64 / 0.91 / 0.84 |

Every other leave-one-out set stays within 0.01 detection and 0.01 FPR of the full set (all rows in
`week9_monitor_ablation_summary.csv`).

- **The hypothesis is rejected.** Without the two work features the monitor still detects 99% of saboteurs within the
  FPR budget; it is about 12 steps slower. The work features alone separate windows reasonably (ROC-AUC 0.86) but cannot
  flag anyone at 5% robot-episode FPR, because honest robots also have long stretches without a delivery.
- **`aisle_blocking` is the feature the monitor depends on.** It is the only single removal that hurts: detection falls
  to 0.80 and TTD more than doubles. With `next_to_stalled`, it alone reaches 0.91 detection. The monitor is mainly a
  detector of "standing where other robots plan to go".
- **Window length** (all features, stride = window / 2): every length from 10 to 40 detects 99 to 100% within the budget
  (15 and 35 slightly exceed it on test, 0.056 and 0.053). Longer windows are faster to flag (TTD 78 to 85 at 25 to 40
  against 90 at 20) and have higher ROC-AUC (0.99 against 0.98), because a longer window needs fewer consecutive
  flagged windows (persist 2 to 3 against 4).

Single-feature training ROC-AUC (`week9_monitor_feature_auc.csv`): idle_ticks 0.89, aisle_blocking 0.85,
unrequested_carried 0.14 and path_efficiency 0.20 (both strong in the reversed direction: saboteurs do little of either).

## Task 2: hill climbing vs. simulated annealing

State: window length (10 to 40 in steps of 5) x threshold quantile (100 levels) x persist (1, 2, 3, 4, 6), 3,500 states.
Objective on the validation split of split 0, fixed before the run:
`J = detection - 20 * max(0, FPR - 0.05) - 0.001 * TTD`. Neighbours: adjacent window length, quantile index +-1 and +-5,
adjacent persist. Both methods get 150 objective calls per run, 20 seeded runs each; steepest-ascent hill climbing
restarts at a random state when stuck; annealing cools geometrically from T = 0.1 to 0.001. Exhaustive scoring of all
3,500 states is the benchmark (922 states are feasible).

| | Hill climbing | Simulated annealing |
|---|---|---|
| Best J, mean (std) | 0.846 (0.289) | 0.906 (0.023) |
| Best J, median | 0.907 | 0.909 |
| Gap to the optimum (0.921), mean | 0.076 | 0.016 |
| Runs within 0.01 of the optimum | 7 / 20 | 9 / 20 |
| Calls to get within 0.01, mean | 65 | 31 |
| Window lengths touched (model fits) | 6.3 | 4.7 |

- **Annealing is more reliable for the same budget.** The medians are close, but one hill-climbing run never reached a
  feasible state (J = -0.38, FPR 0.11): starting from a low quantile it spent the whole budget climbing a long ridge
  (each step scores up to 8 neighbours). Annealing reaches the optimum's neighbourhood in half the calls and fits fewer
  window lengths.
- **The optimum is only slightly better than Version 2.** The exhaustive best is window 35, tau 0.784, persist 3
  (validation J 0.921, against 0.906 for the best window-20, persist-4 state). On test it detects 1.00 with TTD 75.4
  against 91.7, but its FPR is 0.054, just over the budget. We keep window 20 for the closed loop: the gain is about
  16 steps of TTD and it does not hold the FPR budget on test.
- The landscape is small enough to score exhaustively (7 model fits, then cheap replays), so local search was not needed
  here; the comparison shows how the two methods behave, not that search was necessary.

## Task 3: hold-one-behaviour-out

For each behaviour b, every run of b is removed from training and validation; the monitor is fitted and tuned on the
rest and tested on the test seeds of b plus the saboteur-free runs. `seen` is the same test set scored by a monitor
trained on all behaviours.

| Held-out behaviour | Detection, held out | Detection, seen | TTD held out / seen | FPR held out |
|---|---|---|---|---|
| shelf_squatter | 1.00 (0.00) | 1.00 | 82 / 74 | 0.069 |
| goal_blocker | 0.75 (0.30) | 1.00 | 235 / 54 | 0.035 |
| corridor_parker | 0.44 (0.35) | 0.99 | 388 / 112 | 0.034 |
| shelf_hider | 0.07 (0.06) | 1.00 | 473 / 120 | 0.019 |

- **The monitor does not generalise to a behaviour it has not seen**, except shelf_squatter, whose parking looks like
  the others'. shelf_hider is almost never caught when held out: it is the one behaviour that keeps carrying shelves
  and moving, the opposite of what the other three teach the monitor. Window ROC-AUC stays high (0.80 to 0.96), so the
  scores still rank the new saboteur above honest robots; the threshold, tuned on the other behaviours, is what misses it.
- The large spread over splits (0.30 to 0.35 for goal_blocker and corridor_parker) means these are rough estimates.
- For the report: the closed-loop results assume the monitor has seen every behaviour. A new saboteur strategy would
  need new labelled data.

## Limitations

- Tasks 1 to 3 are offline: they use windows of the blind fleet's logs. Closed-loop effects are measured in Task 4.
- 12 test seeds per split, and the three splits reuse the same 60 seeds.
