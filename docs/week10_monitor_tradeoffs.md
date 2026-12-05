# Week 10: monitor trade-offs, sabotage frequency and type, near-collisions

Added for the final report after TA feedback: (1) add an ROC curve and a TTD-vs-FPR curve to understand the trade-offs;
(2) consider how scaling the frequency of sabotage up or down, and changing its type, affects the classifier and
feature selection. The near-collision count closes a promise in the proposal's Ethics section.

The code is in `monitor/tradeoffs.py`, `eval/metrics.py` (`blocked_moves`) and `viz/plots.py`. The scripts are
`scripts/week10_monitor_tradeoffs.py` and `scripts/week10_blocked_moves.py`, and the data configs are
`configs/week10_camo{0,50,80}.yaml`. Every number below comes from `results/summary/week10_*.csv` and
`week9_full_eval_blocked*.csv`.

## Summary

- **Trade-off curves.** The monitor is the pooled V3 (tau 0.728, persist 4), evaluated on the 12 held-out test seeds of
  the tiny and small monitor data. Its window ROC-AUC is 0.983, ranging from 0.971 (shelf_hider) to 0.993
  (shelf_squatter). Persistence is what makes a low robot-episode FPR possible. At the chosen tau, persist 1 flags 41.8%
  of honest robot-episodes, persist 2 16.0%, persist 4 3.9% and persist 6 1.1%. The cost is time: mean TTD is 25, 39,
  76 and 112 steps. Detection is 1.00 for persist 1 to 4 and 0.99 for persist 6.
- **Frequency.** More camouflage (the saboteur acts honestly more often) makes the fixed monitor slower but not blind.
  Detection stays at 1.00 from camouflage 0 to 0.8, window AUC falls from 0.987 to 0.949, and mean TTD rises from 67 to
  86 steps. Honest FPR is 3.9% at 0 and 0.2, and 5.6% and 5.0% at 0.5 and 0.8, at or just above the 5% budget.
  Retraining at each level changes little (TTD 56 to 81). Feature selection shifts with frequency, though. When
  sabotage is constant, activity features alone nearly match the full model. When it is rare, the interaction features
  (aisle blocking, next to a stalled robot) are what still catch it.
- **Type.** Each behaviour is exposed by different features. shelf_squatter is caught by interaction features alone
  and not at all by activity or path features alone. shelf_hider is the reverse: activity features alone detect it
  faster than the full model. Models trained on one behaviour detect it faster than the pooled model (goal_blocker TTD
  15 vs 52), but they would need to know the behaviour in advance.
- **Near-collisions.** Against every behaviour, the monitored fleet makes 4 to 23 fewer blocked moves per 100
  robot-steps than the blind fleet. It stays 0.5 to 1.9 above the oracle fleet. Rerouting does not trade safety for
  throughput.
- **The camouflage "cover" step is itself harmful** (driving to the nearest requested shelf is close to squatting), and
  it is not labelled as sabotage. This is a limitation of the scripted saboteur, described below.

## 1. ROC and TTD-vs-FPR curves

Setup: test split (seed split 0, 12 seeds) of `week7_data` (tiny, tiny_choke) and `week9_small_data` (small). The
pooled V3 monitor was trained on the train split and its tau and persist were chosen on the validation split, so these
seeds were never used for any choice. That gives 6,912 saboteur windows and 34,560 honest windows.

![ROC curves](media/week10_roc.png)

ROC negatives are all honest windows. The left panel's positives are every window of the saboteur; the right panel's
are the windows that contain at least one sabotage-active step. The two panels nearly coincide, because at camouflage
0.2 the saboteur is active in 94% of its windows (6,513 of 6,912; shelf_hider 1,372 of 1,728). Window ROC-AUC
(`week10_roc_auc.csv`):

| behaviour | every saboteur window | sabotage-active windows |
|---|---:|---:|
| all | 0.983 | 0.984 |
| goal_blocker | 0.989 | 0.990 |
| corridor_parker | 0.981 | 0.982 |
| shelf_squatter | 0.993 | 0.993 |
| shelf_hider | 0.971 | 0.969 |

On a log FPR axis the behaviours separate. At a window FPR of 1%, the monitor catches 89% of shelf_squatter and 80%
of goal_blocker windows, but only 51% of corridor_parker and 50% of shelf_hider windows. At 0.1% it catches 11% to 29%.
A single window is never enough on its own, which is why the persistence rule exists.

![TTD vs FPR](media/week10_ttd_fpr.png)

The tau sweep covers 200 quantiles of the test scores plus the chosen tau, for persist 1, 2, 4 and 6
(`week10_ttd_fpr.csv`). FPR is the share of honest robot-episodes flagged at least once. TTD counts a never-flagged
saboteur as the rest of the episode.

| persist (tau 0.728) | honest robot-episode FPR | detection rate | mean TTD |
|---|---:|---:|---:|
| 1 | 0.418 | 1.000 | 25.4 |
| 2 | 0.160 | 1.000 | 38.9 |
| **4 (chosen)** | **0.039** | **1.000** | **76.3** |
| 6 | 0.011 | 0.986 | 111.8 |

- Under the 5% budget, persist 2 to 6 reach detection 1.0 and persist 1 reaches 0.965. A looser budget buys speed:
  the best TTD at 5% FPR is 69 steps, at 10% it is 47 and at 20% it is 35 (`week10_ttd_fpr.csv`).
- Persist 1 is the Version 1 failure mode. With a single window, catching the saboteur quickly means flagging many
  honest robots.
- At the chosen point's FPR (3.9%), persist 4 gives the lowest TTD of the four persistence values: 76 steps, against
  82 for persist 2, 89 for persist 6 and 113 for persist 1.
- Per behaviour (right panel, persist 4): goal_blocker is caught fastest, shelf_hider slowest.

## 2. Sabotage frequency (camouflage)

`camouflage` is the per-step probability that the saboteur takes a cover action instead of its behaviour (only while
it is not carrying a shelf). The Week 7 to 9 data used 0.2. New data at 0, 0.5 and 0.8 uses the Week 7 design (blind
fleet, no monitor, tiny / tiny_choke / small, seeds 2000-2059), so the seed split is identical. It covers the four
saboteur behaviours only, 720 episodes per level. The no-saboteur and idle-robot runs never read `camouflage`, so the
0.2 runs supply them at every level.

**Harm.** Mean deliveries per episode, blind fleet:

| behaviour | layout | 0.0 | 0.2 | 0.5 | 0.8 |
|---|---|---:|---:|---:|---:|
| goal_blocker | tiny / tiny_choke / small | 26.4 / 15.0 / 20.6 | 29.5 / 21.4 / 22.8 | 37.0 / 28.8 / 27.7 | 41.0 / 32.0 / 29.4 |
| corridor_parker | tiny / tiny_choke / small | 21.0 / 10.8 / 14.3 | 34.7 / 19.0 / 20.8 | 37.1 / 21.6 / 23.0 | 36.0 / 25.2 / 25.1 |
| shelf_hider | tiny / tiny_choke / small | 42.2 / 39.2 / 29.9 | 41.0 / 37.9 / 29.2 | 39.1 / 36.8 / 28.6 | 36.2 / 34.0 / 25.9 |
| shelf_squatter | tiny / tiny_choke / small | 31.2 / 29.4 / 22.4 | 31.5 / 29.1 / 22.6 | 31.4 / 29.2 / 22.6 | 31.7 / 28.9 / 22.7 |

For reference, no saboteur delivers 64.0 / 56.1 / 44.9 and the idle robot 47.3 / 43.7 / 33.9. The blockers do less
harm as they camouflage more. shelf_hider does *more* harm, and shelf_squatter is unchanged. The cover action drives to
the nearest requested shelf, which is almost what shelf_squatter does anyway. For shelf_hider it replaces mild hiding
with squatting-like blocking. Cover steps are not labelled `sabotage_active`, so this harm does not count towards TTD.

![frequency](media/week10_frequency.png)

**Fixed monitor** (pooled V3, trained at 0.2), test split at each level (`week10_frequency_fixed.csv`):

| camouflage | window AUC | recall, active windows | detection | mean TTD | honest FPR |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.987 | 0.891 | 1.000 | 66.9 | 0.039 |
| 0.2 | 0.980 | 0.872 | 1.000 | 76.3 | 0.039 |
| 0.5 | 0.969 | 0.830 | 1.000 | 80.9 | 0.056 |
| 0.8 | 0.949 | 0.788 | 1.000 | 86.0 | 0.050 |

- goal_blocker suffers most: TTD rises from 48 to 104 and active-window recall falls from 0.96 to 0.62.
  shelf_squatter barely changes, for the reason given above.
- shelf_hider's TTD is not monotone (84, 110, 82, 76). There are 36 shelf_hider episodes per level, so differences of
  this size are within noise.
- At 0.5 and 0.8 the honest FPR reaches or slightly exceeds the 5% budget. A monitor deployed against a stealthier
  saboteur would need its threshold re-checked.

**Retrained monitor** at each level (V3 recipe, same split; `week10_frequency_retrained.csv`, row `full`): TTD 56, 76,
81 and 78; FPR 4.2%, 3.9%, 4.9% and 4.3%; detection 1.00 at every level. Retraining recovers a few steps at the
extremes but gives no large gain. Its active-window recall at 0.5 is 0.51, because selection picked tau 0.977 with
persist 2. The selection rule maximises robot-episode detection, not window recall, and it still detects every
saboteur.

**Feature selection vs frequency.** Feature-group ablation, retrained at each level. Each cell shows detection rate,
then mean TTD.

| features | 0.0 | 0.2 | 0.5 | 0.8 |
|---|---|---|---|---|
| full | 1.00, 56 | 1.00, 76 | 1.00, 81 | 1.00, 78 |
| only activity | 1.00, 63 | 0.96, 127 | 0.80, 199 | 0.85, 164 |
| only interaction | 0.90, 153 | 0.92, 167 | 0.94, 177 | 0.95, 153 |
| only path | 0.01, 492 | 0.58, 279 | 0.51, 307 | 0.63, 261 |
| only position | 0.38, 345 | 0.40, 351 | 0.31, 386 | 0.51, 310 |
| no interaction | 1.00, 53 | 0.94, 122 | 0.70, 205 | 0.78, 210 |
| no activity | 1.00, 102 | 0.99, 116 | 1.00, 109 | 1.00, 89 |

As sabotage becomes rarer, the activity features (deliveries, idle ticks, shelves carried) lose power and the
interaction features (aisle blocking, next to a stalled robot) keep theirs. Without interaction features, detection
drops to 0.70 at camouflage 0.5; without activity features it stays at 1.00. Position features alone never pass 0.51
detection. The coefficients (`week10_frequency_coefficients.png`) keep their signs, while the weight on
`unrequested_carried` shrinks from -52.7 to -34.3.

## 3. Sabotage type

One monitor per behaviour, trained on that behaviour's runs plus the saboteur-free runs and tested the same way
(`week10_behaviour_models.csv`, `week10_behaviour_coefficients.csv`). The heatmap's colours are clipped at the 90th
percentile of |coefficient|; the printed values are exact.

![coefficients per behaviour](media/week10_behaviour_coefficients.png)

| behaviour | full | only activity | only interaction | only path | only position |
|---|---|---|---|---|---|
| goal_blocker | 1.00, 15 | 1.00, 47 | 1.00, 70 | 1.00, 82 | 1.00, 46 |
| corridor_parker | 1.00, 28 | 1.00, 64 | 0.94, 164 | 0.97, 138 | 0.97, 133 |
| shelf_squatter | 1.00, 50 | 0.00, 500 | 1.00, 79 | 0.00, 500 | 0.42, 319 |
| shelf_hider | 1.00, 61 | 1.00, 33 | 0.81, 258 | 0.06, 474 | 0.92, 196 |

(Each cell shows detection rate, then mean TTD.)

- **shelf_squatter** looks busy by activity measures but sits where honest robots need to go. Interaction features
  alone catch it in every episode, while activity or path features alone catch it in none.
- **shelf_hider** carries shelves that nobody asked for. Activity features alone detect it faster than the full model
  (33 vs 61 steps); interaction features alone are weak (AUC 0.65).
- **goal_blocker** is exposed by every group; the specialised full model detects it in 15 steps.
- Specialised models are faster than the pooled V3 monitor (pooled TTD: goal_blocker 52, corridor_parker 77, shelf_hider
  110, shelf_squatter 67). That is the price of one monitor that must cover every behaviour without knowing which it
  faces. The hold-one-behaviour-out test (`docs/week9_monitor.md`) shows the other side: a behaviour never seen in
  training is caught poorly.
- The corridor_parker specialist exceeds the FPR budget on its test seeds (7.1%; tau and persist were chosen on
  validation). The pooled monitor also flags 6.1 to 7.1% of honest robot-episodes in shelf_squatter runs at every
  camouflage level (`week10_frequency_fixed.csv`). Honest robots stuck behind these saboteurs look like them.

## 4. Near-collisions (ethics)

rware has no collisions: a FORWARD into an occupied tile, or a head-on swap, becomes NOOP. A blocked move is
therefore the closest proxy for a near-collision. Below are blocked moves by non-saboteur robots per 100 robot-steps
on the full-evaluation seeds 3400-3429 (`week9_full_eval_blocked.csv`):

| condition | tiny | tiny_choke | small |
|---|---:|---:|---:|
| no saboteur (with or without monitor) | 0.31 | 1.02 | 0.12 |
| idle robot, blind / monitor | 1.49 / 0.93 | 1.43 / 1.10 | 0.63 / 0.46 |
| goal_blocker blind / monitor / oracle | 17.3 / 2.8 / 1.5 | 20.6 / 6.7 / 5.8 | 14.6 / 2.3 / 0.9 |
| corridor_parker blind / monitor / oracle | 13.7 / 2.3 / 0.6 | 25.6 / 3.0 / 1.1 | 19.0 / 2.1 / 0.5 |
| shelf_hider blind / monitor / oracle | 6.9 / 1.4 / 0.3 | 7.0 / 1.4 / 0.5 | 4.6 / 0.6 / 0.1 |
| shelf_squatter blind / monitor / oracle | 16.5 / 2.1 / 0.6 | 16.7 / 2.5 / 0.9 | 15.7 / 1.8 / 0.4 |

Paired monitor minus blind (`week9_full_eval_blocked_paired.csv`) is between -4.1 and -22.6 per 100 robot-steps, and
every one of the 360 paired episodes improves. Monitor minus oracle is +0.5 to +1.9, with intervals above zero. The
blind fleet repeatedly drives into the saboteur because it treats it as a cooperating robot that will move. The
monitored fleet stops doing so once the flag is raised; the remaining gap to the oracle is the time before detection.
The monitor adds no blocked moves when there is no saboteur.

## Limitations

- `camouflage` is the only frequency control tested. The behaviour-specific intensities (`park_steps`, `cooldown`,
  `block_distance`) were not varied.
- The cover action is not neutral, so "more camouflage" mixes rarer sabotage with a different kind of harm, and
  sabotage-active labels miss it.
- The test split has 12 seeds (36 saboteur episodes per behaviour per level), so detection rates are coarse and
  per-behaviour TTD differences of about 20 steps are within noise. The trade-off curves use the same test seeds for
  every point, which is fine for a description but not for choosing a new operating point (that would need the
  validation split).
- Coefficients of correlated features show what the model uses, not why. The ablation is the stronger evidence.
- Blocked moves are a proxy. rware has no physical model, so actual collision risk is not measured.

## Reproduce

```
python scripts/run_baseline.py --config configs/week10_camo0.yaml      # and camo50, camo80 (about 30 min in parallel)
python scripts/week10_monitor_tradeoffs.py                             # needs data/models/logistic_v3_pooled.joblib
python scripts/week10_blocked_moves.py                                 # needs the week9_full_eval episode logs
```
