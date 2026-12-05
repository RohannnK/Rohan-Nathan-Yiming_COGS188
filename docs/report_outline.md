# Final report outline

Plan for `FinalProject_Rohan-Nathan-Yiming.ipynb`, following the course template section by section. The notebook
only reads `results/summary/*.csv` and imports from `warehouse_sabotage`; it never runs a simulation, so it executes
in seconds and can be exported to PDF for Gradescope. The repo link goes directly under the title (template rule).

## Narrative

**Main point.** A logistic-regression runtime monitor plus A* replanning protects a warehouse fleet against a covert
saboteur. Across four scripted sabotage behaviours on three maps, the monitored fleet beats the blind fleet in all 12
cells (+3.2 to +13.6 deliveries per episode) and is within 1.2 deliveries of an oracle fleet that knows the saboteur
from the start. It detects the saboteur in every episode (TTD 49-99 steps), flags 0-1% of honest robot-episodes and
costs nothing when no saboteur is present (no_saboteur and no_saboteur_monitor deliver the same).

**Secondary points (2-4, in this order).**
1. *How the monitor is selected decides whether it helps.* V1 (threshold chosen by window FPR) flagged 62.7% of honest
   robot-episodes and made the fleet worse; V2 (tau and persistence chosen by robot-episode FPR) fixed it; the
   delivering gate (V3) removed the queuing false flags; the permanent quarantine was dropped. Feature ablation and the
   local search (hill climbing vs simulated annealing) belong here.
2. *Covert sabotage costs more than a missing worker, even when it is known.* Oracle fleets stay well below the idle
   control (e.g. corridor_parker on tiny_choke 29.9 vs 43.7), so detection recovers the blind-vs-oracle gap but not
   the gap to no sabotage. Generalisation limits: held-out behaviours are poorly detected (shelf_hider 0.07,
   corridor_parker 0.44); the tiny-only monitor exceeds the FPR budget on the small map (10.8%), pooled data fixes it.
3. *On-policy vs off-policy (tabular).* With constant epsilon Q-learning learns the aisle and SARSA the detour
   (cliff-walking hypothesis confirmed); the learning-rate grid shows SARSA's detour appears only at alpha >= 0.1; with
   a stochastic blocker only alpha 0.02 finds the optimal aisle. Value iteration is the exact reference.
4. *Learned honest robot (DQN).* Double/Dueling DQN reaches 62% of an A* robot (10.0 vs 16.3); gamma 0.95 beats 0.99 on
   every seed (5.1); longer training alone changed little. The monitor still helps a fleet with a DQN robot in it.

## Sections

| Template section | Content | Sources | Length |
|---|---|---|---|
| Title, repo link, members | Title from the proposal; link; three names | proposal | - |
| Abstract | Goal, simulated data, monitor + A*, tabular and DQN, headline numbers with how they are measured | this outline | < 200 words (hard limit) |
| Background | Proposal background, tightened; add one sentence on the result each reference motivates. Keep the 18 inline HTML-footnote citations | proposal refs 1-18 | ~400 words |
| Problem Statement | Proposal text with the final definitions: N = 4, H = 500, detection with alpha = 5% robot-episode FPR, mitigation by D; quantifiable / measurable / replicable | proposal, project.md s.8 | ~250 words |
| Data | Dataset 1: 720 episodes, 138,240 windows, 12 features, 36/12/12 seed split, label and leakage checks; small-map data (seeds 2000-2059); closed-loop seeds never trained on. Dataset 2: DQN transitions (1M steps x 5 seeds), tabular episodes. Table of the 12 features | week7_results.md, week9_eval.md, `monitor/features.py` | ~400 words + 1 table |
| Proposed Solution | Env and reward wrapper; layouts (tiny, tiny_choke, small) with chokepoints; benchmark A* over (x, y, facing) + cooperative reservation table; 4 scripted behaviours with camouflage; monitor pipeline (windows, logistic, episode-level selection, persistence, gate) and the reroute rule; threshold-rule baseline; gridworld MDP + VI + SARSA/Q; Double/Dueling DQN. **State changes from the proposal**: quarantine dropped (PR #8), gate added, pooled monitor | project.md s.9, week docs | ~700 words + layout figure |
| Evaluation Metrics | D, R, deadlock rate with L per layout; TTD, detection rate, robot-episode FPR, window P/R/F1/ROC-AUC; tabular collision/deadlock and V* gap; DQN return; compute (ms per step, training time). Formulas from the proposal. Paired bootstrap for closed-loop differences. **TA:** ROC curve and TTD-vs-FPR trade-off curve (defined here, plotted in Results 2) | project.md s.8 | ~300 words |
| Results 1 (main) | Full evaluation table (12 cells, blind / monitor / oracle + controls) and `week9_full_eval_retained.png`; paired differences with CIs; detection/TTD/FPR table; side-by-side GIFs (link + one still frame) | week9_full_eval*.csv, docs/media | longest section |
| Results 2 | Monitor development: V1 vs V2 vs V3 table; feature ablation; SA vs hill climbing vs exhaustive; quarantine ablation in one paragraph; logistic coefficients (V3 pooled); **TA:** ROC curves and TTD-vs-FPR curves with the chosen operating point; sensitivity to sabotage frequency and type (plan below) | week7_results.md, week9_monitor.md, week7_quarantine.md, new analysis | ~3 tables, 3 figures |
| Results 3 | Cost of sabotage vs idle control; held-out behaviours; layout transfer table | week6_results.md, week9_monitor.md, week9_eval.md | 1-2 tables |
| Results 4 | Tabular: learned paths, collisions, alpha x epsilon figures, VI reference, settle episodes | week8_tabular.md, week9_eval.md, docs/media/week9_tabular_*.png | 2 figures |
| Results 5 | DQN: pilot screen, 1M curves (both gammas), held-out table vs A*, monitor effect with a DQN robot | week8_dqn.md, week9_dqn.md | 1 figure, 1 table |
| Discussion: interpreting | One paragraph per point above, 2-5 sentences each | - | ~500 words |
| Discussion: limitations | Scripted saboteur only (no learned one); 4 robots, small maps; monitor reads global state and planner-reported paths; held-out behaviours poorly detected; DQN not converged, 5 seeds; blind baseline ignores the saboteur completely | all docs | ~250 words |
| Future work | Learned saboteur against the frozen fleet (proposal extension, not done); adversarial training of the monitor; more robots / larger maps; MC control | - | ~150 words |
| Ethics & Privacy | Revisit the three proposal concerns with what we actually did (see the checklist below); Deon checklist pass | proposal, deon.drivendata.org | ~350 words |
| Conclusion | Main point again, fit with AI control framing (Greenblatt et al.) | - | ~150 words |
| Footnotes | Proposal refs 1-18 (+ rware repo if cited separately) | proposal | - |

Optional appendix: team contributions (who did which week, from project.md s.3).

## Proposal promises: status and how the report handles each

| Proposal promise | Status | Report |
|---|---|---|
| 12 window features, split by episode, train-only scaling, class weighting | Done | Data |
| Logistic monitor vs threshold rule | Done; threshold rule never fires at the FPR budget | Results 2, one sentence |
| Flagged tile becomes a permanent obstacle | Changed: dropped after the Week 7 ablation (it caused the goal_blocker regression); fleet routes around the flagged robot's current tile | Proposed Solution + Results 2 |
| Select setup minimising TTD at a fixed FPR | Selected highest detection at robot-episode FPR <= 5%; TTD reported | State it plainly in Proposed Solution |
| Ablation by feature group; tune C, window, tau; simulated annealing | Done (C by GroupKFold; SA vs hill climbing vs exhaustive) | Results 2 |
| Interpretable coefficients | Done: V3 pooled and per-behaviour / per-camouflage coefficient heatmaps (`docs/week10_monitor_tradeoffs.md`) | Results 2 |
| Robot-level and sabotage-active window results | Both labels exist (`is_saboteur`, `sabotage_window`) and `eval/metrics.py` uses the second, but no doc reports it | Done: ROC per behaviour for both labels, active-window recall (`docs/week10_monitor_tradeoffs.md`) | Results 2 |
| Tabular SARSA vs Q, learning rate and epsilon | Done (gamma sweep, 3 schedules, alpha grid) | Results 4 |
| DQN: lr, gamma, epsilon decay, shaping | Done (5-variant pilot + 1M runs for both gammas) | Results 5 |
| DQN observations normalised | Not done: the network takes rware's flat local observation as is | Data: state it as a change from the proposal |
| Tiny for debugging, small for final results | Done: full table on tiny, tiny_choke and small | Results 1 |
| Metrics: D, R, deadlock, TTD, FPR, P/R/F1/AUC, mean +- std over seeds, compute | Done | Evaluation Metrics, Results |
| Two side-by-side GIFs | Done (PR #12) | Results 1: link + still frame |
| Learned saboteur | Not done (optional extension) | Future work |
| Ethics: report collisions / near-collisions | Not measured; rware has no collisions (a blocked move becomes a no-op) | Done: blocked moves per 100 robot-steps; the monitor cuts them by 4-23 against blind (`docs/week10_monitor_tradeoffs.md` s.4) | Ethics |
| Ethics: probabilistic "caution mode" instead of shutdown | Partly: no shutdown; persistence rule and routing around the current tile only are soft responses | Ethics |
| Ethics: Deon checklist before submission | **To do** | Ethics |
| Logistic regression approval request | Note that it is outside the course | Proposed Solution, one line |

## TA suggestions (added)

**1. ROC and TTD-vs-FPR curves (trade-offs).** Offline, V3 pooled monitor, test split of the tiny + small monitor data
(the split it was never tuned on). (a) Window ROC curves, one per behaviour, for both labels: robot-level
(`is_saboteur`) and sabotage-active windows (`sabotage_window`). (b) Sweep tau for persist 1, 2, 4, 6: x = honest
robot-episode FPR, y = mean TTD (and detection rate), with the 5% budget line and the chosen point (tau 0.728,
persist 4) marked. Shows what a stricter or looser FPR budget would buy. No new simulation.

**2. Sabotage frequency and type vs the classifier and feature selection.**
- *Frequency.* The shared knob is `camouflage`, the per-step probability that the saboteur acts like an honest robot
  (0.2 so far). New monitor data at camouflage 0, 0.5 and 0.8 (the Week 7 design: blind fleet, 4 behaviours + no
  saboteur + idle robot, tiny / tiny_choke / small, seeds 2000-2059 so the seed split is identical); one config per
  level, no code change. Two questions: (i) *robustness*: the fixed V3 pooled monitor tested at each level (window AUC,
  detection, TTD, FPR); (ii) *selection*: retrain at each level and compare coefficients and the feature-group ablation.
  Expected: rarer sabotage gives later detection and lower window recall; whether the important features change is the
  open question. Cost: ~2,000 new episodes, about 2 hours in the background.
- *Type.* Already have per-behaviour detection and hold-one-behaviour-out (Week 9). Add: one model per behaviour
  (that behaviour + the saboteur-free runs) and a behaviour x feature coefficient heatmap plus per-behaviour ablation,
  to show which features each behaviour exposes. Existing data, no simulation.
- Out of scope, stated as a limitation: the behaviour-specific intensity knobs (`park_steps`, `cooldown`,
  `block_distance`).

## Before writing

1. PR #12 (GIFs) and #13 (DQN control) are merged, so everything is on `main`.
2. Done: TA analyses, coefficients, active-window recall and near-collisions (`docs/week10_monitor_tradeoffs.md`).
3. Left: the Deon checklist (in the Ethics section while writing).
4. Build the notebook skeleton with these headings, then fill Results first (it fixes the numbers the Abstract quotes).
