# Catching a Covert Saboteur in an Autonomous Warehouse Fleet

COGS 188 group project (UC San Diego) by Rohan Kaman, Nathan Bustos Medina and Yiming Sun.

Four robots work in the [rware](https://github.com/uoe-agents/robotic-warehouse) warehouse simulator, and one of them is a covert saboteur. Honest robots plan with A* and replanning; a runtime monitor tries to flag the saboteur so the fleet can route around it. We also compare SARSA and Q-learning on a small gridworld and train a Double/Dueling DQN honest robot. The final report is `FinalProject_Rohan-Nathan-Yiming.ipynb`; the proposal notebook has the original plan.

## Setup

Everything runs in the `cogs188` conda environment (Python 3.11). Install [Miniforge](https://github.com/conda-forge/miniforge) first if you do not have conda.

```bash
# 1. Create the environment (installs requirements.txt via pip)
conda env create -f environment.yml
conda activate cogs188

# 2. Install this repo as an editable package so `import warehouse_sabotage` works everywhere
pip install -e .

# 3. Register the Jupyter kernel
python -m ipykernel install --user --name cogs188

# 4. Run the tests (no display or GPU needed)
pytest
```

If `requirements.txt` changes later, update with `conda env update -f environment.yml --prune`.

### Branch workflow

- Never commit to `main`. Branch from an up-to-date `main`: `git checkout main && git pull && git checkout -b feat/<topic>` (or `fix/`, `chore/`, `exp/`).
- Make small commits with imperative messages and run `pytest` before each one.
- Before opening a pull request: `git fetch origin && git rebase origin/main`, then push and open the PR. One teammate reviews before merging.
- Never force-push a shared branch.

## Running the Week 6 baseline

```bash
python scripts/run_baseline.py --smoke        # 2 episodes per condition, 100 steps (under 10 s)
python scripts/run_baseline.py                # full run: 30 episodes x 7 conditions x 2 layouts (about 2 min)
python scripts/compare_planners.py            # BFS vs UCS vs greedy vs A*
python scripts/make_gif.py --conditions no_saboteur goal_blocker --layout tiny_choke   # add --side-by-side for one GIF; no window opens
```

Episode logs go to `data/episodes/` (parquet, gitignored), per-run episode metrics to `results/<run_name>/episodes.csv`, and condition summaries to `results/summary/`. Results and observations: `docs/week6_results.md`.

## Running the Week 7 monitor

```bash
python scripts/run_baseline.py --config configs/week7_data.yaml   # episode logs for the monitor (blind fleet, seeds 2000+)
python scripts/train_monitor.py                                    # Version 1: windows, split by seed, threshold + logistic monitors
python scripts/eval_monitor.py                                     # Version 1 closed loop on seeds 3000+: throughput retained, TTD, FPR
python scripts/train_monitor.py --selection episode --suffix _v2   # Version 2: tau and persistence chosen by robot-episode FPR
python scripts/eval_monitor.py --config configs/week7_eval_v2.yaml # Version 2 closed loop on seeds 3100+
python scripts/paired_analysis.py                                  # paired delivery differences with bootstrap intervals (no simulation)
```

Models are saved to `data/models/` (gitignored). Results, both versions and open items: `docs/week7_results.md`.

## Running Weeks 8 to 10

```bash
# Week 8: tabular SARSA vs Q-learning, DQN honest robot, small map
python scripts/run_tabular.py --config configs/week8_tabular.yaml          # about 1 min
python scripts/train_dqn.py --config configs/week8_dqn.yaml --seed 8100    # about 7 min per seed; then --report
python scripts/run_baseline.py --config configs/week8_small_baseline.yaml  # about 80 s

# Week 9: monitor selection, delivering gate (Version 3), layout transfer, full evaluation table
python scripts/week9_monitor.py --config configs/week9_monitor.yaml        # ablation, local search, hold-one-behaviour-out (about 25 min)
python scripts/train_monitor.py --selection episode --gate --suffix _v3    # Version 3
python scripts/eval_monitor.py --config configs/week9_gate.yaml            # gate closed loop
python scripts/run_tabular.py --config configs/week9_tabular.yaml          # alpha x epsilon grid (about 6 min)
python scripts/run_baseline.py --config configs/week9_small_data.yaml      # small-map monitor data
python scripts/week9_layout_transfer.py                                    # writes the pooled monitor logistic_v3_pooled.joblib
python scripts/eval_monitor.py --config configs/week9_full_eval.yaml       # full evaluation table (about 16 min)
python scripts/paired_analysis.py --config configs/week9_full_eval.yaml

# Week 9 DQN (long runs; see docs/week9_dqn.md)
caffeinate -i bash scripts/run_week9_long.sh
python scripts/eval_week9_dqn.py --checkpoints results/week9_dqn_long_gamma_low --out results/week9_eval_gamma_low

# Week 10: side-by-side GIFs, TA trade-off analyses, near-collisions
python scripts/make_gif.py --config configs/week9_full_eval.yaml --conditions goal_blocker_blind goal_blocker_monitor goal_blocker_oracle --layout tiny_choke --side-by-side
python scripts/run_baseline.py --config configs/week10_camo0.yaml          # and camo50, camo80
python scripts/week10_monitor_tradeoffs.py
python scripts/week10_blocked_moves.py
```

Results notes for each step are in `docs/` (`week8_*.md`, `week9_*.md`, `week10_monitor_tradeoffs.md`). The report
notebook only reads `results/summary/*.csv` and `docs/media/`, so it runs in seconds without any simulation.
