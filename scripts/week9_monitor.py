"""Week 9 monitor: feature ablation and window sweep, hill climbing vs. simulated annealing, hold-one-behaviour-out.

python scripts/week9_monitor.py --config configs/week9_monitor.yaml [--tasks ablation search generalisation] [--smoke]
Reads data/episodes/<prefix>__*/ (window tables cached in data/windows/), writes results/summary/week9_monitor_*.csv
(smoke runs write to results/week9_monitor_smoke/ instead).
"""
import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

from warehouse_sabotage.monitor.ablation import feature_auc, run_feature_ablation, splits, summarise
from warehouse_sabotage.monitor.dataset import load_windows
from warehouse_sabotage.monitor.generalisation import leave_one_behaviour_out
from warehouse_sabotage.monitor.search import Landscape, compare_search

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/week9_monitor.yaml")
p.add_argument("--data", default="data")
p.add_argument("--tasks", nargs="+", default=["ablation", "search", "generalisation"])
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("week9_monitor")
cfg = yaml.safe_load(open(args.config))
search = dict(cfg["search"])
seeds = None
if args.smoke:
    sm = cfg["smoke"]
    seeds, cfg["window_lengths"], cfg["split_seeds"] = sm["seeds"], sm["window_lengths"], sm["split_seeds"]
    search.update(budget=sm["budget"], runs=sm["runs"])
out = Path("results/week9_monitor_smoke" if args.smoke else "results/summary")
out.mkdir(parents=True, exist_ok=True)

frames = {}
for w in cfg["window_lengths"]:
    frames[w] = load_windows(args.data, cfg["prefix"], w, w // 2, seeds)
    log.info("window %d: %d windows", w, len(frames[w]))


def save(df, name):
    df.to_csv(out / f"week9_monitor_{name}.csv", index=False)
    log.info("wrote %s (%d rows)", out / f"week9_monitor_{name}.csv", len(df))


if "ablation" in args.tasks:
    abl = run_feature_ablation(frames, cfg["split_seeds"], cfg["base_window"])
    save(abl, "ablation")
    save(summarise(abl, ["experiment", "name"]), "ablation_summary")
    save(feature_auc(splits(frames[cfg["base_window"]], 0)[0]), "feature_auc")

if "search" in args.tasks:
    land = Landscape(frames, search["split_seed"], max_fpr=search["max_fpr"], fpr_penalty=search["fpr_penalty"],
                     ttd_weight=search["ttd_weight"])
    runs, traces, grid = compare_search(land, search["budget"], search["runs"], search["seed"])
    save(runs, "search_runs")
    save(traces, "search_trace")
    save(grid.drop(columns="state"), "search_landscape")
    best = grid.loc[grid["objective"].idxmax(), "state"]
    report = pd.DataFrame([{"chosen_by": "exhaustive", "objective": grid["objective"].max(), **land.report(best)}])
    save(report, "search_best")
    print(runs.groupby("method")[["best_objective", "gap_to_optimum", "near_optimum", "calls_to_near_optimum",
                                  "fits"]].mean().round(4).to_string())

if "generalisation" in args.tasks:
    gen = leave_one_behaviour_out(frames[cfg["base_window"]], cfg["split_seeds"])
    save(gen, "generalisation")
    save(summarise(gen, ["behaviour", "mode"]), "generalisation_summary")
