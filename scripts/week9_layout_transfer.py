"""Week 9: does the monitor transfer from the tiny maps to the small map?

python scripts/week9_layout_transfer.py [--tiny week7_data] [--small week9_small_data]
Fits the Version 3 monitor on the tiny maps, the small map and both, chooses tau and persist on the matching validation
split, and reports each on the test split of every layout. Writes results/summary/week9_layout_transfer.csv and
data/models/logistic_v3_<source>.joblib (the tiny source reproduces logistic_v3.joblib).
"""
import argparse
from pathlib import Path

from warehouse_sabotage.monitor.dataset import load_windows
from warehouse_sabotage.monitor.generalisation import layout_transfer
from warehouse_sabotage.monitor.quarantine import save_monitor

p = argparse.ArgumentParser()
p.add_argument("--tiny", default="week7_data")
p.add_argument("--small", default="week9_small_data")
p.add_argument("--data", default="data")
args = p.parse_args()

datasets = {"tiny": load_windows(args.data, args.tiny), "small": load_windows(args.data, args.small)}
table, models = layout_transfer(datasets, {"tiny": ("tiny",), "small": ("small",), "pooled": ("tiny", "small")})
out = Path("results/summary")
table.to_csv(out / "week9_layout_transfer.csv", index=False)
for source, (model, persist) in models.items():
    save_monitor(Path(args.data) / "models" / f"logistic_v3_{source}.joblib", model, 20, 10, persist)
print(table.round(3).to_string(index=False))
