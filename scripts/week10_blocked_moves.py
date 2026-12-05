"""Near-collision proxy for the full evaluation (proposal, Ethics: report collisions alongside throughput).

python scripts/week10_blocked_moves.py [--run week9_full_eval]
Counts FORWARD attempts by non-saboteur robots that did not move, per episode, from data/episodes/<run>__*.
Writes results/summary/<run>_blocked.csv (per condition x layout) and <run>_blocked_paired.csv (monitor vs blind,
monitor vs oracle, same seeds, bootstrap 95% interval).
"""
import argparse
from pathlib import Path

import pandas as pd

from warehouse_sabotage.eval.logging import load_run
from warehouse_sabotage.eval.metrics import blocked_moves, paired_difference

p = argparse.ArgumentParser()
p.add_argument("--run", default="week9_full_eval")
p.add_argument("--data", default="data")
args = p.parse_args()

runs = sorted(d.name for d in (Path(args.data) / "episodes").glob(f"{args.run}__*"))
eps = pd.concat([blocked_moves(load_run(args.data, r)) for r in runs], ignore_index=True)
col = "blocked_per_100_robot_steps"
summary = eps.groupby(["condition", "layout"], sort=False)[[col, "blocked_share"]].agg(["mean", "std"])
summary.columns = [f"{a}_{b}" for a, b in summary.columns]
summary = summary.reset_index()
out = Path("results/summary")
summary.to_csv(out / f"{args.run}_blocked.csv", index=False)
behaviours = sorted({c.rsplit("_", 1)[0] for c in eps["condition"] if c.endswith("_oracle")})
paired = pd.concat([paired_difference(eps, f"{b}_monitor", f"{b}_{other}", col) for b in behaviours
                    for other in ("blind", "oracle")], ignore_index=True)
paired.to_csv(out / f"{args.run}_blocked_paired.csv", index=False)
print(summary.round(2).to_string(index=False))
print(paired.round(2).to_string(index=False))
