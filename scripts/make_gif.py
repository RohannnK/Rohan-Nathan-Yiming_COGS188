"""Render one episode per condition to docs/media/<condition>_<layout>.gif (no window or display needed).

python scripts/make_gif.py --conditions no_saboteur goal_blocker --layout tiny_choke
With --side-by-side the conditions (same seed) go into one GIF, for example
docs/media/goal_blocker_blind_monitor_oracle_<layout>.gif.
"""
import argparse
import os

import yaml

from warehouse_sabotage.eval.experiment import episode_specs
from warehouse_sabotage.viz.gif import record_frames, save_gif, side_by_side

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/week6_baseline.yaml")
p.add_argument("--conditions", nargs="+", default=["no_saboteur", "goal_blocker"])
p.add_argument("--layout", default="tiny_choke")
p.add_argument("--seed", type=int, default=None, help="default: first seed in the config")
p.add_argument("--steps", type=int, default=300)
p.add_argument("--every", type=int, default=2, help="keep every n-th frame")
p.add_argument("--side-by-side", action="store_true", help="one GIF with the conditions next to each other")
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))
cfg["env"] = {**cfg.get("env", {}), "max_steps": args.steps}
clips = {}
for spec, seeds in episode_specs(cfg):
    if spec["condition"] in args.conditions and spec["layout"] == args.layout:
        clips[spec["condition"]] = record_frames(spec, args.seed or seeds[0], args.every, args.steps // args.every)
if args.side_by_side:
    names = [c for c in args.conditions if c in clips]
    prefix = os.path.commonprefix(names)[:os.path.commonprefix(names).rfind("_") + 1]
    clips = {prefix + "_".join(c[len(prefix):] for c in names): side_by_side({c: clips[c] for c in names})}
for name, frames in clips.items():
    path = save_gif(frames, f"docs/media/{name}_{args.layout}.gif")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
