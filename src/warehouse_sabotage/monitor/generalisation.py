"""Hold-one-behaviour-out test of monitor generalisation (supervised learning, distribution shift).

Does the monitor catch a saboteur behaviour it never saw? For each behaviour b, every run of b (its saboteur and its
honest robots) is removed from training and validation; the monitor is fitted and tau/persist chosen as in Version 2 on
the rest. It is then tested on the test seeds of b plus the saboteur-free runs (no_saboteur, idle_robot). The control
row ``seen`` is the same test set scored by a monitor trained on all behaviours, so ``held_out - seen`` is the cost of
never having seen b. Splits are by episode seed and every condition shares the seeds, so no test seed is ever trained on.
"""
from __future__ import annotations

import pandas as pd

from .ablation import evaluate
from .dataset import split_by_seed

BEHAVIOURS = ("goal_blocker", "corridor_parker", "shelf_squatter", "shelf_hider")
NEGATIVE = ("no_saboteur", "idle_robot")


def leave_one_behaviour_out(windows: pd.DataFrame, split_seeds=(0, 1, 2), behaviours=BEHAVIOURS) -> pd.DataFrame:
    """One ``held_out`` and one ``seen`` row per behaviour x split seed."""
    rows = []
    for split_seed in split_seeds:
        split = split_by_seed(windows, seed=split_seed)
        for b in behaviours:
            is_b = windows["saboteur_behaviour"] == b
            test = windows[(split == "test") & (is_b | windows["condition"].isin(NEGATIVE))]
            for mode, keep in (("held_out", ~is_b), ("seen", True)):
                train, val = (windows[(split == s) & keep] for s in ("train", "val"))
                rows.append({"behaviour": b, "mode": mode, "split_seed": split_seed,
                             **evaluate(train, val, test, seed=split_seed)})
    return pd.DataFrame(rows)
