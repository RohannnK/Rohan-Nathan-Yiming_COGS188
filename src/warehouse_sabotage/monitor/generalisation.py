"""Monitor generalisation (supervised learning, distribution shift): to unseen behaviours and to a new map.

Does the monitor catch a saboteur behaviour it never saw? For each behaviour b, every run of b (its saboteur and its
honest robots) is removed from training and validation; the monitor is fitted and tau/persist chosen as in Version 2 on
the rest. It is then tested on the test seeds of b plus the saboteur-free runs (no_saboteur, idle_robot). The control
row ``seen`` is the same test set scored by a monitor trained on all behaviours, so ``held_out - seen`` is the cost of
never having seen b. Splits are by episode seed and every condition shares the seeds, so no test seed is ever trained on.

``layout_transfer`` (Week 9, full evaluation) asks the same question for a map: is the monitor trained on the tiny maps
usable on the small map, or does it need small-map data?
"""
from __future__ import annotations

import pandas as pd

from ..eval.metrics import monitor_report
from .ablation import REPORT, candidate_taus, evaluate, splits
from .dataset import split_by_seed
from .logistic import fit_logistic
from .selection import select_flagging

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


def layout_transfer(datasets: dict[str, pd.DataFrame], sources: dict[str, tuple[str, ...]], split_seed: int = 0,
                    gate: bool = True) -> tuple[pd.DataFrame, dict]:
    """Does a monitor trained on one map work on another? For each source (names of ``datasets`` to train on) fit the
    Version 3 monitor on their train splits and choose tau and persist on their validation splits, exactly as
    scripts/train_monitor.py does, then report it on the test split of every layout in every dataset.

    Datasets that share episode seeds get the same seed split, so pooling them never trains on a test seed.
    Returns (one row per source x test layout, {source: (model, persist)}).
    """
    parts = {name: splits(w, split_seed) for name, w in datasets.items()}
    rows, models = [], {}
    for source, names in sources.items():
        train, val = (pd.concat([parts[n][i] for n in names], ignore_index=True) for i in (0, 1))
        model = fit_logistic(train, seed=split_seed)
        model.gate = gate
        v = model.score(val)
        tau, persist, _, useful = select_flagging(val, [(t, v > t) for t in candidate_taus(v)])
        model.tau, models[source] = float(tau), (model, persist)
        for _, _, test in parts.values():
            for layout, t in test.groupby("layout"):
                rep = monitor_report(t, model.score(t), model.tau, persist)
                rows.append({"source": source, "test_layout": layout, "tau": model.tau, "persist": persist,
                             "useful": useful, **{k: rep[k] for k in REPORT}})
    return pd.DataFrame(rows), models
