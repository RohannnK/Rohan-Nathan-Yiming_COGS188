"""Feature ablation and window-length sweep for the logistic monitor (supervised learning, model selection).

Retrains the Version 2 monitor with features removed, to test whether it mostly detects "this robot is not doing
delivery work": if dropping the work features (deliveries, unrequested_carried) keeps detection high at the same
false-positive budget, it does not depend only on them. Every configuration is selected exactly as
``scripts/train_monitor.py --selection episode`` does (``evaluate``): fit on the training seeds, choose tau (a quantile
of the validation scores) and persist on validation by robot-episode FPR, report the test split once. Repeating over
split seeds shows how much of a difference is just which 12 seeds landed in the test split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..eval.metrics import monitor_report
from .dataset import split_by_seed
from .features import FEATURES
from .logistic import fit_logistic
from .selection import select_flagging

PERSISTS = (1, 2, 3, 4, 6)
MAX_FPR = 0.05
WORK_FEATURES = ("deliveries", "unrequested_carried")
GROUPS = {
    "position": ("corridor_frac", "choke_steps", "goal_distance"),
    "activity": ("idle_ticks", "deliveries", "unrequested_carried", "requested_undelivered"),
    "interaction": ("next_to_stalled", "aisle_blocking"),
    "path": ("path_efficiency", "drop_displacement", "action_entropy"),
}
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": FEATURES,
    "drop_work_features": tuple(f for f in FEATURES if f not in WORK_FEATURES),
    "only_work_features": WORK_FEATURES,
    **{f"no_{f}": tuple(g for g in FEATURES if g != f) for f in FEATURES},
    **{f"only_{name}": cols for name, cols in GROUPS.items()},
}
REPORT = ("detection_rate", "ttd_mean", "early_flag_rate", "false_positive_rate", "window_roc_auc", "robot_roc_auc")


def candidate_taus(val_score) -> np.ndarray:
    """Version 2 threshold grid: 100 quantiles of the validation scores in [0.5, 0.9995] plus the max (never flags)."""
    val_score = np.asarray(val_score)
    return np.unique(np.append(np.quantile(val_score, np.linspace(0.5, 0.9995, 100)), val_score.max()))


def splits(windows: pd.DataFrame, split_seed: int):
    """(train, val, test) frames of the episode-seed split."""
    s = split_by_seed(windows, seed=split_seed)
    return tuple(windows[s == name] for name in ("train", "val", "test"))


def evaluate(train, val, test, features=FEATURES, seed: int = 0, max_fpr: float = MAX_FPR, persists=PERSISTS,
             fit=fit_logistic) -> dict:
    """Fit on train, choose tau and persist on val (robot-episode FPR <= max_fpr), report val and test."""
    model = fit(train, seed=seed, features=features)
    v = model.score(val)
    tau, persist, _, useful = select_flagging(val, [(t, v > t) for t in candidate_taus(v)], max_fpr, persists)
    row = {"n_features": len(features), "tau": float(tau), "persist": persist, "useful": useful}
    for name, w, score in (("val", val, v), ("test", test, model.score(test))):
        rep = monitor_report(w, score, tau, persist)
        row.update({f"{name}_{k}": rep[k] for k in REPORT})
    return row


def run_feature_ablation(windows_by_length: dict[int, pd.DataFrame], split_seeds=(0, 1, 2), base_window: int = 20,
                         feature_sets=None) -> pd.DataFrame:
    """Window sweep (all features, every length) plus every feature set at ``base_window``; one row per config x split."""
    rows = []
    for split_seed in split_seeds:
        for w, windows in sorted(windows_by_length.items()):
            rows.append({"experiment": "window_sweep", "name": f"window_{w}", "window": w, "split_seed": split_seed,
                         **evaluate(*splits(windows, split_seed), FEATURES, seed=split_seed)})
        tvt = splits(windows_by_length[base_window], split_seed)
        for name, cols in (feature_sets or FEATURE_SETS).items():
            rows.append({"experiment": "feature_set", "name": name, "window": base_window, "split_seed": split_seed,
                         **evaluate(*tvt, cols, seed=split_seed)})
    return pd.DataFrame(rows)


def feature_auc(train: pd.DataFrame) -> pd.DataFrame:
    """ROC-AUC of each feature alone for the robot label on the training windows (0.5 = useless, < 0.5 = reversed)."""
    return pd.DataFrame([{"feature": f, "train_roc_auc": roc_auc_score(train["is_saboteur"], train[f])}
                         for f in FEATURES])


def summarise(df: pd.DataFrame, by) -> pd.DataFrame:
    """Mean and std over split seeds of every numeric column (std is NaN with one split)."""
    num = [c for c in df.select_dtypes(["number", "bool"]).columns if c not in ("split_seed", "window")]
    out = df.groupby(by, sort=False)[num].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()
