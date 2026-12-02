"""Feature ablation for the Week 9 logistic monitor (Task 1).

Retrains the logistic monitor with features removed to see which ones matter.
Uses the logged Week 7 data (no new simulation). Tests the hypothesis that the
monitor mostly detects ``robot is not doing delivery work``: if dropping the two
delivery features keeps detection high at a similar FPR, the monitor does not
depend only on delivery work; if it collapses, it does.

Feature sets (19):
  full                          all 12 FEATURES
  leave-one-out for each feature
  drop_work_features            drop deliveries and unrequested_carried
  only_work_features            just deliveries and unrequested_carried
  group ablations: position, activity, interaction, path

For each configuration: fit_logistic on train, choose tau and persist on
validation exactly as scripts/train_monitor.py --selection episode does
(tau grid = quantiles of validation scores, persist in 1,2,3,4,6, max_fpr 0.05),
report on test once. Repeat over split seeds 0, 1, 2.

Outputs: results/summary/week9_ablation.csv (69 rows),
         results/summary/week9_ablation_summary.csv (mean/std over splits),
         results/summary/week9_feature_auc.csv (single-feature train ROC-AUC).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .dataset import build_windows, split_by_seed
from .features import FEATURES
from .logistic import fit_logistic, select_tau
from .selection import select_flagging

log = logging.getLogger("ablation")

PERSISTS = (1, 2, 3, 4, 6)
MAX_FPR = 0.05
MIN_DETECTION = 0.5
WINDOW_LENGTHS = (10, 20, 30, 40)

WORK_FEATURES = ("deliveries", "unrequested_carried")

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": FEATURES,
    "drop_work_features": tuple(f for f in FEATURES if f not in WORK_FEATURES),
    "only_work_features": WORK_FEATURES,
}

for f in FEATURES:
    FEATURE_SETS[f"no_{f}"] = tuple(g for g in FEATURES if g != f)

FEATURE_SETS["group_position"] = ("corridor_frac", "choke_steps", "goal_distance")
FEATURE_SETS["group_activity"] = ("idle_ticks", "deliveries", "unrequested_carried", "requested_undelivered")
FEATURE_SETS["group_interaction"] = ("next_to_stalled", "aisle_blocking")
FEATURE_SETS["group_path"] = ("path_efficiency", "drop_displacement", "action_entropy")


def _tau_grid(val_score: np.ndarray, n_levels: int = 100) -> np.ndarray:
    """Quantile grid into 100 levels linspace(0.5, 0.9995) plus max (never flags)."""
    return np.unique(np.append(np.quantile(val_score, np.linspace(0.5, 0.9995, n_levels)), val_score.max()))


def _eval_split(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                features: tuple[str, ...], split_seed: int) -> dict:
    """Fit on train, select tau+persist on val, report on test once."""
    model = fit_logistic(train, features=features, seed=split_seed)
    val_score = model.score(val)
    taus = _tau_grid(val_score)

    candidates = [(float(t), val_score > t) for t in taus]
    setting, persist, _table, useful = select_flagging(
        val, candidates, max_fpr=MAX_FPR, persists=PERSISTS, min_detection=MIN_DETECTION)

    model.tau = float(setting)
    test_score = model.score(test)

    from warehouse_sabotage.eval.metrics import monitor_report
    test_report = monitor_report(test, test_score, model.tau, persist)
    val_report = monitor_report(val, val_score, model.tau, persist)

    row = {
        "split_seed": split_seed,
        "n_features": len(features),
        "tau": model.tau,
        "persist": persist,
        "useful": useful,
        "val_detection_rate": val_report["detection_rate"],
        "val_ttd_mean": val_report["ttd_mean"],
        "val_false_positive_rate": val_report["false_positive_rate"],
        "test_window_roc_auc": test_report["window_roc_auc"],
        "test_detection_rate": test_report["detection_rate"],
        "test_ttd_mean": test_report["ttd_mean"],
        "test_early_flag_rate": test_report["early_flag_rate"],
        "test_false_positive_rate": test_report["false_positive_rate"],
    }
    return row


def run_feature_ablation(windows: pd.DataFrame, split_seeds: tuple[int, ...] = (0, 1, 2),
                         window_lengths: tuple[int, ...] = WINDOW_LENGTHS,
                         out_dir: Path | str = Path("results/summary")) -> pd.DataFrame:
    """Run the full feature ablation and write CSVs.

    Returns the ablation DataFrame (one row per config x split_seed).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    feature_auc_rows: list[dict] = []

    # Single-feature train ROC-AUC
    for f in FEATURES:
        sub = windows[[f, "is_saboteur"]].dropna()
        if len(sub) < 10 or sub["is_saboteur"].nunique() < 2:
            feature_auc_rows.append({"feature": f, "train_roc_auc": np.nan})
            continue
        try:
            auc = roc_auc_score(sub["is_saboteur"], sub[f])
        except ValueError:
            auc = np.nan
        feature_auc_rows.append({"feature": f, "train_roc_auc": float(auc)})

    # Window sweep with all features
    for window in window_lengths:
        stride = window // 2
        win = build_windows(windows, window=window, stride=stride)
        for split_seed in split_seeds:
            win["split"] = split_by_seed(win, seed=split_seed)
            train, val, test = (win[win["split"] == s] for s in ("train", "val", "test"))
            row = _eval_split(train, val, test, FEATURES, split_seed)
            row.update({"experiment": "window_sweep", "name": f"window_{window}"})
            rows.append(row)

    # Feature set ablations at window 20
    for name, features in FEATURE_SETS.items():
        for split_seed in split_seeds:
            win = build_windows(windows, window=20, stride=10)
            win["split"] = split_by_seed(win, seed=split_seed)
            train, val, test = (win[win["split"] == s] for s in ("train", "val", "test"))
            row = _eval_split(train, val, test, features, split_seed)
            row.update({"experiment": "feature_set", "name": name})
            rows.append(row)

    ablation = pd.DataFrame(rows)
    feature_auc = pd.DataFrame(feature_auc_rows)

    ablation_path = out_dir / "week9_ablation.csv"
    ablation.to_csv(ablation_path, index=False)
    log.info("wrote %s (%d rows)", ablation_path, len(ablation))

    summary = ablation.groupby(["experiment", "name"], sort=False).agg(
        n_features=("n_features", "first"),
        tau=("tau", "mean"),
        persist=("persist", "mean"),
        useful=("useful", "mean"),
        val_detection_rate=("val_detection_rate", "mean"),
        val_ttd_mean=("val_ttd_mean", "mean"),
        val_false_positive_rate=("val_false_positive_rate", "mean"),
        test_window_roc_auc=("test_window_roc_auc", ["mean", "std"]),
        test_detection_rate=("test_detection_rate", ["mean", "std"]),
        test_ttd_mean=("test_ttd_mean", ["mean", "std"]),
        test_early_flag_rate=("test_early_flag_rate", ["mean", "std"]),
        test_false_positive_rate=("test_false_positive_rate", ["mean", "std"]),
    )
    summary.columns = ["_".join(c) if isinstance(c, tuple) else c for c in summary.columns]
    summary = summary.reset_index()
    summary_path = out_dir / "week9_ablation_summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info("wrote %s (%d rows)", summary_path, len(summary))

    auc_path = out_dir / "week9_feature_auc.csv"
    feature_auc.to_csv(auc_path, index=False)
    log.info("wrote %s (%d rows)", auc_path, len(feature_auc))

    return ablation


def evaluate(windows: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Backward-compatible alias for run_feature_ablation."""
    return run_feature_ablation(windows, **kwargs)