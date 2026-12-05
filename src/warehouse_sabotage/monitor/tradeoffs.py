"""Monitor trade-offs and sensitivity (supervised learning, model evaluation and selection; Week 10, TA suggestions).

``roc_curves``: window ROC curve per saboteur behaviour against all honest windows, for the robot-level label (every
window of the saboteur) and for sabotage-active windows only. ``ttd_fpr_curve``: sweep tau for several persistence
values and report robot-episode FPR against detection rate and TTD, the trade-off the 5% budget picks one point from.

``fit_select`` is the Version 3 recipe (fit on train, tau and persist on validation by robot-episode FPR, delivering
gate on), shared by ``frequency_sensitivity`` (does a rarer or more frequent saboteur break the fixed monitor, and does
retraining change which features matter?) and ``behaviour_models`` (which features expose each behaviour?).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from ..eval.metrics import detection_metrics, monitor_report
from .ablation import GROUPS, REPORT, candidate_taus, splits
from .features import FEATURES
from .generalisation import BEHAVIOURS, NEGATIVE
from .logistic import fit_logistic
from .selection import Replay, select_flagging

PERSISTS = (1, 2, 4, 6)
# Feature-group ablation at each setting: one group alone, and everything but one group (groups from ablation.py).
GROUP_SETS = {"full": FEATURES, **{f"only_{g}": c for g, c in GROUPS.items()},
              **{f"no_{g}": tuple(f for f in FEATURES if f not in c) for g, c in GROUPS.items()}}


def roc_curves(test: pd.DataFrame, score, behaviours=BEHAVIOURS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(curve points, AUC table). Negatives are every honest window; positives are behaviour b's saboteur windows
    (label ``robot``) or only those in which it is sabotaging (label ``active``)."""
    score = np.asarray(score)
    honest = ~test["is_saboteur"].to_numpy(bool)
    points, aucs = [], []
    for b in ("all", *behaviours):
        of_b = test["is_saboteur"].to_numpy(bool) & ((test["saboteur_behaviour"] == b).to_numpy() | (b == "all"))
        for label, pos in (("robot", of_b), ("active", of_b & test["sabotage_window"].to_numpy(bool))):
            keep = honest | pos
            fpr, tpr, _ = roc_curve(pos[keep], score[keep])
            points.append(pd.DataFrame({"behaviour": b, "label": label, "fpr": fpr, "tpr": tpr}))
            aucs.append({"behaviour": b, "label": label, "positives": int(pos.sum()), "negatives": int(honest.sum()),
                         "roc_auc": roc_auc_score(pos[keep], score[keep])})
    return pd.concat(points, ignore_index=True), pd.DataFrame(aucs)


def ttd_fpr_curve(test: pd.DataFrame, score, taus, persists=PERSISTS, behaviours=BEHAVIOURS) -> pd.DataFrame:
    """One row per (persist, tau, behaviour or 'all'): honest robot-episode FPR, detection rate and mean TTD."""
    replay, score = Replay(test), np.asarray(score)
    behaviour = test.groupby("run_name")["saboteur_behaviour"].first()
    rows = []
    for persist in persists:
        for tau in taus:
            flags = replay.flags(score > tau, persist)
            flags["behaviour"] = flags["run_name"].map(behaviour)
            fpr = detection_metrics(flags)["false_positive_rate"]
            for b in ("all", *behaviours):
                sab = flags[flags["is_saboteur"] & ((flags["behaviour"] == b) | (b == "all"))]
                m = detection_metrics(sab)
                rows.append({"persist": persist, "tau": float(tau), "behaviour": b, "false_positive_rate": fpr,
                             "detection_rate": m["detection_rate"], "ttd_mean": m["ttd_mean"]})
    return pd.DataFrame(rows)


def fit_select(train, val, features=FEATURES, seed: int = 0):
    """Version 3 recipe. Returns (model with tau set, persist, useful)."""
    model = fit_logistic(train, seed=seed, features=features)
    model.gate = True
    v = model.score(val)
    tau, persist, _, useful = select_flagging(val, [(t, v > t) for t in candidate_taus(v)])
    model.tau = float(tau)
    return model, persist, useful


def _report(model, persist, test) -> dict:
    rep = monitor_report(test, model.score(test), model.tau, persist)
    return {k: rep[k] for k in REPORT + ("window_recall",)}


def frequency_sensitivity(levels: dict[float, pd.DataFrame], fixed, split_seed: int = 0,
                          feature_sets=GROUP_SETS) -> tuple[pd.DataFrame, ...]:
    """levels: camouflage -> windows (saboteur runs at that level plus the saboteur-free runs, same seeds).
    fixed: (model, persist) trained at the original level. Returns (fixed-monitor rows per level x behaviour,
    feature-group ablation rows per level after retraining, standardised coefficients per level after retraining)."""
    fixed_rows, ablation, coefs = [], [], []
    for level, w in sorted(levels.items()):
        train, val, test = splits(w, split_seed)
        for b in ("all", *BEHAVIOURS):
            t = test if b == "all" else test[(test["saboteur_behaviour"] == b) | test["condition"].isin(NEGATIVE)]
            fixed_rows.append({"camouflage": level, "behaviour": b, **_report(*fixed, t)})
        for name, cols in feature_sets.items():
            model, persist, useful = fit_select(train, val, cols, split_seed)
            ablation.append({"camouflage": level, "features": name, "tau": model.tau, "persist": persist,
                             "useful": useful, **_report(model, persist, test)})
            if name == "full":
                coefs.append(model.coefficients().rename(level))
    return pd.DataFrame(fixed_rows), pd.DataFrame(ablation), pd.concat(coefs, axis=1).T.rename_axis("camouflage")


def behaviour_models(windows: pd.DataFrame, split_seed: int = 0, behaviours=BEHAVIOURS,
                     feature_sets=GROUP_SETS) -> tuple[pd.DataFrame, ...]:
    """One monitor per behaviour, trained on that behaviour's runs plus the saboteur-free runs and tested the same way.
    Returns (feature-group ablation rows per behaviour, standardised coefficients per behaviour)."""
    rows, coefs = [], []
    for b in behaviours:
        train, val, test = splits(windows[(windows["saboteur_behaviour"] == b) | windows["condition"].isin(NEGATIVE)],
                                  split_seed)
        for name, cols in feature_sets.items():
            model, persist, useful = fit_select(train, val, cols, split_seed)
            rows.append({"behaviour": b, "features": name, "tau": model.tau, "persist": persist, "useful": useful,
                         **_report(model, persist, test)})
            if name == "full":
                coefs.append(model.coefficients().rename(b))
    return pd.DataFrame(rows), pd.concat(coefs, axis=1).T.rename_axis("behaviour")
