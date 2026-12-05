"""Week 10 monitor trade-off curves and sensitivity helpers, on the synthetic logs."""
import numpy as np
import pytest

from monitor_helpers import synthetic_runs
from warehouse_sabotage.monitor.dataset import build_windows
from warehouse_sabotage.monitor.tradeoffs import (GROUP_SETS, behaviour_models, fit_select, frequency_sensitivity,
                                                  roc_curves, ttd_fpr_curve)
from warehouse_sabotage.monitor.ablation import splits

SETS = {k: GROUP_SETS[k] for k in ("full", "only_activity")}


@pytest.fixture(scope="module")
def windows():
    w = build_windows(synthetic_runs(n_seeds=20, steps=120, seed=0), 20, 10)
    w.loc[w["condition"] == "sabotage", "saboteur_behaviour"] = "goal_blocker"
    w.loc[w["condition"] == "clean", "condition"] = "no_saboteur"
    return w


def test_curves_are_monotone_and_match_their_auc(windows):
    test = splits(windows, 0)[2]
    score = test["idle_ticks"].to_numpy(float)  # any score works for the curve mechanics
    points, aucs = roc_curves(test, score, behaviours=("goal_blocker",))
    assert set(aucs["label"]) == {"robot", "active"} and (aucs["positives"] > 0).all()
    for _, c in points.groupby(["behaviour", "label"]):
        assert np.all(np.diff(c["fpr"]) >= 0) and np.all(np.diff(c["tpr"]) >= 0)
    curve = ttd_fpr_curve(test, score, taus=np.unique(score), persists=(1, 2), behaviours=("goal_blocker",))
    for _, c in curve[curve["behaviour"] == "all"].groupby("persist"):
        # raising tau can only remove flags
        assert np.all(np.diff(c["false_positive_rate"]) <= 1e-12) and np.all(np.diff(c["detection_rate"]) <= 1e-12)
    one, two = (curve[(curve["persist"] == p) & (curve["behaviour"] == "all")] for p in (1, 2))
    assert (two["false_positive_rate"].to_numpy() <= one["false_positive_rate"].to_numpy() + 1e-12).all()


def test_sensitivity_and_behaviour_models_run_every_feature_set(windows):
    model, persist, _ = fit_select(*splits(windows, 0)[:2])
    assert model.gate and persist >= 1
    fixed, ablation, coefs = frequency_sensitivity({0.2: windows, 0.5: windows}, (model, persist), feature_sets=SETS)
    assert len(ablation) == 2 * len(SETS) and list(coefs.index) == [0.2, 0.5]
    # the same data at both levels must give the same answers
    a, b = (ablation[ablation["camouflage"] == c].drop(columns="camouflage").reset_index(drop=True) for c in (0.2, 0.5))
    assert a.equals(b) and fixed[fixed["behaviour"] == "all"]["detection_rate"].nunique() == 1
    rows, bc = behaviour_models(windows, behaviours=("goal_blocker",), feature_sets=SETS)
    assert len(rows) == len(SETS) and list(bc.index) == ["goal_blocker"]
