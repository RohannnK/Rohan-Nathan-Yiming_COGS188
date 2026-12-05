"""Week 10 monitor trade-offs and sensitivity (TA suggestions). No simulation: reads episode logs and the saved monitor.

python scripts/week10_monitor_tradeoffs.py [--parts curves behaviours frequency]
curves:     ROC and TTD-vs-FPR curves of the V3 pooled monitor on the test split of the tiny + small monitor data.
behaviours: one monitor per saboteur behaviour (coefficients, feature-group ablation).
frequency:  the fixed V3 pooled monitor and a retrained one at camouflage 0, 0.2, 0.5, 0.8 (configs/week10_camo*.yaml;
            0.2 is the Week 7/9 data). Saboteur-free runs come from the 0.2 data at every level.
Writes results/summary/week10_*.csv and docs/media/week10_*.png.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from warehouse_sabotage.monitor.ablation import splits
from warehouse_sabotage.monitor.dataset import load_windows
from warehouse_sabotage.monitor.generalisation import NEGATIVE
from warehouse_sabotage.monitor.quarantine import load_monitor
from warehouse_sabotage.monitor.tradeoffs import (behaviour_models, frequency_sensitivity, roc_curves,
                                                  ttd_fpr_curve)
from warehouse_sabotage.viz.plots import plot_coef_heatmap, plot_frequency, plot_roc, plot_ttd_fpr

p = argparse.ArgumentParser()
p.add_argument("--parts", nargs="+", default=["curves", "behaviours", "frequency"])
p.add_argument("--monitor", default="data/models/logistic_v3_pooled.joblib")
p.add_argument("--data", default="data")
args = p.parse_args()
out, media = Path("results/summary"), Path("docs/media")

base = pd.concat([load_windows(args.data, "week7_data"), load_windows(args.data, "week9_small_data")], ignore_index=True)
mon = load_monitor(args.monitor)
model, persist = mon.model, mon.persist

if "curves" in args.parts:
    test = splits(base, 0)[2]
    score = model.score(test)
    points, aucs = roc_curves(test, score)
    aucs.to_csv(out / "week10_roc_auc.csv", index=False)
    plot_roc(points, aucs, media / "week10_roc.png")
    taus = np.unique(np.r_[np.quantile(score, np.linspace(0.5, 0.9995, 200)), model.tau, score.max()])
    curve = ttd_fpr_curve(test, score, taus)
    curve.to_csv(out / "week10_ttd_fpr.csv", index=False)
    plot_ttd_fpr(curve, (model.tau, persist), media / "week10_ttd_fpr.png")
    print(aucs.round(3).to_string(index=False))
    print(curve[(curve["behaviour"] == "all") & np.isclose(curve["tau"], model.tau)].round(3).to_string(index=False))

if "behaviours" in args.parts:
    rows, coefs = behaviour_models(base)
    rows.to_csv(out / "week10_behaviour_models.csv", index=False)
    coefs.loc["pooled (V3)"] = model.coefficients()
    coefs.to_csv(out / "week10_behaviour_coefficients.csv")
    plot_coef_heatmap(coefs, media / "week10_behaviour_coefficients.png", "monitor trained on")
    print(rows.round(3).to_string(index=False))

if "frequency" in args.parts:
    negatives = base[base["condition"].isin(NEGATIVE)]
    levels = {0.2: base}
    for c in (0, 50, 80):
        levels[c / 100] = pd.concat([load_windows(args.data, f"week10_camo{c}"), negatives], ignore_index=True)
    fixed, ablation, coefs = frequency_sensitivity(levels, (model, persist))
    fixed.to_csv(out / "week10_frequency_fixed.csv", index=False)
    ablation.to_csv(out / "week10_frequency_retrained.csv", index=False)
    coefs.to_csv(out / "week10_frequency_coefficients.csv")
    plot_frequency(fixed, ablation, media / "week10_frequency.png")
    plot_coef_heatmap(coefs, media / "week10_frequency_coefficients.png", "camouflage")
    print(fixed.round(3).to_string(index=False))
    print(ablation.round(3).to_string(index=False))
