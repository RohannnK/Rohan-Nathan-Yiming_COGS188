"""Static report figures (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = {"sarsa": "#2a78d6", "q_learning": "#eb6834"}  # categorical slots 1 and 2
LABELS = {"sarsa": "SARSA", "q_learning": "Q-learning"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_learning_curves(curves: pd.DataFrame, metric: str, ylabel: str, path: str | Path, gamma: float,
                         window: int = 20, ylim: dict[str, tuple[float, float]] | None = None) -> None:
    """Small multiples (rows: bump_prob, columns: epsilon schedule) of a per-episode metric, rolling mean over
    `window` episodes, mean line and +-1 std band across seeds, one line per method. ``ylim`` maps a schedule to
    its y range; each column has its own y scale."""
    d = curves[curves["gamma"] == gamma]
    bumps, scheds = sorted(d["bump_prob"].unique()), list(dict.fromkeys(d["schedule"]))
    fig, axes = plt.subplots(len(bumps), len(scheds), figsize=(4.2 * len(scheds), 2.8 * len(bumps)),
                             sharex=True, sharey="col", squeeze=False)
    for i, bump in enumerate(bumps):
        for j, sched in enumerate(scheds):
            ax = axes[i, j]
            _style(ax)
            for method, colour in SERIES.items():
                c = d[(d["bump_prob"] == bump) & (d["schedule"] == sched) & (d["method"] == method)]
                smooth = c.groupby("seed")[metric].transform(lambda s: s.rolling(window, min_periods=1).mean())
                stats = smooth.groupby(c["episode"]).agg(["mean", "std"])
                ax.fill_between(stats.index, stats["mean"] - stats["std"], stats["mean"] + stats["std"],
                                color=colour, alpha=0.15, linewidth=0)
                ax.plot(stats.index, stats["mean"], color=colour, linewidth=2, label=LABELS[method])
            ax.set_title(f"blocker bump p = {bump}, {sched} epsilon", fontsize=9, color=INK)
            if ylim and sched in ylim:
                ax.set_ylim(*ylim[sched])
            if i == len(bumps) - 1:
                ax.set_xlabel("training episode", fontsize=8, color=MUTED)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_paths(layout: tuple[str, ...], paths: dict[str, list[tuple[int, int]]], path: str | Path,
               title: str) -> None:
    """Draw the gridworld (shelves dark, blocker lane hatched, aisle tinted) with one greedy path per method."""
    h, w = len(layout), len(layout[0])
    fig, ax = plt.subplots(figsize=(6, 2.9))
    fills = {"x": "#52514e", "b": "#f3d3c6", "a": "#f5f4f0", "S": "#ffffff", "G": "#ffffff", ".": "#ffffff"}
    for y, row in enumerate(layout):
        for x, c in enumerate(row):
            ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=fills[c], edgecolor=GRID, linewidth=1,
                                       hatch="///" if c == "b" else None))
            if c in "SG":
                ax.text(x + 0.5, y + 0.5, c, ha="center", va="center", fontsize=10, color=INK, weight="bold")
    offsets = {"sarsa": -0.12, "q_learning": 0.12}
    for method, tiles in paths.items():
        xs = [x + 0.5 + offsets[method] for x, _ in tiles]
        ys = [y + 0.5 + offsets[method] for _, y in tiles]
        ax.plot(xs, ys, color=SERIES[method], linewidth=2, marker="o", markersize=3,
                label=f"{LABELS[method]} ({len(tiles) - 1} steps)")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_alpha_grid(summary: pd.DataFrame, metric: str, ylabel: str, path: str | Path, logy: bool = False,
                    ylim: tuple[float, float] | None = None) -> None:
    """Week 9 learning-rate grid: small multiples (rows: bump_prob, columns: epsilon schedule) of a per-cell mean
    from ``summarise_runs`` against alpha, one line per method; a ``<metric>_std`` column, if present, is a band."""
    bumps, scheds = sorted(summary["bump_prob"].unique()), list(dict.fromkeys(summary["schedule"]))
    fig, axes = plt.subplots(len(bumps), len(scheds), figsize=(2.9 * len(scheds), 2.6 * len(bumps)),
                             sharex=True, sharey=True, squeeze=False)
    for i, bump in enumerate(bumps):
        for j, sched in enumerate(scheds):
            ax = axes[i, j]
            _style(ax)
            for method, colour in SERIES.items():
                c = summary[(summary["bump_prob"] == bump) & (summary["schedule"] == sched)
                            & (summary["method"] == method)].sort_values("alpha")
                y = c[metric]
                if f"{metric.removesuffix('_mean')}_std" in c and metric.endswith("_mean"):
                    sd = c[f"{metric.removesuffix('_mean')}_std"]
                    ax.fill_between(c["alpha"], y - sd, y + sd, color=colour, alpha=0.15, linewidth=0)
                ax.plot(c["alpha"], y, color=colour, linewidth=2, marker="o", markersize=4, label=LABELS[method])
            ax.set_xscale("log")
            ax.set_xticks(sorted(summary["alpha"].unique()), [f"{a:g}" for a in sorted(summary["alpha"].unique())])
            ax.minorticks_off()
            if logy:
                ax.set_yscale("log")
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_title(f"bump p = {bump}, {sched.replace('_', ' ')}", fontsize=9, color=INK)
            if i == len(bumps) - 1:
                ax.set_xlabel("learning rate alpha", fontsize=8, color=MUTED)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


FLEETS = {"blind": ("#257de0", "blind fleet"), "monitor": ("#f47230", "monitor (V3)"),
          "oracle": ("#00b894", "oracle fleet")}  # categorical slots 1-3


def plot_retained(summary: pd.DataFrame, path: str | Path,
                  behaviours=("goal_blocker", "corridor_parker", "shelf_hider", "shelf_squatter")) -> None:
    """Week 9 full evaluation: throughput retained R = D / D(no saboteur) per behaviour, one panel per layout, bars
    for the blind, monitored and oracle fleets (error bar: std of D over episodes, divided by the no-saboteur mean),
    and the idle-robot control (blind) as a dashed line."""
    layouts = list(dict.fromkeys(summary["layout"]))
    fig, axes = plt.subplots(1, len(layouts), figsize=(4.2 * len(layouts), 3.2), sharey=True, squeeze=False)
    for ax, layout in zip(axes[0], layouts):
        _style(ax)
        s = summary[summary["layout"] == layout].set_index("condition")
        base = s.loc["no_saboteur", "deliveries_mean"]
        width = 0.26
        for k, (fleet, (colour, label)) in enumerate(FLEETS.items()):
            rows = s.loc[[f"{b}_{fleet}" for b in behaviours]]
            x = [i + (k - 1) * width for i in range(len(behaviours))]
            ax.bar(x, rows["ratio_to_no_saboteur"], width * 0.92, color=colour, label=label,
                   yerr=rows["deliveries_std"] / base, error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 0})
        ax.axhline(s.loc["idle_robot_blind", "ratio_to_no_saboteur"], color=INK, linestyle="--", linewidth=1,
                   label="idle-robot control")
        ax.set_xticks(range(len(behaviours)), [b.replace("_", "\n") for b in behaviours])
        ax.set_ylim(0, 1)
        ax.set_title(layout, fontsize=9, color=INK)
    axes[0, 0].set_ylabel("throughput retained R", fontsize=8, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


BEHAVIOUR_COLOURS = {"all": INK, "goal_blocker": "#257de0", "corridor_parker": "#f47230", "shelf_hider": "#00b894",
                     "shelf_squatter": "#f2a600"}  # categorical slots 1-4, "all" in ink


def _legend_below(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=ncol)


def plot_roc(points: pd.DataFrame, aucs: pd.DataFrame, path: str | Path) -> None:
    """Week 10: window ROC curves per behaviour, for every saboteur window and for sabotage-active windows only."""
    titles = {"robot": "every saboteur window", "active": "sabotage-active windows only"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
    for ax, (label, title) in zip(axes, titles.items()):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for b, colour in BEHAVIOUR_COLOURS.items():
            c = points[(points["label"] == label) & (points["behaviour"] == b)]
            auc = aucs[(aucs["label"] == label) & (aucs["behaviour"] == b)]["roc_auc"].iat[0]
            ax.plot(c["fpr"], c["tpr"], color=colour, linewidth=2 if b == "all" else 1.4, label=b.replace("_", " "))
            ax.text(0.98, 0.04 + 0.075 * list(BEHAVIOUR_COLOURS).index(b), f"{b.replace('_', ' ')}  {auc:.3f}",
                    ha="right", fontsize=7, color=INK, transform=ax.transAxes)
        chance = np.logspace(-4, 0, 50)
        ax.plot(chance, chance, color=MUTED, linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1)
        ax.set_title(f"{title} (AUC)", fontsize=9, color=INK)
        ax.set_xlabel("false-positive rate (honest windows, log scale)", fontsize=8, color=MUTED)
    axes[0].set_ylabel("true-positive rate", fontsize=8, color=MUTED)
    _legend_below(fig, axes[0], len(BEHAVIOUR_COLOURS))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ttd_fpr(curve: pd.DataFrame, chosen: tuple[float, int], path: str | Path, budget: float = 0.05,
                 xmax: float = 0.3) -> None:
    """Week 10: the flagging trade-off. Detection rate and mean TTD against honest robot-episode FPR as tau sweeps,
    one line per persistence value (all behaviours), then TTD per behaviour at the chosen persistence."""
    tau, persist = chosen
    persists = sorted(curve["persist"].unique())
    colours = dict(zip(persists, ("#257de0", "#f47230", "#00b894", "#f2a600")))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    allb = curve[curve["behaviour"] == "all"]
    for ax, metric, ylabel in ((axes[0], "detection_rate", "detection rate"), (axes[1], "ttd_mean", "mean TTD (steps)")):
        for p in persists:
            c = allb[allb["persist"] == p].sort_values("false_positive_rate")
            ax.plot(c["false_positive_rate"], c[metric], color=colours[p], linewidth=1.6, label=f"persist {p}")
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    at = curve[(curve["persist"] == persist) & np.isclose(curve["tau"], tau)]
    for b, colour in BEHAVIOUR_COLOURS.items():
        c = curve[(curve["persist"] == persist) & (curve["behaviour"] == b)].sort_values("false_positive_rate")
        axes[2].plot(c["false_positive_rate"], c["ttd_mean"], color=colour, linewidth=2 if b == "all" else 1.4,
                     label=b.replace("_", " "))
    for ax, metric in zip(axes, ("detection_rate", "ttd_mean", "ttd_mean")):
        _style(ax)
        ax.axvline(budget, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("honest robot-episode FPR", fontsize=8, color=MUTED)
        pt = at[at["behaviour"] == "all"]
        ax.plot(pt["false_positive_rate"], pt[metric], "o", markersize=8, markerfacecolor="white",
                markeredgecolor=INK, markeredgewidth=2, zorder=5)
    axes[0].set_title("all behaviours", fontsize=9, color=INK)
    axes[1].set_title("all behaviours", fontsize=9, color=INK)
    axes[2].set_title(f"per behaviour, persist {persist}", fontsize=9, color=INK)
    axes[2].set_ylabel("mean TTD (steps)", fontsize=8, color=MUTED)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[2].legend(frameon=False, fontsize=7, loc="upper right")
    fig.text(0.01, 0.01, f"dashed: {budget:.0%} FPR budget; open circle: chosen monitor (tau {tau:.3f}, persist {persist})",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_coef_heatmap(coefs: pd.DataFrame, path: str | Path, ylabel: str) -> None:
    """Standardised logistic coefficients, rows = models, columns = features; blue pushes towards honest, orange
    towards saboteur, grey is zero. Colours are clipped at the 90th percentile of |coefficient| so that one dominant
    feature does not hide the rest; the printed numbers are the true values."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#f0efec", "#c4511b"])
    lim = float(np.percentile(np.abs(coefs.to_numpy()), 90))
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * coefs.shape[1], 0.9 + 0.42 * coefs.shape[0]))
    im = ax.imshow(coefs.to_numpy(), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(coefs.shape[1]), [c.replace("_", " ") for c in coefs.columns], fontsize=7, color=INK,
                  rotation=30, ha="right")
    ax.set_yticks(range(coefs.shape[0]), [str(i).replace("_", " ") for i in coefs.index], fontsize=8, color=INK)
    for (i, j), v in np.ndenumerate(coefs.to_numpy()):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.7 * lim else INK)
    ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, extend="both")
    bar.ax.tick_params(labelsize=7, colors=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_frequency(fixed: pd.DataFrame, retrained: pd.DataFrame, path: str | Path) -> None:
    """Week 10: the fixed monitor (trained at camouflage 0.2) per behaviour as camouflage changes, and a monitor
    retrained at each level (all behaviours, dashed). Detection rate is 1.0 everywhere, so it is not plotted."""
    panels = (("window_roc_auc", "window ROC-AUC"), ("window_recall", "recall, sabotage-active windows"),
              ("ttd_mean", "mean TTD (steps)"),
              ("false_positive_rate", "honest robot-episode FPR"))
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 3.4))
    for ax, (metric, ylabel) in zip(axes, panels):
        _style(ax)
        for b, colour in BEHAVIOUR_COLOURS.items():
            c = fixed[fixed["behaviour"] == b]
            ax.plot(c["camouflage"], c[metric], "o-", color=colour, markersize=4, linewidth=2 if b == "all" else 1.4,
                    label=b.replace("_", " "))
        r = retrained[retrained["features"] == "full"]
        ax.plot(r["camouflage"], r[metric], "s--", color=INK, markersize=4, linewidth=1.2, label="all, retrained")
        ax.set_xlabel("camouflage (share of cover steps)", fontsize=8, color=MUTED)
        ax.set_title(ylabel, fontsize=9, color=INK)
    _legend_below(fig, axes[0], len(BEHAVIOUR_COLOURS) + 1)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
