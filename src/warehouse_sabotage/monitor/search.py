"""Local search over the monitor's window length, threshold and persistence: hill climbing vs. simulated annealing (L04).

State = (window length, threshold quantile index, persistence index): 7 x 100 x 5 = 3,500 states. For one window length
the logistic model is fitted once on the training seeds (cached: the expensive part), and the threshold is a quantile of
the validation scores, so moving in the other two coordinates only replays validation windows. Objective, on the
validation split only, with weights fixed before any run:

    J = detection_rate - 20 * max(0, robot-episode FPR - 0.05) - 0.001 * mean TTD

A monitor over the FPR budget is penalised rather than forbidden, so the landscape stays connected. Both searches get
the same budget of objective calls (a revisited state still costs a call). The space is small enough to score every
state (``exhaustive``), which is the benchmark: how close each local search gets, and in how many calls. ``fits``
counts the distinct window lengths a run touched, a proxy for wall-clock cost. Only ``Landscape.report`` reads the test
split, once, for the chosen state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..eval.metrics import detection_metrics, monitor_report
from .ablation import PERSISTS, splits
from .features import FEATURES
from .logistic import fit_logistic
from .selection import Replay

WINDOW_LENGTHS = (10, 15, 20, 25, 30, 35, 40)
QUANTILES = np.linspace(0.5, 0.9995, 100)
BUDGET = 150

State = tuple  # (window length, quantile index, persistence index)


@dataclass
class _Fit:
    model: object
    test: pd.DataFrame
    val_score: np.ndarray
    taus: np.ndarray
    replay: Replay


class Landscape:
    """Cached objective over the state space; ``windows_by_length`` maps window length -> build_windows output."""

    def __init__(self, windows_by_length: dict[int, pd.DataFrame], split_seed: int = 0, features=FEATURES,
                 max_fpr: float = 0.05, quantiles=QUANTILES, persists=PERSISTS, ttd_weight: float = 0.001,
                 fpr_penalty: float = 20.0):
        self.frames, self.split_seed, self.features = windows_by_length, split_seed, features
        self.lengths = sorted(windows_by_length)
        self.quantiles, self.persists = np.asarray(quantiles, float), tuple(persists)
        self.max_fpr, self.ttd_weight, self.fpr_penalty = max_fpr, ttd_weight, fpr_penalty
        self._fits: dict[int, _Fit] = {}
        self._scores: dict[State, dict] = {}

    def fit(self, w: int) -> _Fit:
        if w not in self._fits:
            train, val, test = splits(self.frames[w], self.split_seed)
            model = fit_logistic(train, features=self.features, seed=self.split_seed)
            v = model.score(val)
            self._fits[w] = _Fit(model, test, v, np.quantile(v, self.quantiles), Replay(val))
        return self._fits[w]

    def metrics(self, state: State) -> dict:
        if state not in self._scores:
            w, qi, pi = state
            f = self.fit(w)
            m = detection_metrics(f.replay.flags(f.val_score > f.taus[qi], self.persists[pi]))
            det, fpr, ttd = m["detection_rate"], m["false_positive_rate"], m["ttd_mean"]
            j = det - self.fpr_penalty * max(0.0, fpr - self.max_fpr) - self.ttd_weight * ttd
            self._scores[state] = {"objective": j, "detection_rate": det, "false_positive_rate": fpr, "ttd_mean": ttd}
        return self._scores[state]

    def objective(self, state: State) -> float:
        return self.metrics(state)["objective"]

    def states(self):
        return [(w, qi, pi) for w in self.lengths for qi in range(len(self.quantiles)) for pi in range(len(self.persists))]

    def random_state(self, rng) -> State:
        return (self.lengths[int(rng.integers(len(self.lengths)))], int(rng.integers(len(self.quantiles))),
                int(rng.integers(len(self.persists))))

    def neighbours(self, state: State) -> list[State]:
        """Adjacent window length; quantile index +-1 and +-5; adjacent persistence."""
        w, qi, pi = state
        k = self.lengths.index(w)
        out = [(self.lengths[j], qi, pi) for j in (k - 1, k + 1) if 0 <= j < len(self.lengths)]
        out += [(w, j, pi) for j in (qi - 5, qi - 1, qi + 1, qi + 5) if 0 <= j < len(self.quantiles)]
        out += [(w, qi, j) for j in (pi - 1, pi + 1) if 0 <= j < len(self.persists)]
        return out

    def describe(self, state: State) -> dict:
        w, qi, pi = state
        return {"window": w, "quantile": float(self.quantiles[qi]), "tau": float(self.fit(w).taus[qi]),
                "persist": self.persists[pi]}

    def report(self, state: State) -> dict:
        """Test-split metrics of one state (call once, for the chosen state)."""
        w, qi, pi = state
        f = self.fit(w)
        rep = monitor_report(f.test, f.model.score(f.test), f.taus[qi], self.persists[pi])
        return {**self.describe(state), **{f"test_{k}": v for k, v in rep.items()}}


class _Done(Exception):
    pass


class _Run:
    """Counts objective calls, keeps the best state and the best-so-far trace (one entry per call)."""

    def __init__(self, land: Landscape, budget: int):
        self.land, self.budget, self.calls = land, budget, 0
        self.best_j, self.best_state, self.trace, self.lengths = -np.inf, None, [], set()

    def __call__(self, state: State) -> float:
        if self.calls >= self.budget:
            raise _Done
        self.calls += 1
        self.lengths.add(state[0])
        j = self.land.objective(state)
        if j > self.best_j:
            self.best_j, self.best_state = j, state
        self.trace.append(self.best_j)
        return j

    def result(self) -> dict:
        return {"best_state": self.best_state, "best_j": self.best_j, "trace": self.trace, "calls": self.calls,
                "fits": len(self.lengths)}


def hill_climb(land: Landscape, rng, budget: int = BUDGET) -> dict:
    """Steepest-ascent hill climbing with random restarts: move to the best neighbour until none improves."""
    run = _Run(land, budget)
    try:
        while True:
            s = land.random_state(rng)
            cur = run(s)
            while True:
                nbrs = land.neighbours(s)
                vals = [run(n) for n in nbrs]
                k = int(np.argmax(vals))
                if vals[k] <= cur:
                    break
                s, cur = nbrs[k], vals[k]
    except _Done:
        pass
    return run.result()


def simulated_annealing(land: Landscape, rng, budget: int = BUDGET, t_start: float = 0.1,
                        t_end: float = 0.001) -> dict:
    """One random neighbour per call; accept a worse one with probability exp(dJ / T), T cooling geometrically."""
    run = _Run(land, budget)
    try:
        s = land.random_state(rng)
        cur = run(s)
        while True:
            temp = t_start * (t_end / t_start) ** (run.calls / budget)
            nbrs = land.neighbours(s)
            n = nbrs[int(rng.integers(len(nbrs)))]
            j = run(n)
            if j >= cur or rng.random() < np.exp((j - cur) / temp):
                s, cur = n, j
    except _Done:
        pass
    return run.result()


def exhaustive(land: Landscape) -> pd.DataFrame:
    """Validation metrics of every state (the benchmark for both searches)."""
    return pd.DataFrame([{**land.describe(s), "state": s, **land.metrics(s)} for s in land.states()])


def compare_search(land: Landscape, budget: int = BUDGET, runs: int = 20, seed: int = 0, tolerance: float = 0.01):
    """Both searches ``runs`` times with the same budget and seeds. Returns (per-run table, trace table, landscape)."""
    grid = exhaustive(land)
    opt = grid["objective"].max()
    rows, traces = [], []
    for method, fn in (("hill_climbing", hill_climb), ("simulated_annealing", simulated_annealing)):
        for r in range(runs):
            res = fn(land, np.random.default_rng([seed, r]), budget)
            trace = np.asarray(res["trace"])
            hit = np.flatnonzero(trace >= opt - tolerance)
            rows.append({"method": method, "run": r, "best_objective": res["best_j"], "gap_to_optimum": opt - res["best_j"],
                         "near_optimum": bool(len(hit)), "calls_to_near_optimum": hit[0] + 1 if len(hit) else np.nan,
                         "calls": res["calls"], "fits": res["fits"], **land.describe(res["best_state"]),
                         **{k: v for k, v in land.metrics(res["best_state"]).items() if k != "objective"}})
            traces += [{"method": method, "run": r, "call": i + 1, "best_so_far": v} for i, v in enumerate(trace)]
    return pd.DataFrame(rows), pd.DataFrame(traces), grid
