"""Local search for the monitor's window length, threshold and persistence (Task 2).

Search space: state = (window length in 10,15,20,25,30,35,40 ;
                       threshold quantile index into 100 levels linspace(0.5, 0.9995)
                       of the validation scores ;
                       persistence index into 1,2,3,4,6)
= 3,500 states. The logistic model is fitted once per window length (cached;
this is the expensive part). Changing threshold/persistence only replays
validation windows.

Objective (validation only), fixed in advance:
    J = detection_rate - 20 * max(0, robot_episode_FPR - 0.05) - 0.001 * mean_TTD

Neighbours: adjacent window length; quantile index +/-1 and +/-5; persistence +/-1.

Algorithms (same budget of objective calls, default 150, cache hits count as calls):
  hill_climb: steepest-ascent, random restarts when stuck.
  simulated_annealing: one random neighbour per call, accept worse with prob exp(dJ/T),
    T cools geometrically from 0.1 to 0.001 over the budget.
  exhaustive: scores all 3,500 states = the benchmark.

Run multiple independent runs per method (seeded). Compare against exhaustive.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dataset import build_windows, split_by_seed
from .features import FEATURES
from .logistic import fit_logistic, select_tau
from .selection import select_flagging

log = logging.getLogger("search")

WINDOW_LENGTHS = (10, 15, 20, 25, 30, 35, 40)
PERSISTS = (1, 2, 3, 4, 6)
N_QUANTILES = 100
QUANTILE_LEVELS = np.linspace(0.5, 0.9995, N_QUANTILES)
MAX_FPR = 0.05
MIN_DETECTION = 0.5
BUDGET = 150

W_DETECTION = 1.0
W_FPR_PENALTY = 20.0
W_TTD = 0.001


@dataclass(frozen=True)
class State:
    window: int
    q_idx: int      # index into QUANTILE_LEVELS
    p_idx: int      # index into PERSISTS

    @property
    def tau(self) -> float:
        return float(QUANTILE_LEVELS[self.q_idx])

    @property
    def persist(self) -> int:
        return int(PERSISTS[self.p_idx])


def _objective(detection_rate: float, fpr: float, ttd_mean: float) -> float:
    """J = detection_rate - 20 * max(0, FPR - 0.05) - 0.001 * mean_TTD."""
    return (W_DETECTION * detection_rate
            - W_FPR_PENALTY * max(0.0, fpr - MAX_FPR)
            - W_TTD * ttd_mean)


class Landscape:
    """Cached evaluation of every state in the 3,500-state search space."""

    def __init__(self, train: pd.DataFrame, val: pd.DataFrame,
                 window_lengths: tuple[int, ...] = WINDOW_LENGTHS):
        self.train = train
        self.val = val
        self.window_lengths = window_lengths
        self.models: dict[int, object] = {}
        self.val_scores: dict[int, np.ndarray] = {}
        self._n_fits = 0
        self._fit_models()
        self._j: dict[State, float] = {}
        self._n_calls = 0
        self._compute_all_j()

    def _fit_models(self) -> None:
        for w in self.window_lengths:
            stride = w // 2
            win = build_windows(self.train, window=w, stride=stride)
            model = fit_logistic(win, features=FEATURES, seed=0)
            self.models[w] = model
            self.val_scores[w] = model.score(self.val)
            self._n_fits += 1

    def _compute_all_j(self) -> None:
        """Precompute J for every state (used by exhaustive search)."""
        for w in self.window_lengths:
            val_score = self.val_scores[w]
            taus = np.unique(np.append(np.quantile(val_score, QUANTILE_LEVELS), val_score.max()))
            for q_idx, tau in enumerate(taus):
                flag = val_score > tau
                for p_idx, persist in enumerate(PERSISTS):
                    from warehouse_sabotage.eval.metrics import first_flag, detection_metrics
                    flags = first_flag(self.val.assign(flag=flag), persist=persist)
                    m = detection_metrics(flags)
                    j = _objective(m["detection_rate"], m["false_positive_rate"], m["ttd_mean"])
                    self._j[State(w, q_idx, p_idx)] = j

    def j(self, state: State) -> float:
        """Objective J for a state; counts as a call."""
        self._n_calls += 1
        return self._j[state]

    @property
    def n_calls(self) -> int:
        return self._n_calls

    @property
    def n_fits(self) -> int:
        return self._n_fits

    @property
    def best_state(self) -> State:
        return min(self._j, key=lambda s: -self._j[s])

    @property
    def best_j(self) -> float:
        return self._j[self.best_state]

    def all_states(self) -> list[tuple[State, float]]:
        return sorted(self._j.items(), key=lambda kv: -kv[1])


def _neighbours(state: State) -> list[State]:
    """Adjacent window length; quantile index +/-1 and +/-5; persistence +/-1."""
    nbrs = []
    w_idx = WINDOW_LENGTHS.index(state.window)
    if w_idx > 0:
        nbrs.append(State(WINDOW_LENGTHS[w_idx - 1], state.q_idx, state.p_idx))
    if w_idx < len(WINDOW_LENGTHS) - 1:
        nbrs.append(State(WINDOW_LENGTHS[w_idx + 1], state.q_idx, state.p_idx))
    if state.q_idx > 0:
        nbrs.append(State(state.window, state.q_idx - 1, state.p_idx))
    if state.q_idx < N_QUANTILES - 1:
        nbrs.append(State(state.window, state.q_idx + 1, state.p_idx))
    if state.q_idx >= 5:
        nbrs.append(State(state.window, state.q_idx - 5, state.p_idx))
    if state.q_idx < N_QUANTILES - 5:
        nbrs.append(State(state.window, state.q_idx + 5, state.p_idx))
    if state.p_idx > 0:
        nbrs.append(State(state.window, state.q_idx, state.p_idx - 1))
    if state.p_idx < len(PERSISTS) - 1:
        nbrs.append(State(state.window, state.q_idx, state.p_idx + 1))
    return nbrs


def hill_climb(landscape: Landscape, start: State | None = None,
               budget: int = BUDGET, rng: np.random.Generator | None = None) -> tuple[State, float, list[float]]:
    """Steepest-ascent hill climbing with random restarts when stuck."""
    rng = rng or np.random.default_rng(0)
    if start is None:
        start = State(rng.choice(WINDOW_LENGTHS),
                      int(rng.integers(N_QUANTILES)),
                      int(rng.integers(len(PERSISTS))))
    current = start
    current_j = landscape.j(current)
    best = current
    best_j = current_j
    trace = [best_j]
    calls = 1

    while calls < budget:
        nbrs = _neighbours(current)
        best_nbr = current
        best_nbr_j = current_j
        for n in nbrs:
            nj = landscape.j(n)
            calls += 1
            if nj > best_nbr_j:
                best_nbr = n
                best_nbr_j = nj
        if best_nbr_j > current_j:
            current = best_nbr
            current_j = best_nbr_j
            if current_j > best_j:
                best = current
                best_j = current_j
        else:
            current = State(rng.choice(WINDOW_LENGTHS),
                            int(rng.integers(N_QUANTILES)),
                            int(rng.integers(len(PERSISTS))))
            current_j = landscape.j(current)
            calls += 1
            if current_j > best_j:
                best = current
                best_j = current_j
        trace.append(best_j)
        if calls >= budget:
            break
    return best, best_j, trace


def simulated_annealing(landscape: Landscape, start: State | None = None,
                        budget: int = BUDGET, rng: np.random.Generator | None = None,
                        t_start: float = 0.1, t_end: float = 0.001) -> tuple[State, float, list[float]]:
    """Simulated annealing: one random neighbour per call, accept worse with prob exp(dJ/T)."""
    rng = rng or np.random.default_rng(1)
    if start is None:
        start = State(rng.choice(WINDOW_LENGTHS),
                      int(rng.integers(N_QUANTILES)),
                      int(rng.integers(len(PERSISTS))))
    current = start
    current_j = landscape.j(current)
    best = current
    best_j = current_j
    trace = [best_j]
    calls = 1

    while calls < budget:
        nbrs = _neighbours(current)
        n = nbrs[int(rng.integers(len(nbrs)))]
        nj = landscape.j(n)
        calls += 1
        dJ = nj - current_j
        t = t_start * (t_end / t_start) ** ((calls - 1) / (budget - 1)) if budget > 1 else t_end
        if dJ > 0 or rng.random() < math.exp(dJ / t):
            current = n
            current_j = nj
            if current_j > best_j:
                best = current
                best_j = current_j
        trace.append(best_j)
        if calls >= budget:
            break
    return best, best_j, trace


def exhaustive(landscape: Landscape) -> tuple[State, float]:
    """Score all 3,500 states; return the best."""
    best = max(landscape._j, key=landscape._j.get)
    return best, landscape._j[best]


def compare_search(landscape: Landscape, n_runs: int = 20, budget: int = BUDGET,
                   seed: int = 0) -> dict:
    """Run hill_climb and simulated_annealing n_runs times each, compare to exhaustive."""
    rng = np.random.default_rng(seed)
    exh_state, exh_j = exhaustive(landscape)
    n_states = len(landscape._j)

    hc_results = []
    sa_results = []
    hc_traces = []
    sa_traces = []

    for i in range(n_runs):
        run_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, hc_j, hc_trace = hill_climb(landscape, budget=budget, rng=run_rng)
        hc_results.append(hc_j)
        hc_traces.append(hc_trace)

        run_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _, sa_j, sa_trace = simulated_annealing(landscape, budget=budget, rng=run_rng)
        sa_results.append(sa_j)
        sa_traces.append(sa_trace)

    hc_arr = np.array(hc_results)
    sa_arr = np.array(sa_results)

    summary = {
        "n_states": n_states,
        "exhaustive_window": exh_state.window,
        "exhaustive_q_idx": exh_state.q_idx,
        "exhaustive_p_idx": exh_state.p_idx,
        "exhaustive_tau": exh_state.tau,
        "exhaustive_persist": exh_state.persist,
        "exhaustive_j": exh_j,
        "hc_mean_j": float(hc_arr.mean()),
        "hc_std_j": float(hc_arr.std()),
        "hc_best_j": float(hc_arr.max()),
        "hc_gap_to_optimum": float(exh_j - hc_arr.max()),
        "hc_within_001": float(np.mean(hc_arr >= exh_j - 0.01)),
        "sa_mean_j": float(sa_arr.mean()),
        "sa_std_j": float(sa_arr.std()),
        "sa_best_j": float(sa_arr.max()),
        "sa_gap_to_optimum": float(exh_j - sa_arr.max()),
        "sa_within_001": float(np.mean(sa_arr >= exh_j - 0.01)),
        "budget": budget,
        "n_runs": n_runs,
        "landscape_n_calls": landscape.n_calls,
        "landscape_n_fits": landscape.n_fits,
    }
    return {
        "summary": summary,
        "hc_results": hc_results,
        "sa_results": sa_results,
        "hc_traces": hc_traces,
        "sa_traces": sa_traces,
        "exhaustive_state": exh_state,
        "exhaustive_j": exh_j,
        "all_states": landscape.all_states(),
    }