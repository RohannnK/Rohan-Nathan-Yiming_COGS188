"""Week 9 monitor: feature ablation, local search and hold-one-behaviour-out on the synthetic logs."""
import numpy as np
import pytest

from monitor_helpers import synthetic_runs
from warehouse_sabotage.monitor.ablation import FEATURE_SETS, evaluate, run_feature_ablation, splits
from warehouse_sabotage.monitor.dataset import build_windows
from warehouse_sabotage.monitor.features import FEATURES
from warehouse_sabotage.monitor.generalisation import leave_one_behaviour_out
from warehouse_sabotage.monitor.search import Landscape, compare_search, exhaustive, hill_climb, simulated_annealing


@pytest.fixture(scope="module")
def frames():
    eps = synthetic_runs(n_seeds=20, steps=120, seed=0)
    return {w: build_windows(eps, w, w // 2) for w in (10, 20)}


def test_feature_sets():
    assert len(FEATURE_SETS) == 19 and FEATURE_SETS["full"] == FEATURES
    assert set(FEATURE_SETS["drop_work_features"]) == set(FEATURES) - {"deliveries", "unrequested_carried"}
    assert all(set(cols) <= set(FEATURES) for cols in FEATURE_SETS.values())


def test_ablation_detects_the_parked_saboteur(frames):
    abl = run_feature_ablation(frames, (0,), 20, {"full": FEATURES, "only_activity": FEATURE_SETS["only_activity"]})
    assert list(abl["name"]) == ["window_10", "window_20", "full", "only_activity"]
    full = abl[abl["name"] == "full"].iloc[0]
    assert full["test_detection_rate"] == 1.0 and full["test_false_positive_rate"] <= 0.05
    # the window sweep at 20 is the same fit as the full feature set
    assert abl.loc[abl["name"] == "window_20", "tau"].iat[0] == full["tau"]


def test_search_never_beats_exhaustive_and_traces_are_monotone(frames):
    land = Landscape(frames, persists=(1, 2), quantiles=np.linspace(0.5, 0.99, 10))
    grid = exhaustive(land)
    assert len(grid) == 2 * 10 * 2
    for fn in (hill_climb, simulated_annealing):
        res = fn(land, np.random.default_rng(0), budget=15)
        assert res["calls"] == 15 and len(res["trace"]) == 15
        assert np.all(np.diff(res["trace"]) >= 0) and res["best_j"] <= grid["objective"].max() + 1e-12
    runs, traces, _ = compare_search(land, budget=10, runs=2)
    assert len(runs) == 4 and (runs["gap_to_optimum"] >= -1e-12).all() and len(traces) == 40
    assert set(land.report(grid.loc[grid["objective"].idxmax(), "state"])) >= {"test_detection_rate", "persist"}


def test_hold_one_behaviour_out_never_trains_on_the_held_out_behaviour(frames, monkeypatch):
    w = frames[20].copy()
    w.loc[w["condition"] == "sabotage", ["saboteur_behaviour", "condition"]] = "parker"
    w.loc[w["condition"] == "clean", "condition"] = "no_saboteur"
    seen = []
    import warehouse_sabotage.monitor.generalisation as gen

    def spy(train, val, test, **kw):
        seen.append((set(train["saboteur_behaviour"]), set(test["episode_seed"]) & set(train["episode_seed"])))
        return evaluate(train, val, test, **kw) if "parker" in set(train["saboteur_behaviour"]) else {}

    monkeypatch.setattr(gen, "evaluate", spy)
    rows = leave_one_behaviour_out(w, (0,), behaviours=("parker",))
    assert list(rows["mode"]) == ["held_out", "seen"]
    (held_beh, held_overlap), (seen_beh, seen_overlap) = seen
    assert "parker" not in held_beh and "parker" in seen_beh and not held_overlap and not seen_overlap


def test_delivering_gate():
    from monitor_helpers import episode
    from warehouse_sabotage.monitor.features import window_table
    from monitor_helpers import GOALS, HIGHWAYS
    # robot 0 carries a requested shelf down corridor x=3 towards the goals; robot 1 carries it back up; robot 2 is empty
    down = [(3, min(1 + t // 3, 9)) for t in range(25)]
    df = episode([down, down[::-1], down], carrying_requested=False)
    df.loc[df["robot_id"] < 2, ["carrying_shelf_id", "carrying_requested"]] = [5, True]
    w = window_table(df, HIGHWAYS, GOALS)
    assert list(w.sort_values("robot_id")["delivering"]) == [True, False, False]

    class Pipe:
        def predict_proba(self, X):
            return np.tile([0.1, 0.9], (len(X), 1))

    from warehouse_sabotage.monitor.logistic import LogisticMonitorModel
    m = LogisticMonitorModel(Pipe())
    assert (m.score(w) == 0.9).all()
    m.gate = True
    assert list(m.score(w.sort_values("robot_id"))) == [0.0, 0.9, 0.9]
    del m.gate  # a model pickled before Week 9 has no gate attribute and must score as before
    assert (m.score(w) == 0.9).all()


def test_layout_transfer_matches_the_standard_fit_and_pools_by_seed(frames):
    from warehouse_sabotage.monitor.generalisation import layout_transfer
    a = frames[20].assign(layout="a")
    b = frames[20].assign(layout="b", run_name=frames[20]["run_name"] + "_b")
    table, models = layout_transfer({"a": a, "b": b}, {"a": ("a",), "pooled": ("a", "b")}, gate=False)
    assert len(table) == 4 and set(table["test_layout"]) == {"a", "b"}
    # source a on layout a is exactly the Version 2 fit-select-report of evaluate()
    ref = evaluate(*splits(a, 0))
    row = table[(table["source"] == "a") & (table["test_layout"] == "a")].iloc[0]
    assert (row["tau"], row["persist"]) == (ref["tau"], ref["persist"])
    assert row["detection_rate"] == ref["test_detection_rate"]
    assert models["pooled"][0].gate is False and set(models) == {"a", "pooled"}


def test_load_windows_rebuilds_a_stale_cache(tmp_path):
    from warehouse_sabotage.eval.logging import write_episode
    from warehouse_sabotage.monitor.dataset import load_windows
    eps = synthetic_runs(n_seeds=2, steps=60, seed=0)
    for (run, seed), ep in eps.groupby(["run_name", "episode_seed"]):
        write_episode(ep, tmp_path, f"p__{run}", seed)
    fresh = load_windows(tmp_path, "p")
    fresh.drop(columns="delivering").to_parquet(tmp_path / "windows" / "p_w20_s10.parquet")  # cache from older code
    assert list(load_windows(tmp_path, "p").columns) == list(fresh.columns)
