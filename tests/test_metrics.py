"""Fleet metrics: blocked moves (near-collision proxy)."""
import pandas as pd

from warehouse_sabotage.eval.metrics import blocked_moves


def test_blocked_moves_counts_forward_attempts_that_did_not_move():
    rows = [  # robot 0 honest: 3 forward (1 blocked), 1 turn; robot 1 saboteur: ignored
        (0, False, 1, True), (0, False, 1, False), (0, False, 2, False), (0, False, 1, True),
        (1, True, 1, False), (1, True, 1, False), (1, True, 0, False), (1, True, 0, False)]
    log = pd.DataFrame(rows, columns=["robot_id", "is_saboteur", "action", "moved"]).assign(
        run_name="r", condition="c", layout="tiny", episode_seed=1)
    row = blocked_moves(log).iloc[0]
    assert (row["forward"], row["blocked"]) == (3, 1) and row["blocked_per_100_robot_steps"] == 25.0
