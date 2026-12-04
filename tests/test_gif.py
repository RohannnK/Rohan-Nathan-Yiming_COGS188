"""GIF frames and side-by-side composition (no display)."""
import numpy as np

from warehouse_sabotage.env.make_env import make_env
from warehouse_sabotage.viz.gif import AGENT, AGENT_LOADED, CELL, GOAL, SHELF_REQ, draw_frame, side_by_side


def test_side_by_side_places_clips_and_holds_the_last_frame():
    a = [np.full((40, 30, 3), v, np.uint8) for v in (1, 2, 3)]
    b = [np.full((40, 30, 4), 9, np.uint8)]  # RGBA, shorter
    out = side_by_side({"a": a, "b": b}, gap=2, header=18)
    assert len(out) == 3 and out[0].shape == (58, 62, 3)
    assert (out[2][18:, :30] == 3).all() and (out[2][18:, 32:] == 9).all() and (out[2][18:, 30:32] == 255).all()


def test_draw_frame_matches_the_env_state():
    env = make_env({"layout": "tiny_choke", "n_agents": 4})
    env.reset(seed=0)
    w = env.unwrapped
    f = draw_frame(w)
    assert f.shape == (2 + 11 * CELL, 1 + 10 * CELL, 3)
    gx, gy = w.goals[0]
    assert tuple(f[CELL * gy + 2, CELL * gx + 2]) == GOAL
    sh = w.request_queue[0]
    assert tuple(f[CELL * sh.y + 4, CELL * sh.x + 4]) == SHELF_REQ
    for a in w.agents:  # robot centre is its colour
        assert tuple(f[CELL * a.y + 15, CELL * a.x + 15 + (5 if a.dir.value == 2 else -5)]) in (AGENT, AGENT_LOADED)
