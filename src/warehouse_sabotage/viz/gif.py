"""Rendering episodes to GIF. ``draw_frame`` redraws rware's picture (same colours and cell size) with Pillow from the
env state, so no pyglet window opens and no display is needed (rware's own renderer grabs focus on macOS).

The saboteur's cell is outlined in red, since rware draws every robot the same way. A robot the monitor has flagged
is outlined in yellow (outside the red box when it is the saboteur), so the frame where detection happens is visible.
``side_by_side`` puts episodes of several conditions next to each other with a caption above each (Week 10 report).
"""
from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np

from ..eval.rollout import run_episode

CELL = 31  # rware Viewer: 30 px cells plus 1 px grid lines
SHELF, SHELF_REQ, GOAL = (72, 61, 139), (0, 128, 128), (60, 60, 60)
AGENT, AGENT_LOADED = (255, 140, 0), (255, 0, 0)
STEP = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}  # rware Direction: UP, DOWN, LEFT, RIGHT


def draw_frame(w) -> np.ndarray:
    """rware's view of ``w`` (env.unwrapped) as an RGB array: shelves, goals, robots with a facing tick."""
    from PIL import Image, ImageDraw
    rows, cols = w.grid_size
    img = Image.new("RGB", (1 + cols * CELL, 2 + rows * CELL), "white")
    d = ImageDraw.Draw(img)
    for gx, gy in w.goals:
        d.rectangle([CELL * gx + 1, CELL * gy + 1, CELL * (gx + 1) - 1, CELL * (gy + 1) - 1], fill=GOAL)
        d.text((CELL * gx + 12, CELL * gy + 9), "G", fill="white")
    requested = {id(sh) for sh in w.request_queue}
    for sh in w.shelfs:
        d.rectangle([CELL * sh.x + 3, CELL * sh.y + 3, CELL * (sh.x + 1) - 2, CELL * (sh.y + 1) - 2],
                    fill=SHELF_REQ if id(sh) in requested else SHELF)
    for a in w.agents:
        cx, cy = CELL * a.x + CELL / 2, CELL * a.y + CELL / 2
        d.regular_polygon((cx, cy, 10), 6, fill=AGENT_LOADED if a.carrying_shelf else AGENT)
        dx, dy = STEP[a.dir.value]
        d.line([cx, cy, cx + 10 * dx, cy + 10 * dy], fill="black", width=2)
    return np.array(img)


def outline(frame: np.ndarray, x: int, y: int, cols: int, colour=(220, 30, 30), inset: int = 0) -> np.ndarray:
    """Draw a box around grid cell (x, y), ``inset`` pixels inside the cell edge."""
    s = 1
    frame = frame.copy()
    top, left, size = s * (CELL * y + 1 + inset), s * (CELL * x + 1 + inset), s * (CELL - 1 - 2 * inset)
    for d in range(2 * s):
        frame[top + d, left:left + size] = colour
        frame[top + size - 1 - d, left:left + size] = colour
        frame[top:top + size, left + d] = colour
        frame[top:top + size, left + size - 1 - d] = colour
    return frame


def record_frames(spec: dict, seed: int, every: int = 2, max_frames: int = 150) -> list[np.ndarray]:
    """Run one episode and return every `every`-th rendered frame (at most `max_frames`)."""
    frames, step = [], [0]

    def on_step(env):
        if step[0] % every == 0 and len(frames) < max_frames:
            w = env.unwrapped
            frame = draw_frame(w)
            for rid in (env.flag_hook() if env.flag_hook is not None else ()):
                a = w.agents[rid]
                frame = outline(frame, a.x, a.y, w.grid_size[1], colour=(240, 200, 0))
            if env.saboteur_id is not None:
                a = w.agents[env.saboteur_id]
                frame = outline(frame, a.x, a.y, w.grid_size[1], inset=2)
            frames.append(frame)
        step[0] += 1

    run_episode(spec, seed, on_step)
    return frames


def save_gif(frames, path: Path | str, fps: int = 8) -> Path:
    """Save frames as an infinitely looping GIF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, frames, duration=1000 / fps, loop=0)
    return path


def record_gif(spec: dict, seed: int, path: Path | str, every: int = 2, max_frames: int = 150, fps: int = 8) -> Path:
    """Run one episode, keep every `every`-th frame (at most `max_frames`) and save an infinitely looping GIF."""
    return save_gif(record_frames(spec, seed, every, max_frames), path, fps)


def side_by_side(clips: dict[str, list[np.ndarray]], gap: int = 8, header: int = 18) -> list[np.ndarray]:
    """Join equally sized clips left to right on white, each under its caption. A shorter clip holds its last frame."""
    from PIL import Image, ImageDraw
    n = max(len(c) for c in clips.values())
    h, w = next(iter(clips.values()))[0].shape[:2]
    base = Image.new("RGB", (len(clips) * w + (len(clips) - 1) * gap, h + header), "white")
    draw = ImageDraw.Draw(base)
    for i, caption in enumerate(clips):
        draw.text((i * (w + gap) + 4, 3), caption, fill="black")
    out = []
    for t in range(n):
        frame = np.array(base)
        for i, c in enumerate(clips.values()):
            frame[header:, i * (w + gap):i * (w + gap) + w] = c[min(t, len(c) - 1)][..., :3]
        out.append(frame)
    return out
