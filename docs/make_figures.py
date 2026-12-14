# -*- coding: utf-8 -*-
"""
Regenerate the README figures headlessly.

Run from the repository root:
    python docs/make_figures.py

Outputs (docs/img/):
    start.png            initial state x0 = (100/6, ..., 100/6)
    bomb_flight.png      bomb in flight (state not yet moved)
    repair.png           right after impact: off the hyperplane sum(x)=100
    optimum.png          converged state, KKT satisfied
    kkt_multipliers.png  grad f(x*) - nu* per variable, with bound status
    kkt_run.gif          optimize -> bomb -> repair -> re-optimize
"""

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
# Ignore any local matplotlibrc so the figures are reproducible, then add a
# fallback font that has the button glyphs (e.g. U+23F8 pause) if installed.
matplotlib.rcdefaults()
matplotlib.rcParams["font.family"] = ["DejaVu Sans", "Symbola"]

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import kkt_animation as k  # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, "docs", "img")
SEED = 7
DPI_PNG = 100
GIF_SCALE = 0.5


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def new_game():
    """Fresh game with a fixed seed and the animation timer stopped."""
    game = k.KKTStoneGame()
    # FuncAnimation calls game.update() on the first draw event (which savefig
    # triggers) and on every timer tick; both would advance the state machine.
    # Detach it so every step below is explicit.
    game.fig.canvas.mpl_disconnect(game.anim._first_draw_id)
    game.anim.event_source.stop()
    game.rng = np.random.default_rng(SEED)
    return game


def render(game):
    """Draw the current state exactly as the interactive loop does."""
    game.draw_main_panel()
    game.draw_bar()
    game.draw_metrics()


def save_png(game, name):
    path = os.path.join(OUT_DIR, name)
    game.fig.savefig(path, dpi=DPI_PNG)
    print("wrote", path)


def frame_to_image(fig):
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy())


def set_bomb_progress(game, u):
    """
    The bomb flight is timed with wall-clock time (0.25 s). For reproducible
    frames we back-date its start so that bomb_progress() returns u.
    """
    game.stone_start_time = time.perf_counter() - u * game.stone_seconds


def advance(game, n_steps):
    """Run n_steps of the state machine without drawing."""
    for _ in range(n_steps):
        if game.mode == "repair":
            game.step_repair()
        elif game.mode == "optimize":
            game.step_optimize()
        if game.explosion_remaining > 0:
            game.explosion_remaining -= 1


# ------------------------------------------------------------
# Static screenshots
# ------------------------------------------------------------

def make_screenshots():
    game = new_game()

    # 1. Initial state
    render(game)
    save_png(game, "start.png")

    # 2. Optimize part of the way, then drop a bomb and freeze mid-flight
    advance(game, 60)
    game.throw_stone()
    set_bomb_progress(game, 0.75)
    render(game)
    save_png(game, "bomb_flight.png")

    # 3. Impact: state jumps to a random point of the box, off the hyperplane
    set_bomb_progress(game, 1.0)
    game.step_stone()
    render(game)
    save_png(game, "repair.png")

    # 4. Run to convergence
    for _ in range(5000):
        if game.mode == "done":
            break
        advance(game, 1)
    render(game)
    save_png(game, "optimum.png")
    plt.close(game.fig)


def make_multiplier_chart():
    """grad f(x*) - nu* = lambda_U - lambda_L, one bar per variable."""
    g = k.grad_f(k.X_OPT) - k.NU_OPT
    labels = [f"x{i + 1} = {k.X_OPT[i]:g}" for i in range(k.N)]

    status = []
    for xi in k.X_OPT:
        if xi <= k.LOWER + 1e-9:
            status.append("lower bound active")
        elif xi >= k.UPPER - 1e-9:
            status.append("upper bound active")
        else:
            status.append("interior")

    bar_color = "#257de0"
    text_primary = "#191919"
    text_secondary = "#666666"

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ypos = np.arange(k.N)[::-1]
    ax.barh(ypos, g, height=0.55, color=bar_color)
    ax.axvline(0, color=text_secondary, linewidth=1.0)

    for yp, gi, st in zip(ypos, g, status):
        if gi > 0:
            x_text, ha = gi + 0.12, "left"
        elif gi < 0:
            x_text, ha = gi - 0.12, "right"
        else:
            x_text, ha = 0.12, "left"
        value = "0" if gi == 0 else f"{gi:+.0f}".replace("-", "\u2212")
        ax.text(x_text, yp, f"{value}   ({st})", va="center", ha=ha,
                fontsize=10, color=text_primary)

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, color=text_primary)
    ax.set_xlim(-8.5, 8.5)
    ax.set_xlabel(r"$\partial f/\partial x_i(x^\star) - \nu^\star \;=\; \lambda^U_i - \lambda^L_i$",
                  color=text_primary)
    ax.set_title(r"KKT sign pattern at $x^\star$ with $\nu^\star = 1$",
                 color=text_primary, loc="left")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=text_secondary)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()

    path = os.path.join(OUT_DIR, "kkt_multipliers.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------
# Animated GIF
# ------------------------------------------------------------

def make_gif(frame_every=10, flight_frames=5, hold_frames=15):
    game = new_game()
    frames = []

    def grab():
        render(game)
        frames.append(frame_to_image(game.fig))

    def run_until(condition, limit=4000):
        steps = 0
        while not condition() and steps < limit:
            advance(game, 1)
            steps += 1
            if steps % frame_every == 0:
                grab()

    # Phase 1: optimize from x0 for a while
    grab()
    run_until(lambda: game.iterations >= 90)

    # Phase 2: bomb flight, frame by frame
    game.throw_stone()
    for j in range(flight_frames + 1):
        set_bomb_progress(game, j / flight_frames)
        if j == flight_frames:
            game.step_stone()
        grab()

    # Phase 3: explosion + repair, every other step (short)
    while game.mode == "repair":
        advance(game, 2)
        grab()

    # Phase 4: re-optimize until done
    run_until(lambda: game.mode == "done")
    for _ in range(hold_frames):
        grab()

    size = (int(frames[0].width * GIF_SCALE), int(frames[0].height * GIF_SCALE))
    # RGB frames: Pillow builds an adaptive 256-color palette per frame,
    # which keeps the six series colors (incl. their transparent shades) intact.
    small = [im.resize(size, Image.LANCZOS) for im in frames]
    path = os.path.join(OUT_DIR, "kkt_run.gif")
    small[0].save(path, save_all=True, append_images=small[1:], duration=90, loop=0,
                  optimize=True)
    plt.close(game.fig)
    print("wrote", path, f"({len(frames)} frames)")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    make_screenshots()
    make_multiplier_chart()
    make_gif()
