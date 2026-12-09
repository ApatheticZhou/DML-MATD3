"""Trajectory plots and animation for DML-MATD3 evaluation."""
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from usv_env import N_USV, SIDE_M


def _scene(ax, visual):
    ax.set(xlim=(0, SIDE_M), ylim=(0, SIDE_M), xlabel="X (m)", ylabel="Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    for center, radius in zip(visual["static_centers"], visual["static_radii"]):
        ax.add_patch(Circle(center, radius, color="dimgray", alpha=0.7))
    colors = plt.get_cmap("tab20")(np.arange(N_USV) / 20)
    for i in range(N_USV):
        ax.plot(*visual["starts"][i], marker="o", color=colors[i], markersize=3)
        ax.plot(*visual["goals"][i], marker="*", color=colors[i], markersize=8)
    return colors


def save_trajectory(visual, path, title):
    path = Path(path)
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    colors = _scene(ax, visual)
    for i in range(N_USV):
        path_i = visual["positions"][:, i]
        ax.plot(path_i[:, 0], path_i[:, 1], color=colors[i], linewidth=1.2)
        ax.plot(*path_i[-1], marker="^", color=colors[i], markersize=6)
    for j, radius in enumerate(visual["dynamic_radii"]):
        path_j = visual["dynamic_positions"][:, j]
        ax.plot(path_j[:, 0], path_j[:, 1], color="darkorange", alpha=0.45,
                linestyle="--", linewidth=0.8)
        ax.add_patch(Circle(path_j[-1], radius, color="darkorange", alpha=0.55))
    ax.set_title(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def show_animation(visual, title, interval_ms=80, gif_path=None, show=True):
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    colors = _scene(ax, visual)
    lines = [ax.plot([], [], color=colors[i], linewidth=1.2)[0]
             for i in range(N_USV)]
    initial = visual["positions"][0]
    vessels = ax.scatter(initial[:, 0], initial[:, 1], s=55, marker="^",
                         c=colors, zorder=5)
    moving = [Circle((0, 0), radius, color="darkorange", alpha=0.6)
              for radius in visual["dynamic_radii"]]
    for patch in moving:
        ax.add_patch(patch)
    count = len(visual["positions"])
    playing = False
    close_timer = None

    def draw(frame):
        nonlocal close_timer
        positions = visual["positions"]
        for i, line in enumerate(lines):
            line.set_data(positions[:frame + 1, i, 0], positions[:frame + 1, i, 1])
        vessels.set_offsets(positions[frame])
        for j, patch in enumerate(moving):
            patch.center = visual["dynamic_positions"][frame, j]
        ax.set_title(f"{title} | step {frame}/{count - 1}")
        if playing and frame == count - 1 and close_timer is None:
            close_timer = fig.canvas.new_timer(interval=1200)
            close_timer.single_shot = True
            close_timer.add_callback(lambda: plt.close(fig))
            close_timer.start()
        return [*lines, vessels, *moving]

    animation = FuncAnimation(fig, draw, frames=count, interval=interval_ms,
                              repeat=False, blit=False)
    if gif_path is not None:
        animation.save(gif_path, writer=PillowWriter(fps=max(1, round(1000 / interval_ms))))
    if show:
        playing = True
        plt.show(block=True)
    plt.close(fig)
