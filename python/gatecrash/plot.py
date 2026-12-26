"""Figures of a plan and of a flight, needs matplotlib."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


def places(vehicle):
    """Where the four rotors sit, "front right", or "front" on a frame like a plus."""
    near = 0.2 * np.abs(vehicle.rotor_xy).max()

    def part(a, ahead, behind):
        return "" if abs(a) < near else ahead if a > 0 else behind

    return [f"{part(x, 'front', 'back')} {part(y, 'left', 'right')}".strip() for x, y in vehicle.rotor_xy]


def _frames(track):
    for g in track.gates:
        if len(g.size) == 1:
            a = np.linspace(0, 2 * np.pi, 40)
            yield np.asarray(g.p) + g.size[0] * np.c_[np.cos(a), np.sin(a), 0 * a]
            continue
        w, h = g.size
        left = np.array([-np.sin(g.yaw), np.cos(g.yaw), 0])
        up = np.array([np.sin(g.pitch) * np.cos(g.yaw), np.sin(g.pitch) * np.sin(g.yaw), np.cos(g.pitch)])
        corners = [(1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1)]
        yield np.array([np.asarray(g.p) + 0.5 * w * a * left + 0.5 * h * b * up for a, b in corners])


def path(ax, table, track, axes=(0, 1), norm=None):
    """The line seen along one axis, coloured by speed."""
    p, speed = table[:, 1:4][:, axes], np.linalg.norm(table[:, 4:7], axis=1)
    line = LineCollection(
        np.stack([p[:-1], p[1:]], axis=1), array=speed[:-1], cmap="viridis", norm=norm, linewidth=2, capstyle="round"
    )
    for f in _frames(track):
        ax.plot(*f[:, axes].T, color="0.35", linewidth=1.5)
    ax.add_collection(line)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_xlabel(f"{'xyz'[axes[0]]} (m)")
    ax.set_ylabel(f"{'xyz'[axes[1]]} (m)")
    return line


def plan(p, track, vehicle, rho=0.9, dt=0.005):
    """Top view, side view, speed and the four rotor thrusts against their limit, rho as in `solve`."""
    table = p.table(dt)
    fig = plt.figure(figsize=(9, 8), layout="constrained")
    grid = fig.add_gridspec(6, 2, height_ratios=[4, 1.3, 1, 1, 1, 1])
    top, side = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    line = path(top, table, track)
    path(side, table, track, (0, 2))
    fig.colorbar(line, ax=side, label="speed (m/s)")
    t = table[:, 0]
    speed = fig.add_subplot(grid[1, :])
    speed.plot(t, np.linalg.norm(table[:, 4:7], axis=1), color="black", linewidth=1)
    speed.set_ylabel("speed\n(m/s)")
    rows = [speed]
    for i, name in enumerate(places(vehicle)):
        ax = fig.add_subplot(grid[2 + i, :], sharex=speed)
        ax.axhline(rho * vehicle.f_max, color="0.6", linewidth=0.8, linestyle="--")
        ax.plot(t, table[:, 14 + i], color="black", linewidth=1)
        ax.set_ylim(0, vehicle.f_max)
        ax.set_ylabel(f"{name}\n(N)", fontsize=8)
        rows.append(ax)
    for ax in rows:
        ax.set_xlim(0, p.total)
        ax.tick_params(direction="in", top=True, right=True, labelbottom=ax is rows[-1])
        for s in p.splits:
            ax.axvline(s, color="0.85", linewidth=0.8, zorder=0)
    rows[-1].set_xlabel("time (s)")
    return fig
