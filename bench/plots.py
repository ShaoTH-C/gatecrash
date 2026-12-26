"""Recreate the README figures from a fresh plan and the benchmark summaries."""

import json
from pathlib import Path

import gatecrash as gc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import AutoMinorLocator

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "docs"
INK, GREY, BLUE, RED = "#111111", "#535353", "#154598", "#bd241d"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.linewidth": 1.12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "legend.fancybox": False,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    DEST.mkdir(exist_ok=True)
    fig.savefig(DEST / f"{name}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)


def canvas(height):
    fig, ax = plt.subplots(figsize=(11, height / 100))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 1100), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, size=12, color=INK):
    ax.text(x, y, text, ha="center", va="center", family="sans-serif", fontsize=size, color=color)


def route(ax, *points, color=INK):
    ax.plot(*zip(*points[:-1], strict=True), color=color, lw=1.1, solid_capstyle="projecting")
    ax.annotate(
        "",
        points[-1],
        points[-2],
        arrowprops=dict(arrowstyle="-|>", color=color, shrinkA=0, shrinkB=0, lw=1.1, mutation_scale=14),
    )


def profile():
    track = gc.Track.load("split-s")
    plan = gc.solve(gc.Vehicle.load("kingfisher"), track, rho=0.9)
    t, x, y, z, *vel = plan.table(0.005)[:, :7].T
    speed = np.linalg.norm(vel, axis=0)
    fig = plt.figure(figsize=(11, 6.15))
    grid = fig.add_gridspec(
        2, 2, width_ratios=(1.08, 1), left=0.08, right=0.975, bottom=0.14, top=0.92, hspace=0.48, wspace=0.31
    )
    path, spd, alt = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    for ax, letter in zip((path, spd, alt), "abc", strict=True):
        ax.set_title(f"({letter})", loc="left", pad=7, fontsize=14, fontweight="bold")
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    points = np.c_[x, y]
    line = LineCollection(np.stack((points[:-1], points[1:]), 1), cmap="plasma", linewidth=2.1)
    line.set_array(speed[:-1])
    path.add_collection(line)
    for i, gate in enumerate(track.gates):
        if i == 4:
            continue
        d = np.array([-np.sin(gate.yaw), np.cos(gate.yaw)]) * gate.size[0] / 2
        a, b = gate.p[:2] - d, gate.p[:2] + d
        path.plot(*np.stack((a, b)).T, "-|", color=INK, ms=5, lw=1.5)
        label = "3, 4" if i == 3 else str(i)
        xy = [(8, -14), (10, 3), (10, -15), (6, 14), (0, 0), (1, -16), (1, 9)][i]
        path.annotate(label, gate.p[:2], xy, textcoords="offset points", color=INK, fontsize=12)
    path.scatter(x[0], y[0], s=48, c=RED, marker="D", zorder=3)
    path.annotate("Start", (x[0], y[0]), (0, 11), textcoords="offset points", color=RED, ha="center")
    path.set(aspect="equal", xlabel="World x (m)", ylabel="World y (m)", xlim=(-9, 14), ylim=(-9, 10))
    fig.colorbar(
        line,
        ax=path,
        location="bottom",
        pad=0.2,
        fraction=0.045,
        aspect=27,
        label="Speed (m/s)",
        ticks=[0, 5, 10, 15, 20],
    )
    for ax, values, label, color in ((spd, speed, "Speed (m/s)", BLUE), (alt, z, "Height (m)", RED)):
        ax.plot(t, values, color=color, lw=1.5)
        for split in plan.splits:
            ax.axvline(split, color=GREY, lw=0.7, ls=":", zorder=0)
        ax.scatter(plan.splits, np.interp(plan.splits, t, values), c=color, edgecolor="white", s=40, zorder=3)
        ax.set(xlim=(0, 6.35), ylim=(0, values.max() * 1.2), ylabel=label)
    alt.set_xlabel("Plan time (s)")
    save(fig, "profile")


def loop():
    fig, ax = canvas(365)
    blue = "#eaf2fb"
    ax.add_patch(Polygon([(35, 36), (182, 36), (163, 106), (16, 106)], fc="white", ec=INK))
    label(ax, 98, 71, "Gates and\nvehicle limits")
    for x, y, w, text, fill in [
        (227, 36, 168, "Trajectory\noptimization", "white"),
        (467, 36, 156, "Reference\ntiming", "white"),
        (692, 36, 144, "MPC\n100 Hz", blue),
        (908, 36, 162, "Rate control\n1 kHz", blue),
        (908, 249, 162, "Flight\ndynamics", "#f5f5f5"),
        (608, 249, 178, "State estimation\n1 kHz", "white"),
        (266, 249, 170, "Disturbance\nestimation", "white"),
    ]:
        ax.add_patch(Rectangle((x, y), w, 70, fc=fill, ec=INK, lw=1.15))
        label(ax, x + w / 2, y + 35, text)
    for x in (236, 386):
        ax.plot([x, x], [36, 106], color=INK, lw=0.9)
    for start, end in ((173, 227), (395, 467), (623, 692), (836, 908)):
        route(ax, (start, 71), (end, 71))
    label(ax, 431, 53, "Plan", 10)
    label(ax, 657, 53, "Target", 10)
    label(ax, 872, 48, "Rates,\nthrust", 10)
    route(ax, (989, 106), (989, 249))
    label(ax, 1036, 176, "Motor\ninputs", 10.5)
    route(ax, (908, 284), (786, 284))
    label(ax, 847, 257, "Delayed pose\nand IMU", 10.5)
    route(ax, (608, 284), (436, 284))
    label(ax, 522, 266, "Estimated state", 10.5)
    route(ax, (697, 249), (697, 180), (764, 180), (764, 106), color=BLUE)
    label(ax, 822, 166, "State feedback", 10.5, BLUE)
    route(ax, (351, 249), (351, 180), (545, 180), (545, 106), color=BLUE)
    label(ax, 448, 165, "Wind and rotor scale", 10.5, BLUE)
    save(fig, "loop")


def experiments():
    data = json.loads((HERE / "out/state_errors.json").read_text())
    moving = json.loads((HERE / "out/moving_gates-split-s.json").read_text())["rows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.0))
    fig.subplots_adjust(left=0.079, right=0.982, wspace=0.21, top=0.89, bottom=0.272)
    for ax, letter in ((left, "a"), (right, "b")):
        ax.set_title(f"({letter})", loc="left", pad=8, fontsize=14, fontweight="bold")
        ax.set(ylim=(-4, 108), yticks=np.arange(0, 101, 20))
        ax.yaxis.set_minor_locator(AutoMinorLocator(4))
    left.xaxis.set_minor_locator(AutoMinorLocator(5))
    right.set_ylim(bottom=0)
    left.set_ylabel("Finished races (%)")
    for driver, label, marker, color in [
        ("mpc", "MPC", "o", BLUE),
        ("geometric", "Geometric", "s", INK),
        ("lqr", "LQR", "^", RED),
    ]:
        rows = [r for r in data["rows"] if r["driver"] == driver and r["errors"] == "heading" and r["eps_side"] == 1e-4]
        rates = []
        for m in data["margin"]:
            group = [r for r in rows if r["margin"] == m]
            rates.append(sum(r["finished"] for r in group) / sum(r["races"] for r in group))
        left.plot(
            np.multiply(100, data["margin"]),
            np.multiply(100, rates),
            lw=1.5,
            color=color,
            marker=marker,
            ms=6,
            mec=color,
            mfc="white" if driver == "geometric" else color,
            ls={"mpc": "-", "geometric": "--", "lqr": "-."}[driver],
            mew=0.85,
            label=label,
        )
    left.set(xlabel="Planned frame clearance (cm)", xticks=np.arange(0, 36, 5))
    for i, (key, title, color) in enumerate(
        [("kept", "Fixed plan", "#eeeeee"), ("now", "Current", "#93b4d5"), ("ahead", "Predicted", "#336399")]
    ):
        cells = [r[key] for r in moving]
        x = np.array([r["reach"] for r in moving]) + (i - 1) * 0.24
        y = np.array([r["finished"] / r["races"] for r in cells])
        lo, hi = (np.array([r[k] for r in cells]) for k in ("low", "high"))
        right.bar(x, 100 * y, color=color, width=0.21, label=title, edgecolor=INK, lw=0.85)
        right.errorbar(
            x,
            100 * y,
            100 * np.maximum(0, np.array([y - lo, hi - y])),
            fmt="none",
            capsize=3.5,
            elinewidth=1.3,
            color=INK,
        )
    right.set(xticks=[1, 2, 3], xlabel="Horizontal swing, peak to peak (m)")
    for ax in (left, right):
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.235),
            ncol=3,
            frameon=False,
            fontsize=11.7,
            columnspacing=1,
            handlelength=1.5,
            handletextpad=0.5,
        )
    save(fig, "experiments")


if __name__ == "__main__":
    profile()
    loop()
    experiments()
