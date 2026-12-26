"""Recreate the README figures from a fresh plan and the benchmark summaries."""

import json
from pathlib import Path

import gatecrash as gc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "docs"
INK, GREY, GRID = "#132e46", "#41586c", "#dae3eb"
BLUE, RED, GREEN = "#165eab", "#b3451b", "#007764"
mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.labelcolor": INK,
        "axes.edgecolor": GREY,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    DEST.mkdir(exist_ok=True)
    fig.savefig(DEST / f"{name}.png", dpi=180, metadata={"Software": None})
    plt.close(fig)


def canvas(height):
    fig, ax = plt.subplots(figsize=(11, height / 100))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 1100), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def block(ax, x, y, w, title, label, color=BLUE, h=71):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=6",
            edgecolor=color,
            facecolor=mpl.colors.to_rgba(color, 0.055),
            linewidth=1.2,
        )
    )
    ax.text(x + w / 2, y + h / 2 - 12, title, ha="center", va="center", weight="bold", color=color)
    ax.text(x + w / 2, y + h / 2 + 12, label, ha="center", va="center", fontsize=10.5)


def arrow(ax, start, end, color=GREY):
    ax.annotate(
        "",
        end,
        start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            shrinkA=1,
            shrinkB=1,
            lw=1.3,
            mutation_scale=14,
        ),
    )


def profile():
    track = gc.Track.load("split-s")
    plan = gc.solve(gc.Vehicle.load("kingfisher"), track, rho=0.9)
    t, x, y, z, *vel = plan.table(0.005)[:, :7].T
    speed = np.linalg.norm(vel, axis=0)
    fig = plt.figure(figsize=(11, 5.3))
    grid = fig.add_gridspec(
        2, 2, width_ratios=(1.08, 1), left=0.07, right=0.955, bottom=0.14, top=0.88, hspace=0.52, wspace=0.29
    )
    path, spd, alt = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    for ax, title in ((path, "A    Split-S course"), (spd, "B    Speed"), (alt, "C    Height")):
        ax.set_title(title, loc="left", pad=14, color=INK, weight="bold")
        ax.grid(color=GRID, lw=0.7)
    points = np.c_[x, y]
    line = LineCollection(np.stack((points[:-1], points[1:]), 1), cmap="viridis", linewidth=3)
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
        path.annotate(label, gate.p[:2], xy, textcoords="offset points", color=INK, fontsize=10, weight="bold")
    path.scatter(x[0], y[0], s=48, c=RED, marker="D", zorder=3)
    path.annotate("Start", (x[0], y[0]), (0, 11), textcoords="offset points", color=RED, ha="center")
    path.set(aspect="equal", xlabel="World x (m)", ylabel="World y (m)", xlim=(-9, 14), ylim=(-9, 10))
    fig.colorbar(line, ax=path, location="bottom", pad=0.2, fraction=0.05, aspect=32, label="Speed (m/s)")
    for ax, values, label, color in ((spd, speed, "Speed (m/s)", BLUE), (alt, z, "Height (m)", GREEN)):
        ax.plot(t, values, color=color, lw=2)
        for split in plan.splits:
            ax.axvline(split, color=GREY, lw=0.7, ls=":", zorder=0)
        ax.scatter(plan.splits, np.interp(plan.splits, t, values), c=color, edgecolor="white", s=48, zorder=3)
        ax.set(xlim=(0, 6.35), ylim=(0, values.max() * 1.2), ylabel=label)
    alt.set_xlabel("Plan time (s)")
    save(fig, "profile")


def loop():
    fig, ax = canvas(293)
    block(ax, 22, 20, 206, "Vehicle + gates", "Limits and clearances", GREY)
    block(ax, 270, 20, 235, "Trajectory solver", "Primal–dual iterations")
    block(ax, 547, 20, 233, "Reference timing", "Local speed and tilt")
    block(ax, 822, 20, 252, "MPC  ·  100 Hz", "Rates and collective thrust")
    block(ax, 22, 199, 206, "Adaptation", "Wind and rotor scale", GREEN)
    block(ax, 270, 199, 235, "State estimator", "Delayed pose + IMU", GREEN)
    block(ax, 547, 199, 233, "Flight dynamics", "Rotors, drag, battery", RED)
    block(ax, 822, 199, 252, "Rate loop  ·  1 kHz", "Mixer and motor limits", RED)
    for a, b in ((228, 270), (505, 547), (780, 822)):
        arrow(ax, (a, 55), (b, 55))
        arrow(ax, (b, 234), (a, 234))
    arrow(ax, (948, 91), (948, 199))
    ax.plot([125, 125, 633], [199, 137, 137], color=GREEN, lw=1.2)
    arrow(ax, (633, 137), (633, 91), GREEN)
    ax.text(151, 128, "Estimated disturbances", color=GREEN, fontsize=10)
    ax.plot([387, 387, 863], [199, 170, 170], color=GREEN, lw=1.2)
    arrow(ax, (863, 170), (863, 91), GREEN)
    ax.text(410, 161, "State feedback", color=GREEN, fontsize=10)
    save(fig, "loop")


def experiments():
    data = json.loads((HERE / "out/state_errors.json").read_text())
    moving = json.loads((HERE / "out/moving_gates-split-s.json").read_text())["rows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=0.079, right=0.982, wspace=0.21, top=0.85, bottom=0.272)
    for ax, title in ((left, "A    Estimator error replay"), (right, "B    Moving gates")):
        ax.set_title(title, loc="left", pad=16, weight="bold", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set(ylim=(-4, 105), yticks=np.arange(0, 101, 20))
    left.set_ylabel("Finished races (%)")
    for driver, label, marker, color in [
        ("mpc", "MPC", "o", BLUE),
        ("geometric", "Geometric", "s", GREEN),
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
            lw=1.9,
            color=color,
            marker=marker,
            ms=7,
            mec="white",
            mew=0.85,
            label=label,
        )
    left.set(xlabel="Planned frame clearance (cm)", xticks=np.arange(0, 36, 5))
    for i, (key, title, color) in enumerate(
        [("kept", "Fixed plan", GREY), ("now", "Current", GREEN), ("ahead", "Predicted", BLUE)]
    ):
        cells = [r[key] for r in moving]
        x = np.array([r["reach"] for r in moving]) + (i - 1) * 0.24
        y = np.array([r["finished"] / r["races"] for r in cells])
        lo, hi = (np.array([r[k] for r in cells]) for k in ("low", "high"))
        right.bar(x, 100 * y, color=color, width=0.21, label=title, alpha=0.89)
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
            fontsize=10.7,
            columnspacing=1,
            handlelength=1.5,
            handletextpad=0.5,
        )
    save(fig, "experiments")


if __name__ == "__main__":
    profile()
    loop()
    experiments()
