"""Draws the figures of the README from the results in out/."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

ROOT = Path(__file__).parents[1]
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
    "font.size": 11,
    "axes.linewidth": 1.1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.minor.size": 2.5,
    "ytick.minor.size": 2.5,
    "lines.linewidth": 1.3,
    "lines.markersize": 5.5,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
}
BEST = {"color": "black", "marker": "s", "label": "replanned"}
FLOWN = {
    "mpc": {"color": "#154598", "marker": "o", "label": "MPC"},
    "geometric": {"color": "#bf2419", "marker": "^", "label": "geometric"},
}
NAMES = {"mass": "mass", "drag": "drag", "motor_tau": "motor time constant", "v_pitch": "thrust loss speed"}


def read(name):
    return json.loads((ROOT / "bench" / "out" / f"{name}.json").read_text(encoding="utf-8"))


def finish(ax):
    ax.margins(x=0.09)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def flown(ax, x, runs, key, scale, style):
    """filled where every race finished, open where some did, nothing where none did"""
    y = np.array([scale * r[key] if r[key] is not None and r["finished"] else np.nan for r in runs])
    ci = np.array([scale * (r[f"{key}_ci"] or 0) if r["finished"] else np.nan for r in runs])
    ax.errorbar(x, y, ci, fmt="none", ecolor=style["color"], elinewidth=1, capsize=2.5)
    ax.plot(x, y, color=style["color"])
    for a, b, r in zip(x, y, runs, strict=True):
        whole = r["finished"] == r["races"]
        ax.plot(a, b, style["marker"], color=style["color"], markerfacecolor=style["color"] if whole else "white")
        if not whole and r["finished"]:
            text = f"{r['finished']}/{r['races']}"
            ax.annotate(
                text, (a, b), (-8, -3), textcoords="offset points", ha="right", fontsize=8, color=style["color"]
            )


def save(fig, name):
    fig.savefig(ROOT / "docs" / f"{name}.png", dpi=180, metadata={"Software": None})
    plt.close(fig)


def wind(track="alphapilot"):
    rows = [r for r in read("wind")["rows"] if r["track"] == track]
    rotors = sorted({r["rotor"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(1, len(rotors), figsize=(8.2, 3.5), sharey=True, layout="constrained")
    for ax, rotor in zip(axes, rotors, strict=True):
        own = [r for r in rows if r["rotor"] == rotor]
        x = [r["wind"] for r in own]
        ax.plot(x, [r["best"] for r in own], **BEST)
        for driver, style in FLOWN.items():
            flown(ax, x, [r[driver] for r in own], "time", 1, style)
        ax.set_xlabel("wind (m/s)")
        ax.set_title("nominal rotors" if rotor == 1 else f"one rotor at {rotor:g}", fontsize=11)
        finish(ax)
    axes[0].set_ylabel("lap (s)")
    handles = [mpl.lines.Line2D([], [], **s) for s in (BEST, *FLOWN.values())]
    axes[0].legend(handles=handles, loc="upper left")
    save(fig, "wind")


def sensitivity(track="split-s"):
    rows = read(f"sensitivity-{track}")["rows"]
    fields = list(dict.fromkeys(r["field"] for r in rows))
    fig, axes = plt.subplots(
        2,
        len(fields),
        figsize=(2.6 * len(fields), 4.8),
        sharex="col",
        sharey="row",
        layout="constrained",
        squeeze=False,
    )
    for (top, low), field in zip(axes.T, fields, strict=True):
        own = [r for r in rows if r["field"] == field]
        x = [r["scale"] for r in own]
        top.plot(x, [r["best"] for r in own], **BEST)
        for driver, style in FLOWN.items():
            flown(top, x, [r[driver] for r in own], "time", 1, style)
            flown(low, x, [r[driver] for r in own], "off_rms", 100, style)
        low.set_xlabel(f"{NAMES[field]}\nactual / model")
        finish(top)
        finish(low)
    axes[0, 0].set_ylabel("lap (s)")
    axes[1, 0].set_ylabel("cross-track RMS (cm)")
    axes[1, 0].set_ylim(bottom=0)
    handles = [mpl.lines.Line2D([], [], **s) for s in (BEST, *FLOWN.values())]
    axes[0, 0].legend(handles=handles, loc="best")
    save(fig, "sensitivity")


def main():
    with plt.rc_context(STYLE):
        wind()
        sensitivity()


if __name__ == "__main__":
    main()
