"""Fly Split-S with synthetic errors or an optional JSON recording."""

import argparse
import json
from pathlib import Path

import gatecrash as gc
import numpy as np

UNITS = np.repeat([1e-3, 1e-2, 1e-3], 3)  # mm, cm/s and mrad


def synthetic():
    """Eight seconds of periodic position, velocity and attitude errors."""
    t = np.arange(241) / 30
    p = np.sin(t[:, None] * [3.0, 2.0, 4.0]) * [0.04, 0.08, 0.03]
    v = np.gradient(p, t, axis=0)
    a = np.cos(t[:, None] * [1.0, 2.0, 3.0]) * 0.01
    return (
        {"flight": "synthetic", "corners": "none", "passes": [1500, 3100, 4800, 6500], "yaw": [0] * len(t)},
        t,
        np.c_[p, v, a],
    )


def recorded(path=None):
    """name, seconds and errors of every flight"""
    if path is None:
        yield synthetic()
        return
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not np.isfinite(data["hz"]) or data["hz"] <= 0 or not data["flights"]:
        raise ValueError("Expected a positive sample rate and at least one flight")
    for f in data["flights"]:
        e = np.reshape(f["error"], (-1, 9)) * UNITS
        t = np.arange(len(e)) / data["hz"]
        yaw = np.asarray(f["yaw"], dtype=float)
        passes = np.asarray(f["passes"], dtype=float) / 1000
        if len(t) < 2 or not np.isfinite(e).all() or yaw.shape != t.shape or not np.isfinite(yaw).all():
            raise ValueError("Expected at least two finite error samples and one yaw per sample")
        if passes.ndim != 1 or not len(passes) or not np.isfinite(passes).all() or not np.all(np.diff(passes) > 0):
            raise ValueError("Expected increasing gate pass times")
        if passes[0] <= 0 or passes[-1] >= t[-1]:
            raise ValueError("Gate pass times must lie inside the recording")
        yield f, t, e


def with_margin(track, margin):
    for i, g in enumerate(track.gates):
        track = track.with_gate(i, gc.Gate(g.p, g.yaw, g.pitch, w=g.size[0], h=g.size[1], margin=margin))
    return track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="?")
    path = parser.parse_args().recordings
    vehicle = gc.Vehicle.load("kingfisher")
    for margin in (0.05, 0.25):
        track = with_margin(gc.Track.load("split-s"), margin)
        plan = gc.solve(vehicle, track)
        print(f"margin {margin} m, plan {plan.total:.3f} s")
        for flight, t, e in recorded(path):
            race = gc.Race(vehicle, track, plan, state_error=np.column_stack([t, e]))
            race.run()
            off = np.sqrt((e[:, :3] ** 2).sum(axis=1).mean())
            print(
                f"  {flight['flight']:<22} off by {100 * off:4.1f} cm  {race.state:<8} least room {100 * race.gap:5.1f} cm"
            )


if __name__ == "__main__":
    main()
