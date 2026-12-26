import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gatecrash as gc
import numpy as np

OUT = Path(__file__).parent / "out"
RESULTS = Path(os.environ.get("BENCH_OUT", OUT.parent / "local"))
THREADS = int(os.environ.get("BENCH_THREADS", 4))
FIRST_SEED = 20261224  # for the published numbers only, trials use others
Z = 1.96


def save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def table(head, rows):
    text = [[c if isinstance(c, str) else f"{c:g}" for c in r] for r in [head, *rows]]
    width = [max(map(len, c)) for c in zip(*text, strict=True)]
    for r in text:
        print("  ".join(c.rjust(w) for c, w in zip(r, width, strict=True)))


def rate(good, n):
    """share of races finished with its 95 % interval (Wilson)"""
    p, d = good / n, 1 + Z * Z / n
    mid, half = (p + Z * Z / (2 * n)) / d, Z * (p * (1 - p) / n + (Z / (2 * n)) ** 2) ** 0.5 / d
    return {"finished": good, "races": n, "low": max(0.0, mid - half), "high": min(1.0, mid + half)}


def mean(values):
    """mean and half the width of its 95 % interval"""
    if not values:
        return None, None
    return float(np.mean(values)), float(Z * np.std(values, ddof=1) / len(values) ** 0.5) if len(values) > 1 else None


def summary(runs):
    good = [r["time"] for r in runs if r["state"] == "finished"]
    (time, time_ci), (off, off_ci) = mean(good), mean([r["err_rms"] for r in runs])
    return rate(len(good), len(runs)) | {
        "time": time,
        "time_ci": time_ci,
        "worst": max(good, default=None),
        "off_rms": off,
        "off_rms_ci": off_ci,
        "off_max": max(r["err_max"] for r in runs),
        "gap": min(r["gap"] for r in runs),
        "thrust": float(np.mean([r["thrust"] for r in runs])),
        "each_time": [r["time"] and round(r["time"], 4) for r in runs],
        "each_off_rms": [round(r["err_rms"], 5) for r in runs],
        "crashes": [(r["seed"], r["state"], r["gate"], r["passes"]) for r in runs if r["state"] != "finished"],
    }


def pair(x, ci, digits):
    return "" if x is None else f"{x:.{digits}f}" + (f" ±{ci:.{digits}f}" if ci else "")


def share(r):
    return [f"{r['finished']}/{r['races']}", f"{100 * r['low']:.0f}-{100 * r['high']:.0f} %"]


def attempt(*problem, **options):
    """the plan, or where the planner stopped"""
    try:
        return gc.solve(*problem, **options)
    except gc.PlanError as e:
        return e.plan


CELLS = ["finished", "95 %", "flown s", "off the line rms cm", "max cm"]


def cells(r):
    off = [100 * r["off_rms"], 100 * (r["off_rms_ci"] or 0)]
    return [*share(r), pair(r["time"], r["time_ci"], 3), pair(*off, 2), f"{100 * r['off_max']:.1f}"]


def off_line(plan, x, theta, dt=0.002):
    """distance of the positions x from the planned line, looked for within 0.2 s of the plan time theta"""
    line = plan.table(dt)[:, 1:4]
    way = np.gradient(line, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True) + 1e-9
    at = np.rint(theta / dt).astype(int)[:, None] + np.arange(-100, 101)
    gap = x[:, None, :] - line[at.clip(0, len(line) - 1)]
    best = np.linalg.norm(gap, axis=2).argmin(axis=1)
    gap = gap[np.arange(len(x)), best]
    t = way[at[np.arange(len(x)), best].clip(0, len(line) - 1)]
    return np.linalg.norm(gap - (gap * t).sum(axis=1, keepdims=True) * t, axis=1)


def fly(vehicle, track, plan, seed, **options):
    """one race from a stand that is a few centimetres and degrees off"""
    rng = np.random.default_rng(seed)
    p, yaw = track.start
    start = track.with_start(np.asarray(p) + rng.normal(0, 0.03, 3), yaw + np.radians(rng.normal(0, 2)))
    race = gc.Race(vehicle, start, plan, seed=seed, **options)
    state = race.run(plan.total + 5)
    log = race.log
    err = off_line(plan, log["x_true"][:, :3], log["theta"])
    return {
        "seed": seed,
        "state": state,
        "gate": race.crashed_at,
        "passes": len(race.splits),
        "gap": race.gap,
        "time": race.splits[-1] if state == "finished" else None,
        "err_rms": float(np.sqrt((err**2).mean())),
        "err_max": float(err.max()),
        "thrust": float(log["thrust_frac"].mean()),
    }


def fly_many(vehicle, track, plan, n, **options):
    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(lambda s: fly(vehicle, track, plan, FIRST_SEED + s, **options), range(n)))
