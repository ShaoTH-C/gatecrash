"""Gates that swing during the race: one planner iteration per control tick against the line from before the start.

The planner is told where the gate is now, or where it will be when the vehicle gets there: straight on at its present
speed, 0.4 s at most. The race gets a new line only when it can be flown, otherwise it goes on with the last one.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from common import FIRST_SEED, THREADS, gc, rate, save, share, table

WAYS = {"kept": None, "now": 0.0, "ahead": 0.4}


def fly(vehicle, track, moving, reach, period, seed, ahead):
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, (len(moving), 3))
    amplitude = 0.5 * reach * np.array([1, 1, 0.3])
    planner, took, stale = gc.Planner(vehicle, track), [], [0]
    plan = planner.iterate()
    race = gc.Race(vehicle, track, plan, seed=seed)
    while race.step(10) == "racing":
        now, t0 = track, time.perf_counter()
        for i, a in zip(moving, phase, strict=True):
            angle = 2 * np.pi * race.t / period + a
            gate = track.gates[i]
            there = np.add(gate.p, amplitude * (np.sin(angle) - np.sin(a)))
            now = now.with_gate(i, gate.with_pose(there))
            if ahead is not None:
                left = [t - race.t for t, g in zip(plan.splits, track.order, strict=True) if g == i and t > race.t]
                speed = amplitude * np.cos(angle) * 2 * np.pi / period
                planner.set_gate(i, gate.with_pose(there + speed * min([ahead, *left])))
        if ahead is not None:
            line = planner.iterate(1)
            took.append(1e3 * (time.perf_counter() - t0))
            stale.append(0 if line.flyable else stale[-1] + 1)
            plan = line if line.flyable else plan
        race.set_plan(now, plan)
    return {"state": race.state, "passes": len(race.splits), "gap": race.gap, "ms": took, "stale": stale[1:]}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--track", default="split-s")
    a.add_argument("--gates", type=int, nargs="+", default=[2, 5])
    a.add_argument("--reach", type=float, nargs="+", default=[1.0, 2.0, 3.0], help="m between the two ends")
    a.add_argument("--period", type=float, default=3.0)
    a.add_argument("--seeds", type=int, default=50)
    a = a.parse_args()
    vehicle, track, rows = gc.Vehicle.load("kingfisher"), gc.Track.load(a.track), []
    for reach in a.reach:
        row = {"reach": reach, "speed": np.pi * reach / a.period}
        for name, ahead in WAYS.items():
            with ThreadPoolExecutor(THREADS) as pool:
                jobs = [(vehicle, track, a.gates, reach, a.period, FIRST_SEED + s, ahead) for s in range(a.seeds)]
                runs = list(pool.map(lambda j: fly(*j), jobs))
            row[name] = rate(sum(r["state"] == "finished" for r in runs), len(runs))
            row[f"{name}_ends"] = [(r["state"], r["passes"], round(r["gap"], 3)) for r in runs]
        ms, stale = (np.concatenate([r[what] for r in runs]) for what in ("ms", "stale"))
        row |= {"ms": float(np.median(ms)), "ms_p99": float(np.percentile(ms, 99))}
        row |= {"stale": float(np.mean(stale > 0)), "stale_most": int(stale.max())}
        rows.append(row)
    head = ["swing m", "up to m/s"]
    head += [h for name in ("line kept", "gate now", "gate ahead") for h in (name, "95 %")] + [
        "median ms",
        "p99 ms",
        "ticks on an old line",
        "in a row",
    ]
    lines = [
        [f"{r['reach']:g}", f"{r['speed']:.1f}", *(cell for name in WAYS for cell in share(r[name]))]
        + [f"{r['ms']:.2f}", f"{r['ms_p99']:.2f}", f"{r['stale']:.1%}", r["stale_most"]]
        for r in rows
    ]
    table(head, lines)
    save(f"moving_gates-{a.track}", vars(a) | {"rows": rows})


if __name__ == "__main__":
    main()
