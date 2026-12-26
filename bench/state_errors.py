"""Room at the gates against races finished, when the controllers see the state with the errors of a real estimator."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import FIRST_SEED, THREADS, gc, np, off_line, rate, save, table

sys.path.append(str(Path(__file__).parent.parent / "examples"))
from measured_errors import recorded, with_margin
from own_controller import control, gains

TRACKS = ["split-s", "figure8", "oval", "alphapilot"]
DRIVERS = ["mpc", "geometric", "lqr"]
MARGINS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35]
WAYS = ["heading", "world", "gates", "shuffled"]
HEAD = [
    "track",
    "eps_side",
    "margin cm",
    "plan s",
    "driver",
    "errors",
    "finished",
    "95 %",
    "rms cm",
    "room used cm",
    "p95",
    "max",
]


def lay(recording, plan, rng, way):
    """rows for state_error over a plan. The recording plays from a random moment on, and back again from its end.

    heading   the errors keep their direction to the nose
    world     they keep their direction in the room
    gates     as heading, and the time between two gates is stretched to that of the plan
    shuffled  rows in random order
    """
    flight, t, e = recording
    now = np.arange(0, plan.total + 1, 0.01)
    if way == "shuffled":
        return np.column_stack([now, e[rng.integers(len(e), size=len(now))]])
    end = t[-1]
    at = rng.uniform(0, 2 * end) + now
    if way == "gates":
        gone = np.array(flight["passes"]) / 1000
        gone = np.concatenate([gone, 2 * end - gone[::-1]])
        cycles = 2 + len(plan.splits) // len(gone)
        gone = (gone + 2 * end * np.arange(cycles)[:, None]).ravel()
        k = rng.integers(len(flight["passes"]) * 2)
        there = gone[k : k + len(plan.splits)]
        ours = np.array([0, *plan.splits])
        at = np.interp(now, ours, [there[0] - ours[1] + 2 * end, *(there + 2 * end)]) + np.maximum(0, now - ours[-1])
    at = end - np.abs(at % (2 * end) - end)
    out = np.stack([np.interp(at, t, a) for a in e.T], axis=1)
    if way != "world":
        w, x, y, z = np.array([plan.sample(s)[0][6:10] for s in now]).T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        turn = np.exp(1j * (yaw - np.interp(at, t, np.array(flight["yaw"]) / 1000)))
        for i in (0, 3):
            a = (out[:, i] + 1j * out[:, i + 1]) * turn
            out[:, i], out[:, i + 1] = a.real, a.imag
    return np.column_stack([now, out])


def attempt(vehicle, track, eps_side):
    """the plan, with more nodes if 16 per second are not enough"""
    for nodes in (16, 24, 32):
        try:
            return gc.solve(vehicle, track, eps_side=eps_side, nodes_per_s=nodes), nodes
        except gc.PlanError:
            pass
    return None, None


def fly(vehicle, track, plan, driver, feedback, errors, seed):
    rng = np.random.default_rng(seed)
    p, yaw = track.start
    start = track.with_start(np.asarray(p) + rng.normal(0, 0.03, 3), yaw + np.radians(rng.normal(0, 2)))
    race = gc.Race(vehicle, start, plan, "rates" if feedback else driver, seed=seed, state_error=errors)
    while race.step(10) == "racing" and race.t < plan.total + 0.9:
        if feedback:
            race.command(*control(vehicle, plan, feedback, race.t, race.x))
    log = race.log
    off = off_line(plan, log["x_true"][:, :3], log["theta"])
    return {
        "state": race.state,
        "used": round(plan.gap - race.gap, 4),
        "off": float(np.sqrt((off**2).mean())),
        "time": race.splits[-1] if race.state == "finished" else None,
    }


def middle(used):
    """median, 95 % quantile and largest"""
    return [float(np.quantile(used, q)) for q in (0.5, 0.95, 1)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("recordings", nargs="?", help="local JSON file, see docs/replay.md")
    a.add_argument("--track", nargs="+", default=TRACKS)
    a.add_argument("--driver", nargs="+", default=DRIVERS)
    a.add_argument("--margin", type=float, nargs="+", default=MARGINS)
    a.add_argument("--seeds", type=int, default=40)
    a.add_argument("--first-seed", type=int, default=FIRST_SEED)
    a = a.parse_args()
    if a.seeds < 1:
        raise SystemExit("--seeds must be positive")
    vehicle, recordings = gc.Vehicle.load("kingfisher"), list(recorded(a.recordings))
    del a.recordings
    sizes = []
    for f, t, e in recordings:
        pos, vel, att = (float(np.sqrt((e[:, i : i + 3] ** 2).sum(axis=1).mean())) for i in (0, 3, 6))
        sizes.append(
            {
                "flight": f["flight"],
                "corners": f["corners"],
                "s": float(t[-1] + t[1]),
                "pos": pos,
                "vel": vel,
                "att": att,
            }
        )
    rows, lines = [], []

    def cell(pool, name, eps_side, margin, driver, way):
        track = with_margin(gc.Track.load(name), margin)
        plan, nodes = attempt(vehicle, track, eps_side)
        if plan is None:
            print(f"{name}, eps_side {eps_side:g}, margin {margin}: no plan")
            return
        feedback = gains(vehicle, plan) if driver == "lqr" else None

        def one(i):
            seed = a.first_seed + i
            errors = np.zeros((1, 10))
            if way:
                errors = lay(recordings[i % len(recordings)], plan, np.random.default_rng([1, seed]), way)
            return fly(vehicle, track, plan, driver, feedback, errors, seed)

        runs = list(pool.map(one, range(a.seeds)))
        used, times = [r["used"] for r in runs], [r["time"] for r in runs if r["time"]]
        r = {"track": name, "eps_side": eps_side, "margin": margin, "plan": plan.total, "nodes_per_s": nodes}
        r |= {"driver": driver, "errors": way}
        r |= rate(len(times), len(runs))
        r |= {"time": float(np.mean(times)) if times else None, "off_rms": float(np.mean([x["off"] for x in runs]))}
        rows.append(r | {"each_used": used, "states": [x["state"] for x in runs]})
        text = [f"{100 * x:.1f}" for x in (r["off_rms"], *middle(used))]
        share = [f"{r['finished']}/{r['races']}", f"{100 * r['low']:.0f}-{100 * r['high']:.0f} %"]
        lines.append(
            [name, f"{eps_side:g}", f"{100 * margin:.0f}", f"{plan.total:.3f}", driver, way or "none", *share, *text]
        )

    with ThreadPoolExecutor(THREADS) as pool:
        for name in a.track:
            for driver in a.driver:
                for margin in a.margin:
                    cell(pool, name, 1e-4, margin, driver, "heading")
                    if margin <= 0.1:
                        cell(pool, name, 1e-4, margin, driver, None)
                    if margin in (0.1, 0.25):
                        cell(pool, name, 0.0, margin, driver, "heading")
                    for way in WAYS[1:] if driver == "mpc" and margin in (0.15, 0.35) else ():
                        cell(pool, name, 1e-4, margin, driver, way)
            print(name, "done", flush=True)
    save("state_errors", vars(a) | {"flights": sizes, "rows": rows})
    table(HEAD, lines)


if __name__ == "__main__":
    main()
