"""Lap time over the wind with whole rotors and with a weak one: flown without knowing either, and the best possible."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from common import FIRST_SEED, THREADS, attempt, fly, gc, mean, pair, save, share, summary, table

RHO = 0.9  # of the line that is flown, the best possible lap goes to the motor limit


def cell(vehicle, track, line, rotors, winds, seeds, drivers):
    def know(wind):
        return attempt(vehicle, track, 1.0, wind=wind, rotor_scale=rotors)

    with ThreadPoolExecutor(THREADS) as pool:
        plans = list(pool.map(know, winds))
        found = sum(p.converged for p in plans)
        best, ci = mean([p.total for p in plans if found == len(plans)])
        out = {"best": best, "best_ci": ci, "converged": found, "plans": len(plans)}
        out["best_each"] = [round(p.total, 4) for p in plans]
        jobs = [(wind, FIRST_SEED + s) for s in range(seeds) for wind in winds]
        for driver in drivers:

            def race(job, driver=driver):
                return fly(vehicle, track, line, job[1], driver=driver, wind=job[0], rotor_scale=rotors)

            out[driver] = summary(list(pool.map(race, jobs)))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--track", nargs="+", default=["split-s", "alphapilot"])
    a.add_argument("--speed", type=float, nargs="+", default=[0, 2, 4, 6, 8])
    a.add_argument("--directions", type=int, default=10)
    a.add_argument("--seeds", type=int, default=2, help="races per direction")
    a.add_argument("--rotor", type=float, nargs="+", default=[1.0, 0.8], help="thrust of the back right rotor")
    a.add_argument("--driver", nargs="+", default=["mpc", "geometric"])
    a = a.parse_args()
    vehicle, rows, lines = gc.Vehicle.load("kingfisher"), [], []
    angle = 2 * np.pi * np.arange(a.directions) / a.directions
    for name in a.track:
        track = gc.Track.load(name)
        line = gc.solve(vehicle, track, RHO)
        for rotor in a.rotor:
            for speed in a.speed:
                winds = [(speed * np.cos(b), speed * np.sin(b), 0.0) for b in angle]
                r = {"track": name, "rotor": rotor, "wind": speed}
                r |= cell(vehicle, track, line, [1, 1, rotor, 1], winds, a.seeds, a.driver)
                rows.append(r)
                show = [name, f"{rotor:g}", f"{speed:g}", pair(r["best"], r["best_ci"], 3)]
                for f in (r[d] for d in a.driver):
                    off = pair(100 * f["off_rms"], 100 * f["off_rms_ci"], 1)
                    show += [*share(f), pair(f["time"], f["time_ci"], 3), off]
                lines.append(show)
    head = ["track", "rotor", "wind m/s", "best possible s"]
    table(head + [h for d in a.driver for h in (d, "95 %", "flown s", "rms cm")], lines)
    save("wind", vars(a) | {"rows": rows})


if __name__ == "__main__":
    main()
