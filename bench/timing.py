"""Planning and racing on one core. The work is the same in every run, so the best of five is what it takes."""

import time

import numpy as np
from common import gc, save, table

RUNS = 5
MOVES = np.r_[np.linspace(0, 2, 41)[1:], np.linspace(2, 0, 41)[1:]]  # m, 5 cm each


def ms(steps):
    """for every step the best of five runs, `steps` starts a run"""
    runs = []
    for _ in range(RUNS):
        own = []
        for step in steps():
            t0 = time.perf_counter()
            step()
            own.append(1e3 * (time.perf_counter() - t0))
        runs.append(own)
    return np.min(runs, axis=0)


def main():
    vehicle, rows = gc.Vehicle.load("kingfisher"), []

    def note(what, t):
        rows.append(
            {"what": what, "median_ms": float(np.median(t)), "p99_ms": float(np.percentile(t, 99)), "n": len(t)}
        )

    for name in ("split-s", "figure8", "oval", "alphapilot"):
        track = gc.Track.load(name)
        plan = gc.solve(vehicle, track)
        took = ms(lambda t=track: [lambda: gc.solve(vehicle, t)])
        note(f"{name}: plan, {plan.iters} iterations, {len(plan.t)} nodes", took)

    track, ready = gc.Track.load("split-s"), []
    gate, plan = np.array(track.gates[2].p), gc.solve(vehicle, track)

    def drag():
        planner = gc.Planner(vehicle, track)
        planner.iterate()

        def follow(y):
            planner.move_gate(2, gate + [0, y, 0])
            ready.append(any(planner.iterate(1).flyable for _ in range(10)))

        return [lambda y=y: follow(y) for y in MOVES]

    note("split-s: new line for a gate moved by 5 cm", ms(drag))
    rows[-1]["ready"] = float(np.mean(ready))

    def ticks():
        mpc = gc.Mpc(vehicle, plan)
        return [lambda x=x: mpc.tick(x) for x in plan.table(0.01)[:, 1:18].copy()]

    note("split-s: one tick of the MPC", ms(ticks))
    race = {"sensors": "perfect", "estimator": False, "adapt": False}
    took = ms(lambda: [lambda: gc.Race(vehicle, track, plan, **race).run()])
    note(f"split-s: one race of {plan.total:.1f} s", took)
    table(["", "median ms", "p99 ms"], [[r["what"], f"{r['median_ms']:.2f}", f"{r['p99_ms']:.2f}"] for r in rows])
    print(f"gate moved by 5 cm: {rows[4]['ready']:.1%} of the lines could be flown within 10 iterations")
    save("timing", rows)


if __name__ == "__main__":
    main()
