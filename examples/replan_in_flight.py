"""Two gates swing during the race. The planner does one iteration per control tick, the MPC follows the plan."""

import time

import gatecrash as gc
import numpy as np

SWINGING, PERIOD = (2, 5), 3.0


def swing(track, t, reach):
    """the track at time t"""
    a = 2 * np.pi * t / PERIOD
    for i in SWINGING:
        gate = track.gates[i]
        away = [0, reach * np.sin(a), 0.3 * reach * np.sin(a + 1)]
        track = track.with_gate(i, gate.with_pose(np.add(gate.p, away)))
    return track


def fly(vehicle, track, reach, replan):
    planner, took = gc.Planner(vehicle, track), []
    plan = planner.iterate()
    race = gc.Race(vehicle, track, plan)
    while race.step(10) == "racing":
        now = swing(track, race.t, reach)
        if replan:
            t0 = time.perf_counter()
            for i in SWINGING:
                planner.set_gate(i, now.gates[i])
            plan = planner.iterate(1)
            took.append(1e3 * (time.perf_counter() - t0))
        race.set_plan(now, plan)
    return race, took


def main():
    vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s")
    for reach in (0.5, 1.0, 1.5):
        print(f"gates swing by {reach} m, up to {2 * np.pi * reach / PERIOD:.1f} m/s")
        for replan in (False, True):
            race, took = fly(vehicle, track, reach, replan)
            line = f"new line every 10 ms, {np.median(took):.1f} ms each" if replan else "first line kept"
            print(f"  {line:<38} {race.state}, {len(race.splits)} of {len(track.order)} gates")


if __name__ == "__main__":
    main()
