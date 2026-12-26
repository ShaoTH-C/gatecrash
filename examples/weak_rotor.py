"""One rotor loses a fifth of its thrust: the same flight with and without the online estimate of rotor strength."""

import gatecrash as gc
import numpy as np

vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s")
plan = gc.solve(vehicle, track, rho=0.9)
line = plan.table(0.002)[:, 1:4]
print(f"plan {plan.total:.3f} s")

for adapt in (False, True):
    race = gc.Race(vehicle, track, plan, rotor_scale=[1, 1, 0.8, 1], adapt=adapt, seed=1)
    state = race.run()
    flown = race.log["x_true"][:, None, :3]
    off = np.linalg.norm(flown - line, axis=2).min(axis=1)
    print(f"adapt={adapt!s:5}  {state} in {race.splits[-1]:.3f} s, at most {100 * off.max():.0f} cm off the line")
print("estimated strength of the rotors:", race.log["eta"][-1].round(2))
