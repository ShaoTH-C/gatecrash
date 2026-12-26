"""The fastest line through a built-in track, as numbers, CSV and picture."""

import gatecrash as gc
from gatecrash import plot

vehicle = gc.Vehicle.load("kingfisher")
track = gc.Track.load("split-s")

plan = gc.solve(vehicle, track, rho=0.9)
print(plan)
for gate, t in zip(track.order, plan.splits, strict=True):
    print(f"gate {gate}  {t:.3f} s")

plan.save("split-s.csv")
plot.plan(plan, track, vehicle, rho=0.9).savefig("split-s.png", dpi=150)
