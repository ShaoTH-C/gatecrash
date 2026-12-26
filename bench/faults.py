"""Flights with a vehicle that is not the one in the model, with and without adaptation.

Two plans at the same margin: the fastest one, which lets the vehicle fly sideways, and the default one with the nose on the path.
"""

import argparse

from common import CELLS, cells, fly_many, gc, save, summary, table

FAULTS = {
    "none": {},
    "rotor 3 at 0.8": {"rotor_scale": [1, 1, 0.8, 1]},
    "wind 5 m/s": {"wind": [3.54, 3.54, 0]},
    "+100 g": {"extra_mass": 0.1},
}
FLIGHTS = [("mpc", False), ("mpc", True), ("geometric", True)]
HEAD = ["rho", "eps_side", "plan s", "fault", "driver", "adaptation", *CELLS]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--track", default="split-s")
    a.add_argument("--seeds", type=int, default=50)
    a.add_argument("--rho", type=float, nargs="+", default=[0.9])
    a.add_argument("--eps-side", type=float, nargs="+", default=[0.0, 1e-4])
    a = a.parse_args()
    vehicle, track, rows, lines = gc.Vehicle.load("kingfisher"), gc.Track.load(a.track), [], []
    for rho, side in [(r, s) for r in a.rho for s in a.eps_side]:
        plan = gc.solve(vehicle, track, rho, eps_side=side)
        for name, fault in FAULTS.items():
            for driver, adapt in FLIGHTS:
                runs = fly_many(vehicle, track, plan, a.seeds, driver=driver, adapt=adapt, **fault)
                r = {
                    "rho": rho,
                    "eps_side": side,
                    "fault": name,
                    "driver": driver,
                    "adapt": adapt,
                    "plan": plan.total,
                } | summary(runs)
                rows.append(r)
                on = "on" if adapt else "off"
                lines.append([f"{rho:.2f}", f"{side:g}", f"{plan.total:.3f}", name, driver, on, *cells(r)])
    table(HEAD, lines)
    save(f"faults-{a.track}", rows)


if __name__ == "__main__":
    main()
