"""A vehicle that is not the one in the model: plan and controller believe the model, another vehicle flies.

Next to each flown lap stands the best possible one, planned for the vehicle that flies and up to its motor limit.
"""

import argparse

from common import CELLS, attempt, cells, fly_many, gc, pair, save, summary, table

RHO = 0.9
SCALES = {
    "mass": [0.9, 0.95, 1.0, 1.05, 1.1, 1.15],
    "drag": [0.0, 0.5, 1.0, 1.5, 2.0],
    "motor_tau": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    "v_pitch": [0.7, 0.85, 1.0, 1.2, 1.5],
}


def other(vehicle, field, scale):
    value = vehicle.to_dict()[field]
    now = {field: [scale * v for v in value] if isinstance(value, list) else scale * value}
    if field == "mass":  # drag is given per mass, the air does not care about the load
        now["drag"] = [d / scale for d in vehicle.to_dict()["drag"]]
    return vehicle.replace(**now)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--track", default="split-s")
    a.add_argument("--field", nargs="+", default=list(SCALES))
    a.add_argument("--driver", nargs="+", default=["mpc", "geometric"])
    a.add_argument("--seeds", type=int, default=20)
    a = a.parse_args()
    model, track = gc.Vehicle.load("kingfisher"), gc.Track.load(a.track)
    plan, rows, lines = gc.solve(model, track, RHO), [], []
    for field in a.field:
        for scale in SCALES[field]:
            real = other(model, field, scale)
            own = attempt(real, track, 1.0)
            row = {"field": field, "scale": scale, "best": own.total if own.converged else None}
            for driver in a.driver:
                row[driver] = summary(fly_many(model, track, plan, a.seeds, driver=driver, real=real))
                lines.append([field, f"{scale:g}", pair(row["best"], None, 3), driver, *cells(row[driver])])
            rows.append(row)
    table(["real / model", "", "best possible s", "driver", *CELLS], lines)
    save(f"sensitivity-{a.track}", vars(a) | {"plan": plan.total, "rows": rows})


if __name__ == "__main__":
    main()
