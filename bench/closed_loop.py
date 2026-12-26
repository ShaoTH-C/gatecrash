"""How much of the motor limit a plan may use and still be flown: simulator with estimator, against the plan."""

import argparse

from common import CELLS, cells, fly_many, gc, save, summary, table

HEAD = ["track", "rho", "driver", "plan s", *CELLS, "flown/plan", "mean thrust"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--track", nargs="+", default=["split-s", "figure8", "oval", "alphapilot"])
    a.add_argument("--vehicle", default="kingfisher")
    a.add_argument("--driver", nargs="+", default=["mpc", "geometric"])
    a.add_argument("--seeds", type=int, default=50)
    a.add_argument("--rho", type=float, nargs="+", default=[0.9, 0.95])
    a.add_argument("--sensors", default="race")
    a.add_argument("--truth", action="store_true", help="feed the true state back")
    a = a.parse_args()
    vehicle, lines = gc.Vehicle.load(a.vehicle), []
    options = {"sensors": a.sensors, "estimator": not a.truth, "adapt": not a.truth}
    for name in a.track:
        track, rows = gc.Track.load(name), []
        for rho in a.rho:
            plan = gc.solve(vehicle, track, rho)
            for driver in a.driver:
                runs = fly_many(vehicle, track, plan, a.seeds, driver=driver, **options)
                r = {"rho": rho, "driver": driver, "plan": plan.total} | summary(runs)
                rows.append(r)
                ratio = f"{r['time'] / r['plan']:.4f}" if r["time"] else ""
                lines.append([name, f"{rho:.2f}", driver, f"{r['plan']:.3f}", *cells(r), ratio, f"{r['thrust']:.2f}"])
        save(f"closed_loop-{name}-{a.sensors}", vars(a) | {"track": name, "rows": rows})
    table(HEAD, lines)


if __name__ == "__main__":
    main()
