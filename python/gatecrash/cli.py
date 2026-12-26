"""gatecrash plan | fly | show"""

import argparse
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import PlanError, Race, Track, Vehicle, __version__, names, solve


def problem(a):
    track = Track.load(a.track)
    return Vehicle.load(a.vehicle), track.laps(a.laps) if a.laps else track


def plan(a):
    vehicle, track = problem(a)
    p = solve(vehicle, track, a.rho, wind=a.wind, rotor_scale=a.rotors)
    x, u = p.x, p.u
    print(f"{track.name}  {vehicle.name}  rho {a.rho:g}")
    print(f"time        {p.total:.3f} s")
    print(f"top speed   {np.linalg.norm(x[:, 3:6], axis=1).max():.1f} m/s")
    at_limit = (u > 0.995 * a.rho * vehicle.f_max).any(axis=1)
    print(f"at a limit  {at_limit.mean():.0%} of the time")
    if p.gap < np.inf:
        print(f"room        {p.gap:.2f} m to a frame at least")
    print(f"solved in   {p.solve_ms:.0f} ms, {p.iters} iterations, {len(p.t)} nodes")
    print("pass  gate   time s")
    for k, (gate, t) in enumerate(zip([*track.order, "stop"], p.splits, strict=False)):
        print(f"{k:4d}  {gate:>4}  {t:7.3f}")
    if a.csv:
        p.save(a.csv, a.dt)
    if a.plot:
        from . import plot

        plot.plan(p, track, vehicle, a.rho).savefig(a.plot, dpi=160)
    return True


def end(race):
    if race.state != "crashed":
        return race.state
    return "into the ground" if race.crashed_at is None else f"into gate {race.crashed_at}"


def fly(a):
    vehicle, track = problem(a)
    p = solve(vehicle, track, a.rho)
    options = {
        "wind": a.wind,
        "gust": a.gust,
        "extra_mass": a.payload,
        "rotor_scale": a.rotors,
        "sensors": a.sensors,
        "adapt": not a.no_adapt,
    }

    def one(seed):
        race = Race(vehicle, track, p, seed=seed, **options)
        race.run(p.total + 5)
        return race

    with ThreadPoolExecutor(4) as pool:
        races = list(pool.map(one, range(a.seeds)))
    stops = len(p.splits) > len(track.order)
    times = [r.t if stops else r.splits[-1] for r in races if r.state == "finished"]
    print(f"plan      {p.total:.3f} s")
    print(f"finished  {len(times)} of {len(races)}")
    if times:
        print(f"flown     {np.mean(times):.3f} s, worst {max(times):.3f} s")
    room = min(r.gap for r in races)
    if room < np.inf:
        print(f"room      {room:.2f} m to a frame at least")
    for seed, r in enumerate(races):
        if r.state != "finished":
            print(f"seed {seed}: {end(r)} after {len(r.splits)} passes")
    return len(times) == len(races)


def show(a):
    vehicles, tracks = names()
    if not a.name:
        print("vehicles ", *vehicles)
        print("tracks   ", *tracks)
    else:
        file = Path(a.name)
        own = file.is_file() and "mass" in json.loads(file.read_text(encoding="utf-8"))
        kind = Vehicle if own or a.name in vehicles else Track
        print(json.dumps(kind.load(a.name).to_dict(), indent=2))
    return True


def main(argv=None):
    top = argparse.ArgumentParser(prog="gatecrash", description="Time-optimal quadrotor trajectories through gates")
    top.add_argument("--version", action="version", version=__version__)
    sub = top.add_subparsers(required=True, metavar="command")

    both = argparse.ArgumentParser(add_help=False)
    both.add_argument("track", help="name or JSON file")
    both.add_argument("--vehicle", default="kingfisher", help="name or JSON file")
    both.add_argument("--rho", type=float, default=0.9, help="share of the motor limit")
    both.add_argument("--laps", type=int, help="times round, in the order of the file")
    both.add_argument("--wind", type=float, nargs=3, default=[0, 0, 0], metavar="M/S", help="along x, y and z")
    both.add_argument("--rotors", type=float, nargs=4, default=[1] * 4, metavar="SHARE", help="strength of each rotor")

    p = sub.add_parser("plan", parents=[both], help="fastest line through a track")
    p.add_argument("--csv", type=Path, help="write time, state and thrusts")
    p.add_argument("--dt", type=float, default=0.01, help="s between two rows of the CSV")
    p.add_argument("--plot", type=Path, help="write a picture, needs matplotlib")
    p.set_defaults(run=plan)

    unknown = "Flies the line in the simulator. The plan does not know of wind, gusts, payload and weak rotors."
    f = sub.add_parser("fly", parents=[both], help="fly the line in the simulator", description=unknown)
    f.add_argument("--seeds", type=int, default=10, help="number of flights")
    f.add_argument("--gust", type=float, default=0, metavar="M/S", help="standard deviation per axis")
    f.add_argument("--payload", type=float, default=0, metavar="KG", help="3 cm below the centre of mass")
    f.add_argument("--sensors", default="race", choices=["race", "vio", "perfect"])
    f.add_argument("--no-adapt", action="store_true", help="keep the nominal model")
    f.set_defaults(run=fly)

    s = sub.add_parser("show", help="print a track or a vehicle as JSON")
    s.add_argument("name", nargs="?", help="name or JSON file, without it the names of all")
    s.set_defaults(run=show)

    a = top.parse_args(argv)
    warnings.formatwarning = lambda text, *_, **__: f"gatecrash: {text}\n"
    try:
        done = a.run(a)
    except (PlanError, ValueError, OSError) as e:
        raise SystemExit(f"gatecrash: {e}") from None
    raise SystemExit(0 if done else 1)
