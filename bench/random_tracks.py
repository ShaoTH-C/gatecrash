"""Random variants of the built-in tracks and tracks along a random walk: converged, room to the frames, flown."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from common import FIRST_SEED, THREADS, attempt, fly, gc, rate, save, share, table

RIM = 0.15  # m, width of a gate's frame


def vary(track, rng):
    """every gate up to 1.5 m aside, 0.6 m down or 1 m up and turned by up to 34 degrees"""
    doc = track.to_dict()
    for g in doc["gates"]:
        x, y, z = g["p"]
        g["p"] = [x + rng.uniform(-1.5, 1.5), y + rng.uniform(-1.5, 1.5), max(0.9, z + rng.uniform(-0.6, 1.0))]
        g["yaw"] += rng.uniform(-0.6, 0.6)
    gates = [gc.Gate(g["p"], g["yaw"], g["pitch"], w=g["w"], h=g["h"], margin=g["margin"]) for g in doc["gates"]]
    p, yaw = track.start
    return gc.Track(gates, p, yaw, order=track.order, z_min=doc["z_min"], name=track.name)


def turned(yaw):
    return float((yaw + np.pi) % (2 * np.pi) - np.pi)


def walk(rng):
    """3 to 11 gates of 1.4 to 3 m, 4 to 14 m apart, a third of them tilted, 30 % of the tracks with a second lap begun"""
    p, heading = np.array([0, 0, rng.uniform(1, 3)]), rng.uniform(-np.pi, np.pi)
    start, gates = p, []
    for _ in range(rng.integers(3, 12)):
        heading += rng.normal(0, 0.9)
        p = p + rng.uniform(4, 14) * np.array([np.cos(heading), np.sin(heading), 0])
        p[2], size = rng.uniform(1, 6), rng.uniform(1.4, 3)
        pitch = rng.choice([0, 0, rng.normal(0, 0.4)])
        gates.append(gc.Gate(p, turned(heading + rng.normal(0, 0.5)), pitch, w=size, h=size, margin=0.15))
    order = list(range(len(gates)))
    if rng.uniform() < 0.3:
        order += order[: rng.integers(1, len(gates))]
    return gc.Track(gates, start, turned(heading), order=order, name="walk")


def room(plan, track, radius):
    """m, least room between the body and the frames along the line, looked at every millisecond"""
    line, least = plan.table(0.001)[:, 1:4], np.inf
    for g in track.gates:
        c, s, cp, sp = np.cos(g.yaw), np.sin(g.yaw), np.cos(g.pitch), np.sin(g.pitch)
        d = (line - np.array(g.p)) @ np.array([[c * cp, -s, c * sp], [s * cp, c, s * sp], [-sp, 0, cp]])
        over = np.abs(d[:, 1:]) - 0.5 * np.array(g.size)
        beside = np.linalg.norm(np.maximum(over - RIM, 0), axis=1)
        beside = np.where((over < 0).all(axis=1), over.max(axis=1), beside)
        least = min(least, np.hypot(d[:, 0], beside).min())
    return float(least - radius)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tracks", nargs="+", default=["split-s", "figure8", "oval", "alphapilot", "walk"])
    a.add_argument("--variants", type=int, default=100)
    a.add_argument("--seed", type=int, default=FIRST_SEED)
    a.add_argument("--rho", type=float, default=0.9)
    a = a.parse_args()
    vehicle, rng, rows = gc.Vehicle.load("kingfisher"), np.random.default_rng(a.seed), []
    radius = vehicle.to_dict()["radius"]

    def one(job):
        seed, track = job
        plan = attempt(vehicle, track, a.rho)
        row = {
            "seed": seed,
            "converged": plan.converged,
            "iterations": plan.iters,
            "ms": plan.solve_ms,
            "room": room(plan, track, radius),
            "asked": min(g.margin for g in track.gates),
            "plan": plan.total,
        }
        return row | (fly(vehicle, track, plan, a.seed + seed) if plan.converged else {"state": "no plan"})

    for name in a.tracks:
        base = None if name == "walk" else gc.Track.load(name)
        tracks = [vary(base, rng) if base else walk(rng) for _ in range(a.variants)]
        with ThreadPoolExecutor(THREADS) as pool:
            runs = list(pool.map(one, enumerate(tracks)))
        good = [r for r in runs if r["state"] == "finished"]
        solved = [r for r in runs if r["converged"]]
        tight = [r for r in solved if r["room"] < r["asked"] - 0.005]
        ratio = [r["time"] / r["plan"] for r in good]
        rows.append(
            {
                "track": name,
                "variants": len(runs),
                "converged": sum(r["converged"] for r in runs),
                "iterations": float(np.median([r["iterations"] for r in runs])),
                "most_iterations": max(r["iterations"] for r in runs),
                "ms": float(np.median([r["ms"] for r in runs])),
                "asked": runs[0]["asked"],
                "room": min((r["room"] for r in solved), default=None),
                "too_tight": len(tight),
                "gap": min((r["gap"] for r in solved), default=None),
                "ratio": float(np.mean(ratio)) if good else None,
                "worst_ratio": max(ratio, default=None),
                "off_max": max((r["err_max"] for r in good), default=None),
                "bad": [r for r in runs if r in tight or r["state"] != "finished"],
            }
            | rate(len(good), len(runs))
        )
    head = [
        "track",
        "converged",
        "iterations",
        "most",
        "median ms",
        "too tight",
        "room cm",
        "asked",
        "finished",
        "95 %",
    ]
    lines = []
    for r in rows:
        line = [r["track"], f"{r['converged']}/{r['variants']}", r["iterations"], r["most_iterations"]]
        line += [f"{r['ms']:.0f}", r["too_tight"], f"{100 * r['room']:.1f}", f"{100 * r['asked']:.0f}", *share(r)]
        if r["finished"]:
            line += [
                f"{r['ratio']:.4f}",
                f"{r['worst_ratio']:.4f}",
                f"{100 * r['off_max']:.1f}",
                f"{100 * r['gap']:.1f}",
            ]
        lines.append(line + [""] * (len(head) + 4 - len(line)))
    table([*head, "flown/plan", "worst", "max cm", "least gap cm"], lines)
    for r in rows:
        for b in r["bad"]:
            print(r["track"], {k: round(v, 4) if isinstance(v, float) else v for k, v in b.items()})
    save(f"random_tracks-{a.seed}", vars(a) | {"rows": rows})


if __name__ == "__main__":
    main()
