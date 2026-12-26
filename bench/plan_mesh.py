"""What the plan time depends on besides the track: nodes per second and the two small cost terms."""

from common import attempt, gc, save, table

BASE = {"nodes_per_s": 16.0, "eps_r": 1e-4, "eps_side": 0.0}
STUDIES = {
    "nodes_per_s": [8.0, 12.0, 16.0, 24.0, 32.0, 48.0],
    "eps_r": [1e-5, 1e-4, 1e-3],
    "eps_side": [0.0, 3e-5, 1e-4, 3e-4],
}


def main():
    vehicle, rows = gc.Vehicle.load("kingfisher"), []
    for track in ("split-s", "figure8", "oval", "alphapilot"):
        for what, values in STUDIES.items():
            for value in values:
                p = attempt(vehicle, gc.Track.load(track), 0.9, **BASE | {what: value})
                rows.append(
                    {
                        "track": track,
                        "varied": what,
                        "value": value,
                        "nodes": len(p.t),
                        "time": p.total,
                        "iterations": p.iters,
                        "ms": p.solve_ms,
                        "converged": p.converged,
                    }
                )
    table(
        ["track", "varied", "value", "nodes", "time s", "iterations", "ms", ""],
        [
            [
                r["track"],
                r["varied"],
                r["value"],
                r["nodes"],
                f"{r['time']:.4f}",
                r["iterations"],
                f"{r['ms']:.0f}",
                "" if r["converged"] else "not converged",
            ]
            for r in rows
        ],
    )
    save("plan_mesh", rows)


if __name__ == "__main__":
    main()
