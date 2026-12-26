"""Plan times on the Split-S track against published ones: same vehicle, same limits, until it rests at (4.75, -0.9, 1.2).

Through 19 balls of 0.3 m: Table III of arXiv 2407.17944, with CPC (arXiv 2108.04537), the method of Zhou et al. (arXiv
2305.02772) and AOS, the one of the paper itself. Through 19 gates with 1.6 m of free opening: AOS-TOGT from the README of
FSC-Lab/TOGT-Planner, which gives no solve time.
"""

import argparse
import sys
from pathlib import Path
from statistics import median

import numpy as np
from common import attempt, gc, save, table

ROOT = Path(__file__).parents[1]
END = [4.75, -0.9, 1.2]
PURE = {"eps_r": 1e-5, "eps_side": 0.0}
RUNS = 3
TOLERANCE = 1e-5
CASES = {
    "split-s-19wp": [("CPC", 17.58, 2718), ("Zhou et al.", 17.58, 61.32), ("AOS", 17.89, 6.24)],
    "split-s-19g": [("AOS-TOGT", 16.83, None)],
}


def ipopt(name, plan):
    sys.path.insert(0, str(ROOT / "ref"))
    import nlp
    from guess import spline_guess
    from model import load_vehicle

    veh = load_vehicle(ROOT / "data" / "vehicles" / "cpc.json")
    track = nlp.load_track(ROOT / "data" / "tracks" / f"{name}.json") | {"end": {"p": END, "r": 0.05, "rest": True}}
    guess = spline_guess(veh, track, nodes=np.diff([0, *plan.gate_node]))
    return [nlp.solve(veh, track, guess, eps_r=PURE["eps_r"], tol=TOLERANCE) for _ in range(RUNS)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ipopt", action="store_true", help="solve the same problem on the same mesh with IPOPT")
    a = a.parse_args()
    vehicle, rows = gc.Vehicle.load("cpc"), []
    for name, published in CASES.items():
        track = gc.Track.load(name).with_end(END, 0.05)
        for density in (16, 32):
            runs = [attempt(vehicle, track, 1.0, **PURE, nodes_per_s=density, max_iter=400) for _ in range(RUNS)]
            p = runs[0]
            row = {
                "track": name,
                "nodes": len(p.t),
                "converged": p.converged,
                "time": p.total,
                "iterations": p.iters,
                "seconds": median(r.solve_ms for r in runs) / 1e3,
                "published": [{"by": by, "time": lap, "seconds": took} for by, lap, took in published],
            }
            if a.ipopt:
                runs = ipopt(name, p)
                row |= {
                    "ipopt": runs[0].total,
                    "ipopt_seconds": median(r.solve_s for r in runs),
                    "ipopt_status": runs[0].status,
                }
            rows.append(row)
    table(
        [
            "track",
            "nodes",
            "ours s",
            "iterations",
            "solved in s",
            "IPOPT s",
            "solved in s",
            "published s",
            "difference",
        ],
        [
            [
                r["track"],
                r["nodes"],
                f"{r['time']:.3f}" + ("" if r["converged"] else " not converged"),
                r["iterations"],
                f"{r['seconds']:.2f}",
                f"{r['ipopt']:.3f}" if "ipopt" in r else "",
                f"{r['ipopt_seconds']:.1f}" if "ipopt" in r else "",
                f"{r['published'][0]['by']} {r['published'][0]['time']:.2f}",
                f"{r['time'] / r['published'][0]['time'] - 1:+.2%}",
            ]
            for r in rows
        ],
    )
    save("plan_published", rows)


if __name__ == "__main__":
    main()
