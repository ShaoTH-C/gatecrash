"""Split-S times from IPOPT on the mesh of the spline guess, written to data/plan_ipopt.txt."""

import copy
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "ref"))

import nlp  # noqa: E402
from model import environment, load_vehicle  # noqa: E402

track = nlp.load_track(ROOT / "data/tracks/split-s.json")
moved = copy.deepcopy(track)
moved["gates"][2]["p"][1] += 0.5
bare = copy.deepcopy(track)
for g in bare["gates"]:
    g["margin"] = 0.0

king, cpc = (load_vehicle(ROOT / f"data/vehicles/{name}.json") for name in ("kingfisher", "cpc"))
point = copy.copy(king)
point.radius = 0.0
rough = environment(wind=(4, 0, 0), eta=(1, 1, 0.8, 1))

lines = ["# name stages seconds"]
first = nlp.solve(king, track, rho=0.9)
near = first.on_mesh(first.nodes)
for name, s in (
    ("kingfisher", first),
    ("point", nlp.solve(point, bare, rho=0.9)),
    ("cpc", nlp.solve(cpc, track, rho=1.0)),
    ("moved", nlp.solve(king, moved, near, rho=0.9)),
    ("rough", nlp.solve(king, track, near, rho=0.9, env=rough)),
):
    lines.append(f"{name} {s.nodes.sum()} {s.total:.6f}")
    print(lines[-1], s.status, flush=True)
(HERE / "data/plan_ipopt.txt").write_text("\n".join(lines) + "\n", newline="\n")
