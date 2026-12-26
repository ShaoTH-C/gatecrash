"""Convert race tracks of TOGT-Planner and agile_flight to data/tracks/*.json.

python import_togt.py race_uzh_19wp.yaml split-s-19wp --source "..." --out data/tracks
"""

import argparse
import json
import math
import pathlib
import re


def read_yaml(text):
    """the subset the track files use: nested keys, inline lists, one flat list per line"""
    root = {}
    stack = [(-1, root)]
    for line in text.splitlines():
        line = line.split("#")[0].rstrip()
        m = re.match(r"( *)(\w+):\s*(.*)", line)
        if not m:
            continue
        depth, key, value = len(m[1]), m[2], m[3]
        while stack[-1][0] >= depth:
            stack.pop()
        parent = stack[-1][1]
        if value:
            parent[key] = parse(value)
        else:
            parent[key] = {}
            stack.append((depth, parent[key]))
    return root


def parse(value):
    if value.startswith("["):
        return [parse(v.strip()) for v in value[1:-1].split(",")]
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def quat_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def gate_axis(g):
    """heading of the gate normal, sign still open"""
    if "rpy" in g:
        return math.radians(g["rpy"][2])
    if "rotation" in g:
        return quat_yaw(g["rotation"])
    return None


def pass_yaw(axis, before, here, after):
    """travel direction at a gate: bisector of the unit chords, seen from above"""
    a = [h - b for h, b in zip(here[:2], before[:2], strict=True)]
    b = [n - h for n, h in zip(after[:2], here[:2], strict=True)]
    na, nb = math.hypot(*a), math.hypot(*b)
    d = [(a[i] / na if na > 1e-6 else 0) + (b[i] / nb if nb > 1e-6 else 0) for i in range(2)]
    if axis is None:
        return math.atan2(d[1], d[0])
    if d[0] * math.cos(axis) + d[1] * math.sin(axis) < 0:
        axis += math.pi
    return math.remainder(axis, 2 * math.pi)


def convert(doc, name, source, opening, passes):
    if "orders" in doc:
        start, names, raw = doc["initState"]["pos"], doc["orders"], doc
    else:
        raw = {k: v for k, v in doc["gates"].items() if k.startswith("Gate")}
        start, names = doc["start_pos"], sorted(raw, key=lambda k: int(k[4:]))
    route = [raw[n]["position"] for n in names]
    unique, order = [], []
    for n in names:
        g = raw[n]
        known = [i for i, u in enumerate(unique) if u["position"] == g["position"]]
        order.append(known[0] if known else len(unique))
        if not known:
            unique.append(g)

    gates = []
    for i, g in enumerate(unique):
        k = order.index(i)
        before = route[k - 1] if k else start
        after = route[(k + 1) % len(route)] if k + 1 < len(route) else route[0]
        yaw = pass_yaw(gate_axis(g), before, route[k], after)
        out = {"p": [round(c, 4) for c in g["position"]], "yaw": round(yaw, 6), "pitch": 0.0}
        if g.get("type") == "SingleBall":
            out |= {"shape": "ball", "r": g["radius"], "margin": g["margin"]}
        else:
            # a margin of TOGT is one for the centre, taken off the full width
            w = g.get("width", opening) - g.get("marginW", 0.0)
            h = g.get("height", opening) - g.get("marginH", 0.0)
            margin = 0.0 if "marginW" in g else 0.25
            out |= {"shape": "rect", "w": round(w, 4), "h": round(h, 4), "margin": margin}
        gates.append(out)
    if passes:
        order = [i % len(gates) for i in range(passes)]
    heading = math.atan2(route[0][1] - start[1], route[0][0] - start[0])
    return {
        "name": name,
        "source": source,
        "start": {"p": start, "yaw": round(heading, 6) if "gates" in doc else 0.0},
        "z_min": 0.3,
        "gates": gates,
        "order": order,
    }


def dump(track):
    rows = ",\n    ".join(json.dumps(g) for g in track["gates"])
    parts = [f'"{k}": {json.dumps(v)}' for k, v in track.items() if k not in ("gates", "order")]
    parts += [f'"gates": [\n    {rows}\n  ]', f'"order": {json.dumps(track["order"])}']
    return "{\n  " + ",\n  ".join(parts) + "\n}\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml", type=pathlib.Path)
    ap.add_argument("name")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/tracks"))
    ap.add_argument("--opening", type=float, default=2.4)
    ap.add_argument("--passes", type=int)
    a = ap.parse_args()
    track = convert(read_yaml(a.yaml.read_text()), a.name, a.source, a.opening, a.passes)
    (a.out / f"{a.name}.json").write_text(dump(track), encoding="utf-8", newline="\n")
