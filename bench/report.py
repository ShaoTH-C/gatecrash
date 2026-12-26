"""Writes README.md in this folder from the results in out/."""

import json

from common import OUT, np, pair, share

TRACKS = ("split-s", "figure8", "oval", "alphapilot")
FIELDS = {"mass": "mass", "drag": "drag", "motor_tau": "motor time constant", "v_pitch": "thrust loss speed"}
TOP = """# Benchmarks

These tables summarize the [recorded runs](out/). Run `python bench/report.py` to rebuild this page. New experiments write to `bench/local/` by default.
The simulator uses assumed sensor noise and thrust-loss coefficients. See the [model](../ARCHITECTURE.md).

The default configuration uses vehicle `kingfisher`, plans at rho 0.9, which is 90 % of the motor limit, and a simulator with
noisy, delayed sensors, the Kalman filter and the online estimate of rotor strength and wind in the loop. A race starts from a stand, 3 cm and
2 degrees off (one sigma). "Off the line" is the distance of the true position from the planned line, rms over the race. ± and the range behind
a finish count are 95 % intervals.
"""


def load(name):
    return json.loads(next(OUT.glob(f"{name}.json")).read_text(encoding="utf-8"))


def table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in lines)


def lap(r):
    return "-" if r["time"] is None else f"{r['time']:.3f} s"


def off(r):
    return pair(100 * r["off_rms"], 100 * (r["off_rms_ci"] or 0), 1) + " cm"


def finished(r):
    count, interval = share(r)
    return f"{count} ({interval})"


def flown(r):
    return [finished(r), lap(r), off(r)]


def section(title, script, text, *tables, figure=None):
    parts = [f"## {title}", f"`python bench/{script}`", text]
    if figure:
        parts.append(f"![{title}](../docs/{figure}.png)")
    return "\n\n".join([*parts, *tables]) + "\n"


def published():
    rows, others = [], []
    names = {"split-s-19wp": "19 waypoints of 0.3 m", "split-s-19g": "19 gates of 1.6 m"}
    for r in load("plan_published"):
        what = names[r["track"]]
        row = [what, r["nodes"], f"{r['time']:.3f} s", f"{r['seconds']:.2f} s"]
        rows.append([*row, f"{r['ipopt']:.3f} s", f"{r['ipopt_seconds']:.1f} s"])
        for o in r["published"]:
            took = "not given" if o["seconds"] is None else f"{o['seconds']:g} s"
            row = [what, o["by"], f"{o['time']:.2f} s", took, f"{r['time'] / o['time'] - 1:+.1%}"]
            others = [x for x in others if x[:2] != row[:2]] + [row]
    text = """Split-S with the vehicle and the limits of the published plans, until the vehicle rests within 5 cm of the end point. IPOPT with
MUMPS and compiled derivatives gets the same problem on the same nodes, from the same kind of first guess, down to a tolerance of 1e-5. Times
are the median of three runs on one core of a Core i7-14650HX. The planner is asked for 16 and for 32 nodes per second and takes more by itself
when a start does not get through, which is what happened in the first row. The second table compares the last plan with the published laps: CPC
([arXiv 2108.04537](https://arxiv.org/abs/2108.04537)), Zhou et al. ([arXiv 2305.02772](https://arxiv.org/abs/2305.02772)) and AOS as given
in Table III of [arXiv 2407.17944](https://arxiv.org/abs/2407.17944), AOS-TOGT as given in the README of
[TOGT-Planner](https://github.com/FSC-Lab/TOGT-Planner). Their solve times are from other machines."""
    return section(
        "Published plans",
        "plan_published.py --ipopt",
        text,
        table(["through", "nodes", "lap", "solved in", "IPOPT", "solved in"], rows),
        table(["through", "published by", "lap", "solved in", "ours"], others),
    )


def closed_loop():
    rows = []
    for track in TRACKS:
        data = load(f"closed_loop-{track}-race")
        for r in data["rows"]:
            rows.append(
                [track, f"{r['rho']:.2f}", f"{r['plan']:.3f} s", r["driver"], *flown(r), f"{100 * r['gap']:.0f} cm"]
            )
    head = ["track", "rho", "plan", "controller", "finished", "flown", "off the line", "least gap"]
    text = f"{data['seeds']} races per row. The least gap is the closest any of them came to a frame."
    return section("Four tracks", "closed_loop.py", text, table(head, rows))


def faults():
    data = load("faults-split-s")
    rows = []
    for r in data:
        who = r["driver"] if r["adapt"] else "mpc, no adaptation"
        rows.append([f"{r['plan']:.3f} s", r["fault"], who, *flown(r)])
    head = ["plan", "fault", "controller", "finished", "flown", "off the line"]
    text = f"""Split-S, {data[0]["races"]} races per row. Neither plan nor controller know of the fault. The fastest line lets the vehicle fly
sideways (`eps_side=0`), the default one keeps its nose near the path."""
    return section("Weak rotor, wind, payload", "faults.py", text, table(head, rows))


def wind():
    data = load("wind")
    rows = []
    for r in data["rows"]:
        best = "-" if r["best"] is None else f"{r['best']:.3f} s"
        row = [r["track"], f"{r['rotor']:g}", f"{r['wind']:g} m/s", best]
        rows.append([*row, *(c for d in data["driver"] for c in flown(r[d]))])
    head = ["track", "back right rotor", "wind", "replanned"]
    head += [h for d in data["driver"] for h in (d, "flown", "off the line")]
    text = f"""Wind from {data["directions"]} directions, {data["seeds"]} races each, flown on the line for no wind and whole rotors. The replanned lap assumes known wind and rotor strengths and uses the full motor limit."""
    return section("Wind", "wind.py", text, table(head, rows), figure="wind")


def sensitivity():
    data = load("sensitivity-split-s")
    rows = []
    for r in data["rows"]:
        row = [FIELDS[r["field"]], f"{r['scale']:g}", "-" if r["best"] is None else f"{r['best']:.3f} s"]
        rows.append([*row, *(c for d in data["driver"] for c in flown(r[d]))])
    head = ["real / model", "", "replanned"] + [h for d in data["driver"] for h in (d, "flown", "off the line")]
    text = f"""Split-S, {data["seeds"]} races per row. Plan and controller believe the model, the simulator flies a vehicle that differs in one
number. The replanned lap is a plan for that vehicle up to its motor limit."""
    return section("Another vehicle than the model", "sensitivity.py", text, table(head, rows), figure="sensitivity")


def spread(used):
    """median, 95 % quantile and largest"""
    return " / ".join(f"{100 * x:.0f}" for x in np.quantile(used, [0.5, 0.95, 1])) + " cm"


def state_errors():
    data = load("state_errors")
    names = {"mpc": "MPC", "geometric": "geometric controller", "lqr": "LQR"}
    margins, widest = data["margin"], max(data["margin"])

    def runs(**wanted):
        wanted = {"eps_side": 1e-4, "errors": "heading"} | wanted
        return [r for r in data["rows"] if all(r[k] == v for k, v in wanted.items())]

    def share_of(found):
        n = sum(r["races"] for r in found)
        return f"{sum(r['finished'] for r in found)}/{n}" if n else ""

    def used(found):
        return [x for r in found for x in r["each_used"]]

    flights = data["flights"]
    far = runs(margin=widest, driver="mpc")
    size = [
        [
            f["flight"].removeprefix("flight-"),
            f["corners"],
            f"{f['s']:.0f} s",
            f"{100 * f['pos']:.1f} cm",
            f"{f['vel']:.2f} m/s",
            f"{57.3 * f['att']:.1f}°",
            spread([x for r in far for x in r["each_used"][i :: len(flights)]]),
        ]
        for i, f in enumerate(flights)
    ]
    room = [[names[d], *(share_of(runs(driver=d, margin=m)) for m in margins)] for d in names]
    truth = [r for r in data["rows"] if r["errors"] is None]
    room.append(["the true state, all three", *(share_of([r for r in truth if r["margin"] == m]) for m in margins)])
    lap = {r["margin"]: r["plan"] for r in runs(track="split-s", driver="mpc")}
    room.append(["planned lap, Split-S", *(f"{lap[m]:.2f} s" for m in margins)])
    tracks = [[t, *(spread(used(runs(track=t, driver=d, margin=widest))) for d in names)] for t in TRACKS]
    tracks.append(["all four", *(spread(used(runs(driver=d, margin=widest))) for d in names)])
    ways = {
        "heading": "as above",
        "world": "errors keep their direction in the room",
        "gates": "time stretched from gate to gate",
        "shuffled": "rows in random order, white noise of the same size",
    }
    laid = [
        [
            text,
            share_of(runs(errors=w, driver="mpc", margin=0.15)),
            spread(used(runs(errors=w, driver="mpc", margin=widest))),
        ]
        for w, text in ways.items()
    ]
    nose = [
        [f"{e:g}", *(share_of(runs(eps_side=e, driver=d, margin=m)) for d in names for m in (0.1, 0.25))]
        for e in (0, 1e-4)
    ]
    text = f"""This section summarizes an earlier [replay experiment](../docs/replay.md). The controllers see the true state plus the recorded errors. The errors come from a Kalman filter on gate corners and
IMU, run on eight flights of the TII drone racing dataset and compared with its motion capture, between the first and the last moment above
2 m/s ([source](../data/SOURCES.md)). Body rates and rotor thrusts are the true ones, the rate loop has its noisy gyro.

Each recording starts at a random offset and reverses at the endpoints. Horizontal errors rotate with vehicle heading. Every recording has the same share of the {data["seeds"]} races per track. The room used is the least planned clearance minus the smallest simulated clearance. Values show the median, 95th percentile and maximum with a `margin` of {100 * widest:.0f} cm:"""
    head = ["flight", "corners", "", "position", "velocity", "attitude", "room used, MPC"]
    parts = [
        table(head, size),
        "Races finished on the four tracks, by the `margin` of the gates:",
        table(["", *(f"{100 * m:.0f} cm" for m in margins)], room),
        "Room used by track:",
        table(["track", *names.values()], tracks),
        "The same recordings laid on the tracks in other ways, MPC:",
        table(["", "finished, `margin` 15 cm", "room used"], laid),
        "`eps_side`, the price of sideslip, against the same errors:",
        table(["`eps_side`", *(f"{n}, {m} cm" for n in names.values() for m in (10, 25))], nose),
    ]
    return section("Estimator error replay", "state_errors.py recordings.json", text, *parts)


def random_tracks():
    data = load("random_tracks-*")
    rows = []
    for r in data["rows"]:
        row = [
            "random walk" if r["track"] == "walk" else r["track"],
            f"{r['converged']}/{r['variants']}",
            f"{r['ms']:.0f} ms",
        ]
        row += [f"{100 * r['asked']:.0f} cm", f"{100 * r['room']:.1f} cm", finished(r), f"{100 * r['gap']:.1f} cm"]
        rows.append([*row, f"{r['ratio']:.4f}"])
    head = [
        "tracks",
        "lines found",
        "median time",
        "margin",
        "least gap",
        "finished",
        "least gap flown",
        "flown / plan",
    ]
    text = """Variants of the built-in tracks: every gate up to 1.5 m aside, 1 m up or 0.6 m down and turned by up to 34 degrees. The random walk
has 3 to 11 gates of 1.4 to 3 m, a third of them tilted, some of them passed twice. The gap is the one between the body and the nearest frame,
looked at every millisecond. One race on every line."""
    return section("Random tracks", "random_tracks.py", text, table(head, rows))


def moving_gates():
    data = load("moving_gates-split-s")
    rows = [
        [
            f"{r['reach']:g} m",
            f"{r['speed']:.1f} m/s",
            *(finished(r[k]) for k in ("kept", "now", "ahead")),
            f"{r['stale']:.1%}",
        ]
        for r in data["rows"]
    ]
    head = [
        "swing",
        "up to",
        "first line kept",
        "new line for where the gate is",
        "for where it will be",
        "ticks on an old line",
    ]
    text = f"""Two gates of the Split-S swing with a period of {data["period"]:g} s, {data["seeds"]} races per cell. The planner gets one iteration
per control tick. For "where it will be" it assumes that the gate goes straight on, for 0.4 s at most. When the new line cannot be flown yet the
race goes on with the last one, the last column says how often."""
    return section("Moving gates", "moving_gates.py", text, table(head, rows))


def plan_mesh():
    data, tables = load("plan_mesh"), []
    for what in dict.fromkeys(r["varied"] for r in data):
        own = [r for r in data if r["varied"] == what]
        values = list(dict.fromkeys(r["value"] for r in own))
        rows = []
        for track in TRACKS:
            found = {r["value"]: r for r in own if r["track"] == track}
            cell = [f"{r['time']:.4f} s, {r['iterations']}" if r["converged"] else "-" for r in map(found.get, values)]
            rows.append([track, *cell])
        tables.append(table([f"`{what}`", *(f"{v:g}" for v in values)], rows))
    text = """Plan time and iterations, - where it did not converge. The other two options stay at 16 nodes per second, `eps_r` 1e-4 and
`eps_side` 0."""
    return section("Nodes and small cost terms", "plan_mesh.py", text, *tables)


def timing():
    rows = [[r["what"], f"{r['median_ms']:.2f} ms", f"{r['p99_ms']:.2f} ms"] for r in load("timing")]
    text = """One core of a Core i7-14650HX, through the Python interface. The best of five runs for every step, median and 99 % over the
steps: 80 moves of the gate, the ticks of one lap. After a move the planner iterates until the line can be flown."""
    return section("Time", "timing.py", text, table(["", "median", "99 %"], rows))


def main():
    parts = (
        published,
        closed_loop,
        faults,
        wind,
        sensitivity,
        state_errors,
        random_tracks,
        moving_gates,
        plan_mesh,
        timing,
    )
    (OUT.parent / "README.md").write_text("\n".join([TOP, *(p() for p in parts)]), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
