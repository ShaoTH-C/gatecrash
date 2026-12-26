import copy
import json
import pickle

import gatecrash as gc
import numpy as np
import pytest
from gatecrash.cli import main

FIVE_INCH = {
    "name": "five",
    "mass": 0.68,
    "inertia": [0.0028, 0.0025, 0.0045],
    "rotor_xy": [[0.08, -0.08], [-0.08, 0.08], [-0.08, -0.08], [0.08, 0.08]],
    "kappa": 0.014,
    "f_max": 13.0,
    "omega_max": [12, 12, 5],
}


def test_vehicle_from_numbers():
    v = gc.Vehicle(**FIVE_INCH)
    assert (v.name, v.mass, v.f_max) == ("five", 0.68, 13.0)
    assert v.to_dict()["drag"] == [0, 0, 0] and not v.to_dict()["battery"]["enabled"]
    heavy = v.replace(mass=np.float32(0.9), inertia=np.array([0.003, 0.003, 0.005]))
    assert abs(heavy.mass - 0.9) < 1e-6 and heavy.f_max == 13.0 and v.mass == 0.68
    for name, a in v.to_dict().items():
        assert np.array_equal(getattr(v, name), a)


def test_battery_changes_field_by_field():
    v = gc.Vehicle.load("kingfisher")
    old, new = v.battery, v.replace(battery={"capacity_ah": 2.2}).battery
    assert old["enabled"] and new == old | {"capacity_ah": 2.2}
    assert not v.replace(battery=None).battery["enabled"]
    assert gc.Vehicle(**FIVE_INCH, battery={"cells": 6}).battery == gc.Vehicle(**FIVE_INCH).battery | {"cells": 6}


A = 0.08
RING = [[A, A], [-A, A], [-A, -A], [A, -A]]
BETAFLIGHT = [[-A, -A], [A, -A], [-A, A], [A, A]]


@pytest.mark.parametrize(
    "changes, says",
    [
        (dict(inertia=None, kappa=None), "not given: inertia, kappa"),
        (dict(inertia=[1, 1]), "inertia: invalid length 2"),
        (dict(inertia=[0.0028, 0, 0.0045]), r"inertia has to be positive, is \[0.0028, 0.0, 0.0045\]"),
        (dict(inertia=[2.8, 2.5, 4.5]), "inertia is in kg m2"),
        (dict(mass=np.nan), "mass has to be made of finite numbers, is nan"),
        (dict(mass="light"), 'mass: invalid type: string "light"'),
        (dict(mass=680), "cannot hover: 4 x 13 N lift 5.30 kg, mass is 680 kg"),
        (dict(f_max=1.0), "cannot hover: 4 x 1 N lift 0.41 kg, mass is 0.68 kg"),
        (dict(f_max=1325), "f_max is in N"),
        (dict(drag=[-0.3, 0, 0]), "drag cannot be negative"),
        (dict(battery={"enabled": True}), "battery: enabled it needs k_power"),
        (dict(battery={"volts": 16}), "a battery has no volts, there are capacity_ah, cells"),
        (dict(rotor_xy=RING), r"spin \[-1, -1, 1, 1\] does not belong to rotor_xy \[\[0.080, 0.080\]"),
        (dict(rotor_xy=BETAFLIGHT), "spin .* does not belong to rotor_xy"),
    ],
)
def test_vehicle_says_what_is_wrong(changes, says):
    with pytest.raises(ValueError, match=says):
        gc.Vehicle(**FIVE_INCH | changes)


def test_any_order_of_the_rotors():
    with pytest.raises(TypeError, match="no weight, there are name, mass"):
        gc.Vehicle(**FIVE_INCH, weight=3)
    a = gc.Vehicle(**FIVE_INCH)
    b = gc.Vehicle(**FIVE_INCH | dict(rotor_xy=BETAFLIGHT, spin=[1, -1, -1, 1]))
    x, u = a.hover([0, 0, 2]), np.array([3.0, 2, 1, 2.5])
    same = [2, 0, 1, 3]
    xa, xb = gc.step(a, x, u, 0.1, 4), gc.step(b, x, u[same], 0.1, 4)
    assert np.allclose(xa[:13], xb[:13], atol=1e-12) and np.allclose(xa[13:][same], xb[13:])


def test_files_come_back(tmp_path):
    for kind, names in zip((gc.Vehicle, gc.Track), gc.names(), strict=True):
        for name in names:
            a = kind.load(name)
            a.save(tmp_path / "a.json")
            assert kind.load(tmp_path / "a.json").to_dict() == a.to_dict()
    with pytest.raises(FileNotFoundError, match="no track 'splits': neither a file nor one of split-s, figure8"):
        gc.Track.load("splits")
    with pytest.raises(FileNotFoundError, match="kingfisher, cpc"):
        gc.Vehicle.load("mavic")


def test_files_written_by_hand(tmp_path):
    file = tmp_path / "b.json"
    file.write_text('{"start": {"p": [0, 0, 1]}, "gates": [{"p": [4, 0, 1]}, {"p": [6, 0, 1], "r": 0.3}], "source": 1}')
    assert gc.Track.load(file) == gc.Track([gc.Gate([4, 0, 1]), gc.Gate([6, 0, 1], r=0.3)], [0, 0, 1])
    file.write_text(json.dumps(FIVE_INCH | {"source": "scales"}))
    assert gc.Vehicle.load(file) == gc.Vehicle(**FIVE_INCH)
    for kind, text, says in [
        (gc.Track, '{"gates": []}', "b.json: missing field `start`"),
        (
            gc.Track,
            '{"start": {"p": [0, 0, 1]},\n"gates": [{"p": [4, 0, 1], "jaw": 1}]}',
            "unknown field `jaw`.*line 2",
        ),
        (gc.Track, '{"start": {"p": [0, 0, 1]}, "gates": [{"p": [4, 0, 1], "w": 0.4}]}', "gate 0: a margin of 0.25 m"),
        (gc.Vehicle, json.dumps(FIVE_INCH | {"v_pich": 45}), "b.json: a vehicle has no v_pich"),
    ]:
        file.write_text(text)
        with pytest.raises(ValueError, match=says):
            kind.load(file)


def test_copies_are_equal():
    vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s").with_end([1, 2, 1], 0.1, yaw=0.3)
    ball, gate = gc.Gate([1, 2, 3], r=0.2), gc.Gate([1, 2, 3], -0.0, 0.2, w=1.8, margin=0.1)
    for a in (vehicle, track, ball, gate):
        for b in (pickle.loads(pickle.dumps(a)), copy.copy(a), copy.deepcopy(a)):
            assert a == b and hash(a) == hash(b) and a is not b
    assert gate == gc.Gate([1, 2, 3], 0, 0.2, w=1.8, margin=0.1) and hash(gate) == hash(gate.with_pose(yaw=0))
    assert vehicle != vehicle.replace(mass=0.7) and track != track.laps(2) and gate != ball and gate != 3
    points = np.random.default_rng(5).normal(size=(50, 3))
    track = gc.Track([gc.Gate(p, r=0.3) for p in points], points[0], order=[3, 1])
    assert pickle.loads(pickle.dumps(track)) == gc.Track.from_dict(track.to_dict()) == track


def test_nothing_changes_in_place():
    vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s")
    for change in (
        lambda: setattr(vehicle, "mass", 0.7),
        lambda: setattr(track.gates[0], "p", [1, 1, 1]),
        lambda: setattr(track, "gates", []),
    ):
        with pytest.raises(AttributeError):
            change()
    with pytest.raises(TypeError):
        track.gates[0] = track.gates[1]


def test_gate_says_what_is_wrong():
    for changes, says in [
        (dict(yaw=90), "yaw is in radians, 90 is more than a full turn"),
        (dict(pitch=-30), "pitch is in radians"),
        (dict(w=0.6, margin=0.3), "a margin of 0.3 m on every side leaves nothing of 0.6 x 2.4 m"),
        (dict(margin=-0.1), "margin has to be 0 or more"),
        (dict(r=0.3, w=1.6), "r makes a waypoint"),
        (dict(r=0), "no way through a ball of 0 m"),
        (dict(w=-1), "no way through -1 x 2.4 m"),
        (dict(r=0.3, margin=0.3), "leaves nothing of a ball of 0.3 m"),
    ]:
        with pytest.raises(ValueError, match=says):
            gc.Gate(**dict(p=[0, 0, 1]) | changes)
    with pytest.raises(ValueError, match="p has to be 3 numbers, not 2"):
        gc.Gate([0, 0])
    with pytest.raises(ValueError, match="yaw is in radians"):
        gc.Gate([0, 0, 1]).with_pose(yaw=180)
    assert gc.Gate([0, 0, 1], yaw=2 * np.pi).margin == 0.25 and gc.Gate([0, 0, 1], w=1).size == (1, 2.4)
    assert abs(gc.Gate([0, 0, 1], r=0.3).margin - 0.1) < 1e-12 and gc.Gate([0, 0, 1], r=0.3, margin=0).margin == 0


def test_track_from_points():
    points = [[4, 0, 1.5], [6, 4, 2.5], [0, 5, 1.5]]
    track = gc.Track([gc.Gate(p, r=0.3) for p in points], start=[0, 0, 1])
    assert track.order == (0, 1, 2) and track.start == ((0, 0, 1), 0)
    plan = gc.solve(gc.Vehicle(**FIVE_INCH), track, 0.8)
    assert plan.converged and len(plan.splits) == 3
    for k, p in zip(plan.gate_node, points, strict=True):
        assert np.linalg.norm(plan.x[k, :3] - p) < 0.3 + 1e-4
    other = track.with_gate(1, track.gates[1].with_pose([6, 4, 3], yaw=0.2))
    assert other.gates[1].p == (6, 4, 3) and other.gates[1].yaw == 0.2 and other.gates[1].size == (0.3,)
    assert track.gates[1].p == (6, 4, 2.5)
    for wrong in (lambda: track.with_order([0, 3]), lambda: track.with_gate(3, track.gates[0])):
        with pytest.raises(ValueError, match="gate 3, the last of the 3 gates is 2"):
            wrong()
    with pytest.raises(ValueError, match="start has to be 3 numbers"):
        gc.Track(track.gates, start=([0, 0, 1], 0.3))
    with pytest.raises(ValueError, match="a track needs a gate"):
        gc.Track([], [0, 0, 1])


def test_laps_repeat_the_order():
    track = gc.Track([gc.Gate([4 * i, 0, 1], r=0.3) for i in range(6)], start=[0, 0, 1])
    assert track.with_order([0, 1, 2]).laps(2).order == (0, 1, 2, 0, 1, 2, 0)
    twice = track.with_order([0, 1, 2, 0, 3, 4, 5, 0])
    assert twice.laps(1).order == twice.order
    assert twice.laps(2).order == (0, 1, 2, 0, 3, 4, 5, 0, 1, 2, 0, 3, 4, 5, 0)
    assert track.with_order([3]).laps(2).order == (3, 3, 3)
    with pytest.raises(ValueError):
        track.laps(0)


def test_names_of_the_rotors():
    from gatecrash import plot

    v = gc.Vehicle.load("kingfisher")
    assert plot.places(v) == ["front right", "back left", "back right", "front left"]
    plus = v.replace(rotor_xy=[[0, -0.1], [0, 0.1], [-0.1, 0], [0.1, 0]])
    assert plot.places(plus) == ["right", "left", "back", "front"]


def test_command_line(tmp_path, capsys):
    def run(*a):
        with pytest.raises(SystemExit) as end:
            main([str(x) for x in a])
        return end.value.code, capsys.readouterr().out

    code, out = run("plan", "oval", "--rho", 0.8, "--csv", tmp_path / "a.csv", "--plot", tmp_path / "a.png")
    assert code == 0 and "solved in" in out
    assert (tmp_path / "a.png").stat().st_size > 10_000 and len((tmp_path / "a.csv").read_text().splitlines()) > 100
    code, out = run("fly", "split-s", "--seeds", 2, "--rotors", 1, 1, 0.9, 1)
    assert code == 0 and "finished  2 of 2" in out
    code, out = run("show", "oval")
    assert code == 0 and json.loads(out)["name"] == "oval"
    gc.Vehicle.load("kingfisher").save(tmp_path / "quad.json")
    code, out = run("show", tmp_path / "quad.json")
    assert code == 0 and json.loads(out)["mass"] == gc.Vehicle.load("kingfisher").mass
    gc.Track.load("split-s").with_order([0, 1]).with_end([4, 0, 2]).save(tmp_path / "stop.json")
    code, out = run("plan", tmp_path / "stop.json")
    assert code == 0 and out.splitlines()[-1].split()[:2] == ["2", "stop"]
    assert run("plan", "ovals")[0].startswith("gatecrash: no track 'ovals'")
    assert run("plan", "oval", "--rho", 0.2)[0].startswith("gatecrash: cannot hover")
