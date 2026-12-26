import inspect
from pathlib import Path

import gatecrash as gc
import pytest

CLASSES = [gc.Vehicle, gc.Gate, gc.Track, gc.Plan, gc.Planner, gc.Mpc, gc.Race]
FUNCTIONS = [gc.solve, gc.step, gc.step_jac, gc.qp_solve, gc.names]


@pytest.fixture(scope="module")
def stub():
    names = {}
    text = Path(gc.__file__).with_name("_core.pyi").read_text()
    exec("from __future__ import annotations\n" + text, names)
    return names


def arguments(f):
    return [(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values() if p.name != "self"]


def public(c):
    return {k: a for k, a in vars(c).items() if not k.startswith("_")}


def test_stub_and_package_agree(stub):
    for f in FUNCTIONS:
        assert arguments(f) == arguments(stub[f.__name__])
    for c in CLASSES:
        twin, own = stub[c.__name__], public(c)
        assert set(own) == set(public(twin)) | set(twin.__annotations__)
        for name in public(twin):
            assert arguments(getattr(c, name)) == arguments(getattr(twin, name)), f"{c.__name__}.{name}"
        if c is not gc.Plan:
            assert arguments(c) == arguments(twin), c.__name__


def test_help_fits_in_100_columns():
    texts = [(c.__name__, c.__doc__, 95) for c in [gc, *CLASSES, *FUNCTIONS, gc.PlanError]]
    texts += [(f"{c.__name__}.{k}", a.__doc__ or "", 91) for c in CLASSES for k, a in public(c).items()]
    for name, text, width in texts:
        assert max(map(len, text.splitlines()), default=0) <= width, name


def test_help_names_everything():
    vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s")
    plan = gc.solve(vehicle, track)
    race = gc.Race(vehicle, track, plan)
    race.step(20)
    words = [
        (gc.Vehicle, vehicle.to_dict()),
        (gc.Vehicle, vehicle.battery),
        (gc.Race.log, race.log),
        (gc.Race.estimate, race.estimate),
    ]
    for f, arguments in ((gc.solve, (vehicle, track)), (gc.Mpc, (vehicle, plan))):
        with pytest.raises(TypeError) as e:
            f(*arguments, nothing=1)
        words.append((f, str(e.value).split("there are ")[1].split(", ")))
    for thing, names in words:
        for name in names:
            assert f"{name} " in thing.__doc__ or f"{name}," in thing.__doc__ or f"`{name}`" in thing.__doc__, name
