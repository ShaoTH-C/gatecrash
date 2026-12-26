from pathlib import Path

import clarabel
import gatecrash as gc
import model as reference
import numpy as np
import pytest
from scipy import sparse

ROOT = Path(__file__).parents[2]


@pytest.fixture(params=["kingfisher", "cpc"])
def vehicle(request):
    return request.param


def some_state(v, rng):
    q = rng.normal(size=4)
    f = rng.uniform(0.1, 0.9, 4) * v.f_max
    return np.r_[rng.normal(size=3) * 5, rng.normal(size=3) * 8, q / np.linalg.norm(q), rng.normal(size=3) * 4, f]


def test_step_matches_the_casadi_model(vehicle):
    v, ref = gc.Vehicle.load(vehicle), reference.load_vehicle(ROOT / "data" / "vehicles" / f"{vehicle}.json")
    wind, d_acc, rotors = (3, -2, 0.5), (0.3, 0, -0.2), (1, 0.9, 0.8, 1)
    rough = reference.environment(wind, d_acc, rotors)
    calm, f = reference.step_function(ref, substeps=2), reference.step_function(ref, 2, rough)
    rng = np.random.default_rng(1)
    for _ in range(20):
        x, u = some_state(v, rng), rng.uniform(0, 1, 4) * v.f_max
        assert np.abs(gc.step(v, x, u, 0.05, 2) - np.asarray(calm(x, u, 0.05)).ravel()).max() < 1e-10
        xn = gc.step(v, x, u, 0.05, 2, wind=wind, d_acc=d_acc, rotor_scale=rotors)
        assert np.abs(xn - np.asarray(f(x, u, 0.05)).ravel()).max() < 1e-10


def test_jacobian_matches_the_casadi_model(vehicle):
    v, ref = gc.Vehicle.load(vehicle), reference.load_vehicle(ROOT / "data" / "vehicles" / f"{vehicle}.json")
    env = dict(wind=(3, -2, 0.5), d_acc=(0.3, 0, -0.2), rotor_scale=(1, 0.9, 0.8, 1))
    f = reference.step_jac_function(ref, 2, reference.environment(*env.values()))
    rng = np.random.default_rng(4)
    for _ in range(10):
        x, u = some_state(v, rng), rng.uniform(0, 1, 4) * v.f_max
        for ours, theirs in zip(gc.step_jac(v, x, u, 0.05, 2, **env), f(x, u, 0.05), strict=True):
            assert np.abs(ours - np.asarray(theirs).reshape(ours.shape)).max() < 1e-9


def test_jacobian_against_differences(vehicle):
    v = gc.Vehicle.load(vehicle)
    rng = np.random.default_rng(2)
    x, u = some_state(v, rng), rng.uniform(0.2, 0.8, 4) * v.f_max
    env = dict(wind=[3, -2, 0.5], d_acc=[0.3, 0, -0.2], rotor_scale=[1, 0.9, 0.8, 1])
    xn, a, b, fh = gc.step_jac(v, x, u, 0.04, 2, **env)
    assert (a.shape, b.shape, fh.shape) == ((16, 16), (16, 4), (16,))
    assert np.allclose(xn, gc.step(v, x, u, 0.04, 2, **env))
    e = 1e-6
    for i in range(4):
        d = np.eye(4)[i] * e
        slope = (gc.step(v, x, u + d, 0.04, 2, **env) - gc.step(v, x, u - d, 0.04, 2, **env)) / (2 * e)
        assert np.allclose(np.r_[slope[:6], slope[10:]], np.r_[b[:6, i], b[9:, i]], atol=1e-6)


def condensed(d):
    """the same problem with one row per dynamics equation and bound, for Clarabel"""
    n, nx, nu = d["b"].shape
    size = (n + 1) * nx + n * nu
    p, c = np.zeros((size, size)), np.zeros(size)
    eq, rhs = [], []
    xs, us = lambda k: slice(k * nx, (k + 1) * nx), lambda k: slice((n + 1) * nx + k * nu, (n + 1) * nx + (k + 1) * nu)
    for k in range(n + 1):
        p[xs(k), xs(k)] = d["qq"][k]
        c[xs(k)] = d["q"][k]
    for k in range(n):
        p[us(k), us(k)] = d["rr"][k]
        c[us(k)] = d["r"][k]
        row = np.zeros((nx, size))
        row[:, xs(k + 1)], row[:, xs(k)], row[:, us(k)] = np.eye(nx), -d["a"][k], -d["b"][k]
        eq.append(row)
        rhs.append(d["c"][k])
    first = np.zeros((nx, size))
    first[:, xs(0)] = np.eye(nx)
    eq.append(first)
    rhs.append(d["x0"])
    pick = np.eye(size)[(n + 1) * nx :]
    a = np.vstack([*eq, pick, -pick])
    b = np.r_[np.concatenate(rhs), d["ubu"].ravel(), -d["lbu"].ravel()]
    cones = [clarabel.ZeroConeT((n + 1) * nx), clarabel.NonnegativeConeT(2 * n * nu)]
    set_ = clarabel.DefaultSettings()
    set_.verbose = False
    s = clarabel.DefaultSolver(sparse.csc_matrix(np.triu(p)), c, sparse.csc_matrix(a), b, cones, set_).solve()
    z = np.array(s.x)
    return z[: (n + 1) * nx].reshape(n + 1, nx), z[(n + 1) * nx :].reshape(n, nu)


def test_qp_against_clarabel():
    rng = np.random.default_rng(3)
    for n, nx, nu in [(5, 3, 2), (12, 6, 3), (20, 16, 4)]:
        root = rng.normal(size=(n + 1, nx, nx)) * 0.3
        d = dict(
            a=np.eye(nx) + 0.1 * rng.normal(size=(n, nx, nx)),
            b=0.3 * rng.normal(size=(n, nx, nu)),
            c=0.05 * rng.normal(size=(n, nx)),
            qq=root @ root.transpose(0, 2, 1) + 0.1 * np.eye(nx),
            rr=np.tile(0.2 * np.eye(nu), (n, 1, 1)),
            q=rng.normal(size=(n + 1, nx)),
            r=0.1 * rng.normal(size=(n, nu)),
            x0=rng.normal(size=nx),
            lbu=np.full((n, nu), -0.4),
            ubu=np.full((n, nu), 0.4),
        )
        x, u, info = gc.qp_solve(d)
        assert info["status"] == "solved"
        xc, uc = condensed(d)
        assert np.abs(u - uc).max() < 1e-5
        assert np.abs(x - xc).max() < 1e-5


def test_qp_says_what_is_wrong():
    b = np.ones((4, 3, 2))
    for data, says in [
        (dict(b=b, Q=1), "no array Q, there are a, b, c, qq, ss, rr, q, r, x0, lbu, ubu, cg"),
        (dict(b=b, qq=np.ones((4, 3, 3))), r"qq has to be \[5, 3, 3\], is \[4, 3, 3\]"),
        (dict(b=b, ss=np.ones((4, 3, 2))), r"ss has to be \[4, 2, 3\], is \[4, 3, 2\]"),
        (dict(b=b, r="r"), "r has to be an array of numbers"),
        (dict(b=np.ones((3, 2))), r"b has to be \[N, nx, nu\], is \[3, 2\]"),
    ]:
        with pytest.raises(ValueError, match=says):
            gc.qp_solve(data)
    x, u, info = gc.qp_solve(dict(b=b, rr=np.tile(np.eye(2), (4, 1, 1)), x0=[1, 2, 3], c=np.ones((4, 3), np.float32)))
    assert info["status"] == "solved" and x[0].tolist() == [1, 2, 3] and np.allclose(x[1:], 1) and np.allclose(u, 0)


def test_soft_rows_of_the_qp():
    row = dict(cg=np.zeros((2, 1, 1)), dg=np.ones((1, 1, 1)), lg=[[1], [-np.inf]])
    for soft1, soft2, best in [(None, 0, 1), (0.4, 0, 0.4), (0, 3, 0.75)]:
        soft = {} if soft1 is None else dict(soft1=np.full((2, 1), soft1), soft2=np.full((2, 1), soft2))
        _, u, info = gc.qp_solve(dict(b=np.zeros((1, 1, 1)), rr=np.ones((1, 1, 1))) | row | soft)
        assert info["status"] == "solved" and abs(u[0, 0] - best) < 1e-5


def test_bad_input_raises():
    v = gc.Vehicle.load("kingfisher")
    with pytest.raises(ValueError, match="x has to be 17 numbers, not 16"):
        gc.step(v, np.zeros(16), np.zeros(4), 0.01)
    with pytest.raises(ValueError, match="wind has to be finite"):
        gc.step(v, v.hover([0, 0, 1]), np.zeros(4), 0.01, wind=[0, np.nan, 0])
    x = v.hover([0, 0, 1]).astype(np.float32)
    assert np.allclose(gc.step(v, x, [1, 1, 1, 1], 0.01), gc.step(v, x.tolist(), np.ones(4), 0.01))
    with pytest.raises(FileNotFoundError):
        gc.Vehicle.load("no such file.json")
    with pytest.raises(KeyError):
        gc.qp_solve({})
    with pytest.raises(ValueError):
        gc.Track.load("split-s").with_order([99])
    with pytest.raises(ValueError):
        gc.Plan.from_bytes(v, b"1234")


def test_tracks_load():
    for f in (ROOT / "data" / "tracks").glob("*.json"):
        assert gc.Track.load(f.stem).order == gc.Track.load(str(f)).order
