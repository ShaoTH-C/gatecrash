"""Stage QPs with reference solutions from Clarabel, written to data/qp_cases.bin."""

import pathlib
import struct

import clarabel
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

INF = 1e30
SHAPES = {
    "a": lambda n, x, u, g: (n, x, x),
    "b": lambda n, x, u, g: (n, x, u),
    "c": lambda n, x, u, g: (n, x),
    "qq": lambda n, x, u, g: (n + 1, x, x),
    "ss": lambda n, x, u, g: (n, u, x),
    "rr": lambda n, x, u, g: (n, u, u),
    "q": lambda n, x, u, g: (n + 1, x),
    "r": lambda n, x, u, g: (n, u),
    "x0": lambda n, x, u, g: (x,),
    "lbu": lambda n, x, u, g: (n, u),
    "ubu": lambda n, x, u, g: (n, u),
    "cg": lambda n, x, u, g: (n + 1, g, x),
    "dg": lambda n, x, u, g: (n, g, u),
    "lg": lambda n, x, u, g: (n + 1, g),
    "ug": lambda n, x, u, g: (n + 1, g),
    "soft1": lambda n, x, u, g: (n + 1, g),
    "soft2": lambda n, x, u, g: (n + 1, g),
}


class Case:
    def __init__(self, name, n, nx, nu, ng, unique=True):
        self.name, self.dims, self.unique = name, (n, nx, nu, ng), unique
        for k, shape in SHAPES.items():
            setattr(self, k, np.zeros(shape(*self.dims)))
        self.lbu -= INF
        self.ubu += INF
        self.lg -= INF
        self.ug += INF
        self.soft1 += INF

    def round(self):
        for k in SHAPES:
            setattr(self, k, getattr(self, k).astype(np.float32).astype(float))
        for lo, hi in ((self.lbu, self.ubu), (self.lg, self.ug)):
            lo[lo <= -0.99 * INF], hi[hi >= 0.99 * INF] = -INF, INF
        self.soft1[self.soft1 >= 0.99 * INF] = INF
        return self


class Rows:
    def __init__(self):
        self.i, self.j, self.v, self.rhs = [], [], [], []

    def add(self, rhs, *parts):
        for at, v in parts:
            v = np.atleast_1d(v)
            used = np.flatnonzero(v)
            self.i += [len(self.rhs)] * len(used)
            self.j += (at + used).tolist()
            self.v += v[used].tolist()
        self.rhs.append(rhs)


def solve(p, tol=1e-11):
    n, nx, nu, ng = p.dims
    nz = nx + nu
    size = n * nz + nx
    bounded = (p.lg > -INF) | (p.ug < INF)
    slack = {(k, i): size + s for s, (k, i) in enumerate(np.argwhere((p.soft1 < INF) & bounded).tolist())}
    eq, ub, cost = Rows(), Rows(), Rows()
    f = np.zeros(size + len(slack))
    for k in range(n + 1):
        ix, iu = k * nz, k * nz + nx
        last = k == n
        f[ix:iu] = p.q[k]
        for i in range(nx):
            cost.add(0, (ix, p.qq[k, i]), *([] if last else [(iu, p.ss[k, :, i])]))
            if not last:
                eq.add(-p.c[k, i], (ix, p.a[k, i]), (iu, p.b[k, i]), (ix + nz + i, -1.0))
        for j in range(0 if last else nu):
            f[iu + j] = p.r[k, j]
            cost.add(0, (ix, p.ss[k, j]), (iu, p.rr[k, j]))
            lo, hi = p.lbu[k, j], p.ubu[k, j]
            if lo == hi:
                eq.add(lo, (iu + j, 1.0))
                continue
            if lo > -INF:
                ub.add(-lo, (iu + j, -1.0))
            if hi < INF:
                ub.add(hi, (iu + j, 1.0))
        for i in range(ng):
            lo, hi, e = p.lg[k, i], p.ug[k, i], slack.get((k, i))
            c, d = p.cg[k, i], np.zeros(0) if last else p.dg[k, i]
            extra = [] if e is None else [(e, -1.0)]
            if lo == hi and e is None:
                eq.add(lo, (ix, c), (iu, d))
                continue
            if lo > -INF:
                ub.add(-lo, (ix, -c), (iu, -d), *extra)
            if hi < INF:
                ub.add(hi, (ix, c), (iu, d), *extra)
    for i in range(nx):
        eq.add(p.x0[i], (i, 1.0))
    for (k, i), e in slack.items():
        cost.add(0, (e, p.soft2[k, i]))
        f[e] = p.soft1[k, i]
        ub.add(0, (e, -1.0))

    def matrix(r):
        return sp.csc_matrix((r.v, (r.i, r.j)), shape=(len(r.rhs), len(f)))

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 400
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tol
    cones = [clarabel.ZeroConeT(len(eq.rhs)), clarabel.NonnegativeConeT(len(ub.rhs))]
    A, b = sp.vstack([matrix(eq), matrix(ub)]).tocsc(), np.array(eq.rhs + ub.rhs)
    sol = clarabel.DefaultSolver(sp.triu(matrix(cost)).tocsc(), f, A, b, cones, settings).solve()
    z = np.array(sol.x)
    w = z[: n * nz].reshape(n, nz)
    ok = str(sol.status) in ("Solved", "AlmostSolved")
    return ok, np.vstack([w[:, :nx], z[n * nz : size]]), w[:, nx:], sol.obj_val


def random_case(rng, name, tiny):
    n, nx, nu = int(rng.integers(3, 26)), int(rng.integers(2, 11)), int(rng.integers(1, 5))
    ng = int(rng.integers(0, 6))
    p = Case(name, n, nx, nu, ng, unique=not tiny)
    p.a[:] = np.eye(nx) + 0.2 * rng.normal(size=p.a.shape)
    p.a *= 1.0 / np.maximum(1.0, np.abs(np.linalg.eigvals(p.a)).max(axis=1))[:, None, None]
    p.b[:] = rng.normal(size=p.b.shape) * 0.5
    p.c[:] = rng.normal(size=p.c.shape) * 0.1
    p.x0[:] = rng.normal(size=nx)
    for k in range(n + 1):
        m = rng.normal(size=(nx + nu, nx + nu)) / np.sqrt(nx + nu)
        h = 1e-6 * np.diag(10 ** rng.uniform(-1, 1, nx + nu)) if tiny else m @ m.T + 0.1 * np.eye(nx + nu)
        p.qq[k] = h[nu:, nu:]
        if k < n:
            p.rr[k], p.ss[k] = h[:nu, :nu], h[:nu, nu:]
    if not tiny and rng.random() < 0.3:
        p.qq[:-1], p.ss[:] = 0, 0
    p.q[:], p.r[:] = rng.normal(size=p.q.shape), rng.normal(size=p.r.shape)
    p.cg[:], p.dg[:] = rng.normal(size=p.cg.shape), rng.normal(size=p.dg.shape)
    u = rng.normal(size=(n, nu))
    x = [p.x0]
    for k in range(n):
        x.append(p.a[k] @ x[k] + p.b[k] @ u[k] + p.c[k])

    def around(v, free):
        room = np.abs(rng.normal(size=(2, *v.shape))) * (rng.random((2, *v.shape)) < 0.9) + 1e-2
        drop = rng.random((2, *v.shape)) < free
        return np.where(drop[0], -INF, v - room[0]), np.where(drop[1], INF, v + room[1])

    p.lbu[:], p.ubu[:] = around(u, 0.0 if tiny else 0.3)
    fixed = rng.random(u.shape) < 0.1
    p.lbu[fixed] = p.ubu[fixed] = u[fixed]
    g = np.einsum("kij,kj->ki", p.cg, np.array(x))
    g[:-1] += np.einsum("kij,kj->ki", p.dg, u)
    p.lg[:], p.ug[:] = around(g, 0.4)
    if rng.random() < 0.5:
        k = rng.integers(1, n + 1)
        p.lg[k, :1] = p.ug[k, :1] = g[k, :1]
    if rng.random() < 0.6:
        loose = rng.random(g.shape) < 0.5
        p.soft1[loose] = 10 ** rng.uniform(-1, 3)
        p.soft2[loose] = 10 ** rng.uniform(-2, 1)
        shift = rng.normal(size=g.shape) * loose * (p.lg < p.ug)
        p.lg[p.lg > -INF] += shift[p.lg > -INF]
        p.ug[p.ug < INF] += shift[p.ug < INF]
    return p


def dare_case(rng):
    nx, nu = 5, 2
    p = Case("dare", 150, nx, nu, 0)
    a, b = np.eye(nx) + 0.2 * rng.normal(size=(nx, nx)), rng.normal(size=(nx, nu))
    q, r = np.diag(rng.uniform(0.1, 2, nx)), np.diag(rng.uniform(0.1, 1, nu))
    p.a[:], p.b[:], p.qq[:], p.rr[:], p.x0[:] = a, b, q, r, rng.normal(size=nx)
    p.round()
    a, b, q, r = p.a[0], p.b[0], p.qq[0], p.rr[0]
    s = la.solve_discrete_are(a, b, q, r)
    gain = la.solve(r + b.T @ s @ b, b.T @ s @ a)
    x = [p.x0]
    for _ in range(p.dims[0]):
        x.append((a - b @ gain) @ x[-1])
    x = np.array(x)
    return p, x, -x[:-1] @ gain.T, 0.5 * p.x0 @ s @ p.x0


def flight(t, scale):
    """a figure of eight, position and derivatives"""
    w = 1.6 * scale
    p = np.stack([6 * np.sin(w * t), 3.5 * np.sin(2 * w * t), 2 + np.sin(w * t + 1)], -1)
    v = np.stack([6 * w * np.cos(w * t), 7 * w * np.cos(2 * w * t), w * np.cos(w * t + 1)], -1)
    a = np.stack([-6 * w * w * np.sin(w * t), -14 * w * w * np.sin(2 * w * t), -w * w * np.sin(w * t + 1)], -1)
    return p, v, a


def chain(t, h, scale=1.0):
    """A, B, dx/dh of a quadrotor along `flight`, second order in h"""
    mass, tau, jinv, arm, kappa = 0.75, 0.033, 1 / np.array([0.0025, 0.0021, 0.0043]), 0.09, 0.022
    p, v, acc = flight(t, scale)
    push = acc + [0, 0, 9.81]
    size = np.linalg.norm(push, axis=1)
    n = len(t)
    a, b, fh = np.zeros((n, 16, 16)), np.zeros((n, 16, 4)), np.zeros((n, 16))
    torque = np.array([[-arm, arm, -arm, arm], [-arm, arm, arm, -arm], [-kappa, -kappa, kappa, kappa]]) * jinv[:, None]
    for k in range(n):
        z = push[k] / size[k]
        x = np.cross([0, 1.0, 0], z)
        x /= np.linalg.norm(x)
        rot = np.stack([x, np.cross(z, x), z], 1)
        tilt = -rot @ np.cross(np.eye(3), [0, 0, size[k]]).T
        lift = np.outer(z, np.ones(4)) / mass
        e = np.exp(-h[k] / tau)
        cont = np.zeros((16, 16))
        cont[0:3, 3:6] = np.eye(3)
        cont[3:6, 3:6] = -0.26 * np.eye(3)
        cont[3:6, 6:9], cont[3:6, 12:16] = tilt, lift
        cont[6:9, 9:12] = np.eye(3)
        cont[9:12, 12:16] = torque
        a[k] = np.eye(16) + h[k] * cont + h[k] ** 2 / 2 * cont @ cont
        a[k, 12:, 12:] = e * np.eye(4)
        b[k, 12:] = (1 - e) * np.eye(4)
        b[k, :12] = h[k] ** 2 / (2 * tau) * cont[:12, 12:]
        fh[k, :3], fh[k, 3:6] = v[k], acc[k]
    return p, v, acc, mass * size / 4, a, b, fh


def planner_case(rng, name, n, trust, segments=8):
    p = Case(name, n, 17, 5, 9, unique=False)
    ends = np.round(np.linspace(0, n, segments + 1)).astype(int)
    h = np.repeat(rng.uniform(0.045, 0.06, segments), np.diff(ends))
    t = np.r_[0, np.cumsum(h)]
    pos, vel, _, f, a, b, fh = chain(t[:-1], h)
    p.a[:, :16, :16], p.a[:, :16, 16], p.a[:, 16, 16] = a, fh, 1
    p.b[:, :16, :4], p.b[:, 16, 4] = b, 1
    p.c[:, :16] = rng.normal(size=(n, 16)) * np.repeat([0.02, 0.05, 0.02, 0.1, 0.05], [3, 3, 3, 3, 4])
    weight = np.repeat([1, 0.1, 1, 0.01, 0.01, 100.0], [3, 3, 3, 3, 4, 1])
    p.qq[:], p.rr[:] = trust * np.diag(weight), trust * np.diag([0.01] * 4 + [100])
    p.q[:-1, 16] = 1
    p.lbu[:, :4], p.ubu[:, :4] = -f[:, None], 0.9 * 8.5 - f[:, None]
    p.lbu[:, 4] = p.ubu[:, 4] = 0
    for e in ends[1:-1]:
        p.lbu[e - 1, 4], p.ubu[e - 1, 4] = -INF, INF
    p.cg[:, :3, 9:12] = np.eye(3)
    p.lg[:, :3], p.ug[:, :3] = [-9, -9, -4], [11, 10, 4]
    p.cg[:, 3, 2] = 1
    p.lg[1:, 3] = np.r_[0.3 - pos[1:, 2], 0.3 - 2]
    p.cg[:, 4, 16] = 1
    p.lg[:, 4], p.ug[:, 4] = 0.005 - np.r_[h, h[-1]], 0.08 - np.r_[h, h[-1]]
    p.soft1[:, :5], p.soft2[:, :5] = 1e3, 1.0
    for e in ends[1:]:
        v = vel[min(e, n - 1)]
        x = np.array([v[0], v[1], 0]) / np.hypot(v[0], v[1])
        p.cg[e, 5, :3], p.cg[e, 6, :3], p.cg[e, 7, :3], p.cg[e, 8, 3:6] = x, [-x[1], x[0], 0], [0, 0, 1], x
        p.lg[e, 5] = p.ug[e, 5] = 0.1 * rng.normal()
        off = 0.3 * rng.normal(size=2)
        p.lg[e, 6:8], p.ug[e, 6:8] = off - 0.6, off + 0.6
        p.lg[e, 8] = 1 - v @ x
        p.soft1[e, 6:], p.soft2[e, 6:] = 1e3, 1.0
    return p


def mpc_case(rng, name, n=20):
    p = Case(name, n, 16, 4, 3)
    h = np.full(n, 0.05)
    _, _, _, f, a, b, _ = chain(np.arange(n) * 0.05, h)
    p.a[:], p.b[:] = a, b
    p.c[:] = rng.normal(size=(n, 16)) * np.repeat([0.005, 0.02, 0.01, 0.1, 0.05], [3, 3, 3, 3, 4])
    p.x0[:] = rng.normal(size=16) * np.repeat([0.2, 0.5, 0.1, 0.5, 0.5], [3, 3, 3, 3, 4])
    weight = np.repeat([200, 1, 5, 0.1, 1e-3], [3, 3, 3, 3, 4])
    p.qq[:], p.rr[:] = np.diag(weight), 0.05 * np.eye(4)
    p.lbu[:], p.ubu[:] = -f[:, None], 8.5 - f[:, None]
    p.cg[:, :3, 9:12] = np.eye(3)
    p.lg[:], p.ug[:] = [-9, -9, -4], [11, 10, 4]
    p.soft1[:], p.soft2[:] = 1e2, 1e2
    return p


def pack(v):
    v = v.ravel().astype("<f4")
    at = np.flatnonzero(v)
    if 2 * len(at) < len(v):
        return struct.pack("<I", len(at) << 1 | 1) + at.astype("<u4").tobytes() + v[at].tobytes()
    return struct.pack("<I", len(v) << 1) + v.tobytes()


def write(path, cases):
    out = [struct.pack("<I", len(cases))]
    for p, x, u, obj in cases:
        name = p.name.encode()
        out += [struct.pack("<I", len(name)), name, struct.pack("<5I", *p.dims, p.unique), struct.pack("<d", obj)]
        out += [pack(getattr(p, k)) for k in SHAPES] + [pack(x), pack(u)]
    pathlib.Path(path).write_bytes(b"".join(out))


def main():
    rng = np.random.default_rng(7)
    cases = [dare_case(rng)]
    problems = [random_case(rng, f"random {i}", False) for i in range(42)]
    problems += [random_case(rng, f"tiny {i}", True) for i in range(16)]
    problems += [
        planner_case(rng, "planner", 120, 1e-2),
        planner_case(rng, "planner loose", 100, 1e-6),
        mpc_case(rng, "mpc"),
    ]
    for p in problems:
        ok, x, u, obj = solve(p.round())
        print(f"{p.name:14} {p.dims} {'ok' if ok else 'no solution'} {obj:.9g}")
        if ok:
            cases.append((p, x, u, obj))
    path = pathlib.Path(__file__).parent / "data" / "qp_cases.bin"
    write(path, cases)
    print(len(cases), "cases", path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
