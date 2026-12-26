"""Time-optimal flight through gates as one nonlinear program, solved by IPOPT.

One segment per gate pass, every segment with its own step length, the pass on the last node of the segment.
"""

import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import dataclass

import casadi as ca
import numpy as np
from guess import refine, spline_guess
from model import NU, NX, hover, step_function

NZ = NX + NU + 1


@dataclass
class Solution:
    x: np.ndarray
    u: np.ndarray
    h: np.ndarray
    nodes: np.ndarray
    total: float
    status: str
    iters: int
    solve_s: float
    lam: np.ndarray

    @property
    def t(self):
        return np.r_[0, np.cumsum(np.repeat(self.h, self.nodes))]

    @property
    def gate_node(self):
        return np.cumsum(self.nodes)

    def on_mesh(self, nodes):
        return refine(self.x, self.u, self.h, self.nodes, nodes)


def load_track(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def gate_axes(g):
    """columns: pass direction, left, up"""
    sy, cy, sp, cp = np.sin(g["yaw"]), np.cos(g["yaw"]), np.sin(g["pitch"]), np.cos(g["pitch"])
    return np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]])


def native(f, *more):
    """the same function through a C compiler when there is one, about 10 times faster"""
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        warnings.warn("no gcc or clang: IPOPT runs on interpreted functions, about 10 times slower", stacklevel=2)
        return f
    code = ca.CodeGenerator(f.name())
    for part in (f, *more):
        code.add(part)
    text = code.dump()
    base = pathlib.Path(tempfile.gettempdir()) / f"gatecrash-{f.name()}-{hashlib.sha1(text.encode()).hexdigest()[:12]}"
    lib = base.with_suffix(".dll")
    if not lib.exists():
        base.with_suffix(".c").write_text(text)
        subprocess.run([cc, "-O1", "-shared", "-fPIC", "-o", str(lib), str(base.with_suffix(".c"))], check=True)
    return ca.external(f.name(), str(lib))


def stage_functions(veh, substeps=2, env=None):
    """step, step with its Jacobian, Hessian of lam' * step; z = (x, u, h)"""
    z, lam = ca.MX.sym("z", NZ), ca.MX.sym("lam", NX)
    xn = step_function(veh, substeps, env)(z[:NX], z[NX : NX + NU], z[-1])
    step = ca.Function("step_z", [z], [xn])
    return (
        native(step, step.reverse(1)),
        native(ca.Function("jac_z", [z], [xn, ca.jacobian(xn, z)])),
        native(ca.Function("hess_z", [z, lam], [ca.triu(ca.hessian(ca.dot(lam, xn), z)[0])])),
    )


def block_diagonal(f, n, args, out=0):
    """output `out` of f for n columns of the arguments, as one block-diagonal matrix"""
    r = f.map(n)(*args)
    r = r[out] if f.n_out() > 1 else r
    return ca.MX(ca.diagcat(*[f.sparsity_out(out)] * n), r.nz[:])


def solve(
    veh,
    track,
    guess=None,
    rho=1.0,
    env=None,
    eps_r=1e-4,
    substeps=2,
    nodes_per_s=16.0,
    h_range=(0.005, 0.08),
    v_pass=1.0,
    tol=1e-8,
    max_iter=1500,
    mu=None,
    verbose=False,
):
    """guess: x, u, h, nodes as from spline_guess, refine or Solution.on_mesh; env as from model.environment

    track["end"] = {"p", "r", "rest"} asks for one more segment to an end point; with "rest" the ball of radius r
    is around the whole state at rest there, thrusts included if the motors have a lag, not only the position.
    """
    x0, u0, h0, nodes = guess or spline_guess(veh, track, rho, nodes_per_s)
    N = int(nodes.sum())
    ends = np.cumsum(nodes)
    step, jac, hess = stage_functions(veh, substeps, env)

    w = ca.MX.sym("w", NZ * N + NX)
    Z, last = ca.reshape(w[: NZ * N], NZ, N), w[NZ * N :]
    X = ca.horzcat(Z[:NX, :], last)
    U, H = Z[NX : NX + NU, :], Z[-1, :]
    dyn = ca.vec(X[:, 1:] - step.map(N)(Z))

    inside = np.setdiff1d(np.arange(1, N), ends).tolist()
    g, lo, hi = [H[inside].T - H[[k - 1 for k in inside]].T], [np.zeros(len(inside))], [np.zeros(len(inside))]
    for k, i in zip(ends, track["order"], strict=False):
        gate, p, v = track["gates"][i], X[:3, int(k)], X[3:6, int(k)]
        d = p - ca.DM(gate["p"])
        if gate["shape"] == "ball":
            g, lo, hi = [*g, ca.dot(d, d)], [*lo, [0]], [*hi, [(gate["r"] - gate["margin"]) ** 2]]
        else:
            R, half, gap = ca.DM(gate_axes(gate).T), (gate["w"] / 2, gate["h"] / 2), gate["margin"] + veh.radius
            d, v = R @ d, R @ v
            speed = [ca.sqrt(v[0] ** 2 + v[i] ** 2 + 0.01) for i in (1, 2)]
            # what a straight line keeps from the four edges, times its speed
            free = [(half[i] - s * d[i + 1]) * v[0] - gap * speed[i] for i in (0, 1) for s in (-1, 1)]
            g.append(ca.vertcat(d[0], v[0], *free))
            lo.append([0, v_pass, 0, 0, 0, 0])
            hi.append([0] + 5 * [np.inf])
    if "end" in track:
        e = track["end"]
        size = (NX if veh.motor_tau > 0 else 13) if e["rest"] else 3
        at = hover(veh, e["p"], e.get("yaw", 0.0))
        at[13:] /= env.eta if env else 1
        d = X[:size, N] - ca.DM(at[:size])
        g, lo, hi = [*g, ca.dot(d, d)], [*lo, [0]], [*hi, [e["r"] ** 2]]
    g = ca.vertcat(*g)

    start = hover(veh, track["start"]["p"], track["start"]["yaw"])
    zlo, zhi = np.full((N + 1, NZ), -np.inf), np.full((N + 1, NZ), np.inf)
    zlo[:, 2] = track["z_min"]
    zlo[:, 10:13], zhi[:, 10:13] = -np.array(veh.omega_max), veh.omega_max
    zlo[0, :NX] = zhi[0, :NX] = start
    zlo[:, NX : NX + NU], zhi[:, NX : NX + NU] = veh.f_min, rho * veh.f_max
    zlo[:, -1], zhi[:, -1] = h_range

    cost = ca.sum2(H) + eps_r * ca.sumsqr(U - X[13:, :-1])
    lam_f, lam_g = ca.MX.sym("lam_f"), ca.MX.sym("lam_g", NX * N + g.size1())
    lam_dyn, lam_rest = ca.reshape(lam_g[: NX * N], NX, N), lam_g[NX * N :]
    p = ca.MX.sym("p", 0)
    J = ca.jacobian(ca.vec(X[:, 1:]), w) - ca.horzcat(block_diagonal(jac, N, [Z], 1), ca.MX(NX * N, NX))
    Hd = ca.diagcat(block_diagonal(hess, N, [Z, lam_dyn]), ca.MX(NX, NX))
    Hs = ca.triu(ca.hessian(lam_f * cost + ca.dot(lam_rest, g), w)[0])
    both = ca.vertcat(dyn, g)
    opts = {
        "print_time": False,
        "jac_g": ca.Function("jac_g", [w, p], [both, ca.vertcat(J, ca.jacobian(g, w))], ["x", "p"], ["g", "jac_g_x"]),
        "hess_lag": ca.Function("hess_lag", [w, p, lam_f, lam_g], [Hs - Hd], ["x", "p", "lam_f", "lam_g"], ["hess"]),
        "ipopt.print_level": 5 if verbose else 0,
        "ipopt.sb": "yes",
        "ipopt.tol": tol,
        "ipopt.max_iter": max_iter,
        "ipopt.linear_solver": "mumps",
    }
    if mu is not None:
        opts |= {"ipopt.mu_init": mu, "ipopt.bound_push": mu, "ipopt.bound_frac": mu, "ipopt.slack_bound_push": mu}
    solver = ca.nlpsol("plan", "ipopt", {"x": w, "f": cost, "g": both, "p": p}, opts)
    x0 = np.vstack([start, x0[1:]])
    t0 = time.perf_counter()
    r = solver(
        x0=np.r_[np.hstack([x0[:-1], u0, np.repeat(h0, nodes)[:, None]]).ravel(), x0[-1]],
        lbx=zlo.ravel()[: NZ * N + NX],
        ubx=zhi.ravel()[: NZ * N + NX],
        lbg=np.concatenate([np.zeros(NX * N), *lo]),
        ubg=np.concatenate([np.zeros(NX * N), *hi]),
    )
    took = time.perf_counter() - t0
    out, stats = r["x"].full().ravel(), solver.stats()
    z = out[: NZ * N].reshape(N, NZ)
    h = z[ends - 1, -1]
    return Solution(
        np.vstack([z[:, :NX], out[NZ * N :]]),
        z[:, NX : NX + NU],
        h,
        nodes,
        float(h @ nodes),
        stats["return_status"],
        stats["iter_count"],
        took,
        r["lam_g"].full().ravel(),
    )
