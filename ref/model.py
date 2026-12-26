"""Control model of the quadrotor in CasADi: state p3 v3 q4 w3 f4, input 4 commanded rotor thrusts."""

import json
from types import SimpleNamespace

import casadi as ca
import numpy as np

G = 9.8066
NX, NE, NU = 17, 16, 4


def load_vehicle(path):
    with open(path, encoding="utf-8") as f:
        return SimpleNamespace(**json.load(f))


def environment(wind=(0, 0, 0), d_acc=(0, 0, 0), eta=(1, 1, 1, 1)):
    return SimpleNamespace(wind=wind, d_acc=d_acc, eta=eta)


def qmul(a, b):
    return ca.vertcat(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


def rotmat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return ca.vertcat(
        ca.horzcat(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        ca.horzcat(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        ca.horzcat(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def rigid_body(veh, env):
    """time derivative of (p, v, q, w) for given rotor thrusts"""
    s, f = ca.SX.sym("s", 13), ca.SX.sym("f", NU)
    v, q, w = s[3:6], s[6:10], s[10:13]
    R = rotmat(q)
    air = R.T @ (v - ca.DM(env.wind))
    loss = 1 - air[2] / veh.v_pitch if veh.v_pitch > 0 else 1
    push = loss * ca.DM(env.eta) * f
    arm, J = ca.DM(veh.rotor_xy), ca.DM(veh.inertia)
    force = ca.vertcat(0, 0, ca.sum1(push) / veh.mass) - ca.DM(veh.drag) * air
    torque = ca.vertcat(ca.dot(arm[:, 1], push), -ca.dot(arm[:, 0], push), veh.kappa * ca.dot(ca.DM(veh.spin), push))
    ds = ca.vertcat(
        v,
        R @ force + ca.DM([0, 0, -G]) + ca.DM(env.d_acc),
        0.5 * qmul(q, ca.vertcat(0, w)),
        (torque - ca.cross(w, J * w)) / J,
    )
    return ca.Function("rigid_body", [s, f], [ds], {"never_inline": True})


def step_function(veh, substeps=2, env=None):
    rhs = rigid_body(veh, env or environment())
    x, u, h = ca.MX.sym("x", NX), ca.MX.sym("u", NU), ca.MX.sym("h")

    def thrust(t):
        return u + (x[13:] - u) * ca.exp(-t / veh.motor_tau) if veh.motor_tau > 0 else u

    s, dt = x[:13], h / substeps
    for i in range(substeps):
        t = i * dt
        k1 = rhs(s, thrust(t))
        k2 = rhs(s + dt / 2 * k1, thrust(t + dt / 2))
        k3 = rhs(s + dt / 2 * k2, thrust(t + dt / 2))
        k4 = rhs(s + dt * k3, thrust(t + dt))
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s = ca.vertcat(s[:6], s[6:10] / ca.norm_2(s[6:10]), s[10:])
    return ca.Function("step", [x, u, h], [ca.vertcat(s, thrust(h))], ["x", "u", "h"], ["xn"])


def boxminus(x, y):
    """d with x = boxplus(y, d), numpy, arrays of states along the first axis"""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    aw, av = y[:, 6:7], -y[:, 7:10]
    bw, bv = x[:, 6:7], x[:, 7:10]
    w = aw * bw - np.sum(av * bv, axis=1, keepdims=True)
    v = aw * bv + bw * av + np.cross(av, bv)
    sign = np.where(w < 0, -1.0, 1.0)
    w, v = sign * w, sign * v
    n = np.linalg.norm(v, axis=1, keepdims=True)
    k = np.where(n < 1e-9, 2.0 / w, 2 * np.arctan2(n, w) / np.maximum(n, 1e-300))
    return np.hstack([x[:, :6] - y[:, :6], k * v, x[:, 10:] - y[:, 10:]])


def tangent(q):
    """derivative of q * Exp(r) at r = 0"""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return 0.5 * ca.vertcat(ca.horzcat(-x, -y, -z), ca.horzcat(w, -z, y), ca.horzcat(z, w, -x), ca.horzcat(-y, x, w))


def step_jac_function(veh, substeps=2, env=None):
    """xn, A = dxn/dx, B = dxn/du, dxn/dh, all in the tangent space at x and xn"""
    x, u, h = ca.MX.sym("x", NX), ca.MX.sym("u", NU), ca.MX.sym("h")
    xn = step_function(veh, substeps, env)(x, u, h)
    six, seven = ca.DM.eye(6), ca.DM.eye(7)
    lift = ca.diagcat(six, tangent(x[6:10]), seven)
    drop = ca.diagcat(six, 4 * tangent(xn[6:10]).T, seven)
    out = [xn, drop @ ca.jacobian(xn, x) @ lift, drop @ ca.jacobian(xn, u), drop @ ca.jacobian(xn, h)]
    return ca.Function("step_jac", [x, u, h], [ca.densify(o) for o in out], ["x", "u", "h"], ["xn", "a", "b", "fh"])


def hover(veh, p, yaw=0.0):
    f = veh.mass * G / 4
    return np.array([*p, 0, 0, 0, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2), 0, 0, 0, f, f, f, f], dtype=float)
