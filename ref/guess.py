"""Initial guess: spline through the gate centres, speed profile, attitude from the thrust direction."""

import numpy as np
from model import G, boxminus, hover


def qmul(a, b):
    w = a[0] * b[0] - a[1:] @ b[1:]
    return np.r_[w, a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def turn(a, b):
    """shortest rotation taking unit vector a to b"""
    c = a @ b
    if c < -0.9999:
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        return np.r_[0, axis / np.linalg.norm(axis)]
    q = np.r_[1 + c, np.cross(a, b)]
    return q / np.linalg.norm(q)


def axis_z(q):
    w, x, y, z = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def catmull_rom(points, per_segment=80):
    """centripetal; points on the curve and the segment index of each"""
    p = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    curve, seg = [], []
    for i in range(1, len(p) - 2):
        t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(p[i - 1 : i + 3], axis=0), axis=1)))]
        s = np.linspace(t[1], t[2], per_segment, endpoint=False)[:, None]
        a = [((t[k + 1] - s) * p[i - 1 + k] + (s - t[k]) * p[i + k]) / (t[k + 1] - t[k]) for k in range(3)]
        b = [((t[k + 2] - s) * a[k] + (s - t[k]) * a[k + 1]) / (t[k + 2] - t[k]) for k in range(2)]
        curve.append(((t[2] - s) * b[0] + (s - t[1]) * b[1]) / (t[2] - t[1]))
        seg.append(np.full(per_segment, i - 1))
    return np.vstack([*curve, points[-1:]]), np.r_[np.concatenate(seg), len(points) - 2]


def speed_profile(curve, a_lat, a_long, stop=False):
    ds = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    tang = np.gradient(curve, np.r_[0, np.cumsum(ds)], axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    bend = np.linalg.norm(np.gradient(tang, np.r_[0, np.cumsum(ds)], axis=0), axis=1)
    v2 = a_lat / np.maximum(bend, 1e-3)
    v2[0] = 0
    if stop:
        v2[-1] = 0
    for i in range(len(ds)):
        v2[i + 1] = min(v2[i + 1], v2[i] + 2 * a_long * ds[i])
    for i in reversed(range(len(ds))):
        v2[i] = min(v2[i], v2[i + 1] + 2 * a_long * ds[i])
    v = np.sqrt(v2)
    return tang, v, np.r_[0, np.cumsum(2 * ds / (v[1:] + v[:-1]))]


def spline_guess(veh, track, rho=1.0, nodes_per_s=16.0, nodes=None):
    """x (N+1, 17), u (N, 4), h (segments), nodes per segment"""
    points = [track["start"]["p"]] + [track["gates"][i]["p"] for i in track["order"]]
    if "end" in track:
        points.append(track["end"]["p"])
    points = np.array(points)
    a_max = rho * 4 * veh.f_max / veh.mass - G
    curve, seg = catmull_rom(points)
    tang, speed, time = speed_profile(curve, 0.6 * a_max, 0.5 * a_max, "end" in track)
    ends = np.array([time[np.argmax(seg == i)] for i in range(len(points) - 1)] + [time[-1]])
    span = np.diff(ends)
    if nodes is None:
        nodes = np.clip(np.ceil(span * nodes_per_s), 6, 24)
    nodes = np.broadcast_to(np.asarray(nodes, dtype=int), span.shape)
    t = np.concatenate([ends[i] + span[i] * np.arange(n) / n for i, n in enumerate(nodes)] + [ends[-1:]])

    def at(a):
        return np.stack([np.interp(t, time, a[:, j]) for j in range(3)], axis=1)

    vel = tang * speed[:, None]
    p, v = at(curve), at(vel)
    acc = np.gradient(v, t, axis=0)
    push = acc + [0, 0, G]

    N = len(t) - 1
    x = np.tile(hover(veh, points[0], track["start"]["yaw"]), (N + 1, 1))
    x[:, :3], x[:, 3:6] = p, v
    for k in range(1, N + 1):
        z = push[k] / max(np.linalg.norm(push[k]), 1e-9)
        x[k, 6:10] = qmul(turn(axis_z(x[k - 1, 6:10]), z), x[k - 1, 6:10])
    f = np.clip(veh.mass * np.linalg.norm(push, axis=1) / 4, veh.f_min, rho * veh.f_max)
    x[1:, 13:] = f[1:, None]
    dt = np.diff(t)
    x[1:-1, 10:13] = boxminus(x[2:], x[:-2])[:, 6:9] / (dt[1:] + dt[:-1])[:, None]
    limit = np.array(veh.omega_max)
    x[:, 10:13] = np.clip(x[:, 10:13], -limit, limit)
    return x, np.repeat(f[1:, None], 4, axis=1), span / nodes, nodes


def refine(x, u, h, nodes, new_nodes):
    """the same trajectory on another mesh"""
    out_x, out_u, k = [], [], 0
    new_nodes = np.broadcast_to(np.asarray(new_nodes, dtype=int), nodes.shape)
    for n, m in zip(nodes, new_nodes, strict=True):
        s = np.arange(m) * n / m
        i = np.minimum(s.astype(int), n - 1)
        a = (s - i)[:, None]
        out_x.append((1 - a) * x[k + i] + a * x[k + i + 1])
        mid = np.minimum(((np.arange(m) + 0.5) * n / m).astype(int), n - 1)
        out_u.append(u[k + mid])
        k += n
    x2 = np.vstack([*out_x, x[-1:]])
    x2[:, 6:10] /= np.linalg.norm(x2[:, 6:10], axis=1, keepdims=True)
    return x2, np.vstack(out_u), h * nodes / new_nodes, new_nodes
