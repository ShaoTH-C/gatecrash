use super::data::{weakest, PlanCfg};
use crate::math::*;
use crate::model::{boxminus, hover};
use crate::types::*;

const PER_SEGMENT: usize = 80;
/// a spline that crosses a gate at less than this cosine to its axis is led through, over points this far away, m
const ASKEW: Real = 0.26;
const LEAD: Real = 1.75;
pub const FEWEST: usize = 6;

#[derive(Clone, Debug, Default)]
pub struct Traj {
    pub x: Vec<[Real; NX]>,
    pub u: Vec<[Real; NU]>,
    pub h: Vec<Real>,
    pub nodes: Vec<usize>,
}

/// Stages for a segment the spline needs `span` for: `per_s`, fewer behind 1.5 s, 10 per second behind that.
pub fn node_count(span: Real, per_s: Real, fewest: usize) -> usize {
    let n = (per_s * span.min(1.5)).max(10.0 * span.min(100.0));
    (n.ceil() as usize).max(fewest)
}

fn turn(a: &V3, b: &V3) -> Quat {
    let c = dot(a, b);
    if c < -0.9999 {
        let axis = unit(&cross(a, if a[0].abs() < 0.9 { &[1.0, 0.0, 0.0] } else { &[0.0, 1.0, 0.0] }));
        return [0.0, axis[0], axis[1], axis[2]];
    }
    let s = cross(a, b);
    qnormalize(&[1.0 + c, s[0], s[1], s[2]])
}

fn curve(points: &[V3]) -> Vec<V3> {
    let n = points.len();
    let mirror = |a: &V3, b: &V3| sub(&scale(a, 2.0), b);
    let mut p = vec![mirror(&points[0], &points[1])];
    p.extend(points);
    p.push(mirror(&points[n - 1], &points[n - 2]));
    let mut out = Vec::with_capacity((n - 1) * PER_SEGMENT + 1);
    for p in p.windows(4) {
        let mut t = [0.0; 4];
        for j in 0..3 {
            t[j + 1] = t[j] + norm(&sub(&p[j + 1], &p[j])).sqrt().max(0.03);
        }
        for i in 0..PER_SEGMENT {
            let s = t[1] + (t[2] - t[1]) * i as Real / PER_SEGMENT as Real;
            let mix = |a: &V3, b: &V3, lo: usize, hi: usize| {
                let w = (s - t[lo]) / (t[hi] - t[lo]);
                add(&scale(a, 1.0 - w), &scale(b, w))
            };
            let a = [mix(&p[0], &p[1], 0, 1), mix(&p[1], &p[2], 1, 2), mix(&p[2], &p[3], 2, 3)];
            let b = [mix(&a[0], &a[1], 0, 2), mix(&a[1], &a[2], 1, 3)];
            out.push(mix(&b[0], &b[1], 1, 2));
        }
    }
    out.push(points[n - 1]);
    out
}

fn derivative(a: &[V3], t: &[Real]) -> Vec<V3> {
    let n = a.len();
    let chord = |i: usize| scale(&sub(&a[i + 1], &a[i]), 1.0 / (t[i + 1] - t[i]));
    (0..n)
        .map(|i| {
            if i == 0 || i == n - 1 {
                return chord(i.min(n - 2));
            }
            let (l, r) = (t[i] - t[i - 1], t[i + 1] - t[i]);
            add(&scale(&chord(i - 1), r / (l + r)), &scale(&chord(i), l / (l + r)))
        })
        .collect()
}

fn profile(c: &[V3], a_lat: Real, a_long: Real, stop: bool) -> (Vec<V3>, Vec<Real>, Vec<Real>) {
    let n = c.len();
    let ds: Vec<Real> = c.windows(2).map(|w| norm(&sub(&w[1], &w[0])).max(1e-4)).collect();
    let mut way = vec![0.0; n];
    for i in 1..n {
        way[i] = way[i - 1] + ds[i - 1];
    }
    let tangent: Vec<V3> = derivative(c, &way).iter().map(unit).collect();
    let bend = derivative(&tangent, &way);
    let mut v2: Vec<Real> = bend.iter().map(|b| a_lat / norm(b).max(1e-3)).collect();
    v2[0] = 0.0;
    if stop {
        v2[n - 1] = 0.0;
    }
    for i in 1..n {
        v2[i] = v2[i].min(v2[i - 1] + 2.0 * a_long * ds[i - 1]);
    }
    for i in (1..n).rev() {
        v2[i - 1] = v2[i - 1].min(v2[i] + 2.0 * a_long * ds[i - 1]);
    }
    let v: Vec<Real> = v2.iter().map(|a| a.sqrt()).collect();
    let mut t = vec![0.0; n];
    for i in 1..n {
        t[i] = t[i - 1] + 2.0 * ds[i - 1] / (v[i] + v[i - 1]);
    }
    (tangent, v, t)
}

/// Points of the spline and which of them are the nodes. `via` holds places with the axes of the gates, zero for none.
fn leads(start: V3, z_min: Real, via: &[(V3, V3)]) -> (Vec<V3>, Vec<usize>) {
    let (mut points, mut nodes) = (vec![start], vec![0]);
    for (i, (p, axis)) in via.iter().enumerate() {
        let before = if i == 0 { start } else { via[i - 1].0 };
        let after = via.get(i + 1).map_or(sub(&scale(p, 2.0), &before), |a| a.0);
        let way = unit(&add(&unit(&sub(p, &before)), &unit(&sub(&after, p))));
        let askew = norm(axis) > 0.0 && dot(&way, axis) < ASKEW;
        let lead = |far: Real| {
            let a = add(p, &scale(axis, far));
            [a[0], a[1], a[2].max(z_min + 0.5)]
        };
        if askew {
            points.push(lead(-LEAD));
        }
        nodes.push(points.len());
        points.push(*p);
        if askew && i + 1 < via.len() {
            points.push(lead(LEAD));
        }
    }
    (points, nodes)
}

/// Spline through the points at a speed the thrust allows, thrust axis along the acceleration, nose on the path.
pub fn spline(v: &Vehicle, track: &Track, via: &[(V3, V3)], env: &Env, cfg: &PlanCfg) -> Traj {
    let (points, nodes) = leads(track.start_p, track.z_min, via);
    let a_max = (cfg.rho * 4.0 * weakest(env) / v.mass - G).max(1.0);
    let c = curve(&points);
    let (tangent, speed, time) = profile(&c, 0.6 * a_max, 0.5 * a_max, track.end.is_some_and(|e| e.rest));

    let mut out = Traj::default();
    let mut t = Vec::new();
    for i in nodes.windows(2) {
        let (a, b) = (time[i[0] * PER_SEGMENT], time[i[1] * PER_SEGMENT]);
        let n = node_count(b - a, cfg.nodes_per_s, FEWEST);
        out.nodes.push(n);
        out.h.push((b - a) / n as Real);
        t.extend((0..n).map(|j| a + (b - a) * j as Real / n as Real));
    }
    t.push(time[time.len() - 1]);

    let n = t.len();
    let (mut p, mut vel) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for &t in &t {
        let i = time.partition_point(|&a| a <= t).clamp(1, time.len() - 1) - 1;
        let w = ((t - time[i]) / (time[i + 1] - time[i])).min(1.0);
        p.push(add(&scale(&c[i], 1.0 - w), &scale(&c[i + 1], w)));
        vel.push(add(&scale(&tangent[i], (1.0 - w) * speed[i]), &scale(&tangent[i + 1], w * speed[i + 1])));
    }
    let push: Vec<V3> = derivative(&vel, &t).iter().map(|a| add(a, &[0.0, 0.0, G])).collect();

    out.x = vec![hover(v, track.start_p, track.start_yaw); n];
    for k in 1..n {
        let before = out.x[k - 1];
        let q = [before[Q], before[Q + 1], before[Q + 2], before[Q + 3]];
        let r = rotmat(&q);
        let q = qmul(&turn(&[r[2], r[5], r[8]], &unit(&push[k])), &q);
        let b = rot_t(&q, &vel[k]);
        let limit = 0.5 * v.omega_max[2] * (t[k] - t[k - 1]);
        let yaw = if b[0].hypot(b[1]) > 0.1 * norm(&vel[k]) { b[1].atan2(b[0]).clamp(-limit, limit) } else { 0.0 };
        let q = qnormalize(&qmul(&q, &qexp(&[0.0, 0.0, yaw])));
        let x = &mut out.x[k];
        x[P..V].copy_from_slice(&p[k]);
        x[V..Q].copy_from_slice(&vel[k]);
        x[Q..W].copy_from_slice(&q);
        for i in 0..NU {
            x[F + i] = (0.25 * v.mass * norm(&push[k]) / env.eta[i]).max(v.f_min).min(cfg.rho * env.f_max[i]);
        }
    }
    for k in 1..n - 1 {
        let mut d = [0.0; NE];
        boxminus(&out.x[k + 1], &out.x[k - 1], &mut d);
        for i in 0..3 {
            let most = cfg.rate_frac * v.omega_max[i];
            out.x[k][W + i] = (d[ETH + i] / (t[k + 1] - t[k - 1])).clamp(-most, most);
        }
    }
    out.u = out.x[1..].iter().map(|x| core::array::from_fn(|i| x[F + i])).collect();
    out
}
