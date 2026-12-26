//! How fast a plan can be flown with the rotors, the wind and the load of the moment, with a backward and a forward
//! pass over the speed along the path as in TOPP-RA (Pham and Pham, arXiv 1707.07239).

use crate::math::*;
use crate::model::{alloc_inv, deriv};
use crate::plan::Plan;
use crate::types::*;

const USABLE_THRUST: Real = 0.97;
const SLOWEST: Real = 0.2;
/// s of plan time between two places, and how many of them to look ahead
const GRID: Real = 0.02;
const AHEAD: usize = 100;
/// largest change of the pace, in m/s2 along the path and in 1/s
const PUSH: [Real; 2] = [4.0, 1.0];
const SOON: Real = 0.05;
/// m/s at the end of a plan that stops there
const REST: Real = 0.5;

struct Place {
    v: V3,
    a: V3,
    drag: M3,
    /// thrusts behind the torque and the angular momentum, and what the commands are ahead of the thrusts
    torque: [Real; 4],
    spin: [Real; 4],
    lead: [Real; 4],
    push: Real,
}

struct Force {
    c: Real,
    air: V3,
    s: V3,
    /// change of the pace that needs the least thrust
    coast: Real,
}

fn inflow(v: &Vehicle) -> Real {
    if v.v_pitch > 0.0 {
        1.0 / v.v_pitch
    } else {
        0.0
    }
}

impl Place {
    fn new(v: &Vehicle, inv: &[Real; 16], env: &Env, x: &[Real; NX], u: &[Real; NU]) -> Self {
        let mut d = [0.0; NE];
        deriv(v, env, x, u, &mut d);
        let r = rotmat(&[x[Q], x[Q + 1], x[Q + 2], x[Q + 3]]);
        let speed = [x[V], x[V + 1], x[V + 2]];
        let f: [Real; 4] = core::array::from_fn(|i| env.eta[i] * if v.motor_tau > 0.0 { x[F + i] } else { u[i] });
        let all: Real = f.iter().sum();
        let left = 1.0 - mtv3(&r, &sub(&speed, &env.wind))[2] * inflow(v);
        Place {
            v: speed,
            a: [d[EV], d[EV + 1], d[EV + 2]],
            drag: core::array::from_fn(|i| (0..3).map(|k| r[i / 3 * 3 + k] * v.drag[k] * r[i % 3 * 3 + k]).sum()),
            torque: core::array::from_fn(|i| left * (f[i] - inv[4 * i] * all)),
            spin: core::array::from_fn(|i| (0..3).map(|k| inv[4 * i + 1 + k] * v.inertia[k] * x[W + k]).sum()),
            lead: core::array::from_fn(|i| (env.eta[i] * u[i] - f[i]).max(0.0)),
            push: (PUSH[0] / norm(&speed).max(1e-3)).min(PUSH[1]),
        }
    }
}

/// Largest value up to `hi` where a concave function is not negative, or `lo`.
fn largest(lo: Real, mut hi: Real, f: impl Fn(Real) -> Real) -> Real {
    let mut b = f(hi);
    if b >= 0.0 {
        return hi;
    }
    let (mut at, mut a, mut step) = (hi, b, 0.05 * (hi - lo));
    while !(a > 0.0) {
        if at <= lo {
            return lo;
        }
        (hi, b) = (at, a);
        at = (at - step).max(lo);
        a = f(at);
        step *= 4.0;
    }
    for _ in 0..10 {
        if a < 1e-3 {
            break;
        }
        let mid = at + (hi - at) * a / (a - b);
        let m = f(mid);
        if m >= 0.0 {
            (at, a, b) = (mid, m, 0.5 * b);
        } else {
            (hi, b, a) = (mid, m, 0.5 * a);
        }
    }
    at
}

/// Where the reference is on the plan, its speed as a share of the plan and the change of that in 1/s.
pub struct Clock {
    pub(crate) plan: Plan,
    pub theta: Real,
    pub pace: Real,
    pub slope: Real,
    gain: Real,
    v: Vehicle,
    inv: [Real; 16],
    env: Env,
    places: Vec<Place>,
    /// largest pace squared from which the rest can still be flown, known up to `seen`
    limits: Vec<Real>,
    seen: usize,
}

impl Clock {
    pub fn new(v: &Vehicle, plan: &Plan, gain: Real) -> Self {
        let mut c = Clock {
            plan: Plan::default(),
            theta: 0.0,
            pace: 1.0,
            slope: 0.0,
            gain,
            v: v.clone(),
            inv: alloc_inv(v),
            env: Env::nominal(v),
            places: Vec::new(),
            limits: Vec::new(),
            seen: 0,
        };
        c.read(plan);
        c
    }

    fn read(&mut self, plan: &Plan) {
        self.plan = plan.clone();
        let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
        self.places.clear();
        for j in 0..=(plan.total / GRID).ceil() as usize {
            plan.sample(&self.v, j as Real * GRID, &mut x, &mut u);
            self.places.push(Place::new(&self.v, &self.inv, &plan.env, &x, &u));
        }
        self.limits.clear();
        self.limits.resize(self.places.len(), 1.0);
        self.seen = 0;
    }

    /// `t` on another plan, at the same place between the two passes it lies between
    pub(crate) fn moved(&self, plan: &Plan, t: Real) -> Real {
        let pass = |p: &Plan, g: usize| if g == 0 { 0.0 } else { p.t[p.gate_node[g - 1]] };
        let old = &self.plan;
        let last = old.gate_node.len().min(plan.gate_node.len());
        if last == 0 {
            return t;
        }
        let g = (1..last).find(|&g| pass(old, g) > t).unwrap_or(last);
        let (a, b, c, d) = (pass(old, g - 1), pass(old, g), pass(plan, g - 1), pass(plan, g));
        c + (t - a) * (d - c) / (b - a)
    }

    pub(crate) fn stops(&self) -> bool {
        let x = &self.plan.x;
        x.len() >= NX && norm(&core::array::from_fn(|i| x[x.len() - NX + V + i])) < REST
    }

    pub fn set_plan(&mut self, plan: &Plan) {
        self.theta = self.moved(plan, self.theta);
        self.read(plan);
    }

    fn force(&self, p: &Place, a: Real) -> Force {
        let (e, c) = (&self.env, a.sqrt());
        let air = sub(&scale(&p.v, c), &e.wind);
        let (drag, weight) = (mv3(&p.drag, &air), [0.0, 0.0, G]);
        let s = core::array::from_fn(|i| a * p.a[i] + drag[i] + weight[i] - e.d_acc[i]);
        let coast = -(dot(&s, &p.v) + norm(&s) * dot(&air, &p.v) * inflow(&self.v)) / dot(&p.v, &p.v).max(1e-6);
        Force { c, air, s, coast: coast.clamp(-p.push, p.push) }
    }

    /// what the tightest rotor has left at the pace squared `a` that changes by `b`
    fn room(&self, p: &Place, f: &Force, a: Real, b: Real) -> Real {
        let s = add(&f.s, &scale(&p.v, b));
        let size = norm(&s);
        let left = 1.0 - dot(&s, &f.air) / size.max(1e-6) * inflow(&self.v);
        let of = |i: usize| {
            let top = USABLE_THRUST * self.env.eta[i] * self.env.f_max[i] - a * f.c * p.lead[i];
            top * left - self.inv[4 * i] * self.v.mass * size - a * p.torque[i] - b * p.spin[i]
        };
        of(0).min(of(1)).min(of(2)).min(of(3))
    }

    fn look_ahead(&mut self) {
        let from = (self.theta / GRID) as usize;
        self.seen = (from + AHEAD).min(self.places.len() - 1);
        let mut next = 1.0;
        for j in (from.min(self.seen)..=self.seen).rev() {
            let p = &self.places[j];
            let top = (next + 2.0 * GRID * p.push).min(1.0);
            next = largest(SLOWEST * SLOWEST, top, |a| {
                let f = self.force(p, a);
                self.room(p, &f, a, f.coast.min((next - a) / (2.0 * GRID)))
            });
            self.limits[j] = next;
        }
    }

    fn limit(&self, theta: Real) -> Real {
        let at = theta / GRID;
        let j = (at as usize).min(self.limits.len() - 1);
        let k = (j + 1).min(self.limits.len() - 1);
        self.limits[j] + (at - j as Real).min(1.0) * (self.limits[k] - self.limits[j])
    }

    /// Change of the pace over the next `dt`, as fast as the rotors and the limits ahead allow.
    pub(crate) fn change(&self, theta: Real, pace: Real, dt: Real) -> Real {
        let p = &self.places[((theta / GRID + 0.5) as usize).min(self.places.len() - 1)];
        let a = pace * pace;
        let most = ((self.limit(theta + pace * dt) - a) / (2.0 * pace * dt)).clamp(-p.push, p.push);
        let f = self.force(p, a);
        let b = if f.coast < most { largest(f.coast, most, |b| self.room(p, &f, a, b)) } else { most };
        b.max((SLOWEST - pace) / dt)
    }

    /// A vehicle that is behind slows the plan down instead of cutting corners.
    pub fn advance(&mut self, env: &Env, x: &[Real; NX], dt: Real) {
        let soon = (self.theta / GRID) as usize + AHEAD / 2;
        if *env != self.env || self.seen < soon.min(self.places.len() - 1) {
            self.env = *env;
            self.look_ahead();
            if self.theta == 0.0 && norm(&self.places[0].v) < 0.1 {
                self.pace = self.limits[0].sqrt();
            }
        }
        self.slope = self.change(self.theta, self.pace, SOON);
        let (mut r, mut u) = ([0.0; NX], [0.0; NU]);
        self.plan.sample(&self.v, self.theta + self.pace * dt, &mut r, &mut u);
        let along = [r[V], r[V + 1], r[V + 2]];
        let speed = norm(&along).max(1.0);
        let lag = dot(&along, &[r[P] - x[P], r[P + 1] - x[P + 1], r[P + 2] - x[P + 2]]) / speed;
        let rate = 1.0 - self.gain * lag / (speed * self.pace);
        self.theta += dt * self.pace * if rate > 0.6 { rate.min(1.1) } else { 0.6 };
        self.pace += self.slope * dt;
    }

    /// The plan at `t` when it is flown at `pace`, tilted to where the thrust has to point then.
    pub(crate) fn slowed(&self, t: Real, pace: Real, slope: Real, x: &mut [Real; NX]) {
        let mut u = [0.0; NU];
        self.plan.sample(&self.v, t, x, &mut u);
        let p = Place::new(&self.v, &self.inv, &self.plan.env, x, &u);
        let s = add(&self.force(&p, pace * pace).s, &scale(&p.v, slope));
        let q = [x[Q], x[Q + 1], x[Q + 2], x[Q + 3]];
        let (from, to) = (rot(&q, &[0.0, 0.0, 1.0]), unit(&s));
        let (axis, along) = (cross(&from, &to), dot(&from, &to));
        if along > 0.5 {
            x[Q..W].copy_from_slice(&qmul(&qnormalize(&[1.0 + along, axis[0], axis[1], axis[2]]), &q));
        }
        for i in 0..3 {
            x[V + i] *= pace;
            x[W + i] *= pace;
        }
    }
}
