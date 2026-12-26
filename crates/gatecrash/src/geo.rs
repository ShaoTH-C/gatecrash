//! Lee et al. 2010, reference rates and drag as Faessler et al. 2018, tilt before yaw as Sun et al. (arXiv 2109.01365)

use crate::lowlevel::RateRef;
use crate::math::*;
use crate::model::{alloc_inv, deriv};
use crate::mpc::LEASH;
use crate::pace::Clock;
use crate::plan::Plan;
use crate::types::*;

const DT: Real = 1e-3;

/// Gains on the errors of position in 1/s2, velocity, tilt and yaw in 1/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoCfg {
    pub kp: Real,
    pub kv: Real,
    pub tilt: Real,
    pub yaw: Real,
    pub k_theta: Real,
}

/// the fastest within 5 % of the smallest distance from the plan, on four tracks with and without faults
impl Default for GeoCfg {
    fn default() -> Self {
        GeoCfg { kp: 20.25, kv: 3.6, tilt: 16.0, yaw: 1.0, k_theta: 4.0 }
    }
}

pub struct Geo {
    v: Vehicle,
    cfg: GeoCfg,
    clock: Clock,
    hover_share: [Real; 4],
}

fn triple(x: &[Real], at: usize) -> V3 {
    [x[at], x[at + 1], x[at + 2]]
}

fn quat(x: &[Real; NX]) -> Quat {
    [x[Q], x[Q + 1], x[Q + 2], x[Q + 3]]
}

impl Geo {
    pub fn new(v: &Vehicle, plan: &Plan, cfg: GeoCfg) -> Self {
        let g = alloc_inv(v);
        Geo {
            v: v.clone(),
            cfg,
            clock: Clock::new(v, plan, cfg.k_theta),
            hover_share: core::array::from_fn(|i| g[4 * i]),
        }
    }

    pub fn set_plan(&mut self, plan: &Plan) {
        self.clock.set_plan(plan);
    }

    pub fn theta(&self) -> Real {
        self.clock.theta
    }

    pub fn tick(&mut self, est: &Est, env: &Env) -> RateRef {
        let (v, k, x) = (&self.v, &self.cfg, &est.x);
        self.clock.advance(env, x, DT);
        let (c, b) = (self.clock.pace, self.clock.slope);
        let (mut r, mut u, mut slope, mut soon) = ([0.0; NX], [0.0; NU], [0.0; NE], [0.0; NE]);
        self.clock.plan.sample(v, self.clock.theta, &mut r, &mut u);
        deriv(v, &self.clock.plan.env, &r, &u, &mut slope);
        let lead = u.iter().sum::<Real>() - r[F..].iter().sum::<Real>();
        r[F..].copy_from_slice(&u);
        deriv(v, &self.clock.plan.env, &r, &u, &mut soon);

        let (body, goal) = (rotmat(&quat(x)), rotmat(&quat(&r)));
        let air = mtv3(&body, &sub(&triple(x, V), &env.wind));
        let drag = mv3(&body, &core::array::from_fn(|i| v.drag[i] * air[i]));
        let e = sub(&triple(&r, P), &triple(x, P));
        let e = scale(&e, (LEASH / norm(&e)).min(1.0));
        let mut a = [0.0, 0.0, G];
        for i in 0..3 {
            let back = k.kp * e[i] + k.kv * (c * r[V + i] - x[V + i]);
            a[i] += c * c * slope[EV + i] + b * r[V + i] + back + drag[i] - env.d_acc[i];
        }

        let up = unit(&a);
        let side = unit(&cross(&up, &[goal[0], goal[3], goal[6]]));
        let front = cross(&side, &up);
        let want = [front[0], side[0], up[0], front[1], side[1], up[1], front[2], side[2], up[2]];
        let d = qmul(&qconj(&quat(x)), &quat_of(&want));
        let s = 2.0 / d[0].hypot(d[3]).max(1e-3);
        let turn = [
            s * k.tilt * (d[0] * d[1] - d[2] * d[3]),
            s * k.tilt * (d[0] * d[2] + d[1] * d[3]),
            s * k.yaw * d[3] * d[0].signum(),
        ];

        let ahead = |w: V3| mtv3(&body, &mv3(&goal, &w));
        let rates = ahead(scale(&triple(&r, W), c));
        let loss = if v.v_pitch > 0.0 { 1.0 - air[2] / v.v_pitch } else { 1.0 };
        let weak: Real = (0..4).map(|i| self.hover_share[i] / env.eta[i]).sum();
        RateRef {
            w_ref: core::array::from_fn(|i| (rates[i] + turn[i]).clamp(-v.omega_max[i], v.omega_max[i])),
            a_ref: ahead(scale(&triple(&soon, EW), c * c)),
            thrust: weak * (v.mass * dot(&a, &[body[2], body[5], body[8]]) / loss + c * c * lead),
        }
    }
}
