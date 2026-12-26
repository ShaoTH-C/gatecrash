use crate::est::absorb;
use crate::lowlevel::f_ceiling;
use crate::math::*;
use crate::model::deriv;
use crate::sim::Imu;
use crate::types::*;

const DT: Real = 1e-3;
const PER_TICK: Real = 10.0;
const FORGET: Real = 0.98;
const SUDDEN: Real = 0.5;
/// squared surprise per tick, 6 is normal, gusts of 1.5 m/s stay below this
const LIMIT: Real = 200.0;
const TAU: Real = 0.15;
/// specific force and angular acceleration, both as means over one tick
const VAR: [Real; 2] = [0.1, 8.0];
/// variances of a rotor and of the wind end here, a vehicle without drag never says anything about the wind
const MOST: [Real; 2] = [1.0, 400.0];
const N: usize = 6;

/// `x` is the effectiveness of the rotors and the horizontal wind, `rest` what the control model still misses.
pub struct Adapt {
    v: Vehicle,
    x: [Real; N],
    cov: [[Real; N]; N],
    rest: V3,
    rows: [[Real; N]; N],
    got: [Real; N],
    w: V3,
    w_tick: Option<V3>,
    surprise: Real,
}

impl Adapt {
    pub fn new(v: &Vehicle) -> Self {
        let mut a = Adapt {
            v: v.clone(),
            x: [0.0; N],
            cov: [[0.0; N]; N],
            rest: [0.0; 3],
            rows: [[0.0; N]; N],
            got: [0.0; N],
            w: [0.0; 3],
            w_tick: None,
            surprise: 0.0,
        };
        a.reset();
        a
    }

    fn reset(&mut self) {
        self.x = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        self.cov = [[0.0; N]; N];
        for i in 0..N {
            self.cov[i][i] = if i < 4 { 0.01 } else { 9.0 };
        }
        self.rest = [0.0; 3];
    }

    pub fn sample(&mut self, est: &Est, imu: &Imu) {
        let (v, x) = (&self.v, &est.x);
        let r = rotmat(&[x[Q], x[Q + 1], x[Q + 2], x[Q + 3]]);
        let b = mtv3(&r, &[x[V], x[V + 1], x[V + 2]]);
        let w = [x[W], x[W + 1], x[W + 2]];
        let spin = cross(&w, &core::array::from_fn(|i| v.inertia[i] * w[i]));
        for i in 0..3 {
            self.got[i] += (imu.acc[i] + v.drag[i] * b[i]) / PER_TICK;
            self.got[3 + i] += spin[i] / PER_TICK;
            for k in 0..2 {
                self.rows[i][4 + k] += v.drag[i] * r[3 * k + i] / PER_TICK;
            }
        }
        for i in 0..4 {
            let ([px, py], f) = (v.rotor_xy[i], x[F + i]);
            let loss = if v.v_pitch > 0.0 { (f * v.f_max).sqrt() / v.v_pitch } else { 0.0 };
            let real = (f - loss * (b[2] + w[0] * py - w[1] * px)).max(0.0).min(1.3 * f);
            for (j, arm) in [1.0 / v.mass, py, -px, v.kappa * v.spin[i]].into_iter().enumerate() {
                self.rows[2 + j][i] += arm * real / PER_TICK;
                for k in 0..2 {
                    self.rows[2 + j][4 + k] += arm * self.x[i] * loss * r[3 * k + 2] / PER_TICK;
                }
            }
        }
        self.w = w;

        let mut d = [0.0; NE];
        deriv(v, &self.env(v, est.volt), x, &core::array::from_fn(|i| x[F + i]), &mut d);
        let force = mv3(&r, &imu.acc);
        for i in 0..3 {
            let g = if i == 2 { G } else { 0.0 };
            self.rest[i] += DT / TAU * (force[i] - g - d[EV + i]);
        }
    }

    pub fn tick(&mut self, enabled: bool) {
        let rows = core::mem::replace(&mut self.rows, [[0.0; N]; N]);
        let mut got = core::mem::replace(&mut self.got, [0.0; N]);
        let before = self.w_tick.replace(self.w);
        if !enabled {
            self.reset();
        }
        let Some(before) = before.filter(|_| enabled) else { return };
        let keep = if self.surprise > LIMIT { SUDDEN } else { FORGET };
        for c in self.cov.iter_mut().flatten() {
            *c /= keep;
        }
        for i in 0..N {
            let less = (MOST[i / 4] / self.cov[i][i]).min(1.0).sqrt();
            for j in 0..N {
                self.cov[i][j] *= less;
                self.cov[j][i] *= less;
            }
        }
        self.surprise = 0.0;
        for i in 0..N {
            let mut var = VAR[0];
            if i > 2 {
                let j = self.v.inertia[i - 3];
                got[i] += j * (self.w[i - 3] - before[i - 3]) / (PER_TICK * DT);
                var = VAR[1] * j * j;
            }
            self.surprise += absorb(&mut self.x, &mut self.cov, &rows[i], got[i], var);
        }
        for eta in &mut self.x[..4] {
            *eta = eta.clamp(0.4, 1.2);
        }
    }

    pub fn env(&self, v: &Vehicle, volt: Real) -> Env {
        let [a, b, c, d, wx, wy] = self.x;
        Env { wind: [wx, wy, 0.0], d_acc: self.rest, eta: [a, b, c, d], f_max: [f_ceiling(v, volt); 4] }
    }
}
