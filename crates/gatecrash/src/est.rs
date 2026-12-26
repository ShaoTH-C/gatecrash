use crate::math::*;
use crate::sim::{Imu, Pose, SensorCfg};
use crate::types::*;

const DT: Real = 1e-3;
const MEMORY_MS: u64 = 100;
const SILENCE_MS: u64 = 500;

/// p, v, rotation in body axes, gyro bias, accelerometer bias
pub const NERR: usize = 15;
const TH: usize = 6;
const BG: usize = 9;
const BA: usize = 12;

pub type Cov = [[Real; NERR]; NERR];

/// Kalman update with one scalar, got = row . x + noise. Returns the squared surprise in units of what was expected.
pub(crate) fn absorb<const N: usize>(
    x: &mut [Real; N],
    cov: &mut [[Real; N]; N],
    row: &[Real; N],
    got: Real,
    var: Real,
) -> Real {
    let mut cross = [0.0; N];
    for i in 0..N {
        for j in 0..N {
            cross[j] += row[i] * cov[i][j];
        }
    }
    let (mut s, mut miss) = (var, got);
    for i in 0..N {
        s += row[i] * cross[i];
        miss -= row[i] * x[i];
    }
    for i in 0..N {
        let gain = cross[i] / s;
        x[i] += gain * miss;
        // one half is copied, forgetting would blow up any difference between the two
        for j in i..N {
            cov[i][j] -= gain * cross[j];
            cov[j][i] = cov[i][j];
        }
    }
    miss * miss / s
}

#[derive(Clone, Copy)]
struct Slot {
    p: V3,
    v: V3,
    q: Quat,
    bg: V3,
    ba: V3,
    gyro: V3,
    acc: V3,
    cov: Cov,
}

impl Slot {
    fn new(v: &Vehicle, x: &[Real; NX], var: &[Real; 5]) -> Self {
        let mut cov = [[0.0; NERR]; NERR];
        for i in 0..NERR {
            cov[i][i] = var[i / 3];
        }
        Slot {
            p: [x[P], x[P + 1], x[P + 2]],
            v: [x[V], x[V + 1], x[V + 2]],
            q: [x[Q], x[Q + 1], x[Q + 2], x[Q + 3]],
            bg: [0.0; 3],
            ba: [0.0; 3],
            gyro: [x[W], x[W + 1], x[W + 2]],
            acc: [0.0, 0.0, x[F..].iter().sum::<Real>() / v.mass],
            cov,
        }
    }

    fn next(&self, gyro: &V3, acc: &V3, walk: &[Real; 5]) -> Slot {
        let mut to = Slot { gyro: *gyro, acc: *acc, ..*self };
        let turn = scale(&sub(&scale(&add(&self.gyro, gyro), 0.5), &self.bg), DT);
        to.q = qnormalize(&qmul(&self.q, &qexp(&turn)));
        let old = mv3(&rotmat(&self.q), &sub(&self.acc, &self.ba));
        let new = mv3(&rotmat(&to.q), &sub(acc, &self.ba));
        let force = scale(&add(&old, &new), 0.5);
        to.v = add(&self.v, &scale(&sub(&force, &[0.0, 0.0, G]), DT));
        to.p = add(&self.p, &scale(&add(&self.v, &to.v), 0.5 * DT));

        let push = rotmat(&self.q).map(|r| -DT * r);
        let (lean, back) = (mm3(&skew(&force), &push), rotmat(&qexp(&scale(&turn, -1.0))));
        for _ in 0..2 {
            let m = to.cov;
            for i in 0..3 {
                for j in 0..NERR {
                    to.cov[i][j] += DT * m[V + i][j];
                    to.cov[V + i][j] += lean[3 * i] * m[TH][j]
                        + lean[3 * i + 1] * m[TH + 1][j]
                        + lean[3 * i + 2] * m[TH + 2][j]
                        + push[3 * i] * m[BA][j]
                        + push[3 * i + 1] * m[BA + 1][j]
                        + push[3 * i + 2] * m[BA + 2][j];
                    to.cov[TH + i][j] =
                        back[3 * i] * m[TH][j] + back[3 * i + 1] * m[TH + 1][j] + back[3 * i + 2] * m[TH + 2][j]
                            - DT * m[BG + i][j];
                }
            }
            to.cov = core::array::from_fn(|i| core::array::from_fn(|j| to.cov[j][i]));
        }
        for i in 0..NERR {
            to.cov[i][i] += walk[i / 3];
        }
        to
    }

    fn correct(&mut self, pose: &Pose, var_p: Real, var_q: Real) {
        let far = sub(&pose.p, &self.p);
        let turn = qlog(&qmul(&qconj(&self.q), &pose.q));
        let mut d = [0.0; NERR];
        for i in 0..3 {
            for (at, got, var) in [(i, far[i], var_p), (TH + i, turn[i], var_q)] {
                let mut row = [0.0; NERR];
                row[at] = 1.0;
                absorb(&mut d, &mut self.cov, &row, got, var);
            }
        }
        let part = |at: usize| [d[at], d[at + 1], d[at + 2]];
        self.p = add(&self.p, &part(0));
        self.v = add(&self.v, &part(V));
        self.q = qnormalize(&qmul(&self.q, &qexp(&part(TH))));
        self.bg = add(&self.bg, &part(BG));
        self.ba = add(&self.ba, &part(BA));
    }
}

/// A pose goes in at the time it was taken, the samples since then are run again.
pub struct Eskf {
    vehicle: Vehicle,
    ring: Vec<Slot>,
    walk: [Real; 5],
    var_p: Real,
    var_q: Real,
    speed: [Real; 4],
    volt: Real,
    ms: u64,
    heard: u64,
}

impl Eskf {
    pub fn new(v: &Vehicle, cfg: &SensorCfg, x0: &[Real; NX]) -> Self {
        // the floors stand for the integration error when the sensors are perfect
        let (gyro, acc) = (cfg.gyro_sigma.max(1e-3), cfg.acc_sigma.max(1e-2));
        let (var_p, var_q) = (cfg.pos_sigma.max(1e-4).powi(2), cfg.att_sigma.max(1e-4).powi(2));
        let walk =
            [0.0, (acc * DT).powi(2), (gyro * DT).powi(2), cfg.gyro_bias_rw.powi(2) * DT, cfg.acc_bias_rw.powi(2) * DT];
        // biases as after one second at rest
        let start = [var_p, 0.01, var_q, gyro * gyro * DT, acc * acc * DT];
        Eskf {
            ring: vec![Slot::new(v, x0, &start); MEMORY_MS as usize],
            vehicle: v.clone(),
            walk,
            var_p,
            var_q,
            speed: core::array::from_fn(|i| (x0[F + i] / v.k_f).sqrt()),
            volt: v.battery.v_nom,
            ms: 0,
            heard: 0,
        }
    }

    fn slot(&self, ms: u64) -> &Slot {
        &self.ring[(ms % MEMORY_MS) as usize]
    }

    fn run(&mut self, to: u64, gyro: &V3, acc: &V3) {
        self.ring[(to % MEMORY_MS) as usize] = self.slot(to - 1).next(gyro, acc, &self.walk);
    }

    pub fn predict(&mut self, imu: &Imu) {
        self.ms += 1;
        self.run(self.ms, &imu.gyro, &imu.acc);
        self.speed = imu.rotor_speed;
    }

    pub fn update(&mut self, pose: &Pose) -> bool {
        let at = (pose.t_meas / DT).round() as u64;
        if at > self.ms || at + MEMORY_MS <= self.ms {
            return false;
        }
        self.ring[(at % MEMORY_MS) as usize].correct(pose, self.var_p, self.var_q);
        for ms in at + 1..=self.ms {
            let Slot { gyro, acc, .. } = *self.slot(ms);
            self.run(ms, &gyro, &acc);
        }
        self.heard = self.ms;
        true
    }

    pub fn set_volt(&mut self, volt: Real) {
        self.volt = volt;
    }

    pub fn est(&self) -> Est {
        let s = self.slot(self.ms);
        let mut x = [0.0; NX];
        x[P..V].copy_from_slice(&s.p);
        x[V..Q].copy_from_slice(&s.v);
        x[Q..W].copy_from_slice(&s.q);
        x[W..F].copy_from_slice(&sub(&s.gyro, &s.bg));
        for i in 0..4 {
            x[F + i] = self.vehicle.k_f * self.speed[i] * self.speed[i];
        }
        Est { t: self.ms as Real * DT, x, volt: self.volt }
    }

    pub fn cov(&self) -> &Cov {
        &self.slot(self.ms).cov
    }

    pub fn biases(&self) -> (V3, V3) {
        let s = self.slot(self.ms);
        (s.bg, s.ba)
    }

    pub fn healthy(&self) -> bool {
        let trace: Real = (0..NERR).map(|i| self.cov()[i][i]).sum();
        trace.is_finite() && self.ms - self.heard < SILENCE_MS
    }

    pub fn passthrough(&mut self, truth: &[Real; NX], t: Real) {
        self.ms = (t / DT).round() as u64;
        self.heard = self.ms;
        self.speed = core::array::from_fn(|i| (truth[F + i] / self.vehicle.k_f).sqrt());
        self.ring[(self.ms % MEMORY_MS) as usize] = Slot::new(&self.vehicle, truth, &[0.0; 5]);
    }
}
