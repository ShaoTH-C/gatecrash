use crate::lowlevel::f_ceiling;
use crate::math::*;
use crate::model::{decay, rigid, rk4, Body};
use crate::types::*;
use std::collections::VecDeque;

const DT: Real = 1e-3;
const GUST_TAU: Real = 0.5;
/// m below the centre
const LOAD_ARM: Real = 0.03;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Faults {
    pub wind: [Real; 3],
    /// m/s, standard deviation per axis
    pub gust: Real,
    pub extra_mass: Real,
    pub rotor_scale: [Real; 4],
}

impl Faults {
    pub fn none() -> Self {
        Faults { wind: [0.0; 3], gust: 0.0, extra_mass: 0.0, rotor_scale: [1.0; 4] }
    }
}

/// Standard deviations per sample, `_rw` per square root of a second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorCfg {
    pub gyro_sigma: Real,
    pub acc_sigma: Real,
    pub gyro_bias_rw: Real,
    pub acc_bias_rw: Real,
    pub rpm_sigma: Real,
    pub pos_sigma: Real,
    pub att_sigma: Real,
    pub pose_delay_ms: u32,
    pub pose_period_ms: u32,
}

impl SensorCfg {
    pub fn race() -> Self {
        SensorCfg {
            gyro_sigma: 0.02,
            acc_sigma: 1.0,
            gyro_bias_rw: 1e-3,
            acc_bias_rw: 1e-2,
            rpm_sigma: 10.0,
            pos_sigma: 0.005,
            att_sigma: (0.5 as Real).to_radians(),
            pose_delay_ms: 30,
            pose_period_ms: 10,
        }
    }

    pub fn vio() -> Self {
        SensorCfg { pos_sigma: 0.05, pose_delay_ms: 40, ..SensorCfg::race() }
    }

    pub fn perfect() -> Self {
        SensorCfg {
            gyro_sigma: 0.0,
            acc_sigma: 0.0,
            gyro_bias_rw: 0.0,
            acc_bias_rw: 0.0,
            rpm_sigma: 0.0,
            pos_sigma: 0.0,
            att_sigma: 0.0,
            pose_delay_ms: 0,
            pose_period_ms: 10,
        }
    }
}

/// `acc` is the specific force
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Imu {
    pub gyro: [Real; 3],
    pub acc: [Real; 3],
    pub rotor_speed: [Real; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub t_meas: Real,
    pub p: [Real; 3],
    pub q: [Real; 4],
}

pub struct Plant {
    bare: Vehicle,
    v: Vehicle,
    faults: Faults,
    cfg: SensorCfg,
    rng: Rng,
    y: Body,
    speed: [Real; 4],
    gust: V3,
    gyro_bias: V3,
    acc_bias: V3,
    /// kJ per Ah and cell
    energy: Real,
    volt: Real,
    ms: u64,
    poses: VecDeque<(u64, Pose)>,
}

fn rotors(v: &Vehicle, scale: &[Real; 4], speed: &[Real; 4], air: &V3, w: &V3) -> (Real, V3) {
    let rated = (v.f_max / v.k_f).sqrt();
    let (mut t, mut m) = (0.0, [0.0; 3]);
    for i in 0..4 {
        let [x, y] = v.rotor_xy[i];
        let still = v.k_f * speed[i] * speed[i];
        let axial = air[2] + w[0] * y - w[1] * x;
        let loss = if v.v_pitch > 0.0 { v.k_f * speed[i] * rated * axial / v.v_pitch } else { 0.0 };
        let f = scale[i] * (still - loss).max(0.0).min(1.3 * still);
        t += f;
        m[0] += y * f;
        m[1] -= x * f;
        m[2] += v.kappa * v.spin[i] * f;
    }
    (t, m)
}

impl Plant {
    pub fn new(v: &Vehicle, x0: &[Real; NX], faults: Faults, cfg: SensorCfg, seed: u64) -> Self {
        let mut p = Plant {
            bare: v.clone(),
            v: v.clone(),
            faults,
            cfg,
            rng: Rng::new(seed),
            y: core::array::from_fn(|i| x0[i]),
            speed: core::array::from_fn(|i| (x0[F + i] / v.k_f).sqrt()),
            gust: [0.0; 3],
            gyro_bias: [0.0; 3],
            acc_bias: [0.0; 3],
            energy: 0.0,
            volt: v.battery.v_nom,
            ms: 0,
            poses: VecDeque::with_capacity(16),
        };
        p.set_faults(faults);
        p.drain(0.0);
        p
    }

    pub fn set_faults(&mut self, f: Faults) {
        let (c, m) = (&self.bare, f.extra_mass);
        self.v.mass = c.mass + m;
        for i in 0..3 {
            self.v.drag[i] = c.drag[i] * c.mass / self.v.mass;
        }
        for i in 0..2 {
            self.v.inertia[i] = c.inertia[i] + m * LOAD_ARM * LOAD_ARM;
        }
        self.faults = f;
    }

    fn rate(&self, y: &Body, speed: &[Real; 4]) -> Body {
        let wind = add(&self.faults.wind, &self.gust);
        rigid(&self.v, &wind, &[0.0; 3], y, |air, w| rotors(&self.v, &self.faults.rotor_scale, speed, air, w))
    }

    fn drain(&mut self, dt: Real) {
        let b = &self.v.battery;
        if !b.enabled {
            return;
        }
        let (cells, e) = (b.cells as Real, self.energy);
        let power = b.k_power * self.speed.iter().map(|s| (self.v.k_f * s * s).powf(1.5)).sum::<Real>();
        let open = cells * (b.u0[0] + e * (b.u0[1] + e * (b.u0[2] + e * b.u0[3])));
        // from U = open - R P / U
        self.volt = 0.5 * (open + (open * open - 4.0 * cells * b.r_cell * power).max(0.0).sqrt());
        self.energy += power * dt / (cells * b.capacity_ah * 1000.0);
    }

    pub fn step(&mut self, omega_cmd: &[Real; 4]) {
        let top = (f_ceiling(&self.v, self.volt) / self.v.k_f).sqrt();
        let start = self.speed;
        let lagged = |v: &Vehicle, t: Real| -> [Real; 4] {
            core::array::from_fn(|i| {
                let goal = omega_cmd[i].max(0.0).min(top);
                goal + (start[i] - goal) * decay(v, t)
            })
        };
        let keep = (-DT / GUST_TAU).exp();
        let n = self.rng.normal3();
        for i in 0..3 {
            self.gust[i] = keep * self.gust[i] + self.faults.gust * (1.0 - keep * keep).sqrt() * n[i];
        }
        self.y = rk4(&self.y, DT, |y, c| self.rate(y, &lagged(&self.v, c * DT)));
        self.speed = lagged(&self.v, DT);
        self.drain(DT);
        self.ms += 1;

        if self.ms.is_multiple_of(self.cfg.pose_period_ms as u64) {
            let (np, nq) = (self.rng.normal3(), self.rng.normal3());
            let (y, c) = (&self.y, &self.cfg);
            let pose = Pose {
                t_meas: self.ms as Real * DT,
                p: core::array::from_fn(|i| y[P + i] + c.pos_sigma * np[i]),
                q: qmul(&[y[Q], y[Q + 1], y[Q + 2], y[Q + 3]], &qexp(&scale(&nq, c.att_sigma))),
            };
            self.poses.push_back((self.ms + c.pose_delay_ms as u64, pose));
        }
    }

    pub fn imu(&mut self) -> Imu {
        let d = self.rate(&self.y, &self.speed);
        let y = &self.y;
        let s = rot_t(&[y[Q], y[Q + 1], y[Q + 2], y[Q + 3]], &[d[V], d[V + 1], d[V + 2] + G]);
        let (c, r) = (&self.cfg, &mut self.rng);
        let mut out = Imu { gyro: [0.0; 3], acc: [0.0; 3], rotor_speed: [0.0; 4] };
        for i in 0..3 {
            self.gyro_bias[i] += c.gyro_bias_rw * DT.sqrt() * r.normal();
            self.acc_bias[i] += c.acc_bias_rw * DT.sqrt() * r.normal();
            out.gyro[i] = y[W + i] + self.gyro_bias[i] + c.gyro_sigma * r.normal();
            out.acc[i] = s[i] + self.acc_bias[i] + c.acc_sigma * r.normal();
        }
        for i in 0..4 {
            out.rotor_speed[i] = self.speed[i] + c.rpm_sigma * r.normal();
        }
        out
    }

    pub fn pose(&mut self) -> Option<Pose> {
        if self.poses.front()?.0 > self.ms {
            return None;
        }
        self.poses.pop_front().map(|p| p.1)
    }

    pub fn volt(&self) -> Real {
        self.volt
    }

    pub fn wind(&self) -> V3 {
        add(&self.faults.wind, &self.gust)
    }

    pub fn truth(&self) -> [Real; NX] {
        let mut x = [0.0; NX];
        x[..F].copy_from_slice(&self.y);
        for i in 0..4 {
            x[F + i] = self.v.k_f * self.speed[i] * self.speed[i];
        }
        x
    }
}
