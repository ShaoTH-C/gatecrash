#![allow(dead_code)]
use gatecrash::{est::Eskf, lowlevel::*, math::*, sim::*, types::*};

/// plant, sensors and rate loop, flies on the true state unless there is a filter
pub struct Rig {
    pub v: Vehicle,
    pub plant: Plant,
    pub indi: Indi,
    pub cmd: [Real; 4],
    pub est: Est,
    pub filter: Option<Eskf>,
    pub imu: Imu,
}

impl Rig {
    pub fn new(v: &Vehicle, real: &Vehicle, x0: &[Real; NX], faults: Faults, cfg: SensorCfg, seed: u64) -> Self {
        let plant = Plant::new(real, x0, faults, cfg, seed);
        let est = Est { t: 0.0, x: *x0, volt: plant.volt() };
        let cmd = core::array::from_fn(|i| (x0[F + i] / v.k_f).sqrt());
        let imu = Imu { gyro: [0.0; 3], acc: [0.0; 3], rotor_speed: cmd };
        Rig { v: v.clone(), plant, indi: Indi::new(v), cmd, est, filter: None, imu }
    }

    pub fn clean(v: &Vehicle, x0: &[Real; NX]) -> Self {
        Rig::new(v, v, x0, Faults::none(), SensorCfg::perfect(), 1)
    }

    pub fn tick(&mut self, refer: impl FnOnce(&Est) -> RateRef) -> &Est {
        self.plant.step(&self.cmd);
        self.imu = self.plant.imu();
        self.est = Est { t: self.est.t + 1e-3, x: self.plant.truth(), volt: self.plant.volt() };
        if let Some(f) = &mut self.filter {
            f.set_volt(self.est.volt);
            f.predict(&self.imu);
            if let Some(pose) = self.plant.pose() {
                f.update(&pose);
            }
            self.est = f.est();
        }
        let hi = [f_ceiling(&self.v, self.est.volt); 4];
        self.cmd = self.indi.tick(&refer(&self.est), &self.imu, &self.bias(), &hi);
        &self.est
    }

    fn bias(&self) -> V3 {
        self.filter.as_ref().map_or([0.0; 3], |f| f.biases().0)
    }
}

/// position, velocity and acceleration on a lying eight, 16 m by 10 m
pub fn eight(w: Real, t: Real) -> [V3; 3] {
    let ((s, c), (s2, c2)) = ((w * t).sin_cos(), (2.0 * w * t).sin_cos());
    [
        [8.0 * s, 5.0 * s2, 3.0 + s],
        [8.0 * w * c, 10.0 * w * c2, w * c],
        [-8.0 * w * w * s, -20.0 * w * w * s2, -w * w * s],
    ]
}

pub fn chase(v: &Vehicle, est: &Est, [p, vel, acc]: [V3; 3]) -> RateRef {
    let x = &est.x;
    let mut a: V3 =
        core::array::from_fn(|i| acc[i] + v.drag[0] * vel[i] + 12.0 * (p[i] - x[P + i]) + 6.0 * (vel[i] - x[V + i]));
    a[2] += G;
    let up = unit(&a);
    let side = unit(&cross(&up, &vel));
    let nose = cross(&side, &up);
    let goal = quat_of(&core::array::from_fn(|i| [nose, side, up][i % 3][i / 3]));
    let q = quat(x);
    let turn = qlog(&qmul(&qconj(&q), &goal));
    let w_ref = core::array::from_fn(|i| ([12.0, 12.0, 4.0][i] * turn[i]).clamp(-v.omega_max[i], v.omega_max[i]));
    RateRef { w_ref, a_ref: [0.0; 3], thrust: v.mass * dot(&a, &rot(&q, &[0.0, 0.0, 1.0])) }
}

pub fn part(x: &[Real; NX], at: usize) -> V3 {
    [x[at], x[at + 1], x[at + 2]]
}

pub fn quat(x: &[Real; NX]) -> Quat {
    [x[Q], x[Q + 1], x[Q + 2], x[Q + 3]]
}

/// angle between body z and up
pub fn tilt(x: &[Real; NX]) -> Real {
    rotmat(&quat(x))[8].clamp(-1.0, 1.0).acos()
}
