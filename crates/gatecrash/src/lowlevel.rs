use crate::math::*;
use crate::model::{alloc, alloc_inv, decay};
use crate::sim::Imu;
use crate::types::*;

const DT: Real = 1e-3;
const CUTOFF_HZ: Real = 40.0;
const PI: Real = core::f64::consts::PI as Real;
const SQRT_2: Real = core::f64::consts::SQRT_2 as Real;

/// `a_ref` and `thrust` are for the rotors before their lag, `thrust` is static and in total.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RateRef {
    pub w_ref: [Real; 3],
    pub a_ref: [Real; 3],
    pub thrust: Real,
}

pub fn f_ceiling(v: &Vehicle, volt: Real) -> Real {
    let b = &v.battery;
    if !b.enabled {
        return v.f_max;
    }
    let c = (b.thrust_a * b.v_nom + b.thrust_b) / (b.thrust_a * volt + b.thrust_b);
    v.f_max * c.clamp(0.75, 1.05)
}

struct Biquad {
    b: [Real; 3],
    a: [Real; 2],
    s: [V3; 2],
}

impl Biquad {
    fn butterworth() -> Self {
        let k = (PI * CUTOFF_HZ * DT).tan();
        let n = 1.0 / (1.0 + SQRT_2 * k + k * k);
        let b = k * k * n;
        Biquad { b: [b, 2.0 * b, b], a: [2.0 * (k * k - 1.0) * n, (1.0 - SQRT_2 * k + k * k) * n], s: [[0.0; 3]; 2] }
    }

    /// Same poles and the trapezoidal rule, so that it lines up with the filtered torque.
    fn slope() -> Self {
        let f = Biquad::butterworth();
        let b = 2.0 / DT * f.b[0];
        Biquad { b: [b, 0.0, -b], ..f }
    }

    fn settle(&mut self, x: &V3) {
        let gain = (self.b[0] + self.b[1] + self.b[2]) / (1.0 + self.a[0] + self.a[1]);
        for i in 0..3 {
            let y = gain * x[i];
            self.s[1][i] = self.b[2] * x[i] - self.a[1] * y;
            self.s[0][i] = self.b[1] * x[i] - self.a[0] * y + self.s[1][i];
        }
    }

    fn tick(&mut self, x: &V3) -> V3 {
        let mut y = [0.0; 3];
        for i in 0..3 {
            y[i] = self.b[0] * x[i] + self.s[0][i];
            self.s[0][i] = self.b[1] * x[i] - self.a[0] * y[i] + self.s[1][i];
            self.s[1][i] = self.b[2] * x[i] - self.a[1] * y[i];
        }
        y
    }
}

fn thrust_gain(v: &Vehicle, missing_lift: Real, speed: Real) -> Real {
    if v.v_pitch <= 0.0 {
        return 1.0;
    }
    let (speed, rated) = (speed.max(1.0), (v.f_max / v.k_f).sqrt());
    let axial_flow = missing_lift / (4.0 * v.k_f * rated * speed / v.v_pitch + v.mass * v.drag[2]);
    (1.0 - 0.5 * rated / speed * axial_flow / v.v_pitch).clamp(0.5, 1.3)
}

pub struct Indi {
    v: Vehicle,
    g: [Real; 16],
    k: V3,
    gyro: Biquad,
    accel: Biquad,
    torque: Biquad,
    inflow: Biquad,
    fresh: bool,
    pub lam: [Real; 3],
}

impl Indi {
    pub fn new(v: &Vehicle) -> Self {
        // damping 0.7 against rotor lag and filter delay, yaw no faster than its torque in hover allows
        let k = 0.5 / (v.motor_tau + SQRT_2 / (2.0 * PI * CUTOFF_HZ));
        let yaw = v.kappa * v.mass * G / (v.inertia[2] * v.omega_max[2]);
        Indi {
            v: v.clone(),
            g: alloc(v),
            k: [k, k, k.min(yaw)],
            gyro: Biquad::butterworth(),
            accel: Biquad::slope(),
            torque: Biquad::butterworth(),
            inflow: Biquad::butterworth(),
            fresh: true,
            lam: [1.0, 1.0, 0.0],
        }
    }

    pub fn tick(&mut self, r: &RateRef, imu: &Imu, gyro_bias: &[Real; 3], f_hi: &[Real; 4]) -> [Real; 4] {
        let v = &self.v;
        let w = sub(&imu.gyro, gyro_bias);
        let (mut m, mut lift, mut speed) = ([0.0; 3], 0.0, 0.0);
        for i in 0..4 {
            let f = v.k_f * imu.rotor_speed[i] * imu.rotor_speed[i];
            lift += f;
            speed += 0.25 * imu.rotor_speed[i];
            for j in 0..3 {
                m[j] += self.g[4 * (1 + j) + i] * f;
            }
        }
        let z = [lift - v.mass * imu.acc[2], speed, 0.0];
        if self.fresh {
            self.inflow.settle(&z);
            self.gyro.settle(&w);
            self.accel.settle(&w);
            self.torque.settle(&m);
            self.fresh = false;
        }
        let (w, a, m, z) = (self.gyro.tick(&w), self.accel.tick(&w), self.torque.tick(&m), self.inflow.tick(&z));
        let gain = thrust_gain(v, z[0], z[1]);
        let mut want = [0.0; 3];
        for i in 0..3 {
            want[i] = m[i] + v.inertia[i] * (r.a_ref[i] + self.k[i] * (r.w_ref[i] - w[i]) - a[i]) / gain;
        }
        let (f, lam) = mix(v, r.thrust, &want, &[v.f_min; 4], f_hi);
        self.lam = lam;
        // the lag is on the speed, this command makes the thrust follow the first-order lag of `model`
        let part = 1.0 - decay(v, DT);
        core::array::from_fn(|i| {
            let now = imu.rotor_speed[i].max(0.0);
            let next = now * now + (f[i] / v.k_f - now * now) * part;
            (now + (next.sqrt() - now) / part).min((f_hi[i] / v.k_f).sqrt())
        })
    }
}

/// r . (yaw share, thrust, roll and pitch share, 1) <= 0
type Row = [Real; 4];

fn fourier_motzkin(rows: &[Row], k: usize, out: &mut [Row]) -> usize {
    let mut n = 0;
    for p in rows {
        if p[k] == 0.0 {
            out[n] = *p;
            n += 1;
        }
        for q in rows {
            if p[k] > 0.0 && q[k] < 0.0 {
                for j in 0..4 {
                    let (a, b) = (-q[k] * p[j], p[k] * q[j]);
                    let s = a + b;
                    out[n][j] = if s.abs() > 64.0 * Real::EPSILON * a.abs() { s } else { 0.0 };
                }
                n += 1;
            }
        }
    }
    n
}

fn bounds(rows: &[Row], k: usize, at: &Row) -> (Real, Real) {
    let (mut lo, mut hi) = (Real::NEG_INFINITY, Real::INFINITY);
    for r in rows {
        let rest: Real = (0..4).filter(|&j| j != k).map(|j| r[j] * at[j]).sum();
        if r[k] > 0.0 {
            hi = hi.min(-rest / r[k]);
        } else if r[k] < 0.0 {
            lo = lo.max(-rest / r[k]);
        }
    }
    (lo, hi)
}

/// Yaw gives way first, then the total thrust, roll and pitch last.
/// Returns the rotor thrusts and (share of roll and pitch, share of yaw, change of thrust).
pub fn mix(
    v: &Vehicle,
    thrust: Real,
    torque: &[Real; 3],
    f_lo: &[Real; 4],
    f_hi: &[Real; 4],
) -> ([Real; 4], [Real; 3]) {
    let g = alloc_inv(v);
    let mut rows = [[0.0; 4]; 10];
    for i in 0..4 {
        let r = [g[4 * i + 3] * torque[2], g[4 * i], g[4 * i + 1] * torque[0] + g[4 * i + 2] * torque[1]];
        rows[2 * i] = [r[0], r[1], r[2], -f_hi[i]];
        rows[2 * i + 1] = [-r[0], -r[1], -r[2], f_lo[i]];
    }
    rows[8] = [1.0, 0.0, 0.0, -1.0];
    rows[9] = [-1.0, 0.0, 0.0, 0.0];
    let (mut no_yaw, mut no_thrust) = ([[0.0; 4]; 25], [[0.0; 4]; 156]);
    let n = fourier_motzkin(&rows, 0, &mut no_yaw);
    let m = fourier_motzkin(&no_yaw[..n], 1, &mut no_thrust);

    let mut at = [0.0, 0.0, 0.0, 1.0];
    at[2] = bounds(&no_thrust[..m], 2, &at).1.clamp(0.0, 1.0);
    let (lo, hi) = bounds(&no_yaw[..n], 1, &at);
    at[1] = thrust.max(lo).min(hi);
    at[0] = bounds(&rows, 0, &at).1.max(0.0);

    let f = core::array::from_fn(|i| {
        let r = &rows[2 * i];
        (r[0] * at[0] + r[1] * at[1] + r[2] * at[2]).max(f_lo[i]).min(f_hi[i])
    });
    (f, [at[2], at[0], at[1] - thrust])
}
