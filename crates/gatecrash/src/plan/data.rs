use crate::math::*;
use crate::model;
use crate::types::*;

pub const PLAN_ROW: usize = 14;
const SUBSTEPS: u32 = 2;
/// numbers behind the gate nodes in the bytes of a plan
const TAIL: usize = 14 + 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanCfg {
    /// usable share of the thrust and of the body rates
    pub rho: Real,
    pub rate_frac: Real,
    pub substeps: u32,
    /// s/N^2, on the gap between commanded and actual thrust
    pub eps_r: Real,
    /// s/(m/s)^2, on the speed sideways and backwards in body axes, keeps the nose on the path
    pub eps_side: Real,
    pub h_min: Real,
    pub h_max: Real,
    pub v_pass: Real,
    pub max_iter: u32,
    pub nodes_per_s: Real,
}

impl Default for PlanCfg {
    fn default() -> Self {
        PlanCfg {
            rho: 0.9,
            rate_frac: 1.0,
            substeps: SUBSTEPS,
            eps_r: 1e-4,
            eps_side: 1e-4,
            h_min: 0.005,
            h_max: 0.08,
            v_pass: 1.0,
            max_iter: 250,
            nodes_per_s: 16.0,
        }
    }
}

/// wind, d_acc, eta and f_max
pub fn numbers(e: &Env) -> [Real; 14] {
    let mut a = [0.0; 14];
    a[..3].copy_from_slice(&e.wind);
    a[3..6].copy_from_slice(&e.d_acc);
    a[6..10].copy_from_slice(&e.eta);
    a[10..].copy_from_slice(&e.f_max);
    a
}

pub fn conditions(a: &[Real; 14]) -> Env {
    Env {
        wind: [a[0], a[1], a[2]],
        d_acc: [a[3], a[4], a[5]],
        eta: [a[6], a[7], a[8], a[9]],
        f_max: [a[10], a[11], a[12], a[13]],
    }
}

/// what every rotor can give at least
pub fn weakest(e: &Env) -> Real {
    (0..NU).fold(Real::INFINITY, |m, i| m.min(e.eta[i] * e.f_max[i]))
}

/// At rest at p, with the commands that hold the vehicle there.
pub fn at_rest(v: &Vehicle, e: &Env, p: V3, yaw: Real) -> [Real; NX] {
    let mut x = model::hover(v, p, yaw);
    x[F..].iter_mut().zip(e.eta).for_each(|(f, eta)| *f /= eta.max(0.1));
    x
}

pub fn known(e: &Env) -> bool {
    e.wind.iter().chain(&e.d_acc).chain(&e.eta).all(|a| a.is_finite()) && e.f_max.iter().all(|f| !f.is_nan())
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// K node times, states and inputs, the last input repeated
    pub t: Vec<Real>,
    pub x: Vec<Real>,
    pub u: Vec<Real>,
    /// what the line was made for; a rotor gives `env.eta` times what `x` and `u` say
    pub env: Env,
    pub gate_node: Vec<usize>,
    pub total: Real,
    pub iters: u32,
    pub solve_ms: Real,
    pub defect: Real,
    pub violation: Real,
    /// m, least room between the body and a frame, infinite without frames
    pub gap: Real,
    pub converged: bool,
    pub infeasible_gate: Option<usize>,
}

impl Plan {
    /// Close enough to a line of the model through all openings to be flown.
    pub fn flyable(&self) -> bool {
        self.defect < 1e-3 && self.violation < 1e-2
    }

    /// State and input at time t, on the model's own trajectory. Behind the end it goes straight on.
    pub fn sample(&self, v: &Vehicle, t: Real, x: &mut [Real; NX], u: &mut [Real; NU]) {
        if self.t.is_empty() {
            *x = model::hover(v, [0.0; 3], 0.0);
            u.copy_from_slice(&x[F..]);
            return;
        }
        let t = if t > 0.0 { t } else { 0.0 };
        let k = self.t.partition_point(|&a| a <= t).max(1) - 1;
        let from: [Real; NX] = core::array::from_fn(|i| self.x[k * NX + i]);
        *u = core::array::from_fn(|i| self.u[k * NU + i]);
        let dt = t - self.t[k];
        if dt <= 0.0 {
            *x = from;
        } else if k + 1 < self.t.len() {
            model::step(v, &self.env, &from, u, dt, SUBSTEPS, x);
        } else {
            *x = at_rest(v, &self.env, core::array::from_fn(|i| from[P + i] + dt * from[V + i]), 0.0);
            x[V..W].copy_from_slice(&from[V..W]);
            u.copy_from_slice(&x[F..]);
        }
    }

    /// `PLAN_ROW` columns every dt: t, distance flown, p, q, speed, thrusts as a share of f_max
    pub fn rows(&self, v: &Vehicle, dt: Real) -> Vec<f32> {
        if !(dt > 0.0 && self.total.is_finite()) {
            return Vec::new();
        }
        let n = (self.total / dt + 1e-6) as usize + 1;
        let mut out = Vec::with_capacity(n * PLAN_ROW);
        let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
        let (mut way, mut before) = (0.0, 0.0);
        for i in 0..n {
            let t = i as Real * dt;
            self.sample(v, t, &mut x, &mut u);
            let speed = norm(&[x[V], x[V + 1], x[V + 2]]);
            if i > 0 {
                way += 0.5 * (before + speed) * dt;
            }
            before = speed;
            out.extend([t as f32, way as f32]);
            out.extend(x[P..V].iter().chain(&x[Q..W]).map(|&a| a as f32));
            out.push(speed as f32);
            out.extend(x[F..].iter().map(|&f| (f / v.f_max) as f32));
        }
        out
    }

    /// Little endian: u32 K, u32 passes, f64 total, then t, x, u as f64, the gate nodes as u32 and as f64 the conditions,
    /// converged, defect, violation, gap and the infeasible gate or -1.
    pub fn to_bytes(&self) -> Vec<u8> {
        let gate = self.infeasible_gate.map_or(-1.0, |i| i as Real);
        let quality = [self.converged as u8 as Real, self.defect, self.violation, self.gap, gate];
        let count = self.t.len() + self.x.len() + self.u.len() + TAIL;
        let mut b = Vec::with_capacity(16 + 8 * count + 4 * self.gate_node.len());
        b.extend((self.t.len() as u32).to_le_bytes());
        b.extend((self.gate_node.len() as u32).to_le_bytes());
        b.extend((self.total as f64).to_le_bytes());
        for a in self.t.iter().chain(&self.x).chain(&self.u) {
            b.extend((*a as f64).to_le_bytes());
        }
        for &k in &self.gate_node {
            b.extend((k as u32).to_le_bytes());
        }
        for a in numbers(&self.env).iter().chain(&quality) {
            b.extend((*a as f64).to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Option<Plan> {
        let int = |at: usize| Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize);
        let (nodes, passes) = (int(0)?, int(4)?);
        let count = nodes.checked_mul(1 + NX + NU)?;
        let end = count.checked_mul(8)?.checked_add(16)?;
        let tail = passes.checked_mul(4)?.checked_add(end)?;
        if nodes < 2 || b.len() != tail.checked_add(8 * TAIL)? {
            return None;
        }
        let real = |&b: &[u8; 8]| f64::from_le_bytes(b) as Real;
        let all: Vec<Real> = b[16..end].as_chunks().0.iter().map(real).collect();
        let total = real(b[8..].first_chunk()?);
        let gate_node: Vec<usize> = (0..passes).filter_map(|i| int(end + 4 * i)).collect();
        let last: Vec<Real> = b[tail..].as_chunks().0.iter().map(real).collect();
        let (env, quality) = last.split_first_chunk()?;
        let env = conditions(env);
        let [converged, defect, violation, gap, gate] = *quality else { return None };
        let finite = total.is_finite() && all.iter().all(|a| a.is_finite());
        if !(finite && known(&env)) || gate_node.iter().any(|&k| k >= nodes) {
            return None;
        }
        let (t, rest) = all.split_at(nodes);
        let (x, u) = rest.split_at(nodes * NX);
        let (t, x, u) = (t.into(), x.into(), u.into());
        let infeasible_gate = (gate >= 0.0).then_some(gate as usize);
        let converged = converged == 1.0;
        Some(Plan {
            t,
            x,
            u,
            env,
            gate_node,
            total,
            defect,
            violation,
            gap,
            converged,
            infeasible_gate,
            ..Plan::default()
        })
    }
}
