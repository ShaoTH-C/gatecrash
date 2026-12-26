use crate::lowlevel::RateRef;
use crate::math::*;
use crate::model::{boxminus, boxplus, deriv, hover, step, step_jac};
use crate::pace::Clock;
use crate::plan::Plan;
use crate::qp::{Dims, QpInfo, QpStatus, Solver};
use crate::types::*;

pub const TICK: Real = 0.01;
/// The first input is held for longer than the tick it is flown for, otherwise it answers to every bit of noise.
const FIRST: Real = 0.03;
const MAX_HELD: u32 = 5;
const RATE_PENALTY: Real = 30.0;
const CONVERGED: Real = 1e-2;
const USABLE: Real = 0.1;
const ROUNDS: u32 = 3;
pub(crate) const LEASH: Real = 1.0;

/// Weights per axis on the errors of position, velocity, attitude and body rates, `r` on the thrust of each rotor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpcCfg {
    pub n: usize,
    pub h: Real,
    pub qp: [Real; 3],
    pub qv: [Real; 3],
    pub qth: [Real; 3],
    pub qw: [Real; 3],
    pub r: Real,
    pub k_theta: Real,
    pub qp_iters: u32,
}

impl Default for MpcCfg {
    fn default() -> Self {
        MpcCfg {
            n: 20,
            h: 0.05,
            qp: [100.0; 3],
            qv: [2.0; 3],
            qth: [10.0; 3],
            qw: [0.05; 3],
            r: 0.05,
            k_theta: 4.0,
            qp_iters: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MpcStatus {
    Ok,
    Held,
    Failsafe,
}

pub struct Mpc {
    v: Vehicle,
    cfg: MpcCfg,
    env: Env,
    solver: Solver,
    x: Vec<[Real; NX]>,
    u: Vec<[Real; NU]>,
    x_ref: Vec<[Real; NX]>,
    u_ref: Vec<[Real; NU]>,
    /// time of the nodes on the plan
    t_ref: Vec<Real>,
    idle: [Real; NU],
    x_now: [Real; NX],
    u_now: [Real; NU],
    theta: Real,
    /// of the next tick
    clock: Clock,
    /// thrusts of the plan over the next tick, relative to their mean over the first interval
    ahead: [Real; NU],
    held: u32,
    info: QpInfo,
}

fn interval(c: &MpcCfg, k: usize) -> Real {
    if k == 0 {
        FIRST.min(c.h)
    } else {
        c.h
    }
}

fn mean_input(p: &Plan, from: Real, to: Real) -> [Real; NU] {
    let mut k = p.t.partition_point(|t| *t <= from).max(1) - 1;
    let (mut sum, mut at) = ([0.0; NU], from);
    while at < to {
        let end = if k + 1 < p.t.len() { p.t[k + 1].min(to) } else { to };
        for i in 0..NU {
            sum[i] += p.u[k * NU + i] * (end - at) / (to - from);
        }
        at = end;
        k += 1;
    }
    sum
}

fn between(a: &[Real; NX], b: &[Real; NX], s: Real) -> [Real; NX] {
    let (mut d, mut x) = ([0.0; NE], [0.0; NX]);
    boxminus(b, a, &mut d);
    boxplus(a, &d.map(|v| s * v), &mut x);
    x
}

impl Mpc {
    pub fn new(v: &Vehicle, plan: &Plan, cfg: MpcCfg) -> Self {
        let n = cfg.n;
        let mut solver = Solver::new(Dims { n, nx: NE, nu: NU, ng: 3 });
        let qp = solver.qp();
        for i in 0..n * NU {
            qp.rr[i * NU + i % NU] = cfg.r * interval(&cfg, i / NU) / cfg.h;
        }
        for k in 1..=n {
            for i in 0..3 {
                qp.cg[(k * 3 + i) * NE + EW + i] = 1.0;
                qp.soft1[k * 3 + i] = RATE_PENALTY;
            }
        }
        let idle = hover(v, [0.0; 3], 0.0);
        let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
        plan.sample(v, 0.0, &mut x, &mut u);
        let mut m = Mpc {
            v: v.clone(),
            clock: Clock::new(v, plan, cfg.k_theta),
            cfg,
            env: Env::nominal(v),
            info: solver.solve(false, 0, true),
            solver,
            x: vec![[0.0; NX]; n + 1],
            u: vec![[0.0; NU]; n],
            x_ref: vec![[0.0; NX]; n + 1],
            u_ref: vec![[0.0; NU]; n],
            t_ref: vec![0.0; n + 1],
            idle: core::array::from_fn(|i| idle[F + i]),
            x_now: x,
            u_now: u,
            theta: 0.0,
            ahead: [0.0; NU],
            held: 0,
        };
        m.read_plan(&x);
        m.x.copy_from_slice(&m.x_ref);
        m.u.copy_from_slice(&m.u_ref);
        m
    }

    pub fn set_plan(&mut self, plan: &Plan) {
        self.theta = self.clock.moved(plan, self.theta);
        self.clock.set_plan(plan);
    }

    fn read_plan(&mut self, x: &[Real; NX]) {
        let (n, clock) = (self.cfg.n, &self.clock);
        let thrusts = |from: Real, to: Real, c: Real| -> [Real; NU] {
            let (mean, env) = (mean_input(&clock.plan, from, to), &self.env);
            core::array::from_fn(|i| (c * c * clock.plan.env.eta[i] * mean[i] / env.eta[i]).min(env.f_max[i]))
        };
        let (mut t, mut c) = (clock.theta, clock.pace);
        for k in 0..=n {
            let h = interval(&self.cfg, k);
            let b = clock.change(t, c, h);
            clock.slowed(t, c, b, &mut self.x_ref[k]);
            self.t_ref[k] = t;
            let end = t + h * (c + 0.5 * b * h);
            if k < n {
                self.u_ref[k] = thrusts(t, end, c);
            }
            (t, c) = (end, c + b * h);
        }
        let now = thrusts(clock.theta, clock.theta + TICK * clock.pace, clock.pace);
        self.ahead = core::array::from_fn(|i| now[i] - self.u_ref[0][i]);
        let r = &self.x_ref[0];
        let e = [x[P] - r[P], x[P + 1] - r[P + 1], x[P + 2] - r[P + 2]];
        let part = 1.0 - (LEASH / norm(&e)).min(1.0);
        for r in &mut self.x_ref {
            for i in 0..3 {
                r[P + i] += part * e[i];
            }
        }
    }

    fn shift(&mut self, x0: &[Real; NX]) {
        let (n, s) = (self.cfg.n, TICK / self.cfg.h);
        for k in 1..n {
            self.x[k] = between(&self.x[k], &self.x[k + 1], s);
        }
        let end = self.x[n];
        step(&self.v, &self.env, &end, &self.u[n - 1], TICK, 1, &mut self.x[n]);
        self.x[0] = *x0;
        for k in 0..n - 1 {
            let s = TICK / interval(&self.cfg, k);
            for i in 0..NU {
                self.u[k][i] += s * (self.u[k + 1][i] - self.u[k][i]);
            }
        }
    }

    pub fn tick(&mut self, est: &Est, env: &Env) -> MpcStatus {
        self.env = *env;
        (self.x_now, self.u_now, self.theta) = (self.x[0], self.u[0], self.clock.theta);
        for i in 0..NU {
            self.u_now[i] = (self.u_now[i] + self.ahead[i]).max(self.v.f_min).min(env.f_max[i]);
        }
        let mut x0 = [0.0; NX];
        step(&self.v, env, &est.x, &self.u_now, TICK, 1, &mut x0);
        self.clock.advance(env, &x0, TICK);
        self.read_plan(&x0);
        self.shift(&x0);
        self.fill();
        self.solver.x_mut().fill(0.0);
        self.solver.u_mut().fill(0.0);
        let (mut iters, mut miss) = (0, 0.0);
        for _ in 0..ROUNDS {
            self.info = self.solver.solve(true, self.cfg.qp_iters, true);
            iters += self.info.iters;
            miss = self.info.res_eq.max(self.info.res_ineq);
            if self.info.status == QpStatus::Failed || miss < CONVERGED {
                break;
            }
        }
        self.info.iters = iters;

        if self.info.status == QpStatus::Failed || miss > USABLE {
            self.held += 1;
            return if self.held < MAX_HELD { MpcStatus::Held } else { MpcStatus::Failsafe };
        }
        self.held = 0;
        let (dx, _) = self.solver.x().as_chunks::<NE>();
        for (x, d) in self.x.iter_mut().zip(dx) {
            let from = *x;
            boxplus(&from, d, x);
        }
        for (u, d) in self.u.iter_mut().zip(self.solver.u().chunks(NU)) {
            for i in 0..NU {
                u[i] = (u[i] + d[i]).max(self.v.f_min).min(env.f_max[i]);
            }
        }
        MpcStatus::Ok
    }

    fn fill(&mut self) {
        let (n, h, c) = (self.cfg.n, self.cfg.h, &self.cfg);
        let (total, stops) = (self.clock.plan.total, self.clock.stops());
        let on_plan = |k: usize| stops || self.t_ref[k] < total;
        let mut weight = [0.0; NE];
        for i in 0..3 {
            (weight[EP + i], weight[EV + i], weight[ETH + i], weight[EW + i]) = (c.qp[i], c.qv[i], c.qth[i], c.qw[i]);
        }
        let qp = self.solver.qp();
        let (a, _) = qp.a.as_chunks_mut::<{ NE * NE }>();
        let (b, _) = qp.b.as_chunks_mut::<{ NE * NU }>();
        let (gap, _) = qp.c.as_chunks_mut::<NE>();
        let (mut xn, mut fh) = ([0.0; NX], [0.0; NE]);
        for k in 0..n {
            let dt = interval(c, k);
            step_jac(&self.v, &self.env, &self.x[k], &self.u[k], dt, 1, &mut xn, &mut a[k], &mut b[k], &mut fh);
            boxminus(&xn, &self.x[k + 1], &mut gap[k]);
            let goal = if self.t_ref[k] < total { &self.u_ref[k] } else { &self.idle };
            for i in 0..NU {
                let at = k * NU + i;
                qp.r[at] = c.r * dt / h * (self.u[k][i] - goal[i]);
                qp.lbu[at] = self.v.f_min - self.u[k][i];
                qp.ubu[at] = self.env.f_max[i] - self.u[k][i];
            }
        }
        // tilting costs lift, Gauss-Newton leaves that out and then flips the plan every tick with a rotor at its limit
        let (mut pull_p, mut pull_v) = ([0.0; 3], [0.0; 3]);
        for k in (1..=n).rev() {
            let x = &self.x[k];
            let up = rot(&[x[Q], x[Q + 1], x[Q + 2], x[Q + 3]], &[0.0, 0.0, 1.0]);
            let lift: Real = (0..NU).map(|i| self.env.eta[i] * x[F + i]).sum();
            let curvature = (-h * lift / self.v.mass * dot(&pull_v, &up)).max(0.0);
            let on = on_plan(k - 1);
            let part = interval(c, k - 1) / h;
            let mut e = [0.0; NE];
            boxminus(&self.x[k], &self.x_ref[k], &mut e);
            if !on {
                e[EW..EF].copy_from_slice(&self.x[k][W..F]);
            }
            for i in 0..EF {
                let q = if on || i >= EW { part * weight[i] } else { 0.0 };
                qp.q[k * NE + i] = q * e[i];
                qp.qq[(k * NE + i) * NE + i] = if i == ETH || i == ETH + 1 { q + curvature } else { q };
            }
            for i in 0..3 {
                pull_v[i] += h * pull_p[i] + qp.q[k * NE + EV + i];
                pull_p[i] += qp.q[k * NE + EP + i];
            }
            for i in 0..3 {
                let w = self.x[k][W + i];
                qp.lg[k * 3 + i] = -self.v.omega_max[i] - w;
                qp.ug[k * 3 + i] = self.v.omega_max[i] - w;
            }
        }
    }

    pub fn rate_ref(&self, since_tick: Real) -> RateRef {
        let mut x = [0.0; NX];
        step(&self.v, &self.env, &self.x_now, &self.u_now, since_tick, 1, &mut x);
        let w_ref = [x[W], x[W + 1], x[W + 2]];
        x[F..].copy_from_slice(&self.u_now);
        let mut d = [0.0; NE];
        deriv(&self.v, &self.env, &x, &self.u_now, &mut d);
        RateRef { w_ref, a_ref: [d[EW], d[EW + 1], d[EW + 2]], thrust: self.u_now.iter().sum() }
    }

    pub fn theta(&self) -> Real {
        self.theta
    }

    pub fn info(&self) -> QpInfo {
        self.info
    }

    pub fn u(&self) -> [Real; NU] {
        self.u_now
    }

    /// predicted states, the first one `FIRST` after the start of the next tick, then every `h`
    pub fn horizon(&self) -> &[[Real; NX]] {
        &self.x[1..]
    }
}
