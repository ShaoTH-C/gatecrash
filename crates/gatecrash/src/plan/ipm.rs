use super::data::weakest;
use super::guess::Traj;
use super::ocp::{set_rhs, Aim, Ocp, H_LO, ROWS, SOFT};
use super::riccati::{Riccati, Stage, H, RHS, U};
use crate::model::{boxminus, boxplus, step, step_hess, step_jac};
use crate::types::*;

pub const MU_END: Real = 1e-6;
const TO_BOUNDARY: Real = 0.99;
const TRIALS: u32 = 12;
const FRESH: Real = 0.01;
/// a change of this size counts as one when the Hessian needs help: m, m/s, rad, rad/s, N, s, N
const REACH: [Real; NZ] =
    [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.2, 0.2, 0.2, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.005, 1.0, 1.0, 1.0, 1.0];

#[derive(Clone, Default)]
struct Gap {
    c: Vec<[Real; NE]>,
    r: Vec<[Real; ROWS]>,
    e: Vec<Real>,
}

#[derive(Clone, Default)]
struct Point {
    t: Traj,
    s: Vec<[Real; ROWS]>,
    gap: Gap,
    theta: Real,
    cost: Real,
    log: Real,
}

impl Point {
    fn read(&mut self, o: &Ocp) {
        self.read_steps(o);
        self.read_rows(o);
    }

    fn read_steps(&mut self, o: &Ocp) {
        for (k, &seg) in o.seg.iter().enumerate() {
            let mut xn = [0.0; NX];
            step(&o.v, &o.env, &self.t.x[k], &self.t.u[k], self.t.h[seg], o.cfg.substeps, &mut xn);
            boxminus(&xn, &self.t.x[k + 1], &mut self.gap.c[k]);
        }
    }

    fn read_rows(&mut self, o: &Ocp) {
        let n = o.seg.len();
        let (t, gap) = (&self.t, &mut self.gap);
        self.theta = gap.c.iter().flatten().map(|a| a.abs()).sum();
        self.cost = o.total(&t.h);
        self.log = 0.0;
        for (k, node) in o.nodes.iter().enumerate() {
            let u = &t.u[k.min(n - 1)];
            let c = o.rows(k, &t.x[k], u, t.h[node.seg]);
            for i in node.rows() {
                gap.r[k][i] = c[i] - self.s[k][i];
                self.theta += gap.r[k][i].abs();
                self.log += self.s[k][i].ln();
            }
            if let Some(i) = node.aim {
                gap.e[i] = o.aims[i].plane(&t.x[k]);
                self.theta += gap.e[i].abs();
            }
            if k < n {
                self.cost += o.cost(&t.x[k], u);
            }
        }
    }

    fn phi(&self, mu: Real) -> Real {
        self.cost - mu * self.log
    }

    fn go(&mut self, from: &Point, step: &Step, a: Real, o: &Ocp) {
        for k in 1..from.t.x.len() {
            let mut d = [0.0; NE];
            for i in 0..NE {
                d[i] = a * step.z[k][i];
            }
            boxplus(&from.t.x[k], &d, &mut self.t.x[k]);
        }
        let mut at = 0;
        for (i, n) in o.count.iter().enumerate() {
            self.t.h[i] = from.t.h[i] + a * step.z[at][H];
            at += n;
        }
        for (k, z) in step.z[..at].iter().enumerate() {
            for j in 0..NU {
                self.t.u[k][j] = from.t.u[k][j] + a * z[U + j];
            }
        }
        for (k, d) in step.s.iter().enumerate() {
            for i in 0..ROWS {
                self.s[k][i] = from.s[k][i] + a * d[i];
            }
        }
        self.read(o);
    }
}

#[derive(Clone)]
struct Step {
    z: Vec<[Real; NZ]>,
    lam: Vec<[Real; NE]>,
    s: Vec<[Real; ROWS]>,
    y: Vec<[Real; ROWS]>,
    e: Vec<Real>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    Moved(Real),
    Stuck,
    NoStep,
}

#[derive(Clone)]
pub struct Ipm {
    pub o: Ocp,
    pub mu: Real,
    /// least weight on the length of the step, in units of `REACH`
    pub hold: Real,
    now: Point,
    next: Point,
    y: Vec<[Real; ROWS]>,
    lam: Vec<[Real; NE]>,
    y_plane: Vec<Real>,
    grad: Vec<[Real; NZ]>,
    hess: Vec<[Real; NZ * NZ]>,
    stages: Vec<Stage>,
    riccati: Riccati,
    rhs: Gap,
    step: Step,
    fix: Step,
    filter: Vec<(Real, Real)>,
    first_theta: Real,
    help: Real,
    dual: Real,
    dual_scale: Real,
}

/// the time from a to b, which old stages from..to cover, as `count` stages
pub struct Cut {
    pub from: usize,
    pub to: usize,
    pub a: Real,
    pub b: Real,
    pub count: usize,
}

fn longest(v: &[[Real; ROWS]], d: &[[Real; ROWS]], tau: Real) -> Real {
    let mut a: Real = 1.0;
    for (v, d) in v.iter().zip(d) {
        for i in 0..ROWS {
            if d[i] < 0.0 {
                a = a.min(-tau * v[i] / d[i]);
            }
        }
    }
    a
}

impl Ipm {
    pub fn new(o: Ocp, t: Traj, mu: Real, slack: Real) -> Self {
        let (n, g) = (o.seg.len(), o.count.len());
        let gap = Gap { c: vec![[0.0; NE]; n], r: vec![[0.0; ROWS]; n + 1], e: vec![0.0; g] };
        let mut now = Point { t, s: vec![[1.0; ROWS]; n + 1], gap: gap.clone(), ..Default::default() };
        let mut y = vec![[0.0; ROWS]; n + 1];
        for (k, node) in o.nodes.iter().enumerate() {
            let c = o.rows(k, &now.t.x[k], &now.t.u[k.min(n - 1)], now.t.h[node.seg]);
            for i in node.rows() {
                now.s[k][i] = c[i].max(slack);
                y[k][i] = mu / now.s[k][i];
            }
        }
        now.read(&o);
        let step = Step {
            z: vec![[0.0; NZ]; n + 1],
            lam: vec![[0.0; NE]; n],
            s: vec![[0.0; ROWS]; n + 1],
            y: vec![[0.0; ROWS]; n + 1],
            e: vec![0.0; g],
        };
        Ipm {
            mu,
            hold: 0.0,
            first_theta: now.theta,
            next: now.clone(),
            now,
            y,
            lam: vec![[0.0; NE]; n],
            y_plane: vec![0.0; g],
            grad: vec![[0.0; NZ]; n + 1],
            hess: vec![[0.0; NZ * NZ]; n],
            stages: vec![Stage::ZERO; n + 1],
            riccati: Riccati::new(n, g),
            rhs: gap,
            fix: step.clone(),
            step,
            filter: Vec::with_capacity(200),
            help: 0.0,
            dual: Real::INFINITY,
            dual_scale: 1.0,
            o,
        }
    }

    pub fn traj(&self) -> &Traj {
        &self.now.t
    }

    /// Largest jump between two stages, rates and thrusts count a tenth, and the segment it is in.
    pub fn defect(&self) -> (Real, usize) {
        let mut worst = (0.0, 0);
        for (c, &seg) in self.now.gap.c.iter().zip(&self.o.seg) {
            let d = (0..NE).fold(0.0, |m: Real, i| m.max(c[i].abs() * if i < EW { 1.0 } else { 0.1 }));
            if !(d <= worst.0) {
                worst = (d, seg);
            }
        }
        worst
    }

    pub fn times(&self, out: &mut Vec<Real>) {
        out.clear();
        out.push(0.0);
        let mut now = 0.0;
        for (h, &n) in self.now.t.h.iter().zip(&self.o.count) {
            let from = now;
            out.extend((1..=n).map(|i| from + h * i as Real));
            now = from + h * n as Real;
        }
    }

    /// The same line on another mesh. Multipliers of rows and inputs go with the step length.
    pub fn remesh(&self, cuts: &[Cut], aims: Vec<Aim>, mu: Real) -> Ipm {
        let (o, old) = (&self.o, &self.now.t);
        let mut at = Vec::new();
        self.times(&mut at);
        let mut t = Traj { x: vec![old.x[0]], nodes: cuts.iter().map(|c| c.count).collect(), ..Default::default() };
        let (mut lam, mut y, mut y_plane) = (Vec::new(), Vec::new(), Vec::new());
        for c in cuts {
            let h = (c.b - c.a) / c.count as Real;
            t.h.push(h);
            let stage = |s: Real| c.from + at[c.from + 1..c.to].partition_point(|&a| a <= s);
            for j in 0..c.count {
                let from = c.a + j as Real * h;
                let to = if j + 1 < c.count { c.a + (j + 1) as Real * h } else { c.b };
                let mut u = [0.0; NU];
                for i in stage(from)..=stage(to) {
                    let part = (to.min(at[i + 1]) - from.max(at[i])).max(0.0) / h;
                    for a in 0..NU {
                        u[a] += part * old.u[i][a];
                    }
                }
                t.u.push(u);
                let i = stage(to);
                let mut x = [0.0; NX];
                step(&o.v, &o.env, &old.x[i], &old.u[i], to - at[i], o.cfg.substeps, &mut x);
                t.x.push(x);
                let i = i.max(c.from + 1).min(c.to - 1);
                let w = ((to - at[i]) / (at[i + 1] - at[i])).clamp(0.0, 1.0);
                let (a, b) = (&self.lam[i.max(c.from + 1) - 1], &self.lam[i]);
                lam.push(core::array::from_fn(|l| a[l] + w * (b[l] - a[l])));
                y.push(if j == 0 && c.a == at[c.from] {
                    self.y[c.from]
                } else {
                    let i = stage(from + 0.5 * h);
                    let mut y = self.y[i].map(|a| a * h / (at[i + 1] - at[i]));
                    y[H_LO..].fill(0.0);
                    y
                });
            }
            y_plane.push(match o.nodes[c.to].aim {
                Some(i) if c.b == at[c.to] => self.y_plane[i],
                _ => 0.0,
            });
        }
        y.push(self.y[o.seg.len()]);
        let o = Ocp::new(&o.v, &o.env, &o.cfg, o.z_min, aims, &t.nodes);
        let mut new = Ipm::new(o, t, mu, 1e-9);
        for (k, node) in new.o.nodes.iter().enumerate() {
            for i in node.rows() {
                new.y[k][i] = y[k][i];
                if y[k][i] == 0.0 && new.now.s[k][i] < 1e-3 {
                    new.now.s[k][i] = FRESH;
                }
            }
        }
        new.lam = lam;
        new.y_plane = y_plane;
        let aims = new.o.aims.clone();
        new.retarget(&aims, &self.o.env, mu);
        new
    }

    pub fn gaps(&self) -> Real {
        self.now.theta
    }

    pub fn finite(&self) -> bool {
        (self.now.theta + self.now.cost + self.now.log).is_finite()
    }

    /// The same path flown slower, as far as the weakest rotor has lost strength.
    fn stretch(&mut self, env: &Env) {
        let gain = (weakest(env) / weakest(&self.o.env)).min(1.0);
        let slow = gain.sqrt();
        let share: [Real; NU] = core::array::from_fn(|i| gain * self.o.env.eta[i] / env.eta[i]);
        let t = &mut self.now.t;
        for x in &mut t.x[1..] {
            for i in 0..3 {
                x[V + i] *= slow;
                x[W + i] *= slow;
            }
            for i in 0..NU {
                x[F + i] *= share[i];
            }
        }
        for u in &mut t.u {
            for i in 0..NU {
                u[i] *= share[i];
            }
        }
        for h in &mut t.h {
            *h /= slow;
        }
    }

    /// Other gates and conditions under the same trajectory. Rows that touch keep their multiplier, the others their
    /// slack.
    pub fn retarget(&mut self, aims: &[Aim], env: &Env, mu: Real) {
        self.o.aims.clone_from_slice(aims);
        if self.o.env != *env {
            self.stretch(env);
            self.o.env = *env;
            self.now.read_steps(&self.o);
        }
        self.mu = mu;
        self.filter.clear();
        let n = self.o.seg.len();
        for (k, node) in self.o.nodes.iter().enumerate() {
            let t = &self.now.t;
            let c = self.o.rows(k, &t.x[k], &t.u[k.min(n - 1)], t.h[node.seg]);
            for i in node.rows() {
                let (s, y) = (&mut self.now.s[k][i], &mut self.y[k][i]);
                *s = s.max(c[i]).max(1e-12);
                if *y * *s < mu {
                    if *y > *s {
                        *s = mu / *y;
                    } else {
                        *y = mu / *s;
                    }
                }
            }
        }
        self.now.read_rows(&self.o);
    }

    pub fn hold_nose(&mut self, eps_side: Real) {
        if self.o.cfg.eps_side != eps_side {
            self.o.cfg.eps_side = eps_side;
            self.now.read_rows(&self.o);
            self.filter.clear();
        }
    }

    pub fn clear_filter(&mut self) {
        self.filter.clear();
    }

    pub fn linearise(&mut self, hessian: bool) {
        let (o, t) = (&self.o, &self.now.t);
        let n = o.seg.len();
        for k in 0..n {
            let h = t.h[o.seg[k]];
            let (mut xn, mut a, mut b, mut fh) = ([0.0; NX], [0.0; NE * NE], [0.0; NE * NU], [0.0; NE]);
            step_jac(&o.v, &o.env, &t.x[k], &t.u[k], h, o.cfg.substeps, &mut xn, &mut a, &mut b, &mut fh);
            for (i, f) in self.stages[k].f.iter_mut().enumerate() {
                f[..NE].copy_from_slice(&a[i * NE..(i + 1) * NE]);
                f[H] = fh[i];
                f[U..RHS].copy_from_slice(&b[i * NU..(i + 1) * NU]);
            }
            if hessian && self.lam[k] != [0.0; NE] {
                step_hess(&o.v, &o.env, &t.x[k], &t.u[k], h, o.cfg.substeps, &self.lam[k], &mut self.hess[k]);
            }
            self.grad[k] = o.cost_grad(&t.x[k], &t.u[k]);
        }

        let (mut dual, mut sum, mut count): (Real, Real, usize) = (0.0, 0.0, NE * n);
        let mut gh = 0.0;
        for (k, node) in o.nodes.iter().enumerate() {
            let mut g = self.grad[k];
            o.pull(k, &t.x[k], &self.y[k], &mut g);
            if let Some(i) = node.aim {
                let normal = o.aims[i].normal();
                for j in 0..3 {
                    g[j] += normal[j] * self.y_plane[i];
                }
                dual = dual.max(Real::abs(gh));
                gh = 0.0;
            }
            if k > 0 {
                for i in 0..NE {
                    g[i] -= self.lam[k - 1][i];
                }
            }
            if k < n {
                for (l, f) in self.lam[k].iter().zip(&self.stages[k].f) {
                    for j in 0..NZ {
                        g[j] += l * f[j];
                    }
                }
                gh += g[H];
                dual = g[U..].iter().fold(dual, |m, a| m.max(a.abs()));
                sum += self.lam[k].iter().map(|a| a.abs()).sum::<Real>();
            }
            if k > 0 {
                dual = g[..NE].iter().fold(dual, |m, a| m.max(a.abs()));
            }
            for i in node.rows() {
                sum += self.y[k][i];
                count += 1;
            }
        }
        self.dual = dual;
        self.dual_scale = (sum / count as Real / 100.0).max(1.0);
    }

    pub fn error(&self, mu: Real) -> Real {
        let gap = &self.now.gap;
        let mut prim = gap.c.iter().flatten().chain(&gap.e).fold(0.0, |m: Real, a| m.max(a.abs()));
        let mut comp: Real = 0.0;
        for (k, node) in self.o.nodes.iter().enumerate() {
            for i in node.rows() {
                prim = prim.max(gap.r[k][i].abs());
                comp = comp.max((self.now.s[k][i] * self.y[k][i] - mu).abs());
            }
        }
        prim.max(self.dual.max(comp) / self.dual_scale)
    }

    pub fn lower(&mut self) {
        while self.mu > MU_END && self.error(self.mu) <= 10.0 * self.mu {
            self.mu = (0.2 * self.mu).min(self.mu.powf(1.5)).max(MU_END);
            self.filter.clear();
        }
    }

    pub fn advance(&mut self) -> Outcome {
        self.rhs.clone_from(&self.now.gap);
        if !self.newton() {
            return Outcome::NoStep;
        }
        core::mem::swap(&mut self.step, &mut self.fix);
        let tau = TO_BOUNDARY.max(1.0 - self.mu);
        let (theta, phi) = (self.now.theta, self.now.phi(self.mu));
        let slope = self.slope();
        let mut a = longest(&self.now.s, &self.fix.s, tau);
        let mut out = Outcome::Stuck;
        for trial in 0..TRIALS {
            if trial > 0 {
                a *= 0.5;
            }
            self.next.go(&self.now, &self.fix, a, &self.o);
            if self.good(theta, phi, a, slope) {
                out = Outcome::Moved(a);
                break;
            }
            if trial == 0 && self.next.theta >= theta {
                self.correct(a);
                if self.newton() {
                    let b = longest(&self.now.s, &self.step.s, tau);
                    self.next.go(&self.now, &self.step, b, &self.o);
                    if self.good(theta, phi, b, slope) {
                        core::mem::swap(&mut self.step, &mut self.fix);
                        a = b;
                        out = Outcome::Moved(a);
                        break;
                    }
                }
            }
        }
        core::mem::swap(&mut self.step, &mut self.fix);
        self.take(a, tau);
        out
    }

    /// second-order correction: what the full step left over, on top of the old gaps
    fn correct(&mut self, a: Real) {
        let mix = |now: Real, next: Real| a * now + next;
        let (now, next, rhs) = (&self.now.gap, &self.next.gap, &mut self.rhs);
        for (k, c) in rhs.c.iter_mut().enumerate() {
            *c = core::array::from_fn(|i| mix(now.c[k][i], next.c[k][i]));
        }
        for (k, r) in rhs.r.iter_mut().enumerate() {
            *r = core::array::from_fn(|i| mix(now.r[k][i], next.r[k][i]));
        }
        for (k, e) in rhs.e.iter_mut().enumerate() {
            *e = mix(now.e[k], next.e[k]);
        }
    }

    fn slope(&self) -> Real {
        let mut d = 0.0;
        for (k, node) in self.o.nodes.iter().enumerate() {
            if k < self.o.seg.len() {
                d += self.grad[k].iter().zip(&self.fix.z[k]).map(|(a, b)| a * b).sum::<Real>();
            }
            for i in node.rows() {
                d -= self.mu * self.fix.s[k][i] / self.now.s[k][i];
            }
        }
        d
    }

    fn good(&mut self, theta: Real, phi: Real, a: Real, slope: Real) -> bool {
        let (t1, p1) = (self.next.theta, self.next.phi(self.mu));
        if !(t1.is_finite() && p1.is_finite()) {
            return false;
        }
        if self.filter.iter().any(|&(t, p)| t1 >= (1.0 - 1e-5) * t && p1 >= p - 1e-5 * t) {
            return false;
        }
        let downhill = slope < 0.0 && a * (-slope).powf(2.3) > theta.powf(1.1);
        if downhill && theta <= 1e-4 * self.first_theta.max(1.0) {
            return p1 <= phi + 1e-4 * a * slope + 1e-9 * phi.abs();
        }
        let ok = t1 <= (1.0 - 1e-5) * theta || p1 <= phi - 1e-5 * theta;
        if ok {
            self.filter.push((theta, phi));
        }
        ok
    }

    fn take(&mut self, a: Real, tau: Real) {
        core::mem::swap(&mut self.now, &mut self.next);
        let d = &self.step;
        let ad = longest(&self.y, &d.y, tau);
        for (k, node) in self.o.nodes.iter().enumerate() {
            for i in node.rows() {
                let ideal = self.mu / self.now.s[k][i];
                self.y[k][i] = (self.y[k][i] + ad * d.y[k][i]).clamp(1e-10 * ideal, 1e10 * ideal);
            }
        }
        for (l, new) in self.lam.iter_mut().zip(&d.lam) {
            for i in 0..NE {
                l[i] += a * (new[i] - l[i]);
            }
        }
        for (y, d) in self.y_plane.iter_mut().zip(&d.e) {
            *y += a * d;
        }
    }

    fn newton(&mut self) -> bool {
        let (o, mu) = (&self.o, self.mu);
        let n = o.seg.len();
        for (k, node) in o.nodes.iter().enumerate() {
            let (s, x) = (&mut self.stages[k], &self.now.t.x[k]);
            if k < n {
                for i in 0..NZ {
                    s.m[i][..NZ].copy_from_slice(&self.hess[k][i * NZ..(i + 1) * NZ]);
                }
                for i in 0..NE {
                    s.f[i][RHS] = self.rhs.c[k][i];
                }
                o.cost_hess(x, s);
            } else {
                *s = Stage::ZERO;
            }
            let (mut sig, mut w) = ([0.0; ROWS], [0.0; ROWS]);
            for i in node.rows() {
                sig[i] = self.y[k][i] / self.now.s[k][i];
                w[i] = mu / self.now.s[k][i] - sig[i] * self.rhs.r[k][i];
            }
            o.bend(k, x, &sig, &self.y[k], s);
            let mut g = self.grad[k];
            o.pull(k, x, &w, &mut g);
            if let Some(i) = node.aim {
                let normal = o.aims[i].normal();
                for j in 0..3 {
                    g[j] += normal[j] * (self.y_plane[i] + self.rhs.e[i] / SOFT);
                }
            }
            set_rhs(s, &g);
        }

        let (mut d, mut added) = (self.hold, 0.0);
        loop {
            if d > added {
                for s in &mut self.stages {
                    for i in 0..NZ {
                        s.m[i][i] += (d - added) / (REACH[i] * REACH[i]);
                    }
                }
            }
            if self.riccati.factor(&o.seg, &self.stages) {
                break;
            }
            added = d;
            d = match (d == 0.0, self.help == 0.0) {
                (true, true) => 1e-6,
                (true, false) => (self.help / 3.0).max(1e-9),
                (false, true) => 100.0 * d,
                (false, false) => 8.0 * d,
            };
            if d > 1e6 {
                return false;
            }
        }
        if d > self.hold {
            self.help = d;
        }

        let out = &mut self.step;
        self.riccati.roll(&o.seg, &self.stages, &mut out.z, &mut out.lam);
        for (k, node) in o.nodes.iter().enumerate() {
            let slope = o.slope(k, &self.now.t.x[k], &out.z[k]);
            for i in node.rows() {
                let s = self.now.s[k][i];
                out.s[k][i] = slope[i] + self.rhs.r[k][i];
                out.y[k][i] = (mu - self.y[k][i] * out.s[k][i]) / s - self.y[k][i];
            }
            if let Some(i) = node.aim {
                let normal = o.aims[i].normal();
                let along: Real = (0..3).map(|j| normal[j] * out.z[k][j]).sum();
                out.e[i] = (along + self.rhs.e[i]) / SOFT;
            }
        }
        true
    }
}
