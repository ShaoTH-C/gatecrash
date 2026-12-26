use super::data::at_rest;
use super::riccati::{Stage, H, RHS, U};
use super::PlanCfg;
use crate::math::*;
use crate::model::{boxminus, hover};
use crate::types::*;

/// Inequality rows of a node, all of them >= 0: input low and high, rates low and high, floor, step length low and
/// high, gaps to the edges of an opening, speed through it. A ball and a bar use the first gap row.
pub const ROWS: usize = 22;
const U_HI: usize = 4;
const W_LO: usize = 8;
const W_HI: usize = 11;
const FLOOR: usize = 14;
pub const H_LO: usize = 15;
const H_HI: usize = 16;
const GAP: usize = 17;
const PASS: usize = 21;

const WORLD: Real = 1000.0;
/// compliance of the plane of an aim
pub const SOFT: Real = 1e-8;
/// m/s, scale of the gaps at an opening, and what keeps the root in them smooth
const FAST: Real = 10.0;
const STILL: Real = 0.1;

#[derive(Clone, Debug)]
pub enum Aim {
    /// through an opening of these half sizes along the first axis, a straight line keeps `gap` from its edges
    Open { p: V3, r: M3, half: [Real; 2], gap: Real },
    /// through the plane across the first axis, at least `gap` along the second from p
    Beside { p: V3, r: M3, gap: Real },
    /// the first n error states against `at` stay within r
    Ball { at: [Real; NX], n: usize, r: Real },
}

/// axis across an edge of an opening, and its side
fn edge(i: usize) -> (usize, Real) {
    (1 + i / 2, if i.is_multiple_of(2) { -1.0 } else { 1.0 })
}

fn local(p: &V3, r: &M3, x: &[Real; NX]) -> (V3, V3) {
    (mtv3(r, &[x[0] - p[0], x[1] - p[1], x[2] - p[2]]), mtv3(r, &[x[V], x[V + 1], x[V + 2]]))
}

/// ((half - side d) vx - gap |v|) / FAST for every edge, v in the plane across it, and the slope in dp and dv.
fn edges(p: &V3, r: &M3, half: &[Real; 2], gap: Real, x: &[Real; NX]) -> [(Real, [Real; 6]); 4] {
    let (d, v) = local(p, r, x);
    core::array::from_fn(|i| {
        let (a, side) = edge(i);
        let room = half[a - 1] - side * d[a];
        let speed = (v[0] * v[0] + v[a] * v[a] + STILL * STILL).sqrt();
        let (through, along) = ((room - gap * v[0] / speed) / FAST, -gap * v[a] / speed / FAST);
        let mut g = [0.0; 6];
        for j in 0..3 {
            g[j] = -side * v[0] / FAST * r[3 * j + a];
            g[EV + j] = through * r[3 * j] + along * r[3 * j + a];
        }
        ((room * v[0] - gap * speed) / FAST, g)
    })
}

impl Aim {
    pub fn gate(v: &Vehicle, g: &Gate, more: Real) -> Aim {
        match g.shape {
            GateShape::Rect { w, h } => {
                let gap = v.radius + g.margin + more;
                Aim::Open { p: g.p, r: gate_rot(g.yaw, g.pitch), half: [0.5 * w, 0.5 * h], gap }
            }
            GateShape::Ball { r } => Aim::Ball { at: hover(v, g.p, 0.0), n: 3, r: r - g.margin },
        }
    }

    pub fn end(v: &Vehicle, env: &Env, e: &End) -> Aim {
        let n = match e.rest {
            true if v.motor_tau > 0.0 => NE,
            true => EF,
            false => 3,
        };
        Aim::Ball { at: at_rest(v, env, e.p, e.yaw), n, r: e.r }
    }

    fn off(&self, x: &[Real; NX]) -> [Real; NE] {
        let mut d = [0.0; NE];
        if let Aim::Ball { at, n, .. } = self {
            boxminus(x, at, &mut d);
            d[*n..].fill(0.0);
        }
        d
    }

    pub fn open(&self, z_min: Real) -> bool {
        match self {
            Aim::Open { p, r, half, gap } => {
                let room = half.map(|a| a - gap);
                let top = p[2] + (r[7] * room[0]).abs() + (r[8] * room[1]).abs();
                room[0] > 0.0 && room[1] > 0.0 && top > z_min && norm(p) < WORLD
            }
            Aim::Beside { .. } => true,
            Aim::Ball { at, r, .. } => *r > 0.0 && at[2] + r > z_min && norm(&[at[0], at[1], at[2]]) < WORLD,
        }
    }

    pub fn plane(&self, x: &[Real; NX]) -> Real {
        match self {
            Aim::Open { p, r, .. } | Aim::Beside { p, r, .. } => (0..3).map(|i| r[3 * i] * (x[i] - p[i])).sum(),
            Aim::Ball { .. } => 0.0,
        }
    }

    pub fn normal(&self) -> V3 {
        match self {
            Aim::Open { r, .. } | Aim::Beside { r, .. } => [r[0], r[3], r[6]],
            Aim::Ball { .. } => [0.0; 3],
        }
    }

    pub fn miss(&self, x: &[Real; NX]) -> Real {
        self.plane(x).abs().max(-self.spare(x)).max(0.0)
    }

    /// m, what the gap could be wider
    pub fn spare(&self, x: &[Real; NX]) -> Real {
        match self {
            Aim::Open { p, r, half, gap } => {
                let (d, v) = local(p, r, x);
                let left = |i| {
                    let (a, side) = edge(i);
                    (half[a - 1] - side * d[a]) * v[0] / v[0].hypot(v[a]).max(STILL) - gap
                };
                (0..4).map(left).fold(Real::INFINITY, Real::min)
            }
            Aim::Beside { p, r, gap } => local(p, r, x).0[1] - gap,
            Aim::Ball { r, .. } => r - self.off(x).iter().map(|a| a * a).sum::<Real>().sqrt(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub seg: usize,
    pub aim: Option<usize>,
    on: u32,
}

impl Node {
    pub fn rows(&self) -> impl Iterator<Item = usize> {
        let on = self.on;
        (0..ROWS).filter(move |i| on >> i & 1 == 1)
    }
}

#[derive(Clone)]
pub struct Ocp {
    pub v: Vehicle,
    pub env: Env,
    pub cfg: PlanCfg,
    pub z_min: Real,
    pub aims: Vec<Aim>,
    pub nodes: Vec<Node>,
    pub seg: Vec<usize>,
    pub count: Vec<usize>,
}

impl Ocp {
    pub fn new(v: &Vehicle, env: &Env, cfg: &PlanCfg, z_min: Real, aims: Vec<Aim>, count: &[usize]) -> Self {
        let seg: Vec<usize> = count.iter().enumerate().flat_map(|(i, &n)| core::iter::repeat_n(i, n)).collect();
        let n = seg.len();
        let nodes = (0..=n)
            .map(|k| {
                let aim = if k == n || (k > 0 && seg[k] != seg[k - 1]) { Some(seg[k - 1]) } else { None };
                let mut on = 0;
                if k < n {
                    on |= (1 << W_LO) - 1;
                }
                if k > 0 {
                    on |= (1 << H_LO) - (1 << W_LO);
                }
                if k < n && (k == 0 || aim.is_some()) {
                    on |= 1 << H_LO | 1 << H_HI;
                }
                match aim.map(|i| &aims[i]) {
                    Some(Aim::Open { .. }) => on |= 0b11111 << GAP,
                    Some(_) => on |= 1 << GAP,
                    None => {}
                }
                Node { seg: seg[k.min(n - 1)], aim, on }
            })
            .collect();
        Ocp { v: v.clone(), env: *env, cfg: *cfg, z_min, aims, nodes, seg, count: count.to_vec() }
    }

    pub fn rows(&self, k: usize, x: &[Real; NX], u: &[Real; NU], h: Real) -> [Real; ROWS] {
        let mut c = [1.0; ROWS];
        let (v, on) = (&self.v, self.nodes[k].on);
        if on & 1 == 1 {
            for j in 0..NU {
                c[j] = u[j] - v.f_min;
                c[U_HI + j] = self.cfg.rho * self.env.f_max[j] - u[j];
            }
        }
        if k > 0 {
            for j in 0..3 {
                let most = self.cfg.rate_frac * v.omega_max[j];
                c[W_LO + j] = most + x[W + j];
                c[W_HI + j] = most - x[W + j];
            }
            c[FLOOR] = x[2] - self.z_min;
        }
        if on >> H_LO & 1 == 1 {
            c[H_LO] = h - self.cfg.h_min;
            c[H_HI] = self.cfg.h_max - h;
        }
        match self.nodes[k].aim.map(|i| &self.aims[i]) {
            Some(Aim::Open { p, r, half, gap }) => {
                for (c, (room, _)) in c[GAP..].iter_mut().zip(edges(p, r, half, *gap, x)) {
                    *c = room;
                }
                c[PASS] = r[0] * x[V] + r[3] * x[V + 1] + r[6] * x[V + 2] - self.cfg.v_pass;
            }
            Some(aim @ Aim::Beside { .. }) => c[GAP] = aim.spare(x),
            Some(aim @ Aim::Ball { r, .. }) => {
                c[GAP] = 0.5 * (r - aim.off(x).iter().map(|a| a * a).sum::<Real>() / r);
            }
            None => {}
        }
        c
    }

    /// C dz
    pub fn slope(&self, k: usize, x: &[Real; NX], z: &[Real; NZ]) -> [Real; ROWS] {
        let mut d = [0.0; ROWS];
        let on = self.nodes[k].on;
        if on & 1 == 1 {
            for j in 0..NU {
                d[j] = z[U + j];
                d[U_HI + j] = -z[U + j];
            }
        }
        if k > 0 {
            for j in 0..3 {
                d[W_LO + j] = z[EW + j];
                d[W_HI + j] = -z[EW + j];
            }
            d[FLOOR] = z[2];
        }
        if on >> H_LO & 1 == 1 {
            d[H_LO] = z[H];
            d[H_HI] = -z[H];
        }
        match self.nodes[k].aim.map(|i| &self.aims[i]) {
            Some(Aim::Open { p, r, half, gap }) => {
                for (d, (_, g)) in d[GAP..].iter_mut().zip(edges(p, r, half, *gap, x)) {
                    *d = g.iter().zip(z).map(|(a, b)| a * b).sum();
                }
                d[PASS] = r[0] * z[EV] + r[3] * z[EV + 1] + r[6] * z[EV + 2];
            }
            Some(Aim::Beside { r, .. }) => d[GAP] = r[1] * z[0] + r[4] * z[1] + r[7] * z[2],
            Some(aim @ Aim::Ball { r, .. }) => {
                d[GAP] = -aim.off(x).iter().zip(z).map(|(a, b)| a * b).sum::<Real>() / r;
            }
            None => {}
        }
        d
    }

    /// g -= C'w
    pub fn pull(&self, k: usize, x: &[Real; NX], w: &[Real; ROWS], g: &mut [Real; NZ]) {
        for j in 0..NU {
            g[U + j] -= w[j] - w[U_HI + j];
        }
        for j in 0..3 {
            g[EW + j] -= w[W_LO + j] - w[W_HI + j];
        }
        g[2] -= w[FLOOR];
        g[H] -= w[H_LO] - w[H_HI];
        match self.nodes[k].aim.map(|i| &self.aims[i]) {
            Some(Aim::Open { p, r, half, gap }) => {
                for (w, (_, slope)) in w[GAP..].iter().zip(edges(p, r, half, *gap, x)) {
                    for (g, d) in g.iter_mut().zip(slope) {
                        *g -= w * d;
                    }
                }
                for i in 0..3 {
                    g[EV + i] -= w[PASS] * r[3 * i];
                }
            }
            Some(Aim::Beside { r, .. }) => {
                for i in 0..3 {
                    g[i] -= w[GAP] * r[3 * i + 1];
                }
            }
            Some(aim @ Aim::Ball { r, .. }) => {
                for (g, d) in g.iter_mut().zip(aim.off(x)) {
                    *g += w[GAP] * d / r;
                }
            }
            None => {}
        }
    }

    /// Adds C' diag(sig) C and the curvature y brings in, upper triangle.
    pub fn bend(&self, k: usize, x: &[Real; NX], sig: &[Real; ROWS], y: &[Real; ROWS], s: &mut Stage) {
        let m = &mut s.m;
        for j in 0..NU {
            m[U + j][U + j] += sig[j] + sig[U_HI + j];
        }
        for j in 0..3 {
            m[EW + j][EW + j] += sig[W_LO + j] + sig[W_HI + j];
        }
        m[2][2] += sig[FLOOR];
        m[H][H] += sig[H_LO] + sig[H_HI];
        match self.nodes[k].aim.map(|i| &self.aims[i]) {
            Some(Aim::Open { p, r, half, gap }) => {
                for i in 0..3 {
                    for j in i..3 {
                        m[i][j] += r[3 * i] * r[3 * j] / SOFT;
                        m[EV + i][EV + j] += r[3 * i] * sig[PASS] * r[3 * j];
                    }
                }
                let v = local(p, r, x).1;
                for (i, (_, g)) in edges(p, r, half, *gap, x).iter().enumerate() {
                    let ((a, side), w) = (edge(i), y[GAP + i] / FAST);
                    let (vx, va) = (v[0] * v[0] + STILL * STILL, v[a] * v[a] + STILL * STILL);
                    let b = w * gap / (v[0] * v[0] + va).powf(1.5);
                    for j in 0..6 {
                        for l in j..6 {
                            m[j][l] += sig[GAP + i] * g[j] * g[l];
                        }
                    }
                    for j in 0..3 {
                        let (n, e) = (r[3 * j], r[3 * j + a]);
                        for l in 0..3 {
                            let (n2, e2) = (r[3 * l], r[3 * l + a]);
                            m[j][EV + l] += w * side * e * n2;
                            if l >= j {
                                let mixed = v[0] * v[a] * (n * e2 + e * n2);
                                m[EV + j][EV + l] += b * (va * n * n2 + vx * e * e2 - mixed);
                            }
                        }
                    }
                }
            }
            Some(Aim::Beside { r, .. }) => {
                for i in 0..3 {
                    for j in i..3 {
                        m[i][j] += r[3 * i] * r[3 * j] / SOFT + r[3 * i + 1] * sig[GAP] * r[3 * j + 1];
                    }
                }
            }
            Some(aim @ Aim::Ball { r, n, .. }) => {
                let d = aim.off(x);
                for i in 0..*n {
                    m[i][i] += y[GAP] / r;
                    for j in i..*n {
                        m[i][j] += sig[GAP] * d[i] * d[j] / (r * r);
                    }
                }
            }
            None => {}
        }
    }

    /// Speed sideways and speed backwards, each with its slope in dv and dth.
    fn slip(x: &[Real; NX]) -> [(Real, [Real; 6]); 2] {
        let r = rotmat(&[x[Q], x[Q + 1], x[Q + 2], x[Q + 3]]);
        let b = mtv3(&r, &[x[V], x[V + 1], x[V + 2]]);
        let side = (b[1], [r[1], r[4], r[7], b[2], 0.0, -b[0]]);
        let back = if b[0] < 0.0 { (b[0], [r[0], r[3], r[6], 0.0, -b[2], b[1]]) } else { (0.0, [0.0; 6]) };
        [side, back]
    }

    pub fn cost(&self, x: &[Real; NX], u: &[Real; NU]) -> Real {
        let gap: Real = (0..NU).map(|j| (u[j] - x[F + j]) * (u[j] - x[F + j])).sum();
        let mut c = self.cfg.eps_r * gap;
        if self.cfg.eps_side > 0.0 {
            c += self.cfg.eps_side * Self::slip(x).iter().map(|(s, _)| s * s).sum::<Real>();
        }
        c
    }

    pub fn cost_grad(&self, x: &[Real; NX], u: &[Real; NU]) -> [Real; NZ] {
        let mut g = [0.0; NZ];
        g[H] = 1.0;
        for j in 0..NU {
            let d = 2.0 * self.cfg.eps_r * (u[j] - x[F + j]);
            g[U + j] = d;
            g[EF + j] = -d;
        }
        if self.cfg.eps_side > 0.0 {
            for (s, d) in Self::slip(x) {
                for j in 0..6 {
                    g[EV + j] += 2.0 * self.cfg.eps_side * s * d[j];
                }
            }
        }
        g
    }

    pub fn cost_hess(&self, x: &[Real; NX], s: &mut Stage) {
        let e = 2.0 * self.cfg.eps_r;
        for j in 0..NU {
            s.m[EF + j][EF + j] += e;
            s.m[U + j][U + j] += e;
            s.m[EF + j][U + j] -= e;
        }
        if self.cfg.eps_side > 0.0 {
            let r = rotmat(&[x[Q], x[Q + 1], x[Q + 2], x[Q + 3]]);
            let b = mtv3(&r, &[x[V], x[V + 1], x[V + 2]]);
            for (a, (c, d)) in [1, 0].into_iter().zip(Self::slip(x)) {
                for i in 0..6 {
                    for j in i..6 {
                        s.m[EV + i][EV + j] += 2.0 * self.cfg.eps_side * d[i] * d[j];
                    }
                }
                let w = 2.0 * self.cfg.eps_side * c;
                let (n, l) = ((a + 1) % 3, (a + 2) % 3);
                for i in 0..3 {
                    s.m[EV + i][ETH + n] -= w * r[3 * i + l];
                    s.m[EV + i][ETH + l] += w * r[3 * i + n];
                    for j in i..3 {
                        let mixed = if i == a { b[j] } else { 0.0 } + if j == a { b[i] } else { 0.0 };
                        s.m[ETH + i][ETH + j] += w * (0.5 * mixed - if i == j { b[a] } else { 0.0 });
                    }
                }
            }
        }
    }

    pub fn total(&self, h: &[Real]) -> Real {
        h.iter().zip(&self.count).map(|(h, &n)| h * n as Real).sum()
    }
}

pub fn set_rhs(s: &mut Stage, g: &[Real; NZ]) {
    for i in 0..NZ {
        s.m[i][RHS] = g[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::boxplus;
    use crate::presets::kingfisher;

    #[test]
    fn rows_and_cost_match_their_slopes() {
        let v = kingfisher();
        let gate = |shape| Gate { p: [1.0, 2.0, 3.0], yaw: 0.7, pitch: 0.2, shape, margin: 0.1 };
        let end = End { p: [1.5, 2.0, 2.0], yaw: 0.3, r: 0.4, rest: true };
        let aims = vec![
            Aim::gate(&v, &gate(GateShape::Rect { w: 2.0, h: 1.5 }), 0.05),
            Aim::gate(&v, &gate(GateShape::Ball { r: 0.3 }), 0.0),
            Aim::end(&v, &Env::nominal(&v), &end),
            Aim::Beside { p: [1.0, 2.0, 3.0], r: gate_rot(0.7, 0.2), gap: 0.5 },
        ];
        let cfg = PlanCfg { eps_side: 0.01, eps_r: 0.02, ..Default::default() };
        let o = Ocp::new(&v, &Env::nominal(&v), &cfg, 0.3, aims, &[1, 1, 1, 1]);
        let mut r = Rng::new(2);
        for trial in 0..60 {
            let k = trial % 5;
            let mut x = hover(&v, [1.2, 2.2, 2.4], 0.3);
            let far = if k == 3 { 0.05 } else { 1.0 };
            let d: [Real; NE] = core::array::from_fn(|_| far * r.normal());
            let at = x;
            boxplus(&at, &d, &mut x);
            let u: [Real; NU] = core::array::from_fn(|_| r.range(1.0, 5.0));
            let z: [Real; NZ] = core::array::from_fn(|_| r.normal());
            let w: [Real; ROWS] = core::array::from_fn(|_| r.uniform());
            let shifted = |e: Real| {
                let mut y = [0.0; NX];
                boxplus(&x, &core::array::from_fn(|i| e * z[i]), &mut y);
                (y, core::array::from_fn(|i| u[i] + e * z[U + i]), 0.04 + e * z[H])
            };
            let e = 1e-6;
            let ((xa, ua, ha), (xb, ub, hb)) = (shifted(e), shifted(-e));
            let (a, b) = (o.rows(k, &xa, &ua, ha), o.rows(k, &xb, &ub, hb));
            let s = o.slope(k, &x, &z);
            for i in 0..ROWS {
                assert!((s[i] - (a[i] - b[i]) / (2.0 * e)).abs() < 1e-6, "node {k} row {i}");
            }
            let on: Vec<usize> = o.nodes[k].rows().collect();
            let mut g = [0.0; NZ];
            let w: [Real; ROWS] = core::array::from_fn(|i| if on.contains(&i) { w[i] } else { 0.0 });
            o.pull(k, &x, &w, &mut g);
            let (left, right): (Real, Real) =
                (g.iter().zip(&z).map(|(a, b)| a * b).sum(), (0..ROWS).map(|i| w[i] * s[i]).sum());
            assert!((left + right).abs() < 1e-9, "node {k}: {left} {right}");

            let mut g = o.cost_grad(&x, &u);
            g[H] = 0.0;
            let slope: Real = g.iter().zip(&z).map(|(a, b)| a * b).sum();
            assert!((slope - (o.cost(&xa, &ua) - o.cost(&xb, &ub)) / (2.0 * e)).abs() < 1e-6);

            let square = |m: &Stage| {
                let full = |i: usize, j: usize| m.m[i.min(j)][i.max(j)];
                (0..NZ).map(|i| (0..NZ).map(|j| z[i] * full(i, j) * z[j]).sum::<Real>()).sum::<Real>()
            };
            let mut m = Stage::ZERO;
            o.cost_hess(&x, &mut m);
            let bend = square(&m);
            let e = 1e-3;
            let ((xa, ua, ha), (xb, ub, hb)) = (shifted(e), shifted(-e));
            let fd = (o.cost(&xa, &ua) + o.cost(&xb, &ub) - 2.0 * o.cost(&x, &u)) / (e * e);
            assert!((bend - fd).abs() < 1e-4 * (1.0 + fd.abs()), "node {k}: {bend} {fd}");
            if k == 3 {
                continue;
            }

            let mut m = Stage::ZERO;
            o.bend(k, &x, &[0.0; ROWS], &w, &mut m);
            let plane = o.nodes[k].aim.map_or(0.0, |i| dot(&o.aims[i].normal(), &[z[0], z[1], z[2]]));
            let bend = square(&m) - plane * plane / SOFT;
            let sum = |c: [Real; ROWS]| (0..ROWS).map(|i| w[i] * c[i]).sum::<Real>();
            let ends = sum(o.rows(k, &xa, &ua, ha)) + sum(o.rows(k, &xb, &ub, hb));
            let fd = (2.0 * sum(o.rows(k, &x, &u, 0.04)) - ends) / (e * e);
            assert!((bend - fd).abs() < 1e-3 * (1.0 + fd.abs()), "node {k}: rows bend by {bend}, {fd}");
        }
    }
}
