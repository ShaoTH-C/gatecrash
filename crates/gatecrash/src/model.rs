use crate::math::*;
use crate::types::*;

/// p, v, q, w; the thrusts are known in closed form
pub(crate) type Body = [Real; F];

/// offset, six times the weight
const STAGES: [(Real, Real); 4] = [(0.0, 1.0), (0.5, 2.0), (0.5, 2.0), (1.0, 1.0)];

fn quat(y: &[Real]) -> Quat {
    [y[Q], y[Q + 1], y[Q + 2], y[Q + 3]]
}

fn rates(y: &[Real]) -> V3 {
    [y[W], y[W + 1], y[W + 2]]
}

/// `rotors` turns air velocity and rates, both in body axes, into thrust and torque.
pub(crate) fn rigid(v: &Vehicle, wind: &V3, acc: &V3, y: &Body, rotors: impl Fn(&V3, &V3) -> (Real, V3)) -> Body {
    let (q, w) = (quat(y), rates(y));
    let r = rotmat(&q);
    let b = mtv3(&r, &[y[V] - wind[0], y[V + 1] - wind[1], y[V + 2] - wind[2]]);
    let (t, m) = rotors(&b, &w);
    let a = mv3(&r, &[-v.drag[0] * b[0], -v.drag[1] * b[1], t / v.mass - v.drag[2] * b[2]]);
    let j = &v.inertia;
    [
        y[V],
        y[V + 1],
        y[V + 2],
        a[0] + acc[0],
        a[1] + acc[1],
        a[2] + acc[2] - G,
        0.5 * (-q[1] * w[0] - q[2] * w[1] - q[3] * w[2]),
        0.5 * (q[0] * w[0] + q[2] * w[2] - q[3] * w[1]),
        0.5 * (q[0] * w[1] - q[1] * w[2] + q[3] * w[0]),
        0.5 * (q[0] * w[2] + q[1] * w[1] - q[2] * w[0]),
        (m[0] - (j[2] - j[1]) * w[1] * w[2]) / j[0],
        (m[1] - (j[0] - j[2]) * w[2] * w[0]) / j[1],
        (m[2] - (j[1] - j[0]) * w[0] * w[1]) / j[2],
    ]
}

pub(crate) fn rk4(y: &Body, dt: Real, f: impl Fn(&Body, Real) -> Body) -> Body {
    let (mut k, mut sum) = ([0.0; F], [0.0; F]);
    for (c, weight) in STAGES {
        let mut s = *y;
        for i in 0..F {
            s[i] += c * dt * k[i];
        }
        k = f(&s, c);
        for i in 0..F {
            sum[i] += weight * k[i];
        }
    }
    let mut n = *y;
    for i in 0..F {
        n[i] += dt / 6.0 * sum[i];
    }
    let q = qnormalize(&quat(&n));
    n[Q..W].copy_from_slice(&q);
    n
}

fn arm(v: &Vehicle, i: usize) -> [Real; 4] {
    [1.0, v.rotor_xy[i][1], -v.rotor_xy[i][0], v.kappa * v.spin[i]]
}

fn wrench(v: &Vehicle, eta: &[Real; 4], f: &[Real]) -> [Real; 4] {
    let mut s = [0.0; 4];
    for i in 0..4 {
        let a = arm(v, i);
        for j in 0..4 {
            s[j] += a[j] * eta[i] * f[i];
        }
    }
    s
}

fn inflow(v: &Vehicle) -> Real {
    if v.v_pitch > 0.0 {
        1.0 / v.v_pitch
    } else {
        0.0
    }
}

pub(crate) fn decay(v: &Vehicle, t: Real) -> Real {
    if v.motor_tau > 0.0 {
        (-t / v.motor_tau).exp()
    } else {
        0.0
    }
}

fn rate(v: &Vehicle, e: &Env, y: &Body, s: &[Real; 4]) -> Body {
    rigid(v, &e.wind, &e.d_acc, y, |b, _| {
        let l = 1.0 - b[2] * inflow(v);
        (l * s[0], [l * s[1], l * s[2], l * s[3]])
    })
}

fn blend(s0: &[Real; 4], su: &[Real; 4], d: Real) -> [Real; 4] {
    core::array::from_fn(|i| su[i] + (s0[i] - su[i]) * d)
}

fn body(x: &[Real; NX]) -> Body {
    core::array::from_fn(|i| x[i])
}

pub fn deriv(v: &Vehicle, e: &Env, x: &[Real; NX], u: &[Real; NU], dx: &mut [Real; NE]) {
    let lag = v.motor_tau > 0.0;
    let k = rate(v, e, &body(x), &wrench(v, &e.eta, if lag { &x[F..] } else { u }));
    dx[..ETH].copy_from_slice(&k[..Q]);
    dx[ETH..EW].copy_from_slice(&x[W..F]);
    dx[EW..EF].copy_from_slice(&k[W..]);
    for i in 0..4 {
        dx[EF + i] = if lag { (u[i] - x[F + i]) / v.motor_tau } else { 0.0 };
    }
}

pub fn step(v: &Vehicle, e: &Env, x: &[Real; NX], u: &[Real; NU], h: Real, substeps: u32, xn: &mut [Real; NX]) {
    let (s0, su) = (wrench(v, &e.eta, &x[F..]), wrench(v, &e.eta, u));
    let dt = h / substeps as Real;
    let mut y = body(x);
    for n in 0..substeps {
        y = rk4(&y, dt, |y, c| rate(v, e, y, &blend(&s0, &su, decay(v, (n as Real + c) * dt))));
    }
    xn[..F].copy_from_slice(&y);
    let d = decay(v, h);
    for i in 0..4 {
        xn[F + i] = u[i] + (x[F + i] - u[i]) * d;
    }
}

// Columns of the sensitivity: dv 3, dth 3, dw 3, then thrust and torques that die out with the lag,
// thrust and torques that build up with it, h. Nothing depends on the position.
const DYING: usize = 9;
const RISING: usize = 13;
const DH: usize = 17;
const COLS: usize = 18;
type Row = [Real; COLS];
type Sens = [Row; F];
type Half = [Row; COLS];

fn axpy(y: &mut Row, k: Real, x: &Row) {
    for j in 0..COLS {
        y[j] += k * x[j];
    }
}

fn combine<const R: usize>(y: &mut Row, k: &[Real; R], rows: &[&Row; R]) {
    let mut sum = *y;
    for i in 0..R {
        for j in 0..COLS {
            sum[j] += k[i] * rows[i][j];
        }
    }
    *y = sum;
}

/// m += a' b
fn product<const R: usize>(m: &mut Half, a: &[&Row; R], b: &[&Row; R]) {
    for i in 0..COLS {
        combine(&mut m[i], &a.map(|row| row[i]), b);
    }
}

fn dot4(a: &Quat, b: &Quat) -> Real {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// d(R(q) a)/dq, 3x4
fn drot(q: &Quat, a: &V3) -> [Real; 12] {
    let u = [q[1], q[2], q[3]];
    let (c, d, s) = (cross(&u, a), dot(&u, a), skew(a));
    let mut m = [0.0; 12];
    for i in 0..3 {
        m[4 * i] = 2.0 * c[i];
        for j in 0..3 {
            m[4 * i + 1 + j] = 2.0 * (u[i] * a[j] - 2.0 * a[i] * u[j] - q[0] * s[3 * i + j]);
        }
        m[4 * i + 1 + i] += 2.0 * d;
    }
    m
}

fn drot_t(q: &Quat, a: &V3) -> [Real; 12] {
    let mut m = drot(&qconj(q), a);
    for i in 0..3 {
        for j in 1..4 {
            m[4 * i + j] = -m[4 * i + j];
        }
    }
    m
}

/// d2(c . R(q) a)/dq2, 4x4
fn rot_quad(c: &V3, a: &V3) -> [Real; 16] {
    let (d, s) = (dot(c, a), cross(a, c));
    let mut m = [0.0; 16];
    for i in 0..3 {
        m[1 + i] = 2.0 * s[i];
        m[4 * (1 + i)] = 2.0 * s[i];
        for j in 0..3 {
            m[4 * (1 + i) + 1 + j] = 2.0 * (c[i] * a[j] + c[j] * a[i]);
        }
        m[5 * (1 + i)] -= 4.0 * d;
    }
    m
}

/// `wr` is the wrench without inflow loss, `wh` its derivative with respect to h
fn rate_lin(v: &Vehicle, e: &Env, y: &Body, wr: &[Real; 4], left: Real, wh: &[Real; 4], s: &Sens, k: &mut Sens) {
    let (q, w) = (quat(y), rates(y));
    let r = rotmat(&q);
    let air = [y[V] - e.wind[0], y[V + 1] - e.wind[1], y[V + 2] - e.wind[2]];
    let b = mtv3(&r, &air);
    let (iv, t) = (inflow(v), wr[0] / v.mass);
    let slope = [-v.drag[0], -v.drag[1], -v.drag[2] - t * iv];
    let a = [slope[0] * b[0], slope[1] * b[1], slope[2] * b[2] + t];

    let bq = drot_t(&q, &air);
    let mut vq = drot(&q, &a);
    let mut vv = [0.0; 9];
    for i in 0..3 {
        for l in 0..3 {
            let g = r[3 * i + l] * slope[l];
            for j in 0..3 {
                vv[3 * i + j] += g * r[3 * j + l];
            }
            for j in 0..4 {
                vq[4 * i + j] += g * bq[4 * l + j];
            }
        }
    }
    let j = &v.inertia;
    let c = [(j[1] - j[2]) / j[0], (j[2] - j[0]) / j[1], (j[0] - j[1]) / j[2]];
    let l = [-iv * wr[1] / j[0], -iv * wr[2] / j[1], -iv * wr[3] / j[2]];
    let hq = [0.5 * q[0], 0.5 * q[1], 0.5 * q[2], 0.5 * q[3]];
    let hw = [0.5 * w[0], 0.5 * w[1], 0.5 * w[2]];

    for n in 0..COLS {
        let dv = [s[V][n], s[V + 1][n], s[V + 2][n]];
        let dq = [s[Q][n], s[Q + 1][n], s[Q + 2][n], s[Q + 3][n]];
        let dw = [s[W][n], s[W + 1][n], s[W + 2][n]];
        let up = r[2] * dv[0]
            + r[5] * dv[1]
            + r[8] * dv[2]
            + bq[8] * dq[0]
            + bq[9] * dq[1]
            + bq[10] * dq[2]
            + bq[11] * dq[3];
        for i in 0..3 {
            k[P + i][n] = dv[i];
            k[V + i][n] = vv[3 * i] * dv[0]
                + vv[3 * i + 1] * dv[1]
                + vv[3 * i + 2] * dv[2]
                + vq[4 * i] * dq[0]
                + vq[4 * i + 1] * dq[1]
                + vq[4 * i + 2] * dq[2]
                + vq[4 * i + 3] * dq[3];
        }
        k[Q][n] = -hw[0] * dq[1] - hw[1] * dq[2] - hw[2] * dq[3] - hq[1] * dw[0] - hq[2] * dw[1] - hq[3] * dw[2];
        k[Q + 1][n] = hw[0] * dq[0] + hw[2] * dq[2] - hw[1] * dq[3] + hq[0] * dw[0] + hq[2] * dw[2] - hq[3] * dw[1];
        k[Q + 2][n] = hw[1] * dq[0] - hw[2] * dq[1] + hw[0] * dq[3] + hq[0] * dw[1] - hq[1] * dw[2] + hq[3] * dw[0];
        k[Q + 3][n] = hw[2] * dq[0] + hw[1] * dq[1] - hw[0] * dq[2] + hq[0] * dw[2] + hq[1] * dw[1] - hq[2] * dw[0];
        k[W][n] = c[0] * (w[1] * dw[2] + w[2] * dw[1]) + l[0] * up;
        k[W + 1][n] = c[1] * (w[2] * dw[0] + w[0] * dw[2]) + l[1] * up;
        k[W + 2][n] = c[2] * (w[0] * dw[1] + w[1] * dw[0]) + l[2] * up;
    }
    let lam = 1.0 - iv * b[2];
    for i in 0..3 {
        let (gv, gw) = (lam * r[3 * i + 2] / v.mass, lam / j[i]);
        k[V + i][DYING] += gv * left;
        k[V + i][RISING] += gv * (1.0 - left);
        k[V + i][DH] += gv * wh[0];
        k[W + i][DYING + 1 + i] += gw * left;
        k[W + i][RISING + 1 + i] += gw * (1.0 - left);
        k[W + i][DH] += gw * wh[1 + i];
    }
}

fn normalise(y: &mut Body, d: &mut Sens) -> (Real, Row) {
    let raw = quat(y);
    let q = qnormalize(&raw);
    let len = dot4(&q, &raw);
    y[Q..W].copy_from_slice(&q);
    let mut along = [0.0; COLS];
    for j in 0..COLS {
        along[j] = q[0] * d[Q][j] + q[1] * d[Q + 1][j] + q[2] * d[Q + 2][j] + q[3] * d[Q + 3][j];
        for i in 0..4 {
            d[Q + i][j] = (d[Q + i][j] - q[i] * along[j]) / len;
        }
    }
    (len, along)
}

#[derive(Clone, Copy)]
struct Stage {
    offset: Real,
    y: Body,
    dy: Sens,
    wr: [Real; 4],
    /// share of the old thrust, with two derivatives in h
    left: [Real; 3],
}

const BLANK: Stage = Stage { offset: 0.0, y: [0.0; F], dy: [[0.0; COLS]; F], wr: [0.0; 4], left: [0.0; 3] };

struct Sweep<'a> {
    v: &'a Vehicle,
    e: &'a Env,
    s0: [Real; 4],
    su: [Real; 4],
    h: Real,
    substeps: u32,
}

impl<'a> Sweep<'a> {
    fn new(v: &'a Vehicle, e: &'a Env, x: &[Real; NX], u: &[Real; NU], h: Real, substeps: u32) -> Self {
        Sweep { v, e, s0: wrench(v, &e.eta, &x[F..]), su: wrench(v, &e.eta, u), h, substeps }
    }

    fn start(&self, x: &[Real; NX]) -> (Body, Sens) {
        let mut d = [[0.0; COLS]; F];
        for i in 0..3 {
            d[V + i][i] = 1.0;
            d[W + i][6 + i] = 1.0;
            let mut turn = [0.0; 4];
            turn[1 + i] = 0.5;
            let dq = qmul(&quat(x), &turn);
            for j in 0..4 {
                d[Q + j][3 + i] = dq[j];
            }
        }
        (body(x), d)
    }

    /// Leaves the quaternion unnormalised. `stages` has room for four, or for one if nobody looks back.
    fn advance(&self, n: u32, y: &mut Body, d: &mut Sens, stages: &mut [Stage]) {
        let (v, room) = (self.v, stages.len());
        let (dt, dt_dh) = (self.h / self.substeps as Real, 1.0 / self.substeps as Real);
        let (mut k, mut sum) = ([0.0; F], [0.0; F]);
        let (mut dk, mut dsum) = ([[0.0; COLS]; F], [[0.0; COLS]; F]);
        for (at, (c, weight)) in STAGES.into_iter().enumerate() {
            let s = &mut stages[at % room];
            s.offset = c;
            for i in 0..F {
                s.y[i] = y[i] + c * dt * k[i];
                for j in 0..COLS {
                    s.dy[i][j] = d[i][j] + c * dt * dk[i][j];
                }
                s.dy[i][DH] += c * dt_dh * k[i];
            }
            let t = (n as Real + c) * dt;
            let slope = if v.motor_tau > 0.0 { -t / self.h / v.motor_tau } else { 0.0 };
            let left = decay(v, t);
            s.left = [left, slope * left, slope * slope * left];
            s.wr = blend(&self.s0, &self.su, left);
            let wh = core::array::from_fn(|i| s.left[1] * (self.s0[i] - self.su[i]));
            k = rate(v, self.e, &s.y, &s.wr);
            rate_lin(v, self.e, &s.y, &s.wr, left, &wh, &s.dy, &mut dk);
            for i in 0..F {
                sum[i] += weight * k[i];
                axpy(&mut dsum[i], weight, &dk[i]);
            }
        }
        for i in 0..F {
            y[i] += dt / 6.0 * sum[i];
            axpy(&mut d[i], dt / 6.0, &dsum[i]);
            d[i][DH] += dt_dh / 6.0 * sum[i];
        }
    }

    fn lift(&self, row: &Row) -> [Real; NZ] {
        let mut z = [0.0; NZ];
        z[EV..EF].copy_from_slice(&row[..DYING]);
        z[NE] = row[DH];
        for r in 0..4 {
            let g = arm(self.v, r);
            for j in 0..4 {
                z[EF + r] += self.e.eta[r] * g[j] * row[DYING + j];
                z[NE + 1 + r] += self.e.eta[r] * g[j] * row[RISING + j];
            }
        }
        z
    }

    fn push(&self, left: &[Real; 3], i: usize, k: Real, row: &mut Row) {
        row[DYING + i] += k * left[0];
        row[RISING + i] += k * (1.0 - left[0]);
        row[DH] += k * left[1] * (self.s0[i] - self.su[i]);
    }

    /// Adjoint of the state at the start of substep n. `half` + its transpose is the second derivative of lam . end.
    fn second(&self, n: u32, mut y: Body, mut d: Sens, lam: &[Real; NE], half: &mut Half) -> Body {
        let mut stages = [BLANK; 4];
        self.advance(n, &mut y, &mut d, &mut stages);
        let (len, along) = normalise(&mut y, &mut d);
        let q = quat(&y);
        let mut c = if n + 1 < self.substeps {
            self.second(n + 1, y, d, lam, half)
        } else {
            let turn = qmul(&q, &[0.0, 2.0 * lam[ETH], 2.0 * lam[ETH + 1], 2.0 * lam[ETH + 2]]);
            let mut c = [0.0; F];
            c[..Q].copy_from_slice(&lam[..ETH]);
            c[Q..W].copy_from_slice(&turn);
            c[W..].copy_from_slice(&lam[EW..EF]);
            c
        };

        // q / |q| bends by -dq dq' (c . q), left to the first stage of the next substep, and this
        let cq = quat(&c);
        let mut row = [0.0; COLS];
        combine(&mut row, &cq.map(|c| -c / len), &[&d[Q], &d[Q + 1], &d[Q + 2], &d[Q + 3]]);
        product(half, &[&along], &[&row]);
        let radial = dot4(&q, &cq);
        for i in 0..4 {
            c[Q + i] = (cq[i] - radial * q[i]) / len;
        }

        let (end, mut g, mut ahead) = (c, [0.0; F], 0.0);
        for (stage, (_, weight)) in stages.iter().zip(STAGES).rev() {
            let dt = self.h / self.substeps as Real;
            let a = core::array::from_fn(|i| dt * (weight / 6.0 * end[i] + ahead * g[i]));
            g = self.bend(stage, &a, &mut c, half);
            ahead = stage.offset;
        }
        c
    }

    /// Gradient of a . rate in the state, also added to `c`; the second derivative goes to `half`.
    fn bend(&self, s: &Stage, a: &Body, c: &mut Body, half: &mut Half) -> Body {
        let (v, e) = (self.v, self.e);
        let (q, w, aq) = (quat(&s.y), rates(&s.y), quat(a));
        let r = rotmat(&q);
        let air = [s.y[V] - e.wind[0], s.y[V + 1] - e.wind[1], s.y[V + 2] - e.wind[2]];
        let force = [a[V], a[V + 1], a[V + 2]];
        let turn = [a[W] / v.inertia[0], a[W + 1] / v.inertia[1], a[W + 2] / v.inertia[2]];
        let (b, g) = (mtv3(&r, &air), mtv3(&r, &force));
        let (iv, t) = (inflow(v), s.wr[0] / v.mass);
        let lam = 1.0 - iv * b[2];

        // phi = force . R acc(b) + ..., acc and beta are its derivatives in g = R' force and b = R' air
        let acc = [-v.drag[0] * b[0], -v.drag[1] * b[1], lam * t - v.drag[2] * b[2]];
        let slope = [-v.drag[0], -v.drag[1], -v.drag[2] - iv * t];
        let torque = turn[0] * s.wr[1] + turn[1] * s.wr[2] + turn[2] * s.wr[3];
        let beta = [slope[0] * g[0], slope[1] * g[1], slope[2] * g[2] - iv * torque];
        let (gq, bq, vq) = (drot_t(&q, &force), drot_t(&q, &air), drot(&q, &beta));
        let gw = [lam * g[2] / v.mass, lam * turn[0], lam * turn[1], lam * turn[2]];
        let spin = [
            (v.inertia[1] - v.inertia[2]) * turn[0],
            (v.inertia[2] - v.inertia[0]) * turn[1],
            (v.inertia[0] - v.inertia[1]) * turn[2],
        ];

        let mut grad = [0.0; F];
        let (vb, wq, qw) = (mv3(&r, &beta), qmul(&qconj(&q), &aq), qmul(&aq, &[0.0, -w[0], -w[1], -w[2]]));
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            grad[V + i] = a[P + i] + vb[i];
            grad[W + i] = 0.5 * wq[1 + i] + spin[j] * w[k] + spin[k] * w[j];
        }
        for i in 0..4 {
            grad[Q + i] = 0.5 * qw[i];
            for l in 0..3 {
                grad[Q + i] += acc[l] * gq[4 * l + i] + beta[l] * bq[4 * l + i];
            }
        }

        for i in 0..F {
            c[i] += grad[i];
        }
        let start = if s.offset == 0.0 { 0.5 * dot4(&quat(c), &q) } else { 0.0 };

        let rows: [&Row; F - V] = core::array::from_fn(|i| &s.dy[V + i]);
        let mut along = [0.0; COLS];
        combine(&mut along, &core::array::from_fn(|i| grad[V + i]), &rows);
        for i in 0..4 {
            self.push(&s.left, i, gw[i], &mut along);
            let gap = self.s0[i] - self.su[i];
            half[DH][DYING + i] += gw[i] * s.left[1];
            half[DH][RISING + i] -= gw[i] * s.left[1];
            half[DH][DH] += 0.5 * gw[i] * gap * s.left[2];
        }
        axpy(&mut half[DH], 1.0 / self.h, &along);

        let (mg, mb) = (rot_quad(&force, &acc), rot_quad(&air, &beta));
        let half_a = [0.5 * a[Q], 0.5 * a[Q + 1], 0.5 * a[Q + 2], 0.5 * a[Q + 3]];
        let mix = [
            [half_a[1], half_a[2], half_a[3]],
            [-half_a[0], half_a[3], -half_a[2]],
            [-half_a[3], -half_a[0], half_a[1]],
            [half_a[2], -half_a[1], -half_a[0]],
        ];
        let mut left = [[0.0; COLS]; 6];
        for i in 0..4 {
            let k = [slope[0] * gq[i], slope[1] * gq[4 + i], slope[2] * gq[8 + i]];
            let mut m = [0.0; F - V];
            for j in 0..3 {
                m[j] = vq[4 * j + i] + k[0] * r[3 * j] + k[1] * r[3 * j + 1] + k[2] * r[3 * j + 2];
                m[7 + j] = mix[i][j];
            }
            for j in 0..4 {
                m[3 + j] = 0.5 * (mg[4 * i + j] + mb[4 * i + j]) + k[0] * bq[j] + k[1] * bq[4 + j] + k[2] * bq[8 + j];
            }
            m[3 + i] -= start;
            combine(&mut left[i], &m, &rows);
            self.push(&s.left, 0, lam / v.mass * gq[8 + i], &mut left[i]);
        }
        combine(&mut left[4], &[spin[2], spin[1]], &[rows[8], rows[9]]);
        combine(&mut left[5], &[spin[0]], &[rows[9]]);
        let [l0, l1, l2, l3, l4, l5] = &left;
        product(half, &[rows[3], rows[4], rows[5], rows[6], rows[7], rows[8]], &[l0, l1, l2, l3, l4, l5]);

        if iv > 0.0 {
            let (mut up, mut row) = ([0.0; COLS], [0.0; COLS]);
            combine(&mut up, &[r[2], r[5], r[8], bq[8], bq[9], bq[10], bq[11]], &core::array::from_fn(|i| rows[i]));
            for (i, k) in [g[2] / v.mass, turn[0], turn[1], turn[2]].into_iter().enumerate() {
                self.push(&s.left, i, -iv * k, &mut row);
            }
            for i in DYING..COLS {
                axpy(&mut half[i], row[i], &up);
            }
        }
        grad
    }
}

pub fn step_jac(
    v: &Vehicle,
    e: &Env,
    x: &[Real; NX],
    u: &[Real; NU],
    h: Real,
    substeps: u32,
    xn: &mut [Real; NX],
    a: &mut [Real; NE * NE],
    b: &mut [Real; NE * NU],
    fh: &mut [Real; NE],
) {
    let sweep = Sweep::new(v, e, x, u, h, substeps);
    let (mut y, mut d) = sweep.start(x);
    for n in 0..substeps {
        sweep.advance(n, &mut y, &mut d, &mut [BLANK]);
        normalise(&mut y, &mut d);
    }
    xn[..F].copy_from_slice(&y);

    let q = quat(&y);
    let mut t = [[0.0; COLS]; EF];
    t[..ETH].copy_from_slice(&d[..Q]);
    t[EW..].copy_from_slice(&d[W..]);
    for j in 0..COLS {
        let dq = qmul(&qconj(&q), &[d[Q][j], d[Q + 1][j], d[Q + 2][j], d[Q + 3][j]]);
        for i in 0..3 {
            t[ETH + i][j] = 2.0 * dq[1 + i];
        }
    }

    a.fill(0.0);
    b.fill(0.0);
    for i in 0..EF {
        let z = sweep.lift(&t[i]);
        a[i * NE..(i + 1) * NE].copy_from_slice(&z[..NE]);
        b[i * NU..(i + 1) * NU].copy_from_slice(&z[NE + 1..]);
        fh[i] = z[NE];
    }
    for i in 0..3 {
        a[i * NE + i] = 1.0;
    }
    let left = decay(v, h);
    for r in 0..4 {
        xn[F + r] = u[r] + (x[F + r] - u[r]) * left;
        a[(EF + r) * NE + EF + r] = left;
        b[(EF + r) * NU + r] = 1.0 - left;
        fh[EF + r] = if v.motor_tau > 0.0 { (u[r] - xn[F + r]) / v.motor_tau } else { 0.0 };
    }
}

/// Second derivative of lam . (step(x [+] dx, u + du, h + dh) [-] step(x, u, h)) at zero, order dx, dh, du.
pub fn step_hess(
    v: &Vehicle,
    e: &Env,
    x: &[Real; NX],
    u: &[Real; NU],
    h: Real,
    substeps: u32,
    lam: &[Real; NE],
    hess: &mut [Real; NZ * NZ],
) {
    let sweep = Sweep::new(v, e, x, u, h, substeps);
    let (y, d) = sweep.start(x);
    let mut half = [[0.0; COLS]; COLS];
    sweep.second(0, y, d, lam, &mut half);

    hess.fill(0.0);
    let half = half.map(|row| sweep.lift(&row));
    for j in 0..NZ {
        let column = sweep.lift(&core::array::from_fn(|i| half[i][j]));
        for i in 0..NZ {
            hess[i * NZ + j] += column[i];
            hess[j * NZ + i] += column[i];
        }
    }
    if v.motor_tau > 0.0 {
        let left = decay(v, h) / v.motor_tau;
        for i in 0..4 {
            let k = lam[EF + i] * left;
            hess[NE * NZ + NE] += k * (x[F + i] - u[i]) / v.motor_tau;
            for (j, k) in [(EF + i, -k), (NE + 1 + i, k)] {
                hess[NE * NZ + j] += k;
                hess[j * NZ + NE] += k;
            }
        }
    }
}

pub fn boxminus(x: &[Real; NX], y: &[Real; NX], d: &mut [Real; NE]) {
    let r = qlog(&qmul(&qconj(&quat(y)), &quat(x)));
    for i in 0..3 {
        d[EP + i] = x[P + i] - y[P + i];
        d[EV + i] = x[V + i] - y[V + i];
        d[ETH + i] = r[i];
        d[EW + i] = x[W + i] - y[W + i];
    }
    for i in 0..4 {
        d[EF + i] = x[F + i] - y[F + i];
    }
}

pub fn boxplus(x: &[Real; NX], d: &[Real; NE], out: &mut [Real; NX]) {
    let q = qmul(&quat(x), &qexp(&[d[ETH], d[ETH + 1], d[ETH + 2]]));
    out[Q..W].copy_from_slice(&qnormalize(&q));
    for i in 0..3 {
        out[P + i] = x[P + i] + d[EP + i];
        out[V + i] = x[V + i] + d[EV + i];
        out[W + i] = x[W + i] + d[EW + i];
    }
    for i in 0..4 {
        out[F + i] = x[F + i] + d[EF + i];
    }
}

pub fn hover(v: &Vehicle, p: [Real; 3], yaw: Real) -> [Real; NX] {
    let g = alloc_inv(v);
    let mut x = [0.0; NX];
    x[..V].copy_from_slice(&p);
    x[Q..W].copy_from_slice(&qexp(&[0.0, 0.0, yaw]));
    for i in 0..4 {
        x[F + i] = g[4 * i] * v.mass * G;
    }
    x
}

/// rows: thrust, torque x, y, z; columns: rotors
pub fn alloc(v: &Vehicle) -> [Real; 16] {
    let mut g = [0.0; 16];
    for i in 0..4 {
        let a = arm(v, i);
        for j in 0..4 {
            g[4 * j + i] = a[j];
        }
    }
    g
}

pub fn alloc_inv(v: &Vehicle) -> [Real; 16] {
    let mut g = alloc(v);
    let mut inv = [0.0; 16];
    for i in 0..4 {
        inv[5 * i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&i, &j| g[4 * i + c].abs().total_cmp(&g[4 * j + c].abs())).unwrap_or(c);
        let s = 1.0 / g[4 * p + c];
        for j in 0..4 {
            g.swap(4 * c + j, 4 * p + j);
            inv.swap(4 * c + j, 4 * p + j);
            g[4 * c + j] *= s;
            inv[4 * c + j] *= s;
        }
        for i in (0..4).filter(|&i| i != c) {
            let m = g[4 * i + c];
            for j in 0..4 {
                g[4 * i + j] -= m * g[4 * c + j];
                inv[4 * i + j] -= m * inv[4 * c + j];
            }
        }
    }
    inv
}
