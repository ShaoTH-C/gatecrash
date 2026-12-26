use crate::types::Real;

/// a bound of this size is no bound, a row with this `soft1` is hard
pub const INF: Real = 1e30;

const SINGLE: bool = core::mem::size_of::<Real>() == 4;
const TO_BOUNDARY: Real = 0.995;
/// compliance of equality rows inside one Newton step, their multipliers are updated in every iteration
const DELTA: Real = if SINGLE { 1e-3 } else { 1e-7 };
const MU_COLD: Real = 0.3;
const MU_WARM: Real = 0.1;
const MU_WARM_MIN: Real = 1e-7;

/// n intervals, n + 1 nodes, at most ng rows per node
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub n: usize,
    pub nx: usize,
    pub nu: usize,
    pub ng: usize,
}

/// Row-major blocks, the one of stage k starts at k * (block size).
#[derive(Clone, Debug, PartialEq)]
pub struct Qp {
    pub a: Vec<Real>,
    pub b: Vec<Real>,
    pub c: Vec<Real>,
    pub qq: Vec<Real>,
    pub ss: Vec<Real>,
    pub rr: Vec<Real>,
    pub q: Vec<Real>,
    pub r: Vec<Real>,
    pub x0: Vec<Real>,
    pub lbu: Vec<Real>,
    pub ubu: Vec<Real>,
    pub cg: Vec<Real>,
    pub dg: Vec<Real>,
    pub lg: Vec<Real>,
    pub ug: Vec<Real>,
    pub soft1: Vec<Real>,
    pub soft2: Vec<Real>,
}

impl Qp {
    pub fn new(d: Dims) -> Self {
        let Dims { n, nx, nu, ng } = d;
        let z = |len: usize| vec![0.0; len];
        Qp {
            a: z(n * nx * nx),
            b: z(n * nx * nu),
            c: z(n * nx),
            qq: z((n + 1) * nx * nx),
            ss: z(n * nu * nx),
            rr: z(n * nu * nu),
            q: z((n + 1) * nx),
            r: z(n * nu),
            x0: z(nx),
            lbu: vec![-INF; n * nu],
            ubu: vec![INF; n * nu],
            cg: z((n + 1) * ng * nx),
            dg: z(n * ng * nu),
            lg: vec![-INF; (n + 1) * ng],
            ug: vec![INF; (n + 1) * ng],
            soft1: vec![INF; (n + 1) * ng],
            soft2: z((n + 1) * ng),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QpStatus {
    Solved,
    MaxIter,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QpInfo {
    pub status: QpStatus,
    pub iters: u32,
    pub res_eq: Real,
    pub res_ineq: Real,
    pub res_dual: Real,
    pub gap: Real,
    pub objective: Real,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Kind {
    Equal,
    #[default]
    Hard,
    Soft,
}

/// sgn (g - b) + s = e with s, e >= 0. An equality has neither, there g - b yields by DELTA dlam.
#[derive(Clone, Copy, Debug, Default)]
struct Side {
    kind: Kind,
    /// entry of w, or nz + dense row
    at: usize,
    id: usize,
    input: bool,
    /// the row divided by its only entry, 1 for a dense one
    unit: Real,
    sgn: Real,
    b: Real,
    l1: Real,
    l2: Real,
    s: Real,
    lam: Real,
    e: Real,
    nu: Real,
    rs: Real,
    re: Real,
    w: Real,
    t: Real,
    c2: Real,
    ds: Real,
    dlam: Real,
    de: Real,
    dnu: Real,
}

impl Side {
    fn place(&mut self, g: Real, lam: Real) {
        if self.kind == Kind::Equal {
            self.lam = lam;
            return;
        }
        self.s = (self.sgn * (self.b - g)).max(0.0);
        self.lam = lam.max(0.0);
        self.nu = (self.l1 - self.lam).max(0.0);
    }

    fn center(&mut self, mu: Real, scale: Real) {
        if self.kind == Kind::Equal {
            return;
        }
        let t = self.s - self.lam / scale;
        let big = 0.5 * (t.abs() + (t * t + 4.0 * mu / scale).sqrt());
        self.s = if t < 0.0 { mu / (scale * big) } else { big };
        self.lam = mu / self.s;
        if self.kind == Kind::Soft {
            if self.l2 == 0.0 && self.lam > 0.9 * self.l1 {
                self.lam = 0.9 * self.l1;
                self.s = mu / self.lam;
            }
            let c = self.l1 - self.lam;
            self.e = 2.0 * mu / (c + (c * c + 4.0 * self.l2 * mu).sqrt());
            self.nu = mu / self.e;
        }
    }

    fn residual(&mut self, g: Real) {
        self.rs = self.sgn * (g - self.b) + self.s - self.e;
        if self.kind == Kind::Soft {
            self.re = self.l1 + self.l2 * self.e - self.lam - self.nu;
        }
    }

    /// dlam = w sgn dg + t for a Newton step towards s lam = c1, e nu = c2
    fn eliminate(&mut self, c1: Real, c2: Real) {
        if self.kind == Kind::Equal {
            self.w = 1.0 / DELTA;
            self.t = self.rs / DELTA;
            return;
        }
        self.w = self.lam / self.s;
        self.t = self.w * self.rs + c1 / self.s - self.lam;
        if self.kind == Kind::Soft {
            self.c2 = c2 / self.e - self.nu;
            let f = self.w / (self.l2 + self.nu / self.e);
            self.t = (self.t - f * (self.c2 - self.re)) / (1.0 + f);
            self.w /= 1.0 + f;
        }
    }

    fn step(&mut self, dg: Real) {
        self.dlam = self.w * self.sgn * dg + self.t;
        if self.kind == Kind::Equal {
            return;
        }
        if self.kind == Kind::Soft {
            let y = self.nu / self.e;
            self.de = (self.dlam + self.c2 - self.re) / (self.l2 + y);
            self.dnu = self.c2 - y * self.de;
        }
        self.ds = self.de - self.sgn * dg - self.rs;
    }
}

/// y += sum over the rows l of a(l) m[l], row 0 starts at `at`
#[inline(always)]
fn add_rows(y: &mut [Real], rows: usize, a: impl Fn(usize) -> Real, m: &[Real], at: usize, stride: usize) {
    let mut l = 0;
    while l + 4 <= rows {
        add_block::<4>(y, l, &a, m, at, stride);
        l += 4;
    }
    match rows - l {
        3 => add_block::<3>(y, l, &a, m, at, stride),
        2 => add_block::<2>(y, l, &a, m, at, stride),
        1 => add_block::<1>(y, l, &a, m, at, stride),
        _ => {}
    }
}

#[inline(always)]
fn add_block<const R: usize>(
    y: &mut [Real],
    l: usize,
    a: &impl Fn(usize) -> Real,
    m: &[Real],
    at: usize,
    stride: usize,
) {
    let n = y.len();
    let rows: [&[Real]; R] = core::array::from_fn(|i| &m[at + (l + i) * stride..][..n]);
    let a: [Real; R] = core::array::from_fn(|i| a(l + i));
    for j in 0..n {
        let mut v = y[j];
        for i in 0..R {
            v += a[i] * rows[i][j];
        }
        y[j] = v;
    }
}

#[inline(always)]
fn add(y: &mut [Real], a: Real, x: &[Real]) {
    let x = &x[..y.len()];
    for j in 0..y.len() {
        y[j] += a * x[j];
    }
}

#[inline(always)]
fn dot(a: &[Real], b: &[Real]) -> Real {
    let n = a.len();
    let b = &b[..n];
    let mut s = [0.0; 4];
    let mut i = 0;
    while i + 4 <= n {
        for j in 0..4 {
            s[j] += a[i + j] * b[i + j];
        }
        i += 4;
    }
    let mut t = (s[0] + s[2]) + (s[1] + s[3]);
    while i < n {
        t += a[i] * b[i];
        i += 1;
    }
    t
}

/// y += P v, P = U'U with U the lower right block of the stage factor f
#[inline(always)]
fn add_p(y: &mut [Real], f: &[Real], nu: usize, v: &[Real]) {
    let nx = v.len();
    for i in 0..nx {
        let u = &f[(nu + i) * (nu + nx) + nu + i..][..nx - i];
        add(&mut y[i..], dot(u, &v[i..]), u);
    }
}

#[inline(always)]
fn value(at: usize, w: &[Real], rows: &[Real]) -> Real {
    let nz = w.len();
    if at < nz {
        w[at]
    } else {
        dot(&rows[(at - nz) * nz..][..nz], w)
    }
}

fn worst(m: Real, v: &[Real]) -> Real {
    v.iter().fold(m, |m, x| m.max(x.abs()))
}

/// Primal-dual interior point method with one Riccati recursion per iteration.
pub struct Solver {
    d: Dims,
    qp: Qp,
    pub tol: Real,
    x: Vec<Real>,
    u: Vec<Real>,
    pi: Vec<Real>,
    lam: Vec<Real>,
    lamu: Vec<Real>,
    // the problem in w = [u; x] with the fixed inputs substituted
    ba: Vec<Real>,
    h: Vec<Real>,
    g: Vec<Real>,
    c: Vec<Real>,
    rows: Vec<Real>,
    row_n: Vec<usize>,
    sides: Vec<Side>,
    first: Vec<usize>,
    pairs: Real,
    scale: Real,
    out0: Real,
    w: Vec<Real>,
    dw: Vec<Real>,
    rw: Vec<Real>,
    rc: Vec<Real>,
    fac: Vec<Real>,
    pc: Vec<Real>,
    z: Vec<Real>,
    m: Vec<Real>,
    y: Vec<Real>,
    v: Vec<Real>,
}

impl Solver {
    pub fn new(d: Dims) -> Self {
        let Dims { n, nx, nu, ng } = d;
        let nz = nu + nx;
        let z = |len: usize| vec![0.0; len];
        Solver {
            d,
            qp: Qp::new(d),
            tol: if SINGLE { 1e-4 } else { 1e-8 },
            x: z((n + 1) * nx),
            u: z(n * nu),
            pi: z(n * nx),
            lam: z((n + 1) * ng),
            lamu: z(n * nu),
            ba: z(n * nx * nz),
            h: z((n + 1) * nz * nz),
            g: z((n + 1) * nz),
            c: z(n * nx),
            rows: z((n + 1) * ng * nz),
            row_n: vec![0; n + 1],
            sides: Vec::with_capacity(2 * (n + 1) * (nu + ng)),
            first: vec![0; n + 2],
            pairs: 0.0,
            scale: 1.0,
            out0: 0.0,
            w: z((n + 1) * nz),
            dw: z((n + 1) * nz),
            rw: z((n + 1) * nz),
            rc: z(n * nx),
            fac: z((n + 1) * nz * nz),
            pc: z(n * nx),
            z: z((n + 1) * nz),
            m: z((nx + ng) * nz),
            y: z(nz + ng),
            v: z(nx),
        }
    }

    pub fn qp(&mut self) -> &mut Qp {
        &mut self.qp
    }

    pub fn x(&self) -> &[Real] {
        &self.x
    }

    pub fn u(&self) -> &[Real] {
        &self.u
    }

    /// multipliers of A x + B u + c - x_next
    pub fn pi(&self) -> &[Real] {
        &self.pi
    }

    /// row multipliers, positive at the upper bound, negative at the lower one
    pub fn lam(&self) -> &[Real] {
        &self.lam
    }

    /// where a warm `solve` starts, holds the last solution
    pub fn x_mut(&mut self) -> &mut [Real] {
        &mut self.x
    }

    pub fn u_mut(&mut self) -> &mut [Real] {
        &mut self.u
    }

    pub fn shift(&mut self) {
        let Dims { nx, nu, ng, .. } = self.d;
        for (v, len) in
            [(&mut self.x, nx), (&mut self.u, nu), (&mut self.pi, nx), (&mut self.lam, ng), (&mut self.lamu, nu)]
        {
            v.copy_within(len.., 0);
        }
    }

    pub fn solve(&mut self, warm: bool, max_iter: u32, realtime: bool) -> QpInfo {
        match (self.d.nx, self.d.nu) {
            (16, 4) => self.run(16, 4, warm, max_iter, realtime),
            (17, 5) => self.run(17, 5, warm, max_iter, realtime),
            (nx, nu) => self.run(nx, nu, warm, max_iter, realtime),
        }
    }

    #[inline(always)]
    fn run(&mut self, nx: usize, nu: usize, warm: bool, max_iter: u32, realtime: bool) -> QpInfo {
        self.load();
        self.place(warm);
        let i = self.residuals(nx, nu);
        let scale = self.scale;
        let mut mu = MU_COLD * scale;
        if warm {
            let r = i.res_eq.max(i.res_ineq) * scale + i.res_dual;
            let near = (MU_WARM * r * r / scale).max(MU_WARM_MIN * scale);
            if near < mu {
                mu = near;
            } else {
                self.place(false);
            }
        }
        for s in &mut self.sides {
            s.center(mu, scale);
        }
        let mut info = self.residuals(nx, nu);
        let mut ok = info.gap.is_finite();
        while ok && info.iters < max_iter && (realtime || info.status != QpStatus::Solved) {
            ok = self.iterate(nx, nu, &info);
            if ok {
                info = QpInfo { iters: info.iters + 1, ..self.residuals(nx, nu) };
            }
        }
        self.store();
        info.objective = self.objective();
        if !ok {
            info.status = QpStatus::Failed;
        }
        info
    }

    fn load(&mut self) {
        self.sides.clear();
        self.out0 = 0.0;
        for k in 0..=self.d.n {
            self.first[k] = self.sides.len();
            self.load_cost(k);
            self.load_rows(k);
            if k < self.d.n {
                self.load_inputs(k);
            }
        }
        self.first[self.d.n + 1] = self.sides.len();
        let pairs = |s: &Side| [0.0, 1.0, 2.0][s.kind as usize];
        self.pairs = self.sides.iter().map(pairs).sum::<Real>().max(1.0);
    }

    fn load_cost(&mut self, k: usize) {
        let Dims { n, nx, nu, .. } = self.d;
        let nz = nu + nx;
        let p = &self.qp;
        let g = &mut self.g[k * nz..][..nz];
        let h = &mut self.h[k * nz * nz..][..nz * nz];
        g[nu..].copy_from_slice(&p.q[k * nx..][..nx]);
        for i in 0..nx {
            h[(nu + i) * nz + nu..][..nx].copy_from_slice(&p.qq[(k * nx + i) * nx..][..nx]);
        }
        if k == n {
            return;
        }
        g[..nu].copy_from_slice(&p.r[k * nu..][..nu]);
        for i in 0..nu {
            let s = &p.ss[(k * nu + i) * nx..][..nx];
            h[i * nz..][..nu].copy_from_slice(&p.rr[(k * nu + i) * nu..][..nu]);
            h[i * nz + nu..][..nx].copy_from_slice(s);
            for j in 0..nx {
                h[(nu + j) * nz + i] = s[j];
            }
        }
        self.c[k * nx..][..nx].copy_from_slice(&p.c[k * nx..][..nx]);
        for i in 0..nx {
            let row = &mut self.ba[(k * nx + i) * nz..][..nz];
            row[..nu].copy_from_slice(&p.b[(k * nx + i) * nu..][..nu]);
            row[nu..].copy_from_slice(&p.a[(k * nx + i) * nx..][..nx]);
        }
    }

    fn load_rows(&mut self, k: usize) {
        let Dims { n, nx, nu, ng } = self.d;
        let nz = nu + nx;
        let p = &self.qp;
        let mut nr = 0;
        for id in k * ng..(k + 1) * ng {
            let (mut lo, mut hi, l1, l2) = (p.lg[id], p.ug[id], p.soft1[id], p.soft2[id]);
            if (lo <= -INF && hi >= INF) || (l1 == 0.0 && l2 == 0.0) {
                continue;
            }
            let kind = match (l1 >= INF, lo == hi) {
                (true, true) => Kind::Equal,
                (true, false) => Kind::Hard,
                _ => Kind::Soft,
            };
            let row = &mut self.rows[(k * ng + nr) * nz..][..nz];
            row[nu..].copy_from_slice(&p.cg[id * nx..][..nx]);
            if k < n {
                row[..nu].copy_from_slice(&p.dg[id * nu..][..nu]);
                for j in 0..nu {
                    let u = p.lbu[k * nu + j];
                    if u == p.ubu[k * nu + j] {
                        lo -= row[j] * u;
                        hi -= row[j] * u;
                        row[j] = 0.0;
                    }
                }
            }
            // nothing can move a row of the fixed start
            if k == 0 && row[..nu].iter().all(|v| *v == 0.0) {
                let g = dot(&row[nu..], &p.x0);
                let out = (lo - g).max(g - hi).max(0.0);
                if kind != Kind::Soft || out == 0.0 {
                    self.out0 = self.out0.max(out);
                    continue;
                }
            }
            let first = row.iter().position(|v| *v != 0.0).unwrap_or(0);
            let single = row[first] != 0.0 && row[first + 1..].iter().all(|v| *v == 0.0);
            let (at, unit) = if single { (first, row[first]) } else { (nz + nr, 1.0) };
            nr += !single as usize;
            let side = Side { kind, at, id, unit, l1: l1 * unit.abs(), l2: l2 * unit * unit, ..Side::default() };
            for (sgn, b) in [(-1.0, lo), (1.0, hi)] {
                if b.abs() < INF && (kind != Kind::Equal || sgn > 0.0) {
                    self.sides.push(Side { sgn: sgn * unit.signum(), b: b / unit, ..side });
                }
            }
        }
        self.row_n[k] = nr;
    }

    fn load_inputs(&mut self, k: usize) {
        let Dims { nx, nu, .. } = self.d;
        let nz = nu + nx;
        for j in 0..nu {
            let (lo, hi) = (self.qp.lbu[k * nu + j], self.qp.ubu[k * nu + j]);
            if lo != hi {
                for (sgn, b) in [(-1.0, lo), (1.0, hi)] {
                    if b.abs() < INF {
                        let id = k * nu + j;
                        self.sides.push(Side { at: j, id, input: true, unit: 1.0, sgn, b, ..Side::default() });
                    }
                }
                continue;
            }
            for i in 0..nx {
                let b = &mut self.ba[(k * nx + i) * nz + j];
                self.c[k * nx + i] += *b * lo;
                *b = 0.0;
            }
            let g = &mut self.g[k * nz..][..nz];
            let h = &mut self.h[k * nz * nz..][..nz * nz];
            for i in 0..nz {
                g[i] += h[i * nz + j] * lo;
                h[i * nz + j] = 0.0;
                h[j * nz + i] = 0.0;
            }
            h[j * nz + j] = 1.0;
            g[j] = 0.0;
        }
    }

    fn place(&mut self, warm: bool) {
        let Dims { n, nx, nu, ng } = self.d;
        let nz = nu + nx;
        if !warm {
            for v in [&mut self.x, &mut self.u, &mut self.pi, &mut self.lam, &mut self.lamu] {
                v.fill(0.0);
            }
        }
        self.x[..nx].copy_from_slice(&self.qp.x0);
        for k in 0..=n {
            let w = &mut self.w[k * nz..][..nz];
            w[nu..].copy_from_slice(&self.x[k * nx..][..nx]);
            if k < n {
                for j in 0..nu {
                    let (lo, hi) = (self.qp.lbu[k * nu + j], self.qp.ubu[k * nu + j]);
                    let inside = if warm { 0.0 } else { (0.1 * (hi - lo)).min(1.0) };
                    w[j] = if lo == hi { 0.0 } else { self.u[k * nu + j].max(lo + inside).min(hi - inside) };
                }
            }
            let rows = &self.rows[k * ng * nz..];
            for s in &mut self.sides[self.first[k]..self.first[k + 1]] {
                let lam = if s.input { self.lamu[s.id] } else { self.lam[s.id] };
                s.place(value(s.at, w, rows), s.sgn * s.unit * lam);
            }
        }
    }

    #[inline(always)]
    fn residuals(&mut self, nx: usize, nu: usize) -> QpInfo {
        let (n, ng, nz) = (self.d.n, self.d.ng, nx + nu);
        let (mut res_eq, mut res_ineq, mut res_dual, mut gap, mut objective): (Real, Real, Real, Real, Real) =
            (0.0, self.out0, 0.0, 0.0, 0.0);
        self.scale = 1e-3;
        for k in 0..=n {
            let w = &self.w[k * nz..][..nz];
            let nr = self.row_n[k];
            let rows = &self.rows[k * ng * nz..][..nr * nz];
            let y = &mut self.y[..nz + nr];
            y.fill(0.0);
            for s in &mut self.sides[self.first[k]..self.first[k + 1]] {
                s.residual(value(s.at, w, rows));
                y[s.at] += s.sgn * s.lam;
                gap += s.s * s.lam + s.e * s.nu;
                let r = if s.kind == Kind::Equal { &mut res_eq } else { &mut res_ineq };
                *r = r.max(s.rs.abs());
                res_dual = res_dual.max(s.re.abs());
            }
            let rw = &mut self.rw[k * nz..][..nz];
            rw.fill(0.0);
            add_rows(rw, nz, |i| w[i], &self.h, k * nz * nz, nz);
            let g = &self.g[k * nz..][..nz];
            for i in 0..nz {
                objective += w[i] * (0.5 * rw[i] + g[i]);
                rw[i] += g[i];
            }
            self.scale = worst(self.scale, rw);
            add(rw, 1.0, y);
            add_rows(rw, nr, |r| y[nz + r], rows, 0, nz);
            if k < n {
                let ba = &self.ba[k * nx * nz..][..nx * nz];
                let pi = &self.pi[k * nx..][..nx];
                add_rows(rw, nx, |i| pi[i], ba, 0, nz);
                let next = &self.w[(k + 1) * nz + nu..][..nx];
                let rc = &mut self.rc[k * nx..][..nx];
                for i in 0..nx {
                    rc[i] = self.c[k * nx + i] - next[i] + dot(&ba[i * nz..][..nz], w);
                }
                res_eq = worst(res_eq, rc);
                res_dual = worst(res_dual, &rw[..nu]);
            }
            if k > 0 {
                add(&mut rw[nu..], -1.0, &self.pi[(k - 1) * nx..]);
                res_dual = worst(res_dual, &rw[nu..]);
            }
        }
        let done = gap <= self.tol * (1.0 + objective.abs())
            && res_eq.max(res_ineq) <= 0.1 * self.tol
            && res_dual <= self.tol * (1.0 + self.scale);
        let status = if done { QpStatus::Solved } else { QpStatus::MaxIter };
        QpInfo { status, iters: 0, res_eq, res_ineq, res_dual, gap, objective }
    }

    #[inline(always)]
    fn iterate(&mut self, nx: usize, nu: usize, info: &QpInfo) -> bool {
        for s in &mut self.sides {
            s.eliminate(0.0, 0.0);
        }
        self.factor(nx, nu);
        self.newton(nx, nu);
        let a = self.step_len().min(1.0);
        let after = |s: &Side| (s.s + a * s.ds) * (s.lam + a * s.dlam) + (s.e + a * s.de) * (s.nu + a * s.dnu);
        let sigma = if info.gap > 0.0 { (self.sides.iter().map(after).sum::<Real>() / info.gap).powi(3) } else { 0.0 };
        // far below the tolerance rounding times lam / s would spoil the dual residual
        let floor = 0.1 * self.tol * (1.0 + info.objective.abs());
        let mu = (sigma * info.gap).max(floor) / self.pairs;
        for s in &mut self.sides {
            s.eliminate(mu - s.ds * s.dlam, mu - s.de * s.dnu);
        }
        self.newton(nx, nu);
        let a = (TO_BOUNDARY * self.step_len()).min(1.0);
        if !self.dw.iter().sum::<Real>().is_finite() || a < 1e-10 {
            return false;
        }
        add(&mut self.w, a, &self.dw);
        for s in &mut self.sides {
            s.s += a * s.ds;
            s.lam += a * s.dlam;
            s.e += a * s.de;
            s.nu += a * s.dnu;
        }
        let nz = nx + nu;
        for k in 0..self.d.n {
            let v = &mut self.v[..nx];
            v.copy_from_slice(&self.z[(k + 1) * nz + nu..][..nx]);
            add_p(v, &self.fac[(k + 1) * nz * nz..], nu, &self.dw[(k + 1) * nz + nu..][..nx]);
            add(&mut self.pi[k * nx..][..nx], a, v);
        }
        true
    }

    /// Backward recursion in square root form: `fac` holds U, U'U the Hessian of the cost to go in [u; x].
    #[inline(always)]
    fn factor(&mut self, nx: usize, nu: usize) {
        let (n, ng, nz) = (self.d.n, self.d.ng, nx + nu);
        for k in (0..=n).rev() {
            let nr = self.row_n[k];
            let weight = &mut self.y[..nz + nr];
            weight.fill(0.0);
            for s in &self.sides[self.first[k]..self.first[k + 1]] {
                weight[s.at] += s.w;
            }
            let (head, next) = self.fac.split_at_mut((k + 1) * nz * nz);
            let m = &mut self.m[..(nx + ng) * nz];
            let from = if k < n { 0 } else { nu };
            let mr = nr + if k < n { nx } else { 0 };
            for r in 0..nr {
                let a = weight[nz + r].sqrt();
                let row = &self.rows[(k * ng + r) * nz..][..nz];
                for (m, v) in m[(mr - nr + r) * nz..][..nz].iter_mut().zip(row) {
                    *m = a * v;
                }
            }
            if k < n {
                let ba = &self.ba[k * nx * nz..][..nx * nz];
                for i in 0..nx {
                    let u = &next[(nu + i) * nz + nu + i..][..nx - i];
                    let row = &mut m[i * nz..][..nz];
                    row.fill(0.0);
                    add_rows(row, nx - i, |l| u[l], ba, i * nz, nz);
                }
                let pc = &mut self.pc[k * nx..][..nx];
                pc.fill(0.0);
                add_p(pc, next, nu, &self.rc[k * nx..][..nx]);
            }
            let f = &mut head[k * nz * nz..][..nz * nz];
            let h = &self.h[k * nz * nz..][..nz * nz];
            for i in from..nz {
                let (done, rest) = f.split_at_mut(i * nz);
                let row = &mut rest[i..nz];
                row.copy_from_slice(&h[i * nz + i..][..nz - i]);
                row[0] += weight[i];
                add_rows(row, mr, |l| m[l * nz + i], m, i, nz);
                let full = row[0];
                add_rows(row, i - from, |l| -done[(from + l) * nz + i], done, from * nz + i, nz);
                let a = if row[0] > 4.0 * Real::EPSILON * full { 1.0 / row[0].sqrt() } else { 0.0 };
                for v in row {
                    *v *= a;
                }
            }
        }
    }

    #[inline(always)]
    fn newton(&mut self, nx: usize, nu: usize) {
        let (n, ng, nz) = (self.d.n, self.d.ng, nx + nu);
        for k in (0..=n).rev() {
            let nr = self.row_n[k];
            let y = &mut self.y[..nz + nr];
            y.fill(0.0);
            for s in &self.sides[self.first[k]..self.first[k + 1]] {
                y[s.at] += s.sgn * s.t;
            }
            let (head, next) = self.z.split_at_mut((k + 1) * nz);
            let z = &mut head[k * nz..][..nz];
            z.copy_from_slice(&self.rw[k * nz..][..nz]);
            add(z, 1.0, y);
            add_rows(z, nr, |r| y[nz + r], &self.rows, k * ng * nz, nz);
            if k == n {
                continue;
            }
            let pc = &self.pc[k * nx..][..nx];
            let p = &next[nu..nz];
            add_rows(z, nx, |i| p[i] + pc[i], &self.ba, k * nx * nz, nz);
            for i in 0..nu {
                let f = &self.fac[(k * nz + i) * nz + i..][..nz - i];
                z[i] = if f[0] > 0.0 { z[i] / f[0] } else { 0.0 };
                let a = z[i];
                add(&mut z[i + 1..], -a, &f[1..]);
            }
        }
        for k in 0..=n {
            let (head, next) = self.dw.split_at_mut((k + 1) * nz);
            let dw = &mut head[k * nz..][..nz];
            if k < n {
                for i in (0..nu).rev() {
                    let f = &self.fac[(k * nz + i) * nz + i..][..nz - i];
                    let r = self.z[k * nz + i] + dot(&f[1..], &dw[i + 1..]);
                    dw[i] = if f[0] > 0.0 { -r / f[0] } else { 0.0 };
                }
                let ba = &self.ba[k * nx * nz..][..nx * nz];
                for i in 0..nx {
                    next[nu + i] = self.rc[k * nx + i] + dot(&ba[i * nz..][..nz], dw);
                }
            }
            for s in &mut self.sides[self.first[k]..self.first[k + 1]] {
                s.step(value(s.at, dw, &self.rows[k * ng * nz..]));
            }
        }
    }

    fn step_len(&self) -> Real {
        let mut r: Real = 0.0;
        for s in &self.sides {
            if s.kind != Kind::Equal {
                r = r.max(-s.ds / s.s).max(-s.dlam / s.lam);
            }
            if s.kind == Kind::Soft {
                r = r.max(-s.de / s.e).max(-s.dnu / s.nu);
            }
        }
        1.0 / r.max(1e-3)
    }

    fn store(&mut self) {
        let Dims { n, nx, nu, .. } = self.d;
        let nz = nu + nx;
        self.lam.fill(0.0);
        self.lamu.fill(0.0);
        for k in 0..=n {
            let w = &self.w[k * nz..][..nz];
            self.x[k * nx..][..nx].copy_from_slice(&w[nu..]);
            for j in 0..if k < n { nu } else { 0 } {
                let (lo, hi) = (self.qp.lbu[k * nu + j], self.qp.ubu[k * nu + j]);
                self.u[k * nu + j] = if lo == hi { lo } else { w[j] };
            }
        }
        for s in &self.sides {
            let v = if s.input { &mut self.lamu[s.id] } else { &mut self.lam[s.id] };
            *v += s.sgn * s.lam / s.unit;
        }
    }

    fn objective(&self) -> Real {
        let Dims { n, nx, nu, ng } = self.d;
        let p = &self.qp;
        let mut obj = 0.0;
        for k in 0..=n {
            let x = &self.x[k * nx..][..nx];
            let u = if k < n { &self.u[k * nu..][..nu] } else { &[] };
            for i in 0..nx {
                obj += x[i] * (p.q[k * nx + i] + 0.5 * dot(&p.qq[(k * nx + i) * nx..][..nx], x));
            }
            for i in 0..u.len() {
                let j = k * nu + i;
                obj += u[i] * (p.r[j] + dot(&p.ss[j * nx..][..nx], x) + 0.5 * dot(&p.rr[j * nu..][..nu], u));
            }
            for i in (k * ng..(k + 1) * ng).filter(|&i| p.soft1[i] < INF) {
                let g = dot(&p.cg[i * nx..][..nx], x) + if k < n { dot(&p.dg[i * nu..][..nu], u) } else { 0.0 };
                let e = (p.lg[i] - g).max(g - p.ug[i]).max(0.0);
                obj += e * (p.soft1[i] + 0.5 * p.soft2[i] * e);
            }
        }
        obj
    }
}
