use crate::types::*;

/// stage columns: dx, dh, du, right-hand side
pub const H: usize = NE;
pub const U: usize = NE + 1;
pub const RHS: usize = NZ;
pub const NW: usize = NZ + 1;

const LIN: usize = NE + 1;
type Value = [[Real; NE + 2]; NE + 1];

#[derive(Clone)]
pub struct Stage {
    /// dx+ = f (dz, 1). Position columns are unit vectors, a thrust depends on itself, h and its own input.
    pub f: [[Real; NW]; NE],
    /// upper triangle, gradient in the last column
    pub m: [[Real; NW]; NZ],
}

impl Stage {
    pub const ZERO: Stage = Stage { f: [[0.0; NW]; NE], m: [[0.0; NW]; NZ] };
}

/// min sum 1/2 z'Mz + m'z over dx+ = Fz + c with dx = 0 at the start and one dh per segment
#[derive(Clone)]
pub struct Riccati {
    value: Vec<Value>,
    gain: Vec<[[Real; NE + 2]; NU]>,
    dh: Vec<[Real; NE + 1]>,
}

impl Riccati {
    pub fn new(stages: usize, segments: usize) -> Self {
        Riccati {
            value: vec![[[0.0; NE + 2]; NE + 1]; stages + 1],
            gain: vec![[[0.0; NE + 2]; NU]; stages],
            dh: vec![[0.0; NE + 1]; segments],
        }
    }

    /// `seg` is the segment of every stage. False if some pivot is not positive.
    pub fn factor(&mut self, seg: &[usize], stages: &[Stage]) -> bool {
        let n = seg.len();
        let end = &mut self.value[n];
        *end = [[0.0; NE + 2]; NE + 1];
        for i in 0..NE {
            for j in i..NE {
                end[i][j] = stages[n].m[i][j];
                end[j][i] = stages[n].m[i][j];
            }
            end[i][LIN] = stages[n].m[i][RHS];
        }
        for k in (0..n).rev() {
            let (head, tail) = self.value.split_at_mut(k + 1);
            let w = back(&stages[k], &tail[0]);
            let p = &mut head[k];
            if !eliminate_inputs(&w, p, &mut self.gain[k]) {
                return false;
            }
            if k == 0 || seg[k - 1] != seg[k] {
                let d = p[H][H];
                if !(d > 0.0 && d.is_finite()) {
                    return false;
                }
                let row: [Real; NE + 2] = p[H].map(|a| -a / d);
                let law = &mut self.dh[seg[k]];
                law[..NE].copy_from_slice(&row[..NE]);
                law[NE] = row[LIN];
                for i in 0..NE {
                    let a = p[i][H];
                    for j in 0..NE + 2 {
                        p[i][j] += a * row[j];
                    }
                    p[i][H] = 0.0;
                }
                p[H] = [0.0; NE + 2];
            }
        }
        true
    }

    pub fn roll(&self, seg: &[usize], stages: &[Stage], dz: &mut [[Real; NZ]], lam: &mut [[Real; NE]]) {
        let mut dx = [0.0; NE];
        let mut dh = 0.0;
        for k in 0..seg.len() {
            if k == 0 || seg[k - 1] != seg[k] {
                let law = &self.dh[seg[k]];
                dh = law[NE] + (0..NE).map(|i| law[i] * dx[i]).sum::<Real>();
            }
            let z = &mut dz[k];
            z[..NE].copy_from_slice(&dx);
            z[H] = dh;
            for (i, g) in self.gain[k].iter().enumerate() {
                z[U + i] = g[LIN] + (0..U).map(|j| g[j] * z[j]).sum::<Real>();
            }
            for (i, f) in stages[k].f.iter().enumerate() {
                dx[i] = f[RHS] + (0..NZ).map(|j| f[j] * z[j]).sum::<Real>();
            }
            let p = &self.value[k + 1];
            for i in 0..NE {
                lam[k][i] = p[i][LIN] + p[i][H] * dh + (0..NE).map(|j| p[i][j] * dx[j]).sum::<Real>();
            }
        }
        let z = &mut dz[seg.len()];
        *z = [0.0; NZ];
        z[..NE].copy_from_slice(&dx);
    }
}

#[inline(always)]
fn back(s: &Stage, p: &Value) -> [[Real; NW]; NZ] {
    let f = &s.f;
    let mut pf = [[0.0; NW]; NE];
    for i in 0..NE {
        let (q, out) = (&p[i], &mut pf[i]);
        let mut row = [0.0; NW - 2];
        for l in [0, 4, 8] {
            let (a, b, c, d) = (&f[l], &f[l + 1], &f[l + 2], &f[l + 3]);
            for j in 0..NW - 2 {
                row[j] += q[l] * a[j + 2] + q[l + 1] * b[j + 2] + q[l + 2] * c[j + 2] + q[l + 3] * d[j + 2];
            }
        }
        out[..2].copy_from_slice(&q[..2]);
        out[2..].copy_from_slice(&row);
        for r in 0..NU {
            let t = &f[EF + r];
            out[EF + r] += q[EF + r] * t[EF + r];
            out[H] += q[EF + r] * t[H];
            out[U + r] += q[EF + r] * t[U + r];
            out[RHS] += q[EF + r] * t[RHS];
        }
        out[H] += q[H];
        out[RHS] += q[LIN];
    }

    let mut w = s.m;
    for i in 0..3 {
        for j in 0..NW {
            w[i][j] += pf[i][j];
        }
    }
    for i in 3..NZ {
        let from = i & !1;
        let row = &mut w[i][from..];
        let mut add = |a: [Real; 4], at: usize| {
            let (r0, r1, r2, r3) = (&pf[at][from..], &pf[at + 1][from..], &pf[at + 2][from..], &pf[at + 3][from..]);
            for (j, y) in row.iter_mut().enumerate() {
                *y += a[0] * r0[j] + a[1] * r1[j] + a[2] * r2[j] + a[3] * r3[j];
            }
        };
        for l in [0, 4, 8] {
            add([f[l][i], f[l + 1][i], f[l + 2][i], f[l + 3][i]], l);
        }
        if i >= EF {
            add([f[EF][i], f[EF + 1][i], f[EF + 2][i], f[EF + 3][i]], EF);
        }
    }
    for l in 0..NE {
        let a = p[H][l];
        for j in H..NW {
            w[H][j] += a * f[l][j];
        }
    }
    w[H][H] += p[H][H];
    w[H][RHS] += p[H][LIN];
    w
}

#[inline(always)]
fn eliminate_inputs(w: &[[Real; NW]; NZ], p: &mut Value, gain: &mut [[Real; NE + 2]; NU]) -> bool {
    let mut c = [[0.0; NU]; NU];
    let mut y = [[0.0; NE + 2]; NU];
    for i in 0..NU {
        for j in i..NU {
            c[i][j] = w[U + i][U + j] - (0..i).map(|t| c[t][i] * c[t][j]).sum::<Real>();
        }
        if !(c[i][i] > 0.0 && c[i][i].is_finite()) {
            return false;
        }
        let d = 1.0 / c[i][i].sqrt();
        for j in i..NU {
            c[i][j] *= d;
        }
        let mut row: [Real; NE + 2] = core::array::from_fn(|j| if j < U { w[j][U + i] } else { w[U + i][RHS] });
        for t in 0..i {
            for j in 0..NE + 2 {
                row[j] -= c[t][i] * y[t][j];
            }
        }
        y[i] = row.map(|a| a * d);
    }
    for i in 0..U {
        for j in 0..U {
            p[i][j] = if j < i { w[j][i] } else { w[i][j] };
        }
        p[i][LIN] = w[i][RHS];
        for j in 0..NE + 2 {
            p[i][j] -= y[0][i] * y[0][j] + y[1][i] * y[1][j] + y[2][i] * y[2][j] + y[3][i] * y[3][j];
        }
    }
    for i in (0..NU).rev() {
        let mut row = y[i].map(|a| -a);
        for t in i + 1..NU {
            for j in 0..NE + 2 {
                row[j] -= c[i][t] * gain[t][j];
            }
        }
        gain[i] = row.map(|a| a / c[i][i]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solution_satisfies_the_optimality_conditions() {
        let mut r = Rng::new(5);
        let seg = [0, 0, 0, 1, 1, 2, 2, 2, 2];
        let n = seg.len();
        let mut stages = vec![Stage::ZERO; n + 1];
        for s in &mut stages {
            let l: Vec<[Real; NZ]> = (0..NZ).map(|_| core::array::from_fn(|_| 0.3 * r.normal())).collect();
            for i in 0..NZ {
                for j in i..NZ {
                    s.m[i][j] = (0..NZ).map(|a| l[a][i] * l[a][j]).sum::<Real>() + if i == j { 0.2 } else { 0.0 };
                }
                s.m[i][RHS] = r.normal();
            }
            for i in 0..NE {
                for j in 0..NW {
                    let free = if i < EF { j >= 3 } else { j == i || j == H || j == U + i - EF || j == RHS };
                    s.f[i][j] = if free { 0.4 * r.normal() } else { 0.0 };
                }
                if i < 3 {
                    s.f[i][i] = 1.0;
                }
            }
        }
        let mut ric = Riccati::new(n, 3);
        assert!(ric.factor(&seg, &stages));
        let (mut z, mut lam) = (vec![[0.0; NZ]; n + 1], vec![[0.0; NE]; n]);
        ric.roll(&seg, &stages, &mut z, &mut lam);

        let mut gh = [0.0; 3];
        for k in 0..=n {
            let m = |i: usize, j: usize| stages[k].m[i.min(j)][i.max(j)];
            let mut g: [Real; NZ] =
                core::array::from_fn(|i| m(i, RHS) + (0..NZ).map(|j| m(i, j) * z[k][j]).sum::<Real>());
            if k < n {
                for i in 0..NE {
                    let f = &stages[k].f[i];
                    let next = f[RHS] + (0..NZ).map(|j| f[j] * z[k][j]).sum::<Real>();
                    assert!((next - z[k + 1][i]).abs() < 1e-10);
                    for j in 0..NZ {
                        g[j] += lam[k][i] * f[j];
                    }
                }
                gh[seg[k]] += g[H];
                assert!(g[U..].iter().all(|a| a.abs() < 1e-9), "{k} {g:?}");
            }
            if k > 0 {
                assert!((0..NE).all(|i| (g[i] - lam[k - 1][i]).abs() < 1e-9), "{k} {g:?}");
            }
        }
        assert!(gh.iter().all(|a| a.abs() < 1e-9), "{gh:?}");

        stages[4].m[U][U] = -1e3;
        assert!(!ric.factor(&seg, &stages));
    }
}
