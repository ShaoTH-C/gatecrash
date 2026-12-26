use crate::types::Real;

pub type V3 = [Real; 3];
pub type Quat = [Real; 4];
/// row-major 3x3
pub type M3 = [Real; 9];

#[inline(always)]
pub fn dot(a: &V3, b: &V3) -> Real {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
pub fn add(a: &V3, b: &V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
pub fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
pub fn scale(a: &V3, s: Real) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline(always)]
pub fn norm(a: &V3) -> Real {
    dot(a, a).sqrt()
}

/// zero stays zero
pub fn unit(a: &V3) -> V3 {
    let n = norm(a);
    if n > 0.0 {
        scale(a, 1.0 / n)
    } else {
        *a
    }
}

#[inline(always)]
pub fn qmul(a: &Quat, b: &Quat) -> Quat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline(always)]
pub fn qconj(q: &Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

pub fn qnormalize(q: &Quat) -> Quat {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

/// rotation vector to quaternion
pub fn qexp(r: &V3) -> Quat {
    let a2 = dot(r, r);
    let (c, s) = if a2 < 1e-8 {
        (1.0 - a2 / 8.0, 0.5 - a2 / 48.0)
    } else {
        let a = a2.sqrt();
        ((0.5 * a).cos(), (0.5 * a).sin() / a)
    };
    [c, s * r[0], s * r[1], s * r[2]]
}

/// quaternion to rotation vector, at most half a turn
pub fn qlog(q: &Quat) -> V3 {
    let sgn = if q[0] < 0.0 { -1.0 } else { 1.0 };
    let v = [sgn * q[1], sgn * q[2], sgn * q[3]];
    let w = sgn * q[0];
    let n = norm(&v);
    let k = if n < 1e-6 { 2.0 / w * (1.0 - n * n / (3.0 * w * w)) } else { 2.0 * n.atan2(w) / n };
    scale(&v, k)
}

/// Body to world for a unit quaternion. Outside unit length the polynomial below is the definition the model uses.
#[inline(always)]
pub fn rotmat(q: &Quat) -> M3 {
    let [w, x, y, z] = *q;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

/// rotation matrix to quaternion, w >= 0
pub fn quat_of(m: &M3) -> Quat {
    let t = m[0] + m[4] + m[8];
    let q = if t > 0.0 {
        let s = (t + 1.0).sqrt() * 2.0;
        [0.25 * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s]
    } else if m[0] > m[4] && m[0] > m[8] {
        let s = (1.0 + m[0] - m[4] - m[8]).sqrt() * 2.0;
        [(m[7] - m[5]) / s, 0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s]
    } else if m[4] > m[8] {
        let s = (1.0 + m[4] - m[0] - m[8]).sqrt() * 2.0;
        [(m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s]
    } else {
        let s = (1.0 + m[8] - m[0] - m[4]).sqrt() * 2.0;
        [(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s]
    };
    if q[0] < 0.0 {
        [-q[0], -q[1], -q[2], -q[3]]
    } else {
        q
    }
}

#[inline(always)]
pub fn mv3(m: &M3, v: &V3) -> V3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// transpose(m) * v
#[inline(always)]
pub fn mtv3(m: &M3, v: &V3) -> V3 {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

pub fn mm3(a: &M3, b: &M3) -> M3 {
    let mut c = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    c
}

#[inline(always)]
pub fn skew(v: &V3) -> M3 {
    [0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0]
}

/// R(q) v
#[inline(always)]
pub fn rot(q: &Quat, v: &V3) -> V3 {
    mv3(&rotmat(q), v)
}

/// transpose(R(q)) v
#[inline(always)]
pub fn rot_t(q: &Quat, v: &V3) -> V3 {
    mtv3(&rotmat(q), v)
}

/// Gate frame to world, columns: pass direction, left, up.
pub fn gate_rot(yaw: Real, pitch: Real) -> M3 {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    [cy * cp, -sy, cy * sp, sy * cp, cy, sy * sp, -sp, 0.0, cp]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Rng;

    fn close(a: &[Real], b: &[Real], tol: Real) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < tol, "{a:?} {b:?}");
        }
    }

    #[test]
    fn quaternion_round_trips() {
        let mut r = Rng::new(3);
        for _ in 0..500 {
            let v = scale(&r.normal3(), 0.8);
            let q = qexp(&v);
            if norm(&v) < 3.1 {
                close(&qlog(&q), &v, 1e-9);
            }
            let m = rotmat(&q);
            let q2 = quat_of(&m);
            let s = if q[0] * q2[0] + q[1] * q2[1] + q[2] * q2[2] + q[3] * q2[3] < 0.0 { -1.0 } else { 1.0 };
            close(&[s * q2[0], s * q2[1], s * q2[2], s * q2[3]], &q, 1e-9);
            let p = qexp(&r.normal3());
            close(&rotmat(&qmul(&q, &p)), &mm3(&m, &rotmat(&p)), 1e-12);
        }
        close(&qlog(&qexp(&[1e-9, 0.0, 0.0])), &[1e-9, 0.0, 0.0], 1e-18);
    }

    #[test]
    fn gate_axes() {
        close(
            &gate_rot(0.5, 0.0),
            &[
                0.5f64.cos() as Real,
                -(0.5f64.sin() as Real),
                0.0,
                0.5f64.sin() as Real,
                0.5f64.cos() as Real,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            1e-12,
        );
        let m = gate_rot(1.1, -0.4);
        close(&cross(&[m[0], m[3], m[6]], &[m[1], m[4], m[7]]), &[m[2], m[5], m[8]], 1e-12);
    }
}
