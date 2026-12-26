use super::ocp::Aim;
use crate::frame::distance;
use crate::math::*;
use crate::types::*;

/// m between two looks at a frame
const STEP: Real = 0.1;
const THIN: Real = 1e-3;
/// sine of the angle to a bar under which there is no way past it
const ALONG: Real = 0.25;
/// what a way through the opening costs a line that is inside already
const INSIDE: Real = 0.7;
const LOW: Real = 0.1;

pub fn keep(v: &Vehicle, g: &Gate) -> Real {
    v.radius + g.margin
}

pub struct Line<'a> {
    pub t: Vec<Real>,
    pub x: &'a [[Real; NX]],
}

impl Line<'_> {
    pub fn stage(&self, at: Real) -> usize {
        self.t.partition_point(|&t| t <= at).clamp(1, self.t.len() - 1) - 1
    }

    pub fn nearest(&self, at: Real) -> usize {
        let k = self.stage(at);
        k + (self.t[k + 1] - at < at - self.t[k]) as usize
    }

    pub fn node(&self, k: usize) -> V3 {
        [self.x[k][0], self.x[k][1], self.x[k][2]]
    }

    pub fn look(&self, at: Real) -> (V3, V3) {
        let k = self.stage(at);
        let (a, b, h) = (&self.x[k], &self.x[k + 1], self.t[k + 1] - self.t[k]);
        let s = (at - self.t[k]) / h;
        let mut out = ([0.0; 3], [0.0; 3]);
        for i in 0..3 {
            let (d, va, vb) = (b[i] - a[i], h * a[V + i], h * b[V + i]);
            let (c2, c3) = (3.0 * d - 2.0 * va - vb, va + vb - 2.0 * d);
            out.0[i] = a[i] + s * (va + s * (c2 + s * c3));
            out.1[i] = (va + s * (2.0 * c2 + 3.0 * s * c3)) / h;
        }
        out
    }
}

/// Where the line is closer to a frame than just before and after.
#[derive(Clone, Copy, Debug)]
pub struct Near {
    pub gate: usize,
    pub at: Real,
    pub gap: Real,
    pub p: V3,
    pub v: V3,
}

fn lowest(f: impl Fn(Real) -> Real, mut a: Real, mut b: Real) -> Real {
    for _ in 0..16 {
        let (c, d) = (b - 0.618 * (b - a), a + 0.618 * (b - a));
        if f(c) < f(d) {
            b = d;
        } else {
            a = c;
        }
    }
    0.5 * (a + b)
}

pub fn close(line: &Line, gates: &[Gate], within: impl Fn(&Gate) -> Real) -> Vec<Near> {
    let mut out = Vec::new();
    let end = line.t[line.t.len() - 1];
    for (gate, g) in gates.iter().enumerate() {
        let (GateShape::Rect { w, h }, within) = (g.shape, within(g)) else { continue };
        let size = within + (0.5 * w + RIM).hypot(0.5 * h + RIM);
        let gap = |at: Real| distance(g, &line.look(at).0);
        let mut seen = vec![(0.0, Real::INFINITY)];
        for (k, x) in line.x.windows(2).enumerate() {
            let speed = |x: &[Real; NX]| norm(&[x[V], x[V + 1], x[V + 2]]);
            let off = |k: usize| norm(&sub(&line.node(k), &g.p));
            let (a, h) = (line.t[k], line.t[k + 1] - line.t[k]);
            let way = h * speed(&x[0]).max(speed(&x[1]));
            if off(k).min(off(k + 1)) > size + way {
                seen.push((a, Real::INFINITY));
                continue;
            }
            let parts = (way / STEP).ceil().clamp(2.0, 40.0);
            seen.extend((0..parts as usize).map(|i| a + h * i as Real / parts).map(|at| (at, gap(at))));
        }
        seen.extend([(end, gap(end)), (end, Real::INFINITY)]);
        for s in seen.windows(3) {
            if s[1].1 <= s[0].1 && s[1].1 < s[2].1 && s[1].1 < within + STEP {
                let at = lowest(gap, s[0].0, s[2].0);
                let ((p, v), gap) = (line.look(at), gap(at));
                if gap < within {
                    out.push(Near { gate, at, gap, p, v });
                }
            }
        }
    }
    out.sort_by(|a, b| a.at.total_cmp(&b.at));
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    Through,
    /// the side the line is on
    Keep,
    Left,
    Right,
    Over,
    Under,
}

const WAYS: [Way; 6] = [Way::Through, Way::Keep, Way::Left, Way::Right, Way::Over, Way::Under];

/// One way past a frame, place and direction of the line in the axes of the gate.
#[derive(Clone, Copy, Debug)]
pub struct Detour {
    pub gate: usize,
    way: Way,
    p: V3,
    dir: V3,
    tried: u32,
    pub more: Real,
}

fn half(g: &Gate) -> [Real; 2] {
    match g.shape {
        GateShape::Rect { w, h } => [0.5 * w, 0.5 * h],
        GateShape::Ball { .. } => [0.0; 2],
    }
}

fn limit(a: Real, most: Real) -> Real {
    a.max(-most).min(most)
}

fn nearest(half: &[Real; 2], d: &V3) -> V3 {
    let (y, z) = (d[1].abs() - half[0], d[2].abs() - half[1]);
    if y.max(z) >= 0.0 {
        [0.0, limit(d[1], half[0] + RIM), limit(d[2], half[1] + RIM)]
    } else if y > z {
        [0.0, half[0].copysign(d[1]), d[2]]
    } else {
        [0.0, d[1], half[1].copysign(d[2])]
    }
}

impl Detour {
    /// `beside` rules out a way through the opening.
    pub fn new(v: &Vehicle, gates: &[Gate], z_min: Real, n: &Near, beside: bool) -> Option<Self> {
        let (p, dir) = ([0.0; 3], [0.0; 3]);
        let mut d = Detour { gate: n.gate, way: Way::Through, p, dir, tried: beside as u32, more: 0.0 };
        d.put(&gates[n.gate], &(n.p, n.v));
        d.next(v, gates, z_min)
    }

    fn put(&mut self, g: &Gate, (p, v): &(V3, V3)) {
        let r = gate_rot(g.yaw, g.pitch);
        self.p = mtv3(&r, &sub(p, &g.p));
        self.dir = unit(&mtv3(&r, v));
    }

    /// The same way seen from another place of the line, if there is one.
    pub fn slide(&mut self, g: &Gate, to: &(V3, V3)) {
        let mut d = *self;
        d.put(g, to);
        if d.bar(&half(g)).is_some() {
            *self = d;
        }
    }

    pub fn sees(&self, g: &Gate, n: &Near) -> bool {
        let p = mtv3(&gate_rot(g.yaw, g.pitch), &sub(&n.p, &g.p));
        let away = sub(&p, &nearest(&half(g), &p));
        let along = |(r, _): (M3, V3)| r[1] * away[0] + r[4] * away[1] + r[7] * away[2];
        n.gap > THIN && self.bar(&half(g)).is_some_and(|b| along(b) > 0.5 * n.gap)
    }

    pub fn through(&self) -> bool {
        self.way == Way::Through
    }

    /// Axes along the flight, away from the edge and along it, and the point of the edge.
    fn bar(&self, half: &[Real; 2]) -> Option<(M3, V3)> {
        let (p, t) = (&self.p, &self.dir);
        let (a, side) = match self.way {
            Way::Through => return None,
            Way::Keep => (0, 1.0),
            Way::Left => (1, 1.0),
            Way::Right => (1, -1.0),
            Way::Over => (2, 1.0),
            Way::Under => (2, -1.0),
        };
        let (mut c, away) = if a == 0 {
            let c = nearest(half, p);
            (c, sub(p, &c))
        } else {
            let b = 3 - a;
            let (mut c, mut bar) = ([0.0; 3], [0.0; 3]);
            c[a] = side * (half[a - 1] + RIM);
            c[b] = limit(p[b], half[b - 1] + RIM);
            bar[b] = 1.0;
            let n = cross(t, &bar);
            if norm(&n) < ALONG {
                return None;
            }
            (c, if n[a] * side < 0.0 || n[a] == 0.0 && side < 0.0 { scale(&n, -1.0) } else { n })
        };
        let n = sub(&away, &scale(t, dot(t, &away)));
        if norm(&n) < THIN {
            return None;
        }
        let n = unit(&n);
        let k = cross(t, &n);
        c = add(&c, &scale(t, dot(t, &sub(p, &c))));
        Some(([t[0], n[0], k[0], t[1], n[1], k[1], t[2], n[2], k[2]], c))
    }

    /// How far to the side this way is, and where that ends.
    fn shift(&self, half: &[Real; 2], keep: Real) -> Option<(Real, V3)> {
        let (p, t) = (&self.p, &self.dir);
        if self.way != Way::Through {
            let (r, c) = self.bar(half)?;
            let n = [r[1], r[4], r[7]];
            let short = (keep - dot(&n, &sub(p, &c))).max(0.0);
            return Some((short, add(p, &scale(&n, short))));
        }
        let room = |a: usize| half[a - 1] - keep * t[0].hypot(t[a]) / t[0].abs();
        if t[0].abs() < ALONG || room(1) <= 0.0 || room(2) <= 0.0 {
            return None;
        }
        let at = |a: usize| p[a] - t[a] * p[0] / t[0];
        let to = |a: usize| limit(at(a), room(a));
        let inside = at(1).abs() < half[0] && at(2).abs() < half[1];
        let far = (to(1) - at(1)).hypot(to(2) - at(2));
        Some((if inside { INSIDE * far } else { far }, [0.0, to(1), to(2)]))
    }

    /// The shortest way that was not tried yet, one that ends in another frame last.
    pub fn next(&self, v: &Vehicle, gates: &[Gate], z_min: Real) -> Option<Self> {
        let g = &gates[self.gate];
        let mut best: Option<(Real, Self)> = None;
        for (i, way) in WAYS.into_iter().enumerate() {
            let d = Detour { way, tried: self.tried | 1 << i, more: 0.0, ..*self };
            let Some((cost, _)) = d.shift(&half(g), keep(v, g)).filter(|_| self.tried >> i & 1 == 0) else { continue };
            let p = d.spot(v, g);
            if p[2] < z_min + LOW {
                continue;
            }
            let taken = gates.iter().enumerate().any(|(j, g)| j != self.gate && distance(g, &p) < keep(v, g));
            let cost = cost + if taken { 10.0 } else { 0.0 };
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, d));
            }
        }
        best.map(|b| b.1)
    }

    pub fn spot(&self, v: &Vehicle, g: &Gate) -> V3 {
        let to = self.shift(&half(g), keep(v, g)).map_or(self.p, |s| s.1);
        add(&g.p, &mv3(&gate_rot(g.yaw, g.pitch), &to))
    }

    pub fn aim(&self, v: &Vehicle, g: &Gate) -> Aim {
        let (r, half, gap) = (gate_rot(g.yaw, g.pitch), half(g), keep(v, g) + self.more);
        match self.bar(&half) {
            Some((axes, c)) => Aim::Beside { p: add(&g.p, &mv3(&r, &c)), r: mm3(&r, &axes), gap },
            None => {
                let f = if self.dir[0] < 0.0 { -1.0 } else { 1.0 };
                Aim::Open { p: g.p, r: mm3(&r, &[f, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 1.0]), half, gap }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::hover;
    use crate::presets::{kingfisher, split_s};

    fn gate(r: &mut Rng) -> Gate {
        Gate {
            p: [3.0, -2.0, 20.0],
            yaw: r.range(-3.0, 3.0),
            pitch: r.range(-0.5, 0.5),
            margin: 0.2,
            ..split_s(8).gates[0].clone()
        }
    }

    fn wild(r: &mut Rng, g: &Gate) -> Vec<[Real; NX]> {
        let way = [11.0, 4.5, 1.0];
        let node = |k: usize| {
            let mut x = hover(&kingfisher(), g.p, 0.0);
            for i in 0..3 {
                x[i] += 0.1 * (k as Real - 3.0) * way[i] + 0.4 * r.normal();
                x[V + i] = way[i] + r.normal();
            }
            x
        };
        (0..7).map(node).collect()
    }

    #[test]
    fn every_way_keeps_the_gap_on_a_straight_line() {
        let v = kingfisher();
        let mut r = Rng::new(3);
        let mut seen = [0; 6];
        for _ in 0..300 {
            let g = gate(&mut r);
            let dir = unit(&core::array::from_fn(|_| r.normal()));
            let p = add(&g.p, &core::array::from_fn(|_| r.range(-1.3, 1.3)));
            let near = Near { gate: 0, at: 0.0, gap: 0.0, p, v: scale(&dir, 7.0) };
            let mut d = Detour::new(&v, core::slice::from_ref(&g), 0.3, &near, false);
            while let Some(now) = d {
                let (aim, spot) = (now.aim(&v, &g), now.spot(&v, &g));
                let mut x = hover(&v, spot, 0.0);
                x[V..V + 3].copy_from_slice(&near.v);
                assert!(aim.spare(&x) > -1e-9, "{now:?} {}", aim.spare(&x));
                let gap = (-400..=400).map(|i| distance(&g, &add(&spot, &scale(&dir, 0.01 * i as Real))));
                let least = gap.fold(Real::INFINITY, Real::min);
                assert!(least > keep(&v, &g) - 1e-3 || now.way == Way::Keep, "{now:?} {least}");
                seen[now.way as usize] += 1;
                d = now.next(&v, core::slice::from_ref(&g), 0.3);
            }
        }
        assert!(seen.iter().all(|&n| n > 30), "{seen:?}");
    }

    #[test]
    fn misses_no_place_that_is_too_close() {
        let mut r = Rng::new(8);
        let mut found = 0;
        for _ in 0..200 {
            let g = gate(&mut r);
            let x = wild(&mut r, &g);
            let line = Line { t: (0..7).map(|k| 0.1 * k as Real).collect(), x: &x };
            let near = close(&line, core::slice::from_ref(&g), |_| 0.6);
            let gap = |i: usize| distance(&g, &line.look(i as Real / 5000.0).0);
            for i in 1..3000 {
                if gap(i) < 0.599 && gap(i) < gap(i - 1) && gap(i) < gap(i + 1) {
                    let at = i as Real / 5000.0;
                    let seen = near.iter().any(|n| (n.at - at).abs() < 0.02 && n.gap < gap(i) + 1e-3);
                    assert!(seen, "{at}: {} {near:?}", gap(i));
                    found += 1;
                }
            }
        }
        assert!(found > 100, "{found}");
    }

    #[test]
    fn the_side_of_the_line_is_the_first_choice() {
        let v = kingfisher();
        let mut r = Rng::new(5);
        for _ in 0..200 {
            let g = gate(&mut r);
            let x = wild(&mut r, &g);
            let line = Line { t: (0..7).map(|k| 0.1 * k as Real).collect(), x: &x };
            for n in close(&line, core::slice::from_ref(&g), |_| 0.38).iter().filter(|n| n.gap > 0.01) {
                if n.at < 1e-3 || n.at > 0.599 {
                    continue;
                }
                let d = Detour::new(&v, core::slice::from_ref(&g), 0.3, n, true).unwrap();
                assert!(d.way == Way::Keep && d.sees(&g, n), "{d:?}");
                let (x, aim) = (hover(&v, n.p, 0.0), d.aim(&v, &g));
                assert!(aim.plane(&x).abs() < 1e-9);
                assert!((aim.spare(&x) + keep(&v, &g) - n.gap).abs() < 2e-3, "{n:?} {}", aim.spare(&x));
            }
        }
    }
}
