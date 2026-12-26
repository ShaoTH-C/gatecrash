use crate::math::*;
use crate::types::*;

/// From a point to the frame of a gate, a flat ring of width `RIM` around the opening. A ball has none.
pub fn distance(g: &Gate, p: &V3) -> Real {
    let GateShape::Rect { w, h } = g.shape else { return Real::INFINITY };
    let d = mtv3(&gate_rot(g.yaw, g.pitch), &sub(p, &g.p));
    let (y, z) = (d[1].abs() - 0.5 * w, d[2].abs() - 0.5 * h);
    let beside = if y < 0.0 && z < 0.0 { y.max(z) } else { (y - RIM).max(0.0).hypot((z - RIM).max(0.0)) };
    d[0].hypot(beside)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_point_of_the_ring() {
        let g =
            Gate { p: [1.0, -2.0, 3.0], yaw: 0.7, pitch: -0.4, shape: GateShape::Rect { w: 2.0, h: 1.4 }, margin: 0.3 };
        let r = gate_rot(g.yaw, g.pitch);
        let place = |d: [Real; 3]| add(&g.p, &mv3(&r, &d));
        let steps = |half: Real| (0..=230).map(move |i| half * (i as Real / 115.0 - 1.0));
        let ring: Vec<V3> = steps(1.0 + RIM)
            .flat_map(|y| steps(0.7 + RIM).map(move |z| [0.0, y, z]))
            .filter(|d| d[1].abs() >= 1.0 || d[2].abs() >= 0.7)
            .map(place)
            .collect();
        let mut rng = Rng::new(4);
        for _ in 0..200 {
            let p = place([rng.range(-1.0, 1.0), rng.range(-2.0, 2.0), rng.range(-1.5, 1.5)]);
            let near = ring.iter().map(|q| norm(&sub(q, &p))).fold(Real::INFINITY, Real::min);
            let d = distance(&g, &p);
            assert!(d <= near + 1e-9 && near - d < 0.012, "{p:?}: {d} {near}");
        }
        assert_eq!(distance(&Gate { shape: GateShape::Ball { r: 0.3 }, ..g.clone() }, &g.p), Real::INFINITY);
    }
}
