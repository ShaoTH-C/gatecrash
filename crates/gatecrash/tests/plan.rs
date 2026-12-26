use gatecrash::model::hover;
use gatecrash::plan::{Plan, PLAN_ROW};
use gatecrash::presets::{kingfisher, split_s};
use gatecrash::types::*;

const FILE: &[u8] = include_bytes!("data/plan-split-s-kingfisher-090.bin");

fn plan() -> Plan {
    Plan::from_bytes(FILE).expect("fixture")
}

#[test]
fn bytes_round_trip() {
    let mut p = plan();
    assert_eq!((p.t.len(), p.gate_node.len()), (156, 8));
    assert_eq!(p.env, Env::nominal(&kingfisher()));
    assert!(p.converged && p.flyable() && p.infeasible_gate.is_none());
    assert_eq!(p.to_bytes(), FILE);
    p.env =
        Env { wind: [4.0, 0.0, -1.0], d_acc: [0.1, 0.2, 0.3], eta: [1.0, 0.9, 0.8, 0.7], f_max: [8.0, 7.0, 6.0, 5.0] };
    (p.converged, p.defect, p.violation, p.infeasible_gate) = (false, 2e-3, 0.3, Some(4));
    let back = Plan::from_bytes(&p.to_bytes()).unwrap();
    assert!(!back.flyable() && back == p);
    assert!(Plan::from_bytes(&FILE[..FILE.len() - 1]).is_none());
    assert!(Plan::from_bytes(&[]).is_none());
    let mut broken = FILE.to_vec();
    broken[16..24].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(Plan::from_bytes(&broken).is_none());
}

#[test]
fn samples_lie_on_the_nodes_and_between_them() {
    let (p, v) = (plan(), kingfisher());
    let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
    for k in 1..p.t.len() {
        p.sample(&v, p.t[k] - 1e-12, &mut x, &mut u);
        for i in 0..NX {
            assert!((x[i] - p.x[k * NX + i]).abs() < 1e-7, "node {k} entry {i}: {} {}", x[i], p.x[k * NX + i]);
        }
        assert_eq!(u[..], p.u[(k - 1) * NU..k * NU]);
        p.sample(&v, p.t[k], &mut x, &mut u);
        assert_eq!(x[..], p.x[k * NX..(k + 1) * NX]);
    }
}

#[test]
fn goes_straight_on_behind_the_last_gate() {
    let (p, v) = (plan(), kingfisher());
    let (mut a, mut b, mut u) = ([0.0; NX], [0.0; NX], [0.0; NU]);
    p.sample(&v, p.total, &mut a, &mut u);
    for dt in [0.1, 3.0] {
        p.sample(&v, p.total + dt, &mut b, &mut u);
        assert!((0..3).all(|i| (b[P + i] - a[P + i] - dt * a[V + i]).abs() < 1e-9));
        assert_eq!(b[V..W], a[V..W]);
        assert_eq!(b[W..], hover(&v, [0.0; 3], 0.0)[W..]);
        assert_eq!(u, b[F..]);
    }
    p.sample(&v, Real::NAN, &mut a, &mut u);
    assert_eq!(a[..], p.x[..NX]);
}

#[test]
fn rows_for_the_page() {
    let (p, v) = (plan(), kingfisher());
    let r = p.rows(&v, 0.01);
    assert_eq!(r.len(), 617 * PLAN_ROW);
    let last = &r[616 * PLAN_ROW..];
    assert!((last[0] - 6.16).abs() < 1e-5 && (last[1] - 78.880).abs() < 0.02, "{last:?}");
    assert!(r.chunks(PLAN_ROW).all(|c| c[10..].iter().all(|f| (0.0..=0.9001).contains(f))));
    let gate = &split_s(8).gates[0];
    assert!((last[2] as Real - gate.p[0]).abs() < 0.1);
    assert!(p.rows(&v, 0.0).is_empty());
}
