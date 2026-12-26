use gatecrash::frame::distance;
use gatecrash::math::{add, gate_rot, mtv3, norm, rot_t, sub};
use gatecrash::model::step;
use gatecrash::plan::{solve, Plan, PlanCfg, Planner};
use gatecrash::presets::{cpc, kingfisher, split_s};
use gatecrash::types::*;

fn cfg(rho: Real) -> PlanCfg {
    PlanCfg { rho, eps_side: 0.0, ..Default::default() }
}

/// a steady wind and one rotor at four fifths
fn rough(v: &Vehicle) -> Env {
    Env { wind: [4.0, 0.0, 0.0], eta: [1.0, 1.0, 0.8, 1.0], ..Env::nominal(v) }
}

fn flies(p: &Plan) -> bool {
    p.defect < 1e-3 && p.violation < 1e-2
}

fn settled() -> (Vehicle, Track, Planner) {
    let (v, t) = (kingfisher(), split_s(8));
    let mut p = Planner::new(&v, &t, &Env::nominal(&v), cfg(0.9));
    assert!(p.iterate(200).converged);
    (v, t, p)
}

/// seconds from the file that `gen_plan_ipopt.py` writes
fn ipopt(name: &str) -> Real {
    let line = include_str!("data/plan_ipopt.txt").lines().find(|l| l.starts_with(name)).expect(name);
    line.split_whitespace().last().unwrap().parse().unwrap()
}

/// The room beside the passes is not in the reference, it costs a little.
fn as_fast(p: &Plan, name: &str) -> bool {
    (-0.001..0.003).contains(&(p.total / ipopt(name) - 1.0))
}

/// The inputs alone, in steps of a millisecond: how far off centre each gate is passed, sideways or up, and the time
/// at the last.
fn replay(v: &Vehicle, t: &Track, p: &Plan) -> (Vec<Real>, Real) {
    let mut x: [Real; NX] = p.x[..NX].try_into().unwrap();
    let mut across = Vec::new();
    let mut now = 0.0;
    let last = p.t.len() - 2;
    for k in (0..=last).chain([last; 5]) {
        let u: [Real; NU] = p.u[k * NU..(k + 1) * NU].try_into().unwrap();
        let h = p.t[k + 1] - p.t[k];
        let n = (h / 0.001).ceil();
        for _ in 0..n as usize {
            if across.len() == t.order.len() {
                break;
            }
            let mut next = [0.0; NX];
            step(v, &p.env, &x, &u, h / n, 1, &mut next);
            now += h / n;
            let g = &t.gates[t.order[across.len()]];
            let r = gate_rot(g.yaw, g.pitch);
            let local = |x: &[Real; NX]| mtv3(&r, &sub(&[x[0], x[1], x[2]], &g.p));
            let (a, b) = (local(&x), local(&next));
            let off = b[1].abs().max(b[2].abs());
            if a[0] < 0.0 && b[0] >= 0.0 && off < 1.2 {
                across.push(off);
            }
            x = next;
        }
    }
    (across, now)
}

/// Least gap between the body and a frame, every millisecond, beyond what the gates ask for.
fn spare(v: &Vehicle, t: &Track, p: &Plan) -> Real {
    let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
    let mut least = Real::INFINITY;
    for i in 0..=(p.total * 1000.0) as usize {
        p.sample(v, i as Real * 1e-3, &mut x, &mut u);
        for g in &t.gates {
            least = least.min(distance(g, &[x[0], x[1], x[2]]) - v.radius - g.margin);
        }
    }
    least
}

/// Moves gate i along a path, n iterations per step. The steps without a new line, all and in a row, `plan` stays the
/// last one that can be flown.
fn drag(p: &mut Planner, t: &mut Track, i: usize, path: impl Iterator<Item = [Real; 3]>, n: u32) -> (u32, u32) {
    let home = t.gates[i].p;
    let (mut late, mut run, mut row) = (0, 0, 0u32);
    for d in path {
        t.gates[i].p = add(&home, &d);
        p.move_gate(i, &t.gates[i]);
        let q = p.iterate(n);
        assert!(q.defect < 1e-3 && q.x.iter().chain(&q.u).chain(&q.t).all(|a| a.is_finite()));
        run = if flies(q) { 0 } else { run + 1 };
        late += (run > 0) as u32;
        row = row.max(run);
    }
    (late, row)
}

#[test]
fn vertical_sprint() {
    let v = cpc();
    let up = -core::f64::consts::FRAC_PI_2 as Real;
    let shape = GateShape::Rect { w: 2.0, h: 2.0 };
    let gate = Gate { p: [0.0, 0.0, 13.0], yaw: 0.0, pitch: up, shape, margin: 0.0 };
    let t = Track {
        name: "up".into(),
        start_p: [0.0, 0.0, 1.0],
        start_yaw: 0.0,
        gates: vec![gate],
        order: vec![0],
        z_min: 0.0,
        end: None,
    };
    let p = solve(&v, &t, &Env::nominal(&v), PlanCfg { eps_r: 1e-6, ..cfg(1.0) });
    let best = (2.0 * 12.0 / (4.0 * v.f_max / v.mass - G)).sqrt();
    assert!(p.converged && (p.total / best - 1.0).abs() < 0.005, "{} {best}", p.total);
}

#[test]
fn as_fast_as_ipopt_on_the_same_mesh() {
    for (v, rho) in [(kingfisher(), 0.9), (cpc(), 1.0)] {
        let t = split_s(8);
        let p = solve(&v, &t, &Env::nominal(&v), cfg(rho));
        assert!(p.converged && p.iters < 60, "{} iterations", p.iters);
        assert!(as_fast(&p, &v.name), "{} {}", v.name, p.total);

        let (across, end) = replay(&v, &t, &p);
        assert_eq!(across.len(), 8);
        assert!((end / p.total - 1.0).abs() < 0.005, "{end} {}", p.total);
        assert!(across.iter().all(|&a| a < 1.2 - v.radius), "{across:?}");
    }
}

#[test]
fn as_fast_as_ipopt_without_a_body() {
    let v = Vehicle { radius: 0.0, ..kingfisher() };
    let mut t = split_s(8);
    t.gates.iter_mut().for_each(|g| g.margin = 0.0);
    let p = solve(&v, &t, &Env::nominal(&v), cfg(0.9));
    assert!(p.converged && (p.total / ipopt("point") - 1.0).abs() < 0.001, "{}", p.total);
}

#[test]
fn knows_the_wind_and_a_weak_rotor() {
    let (v, t) = (kingfisher(), split_s(8));
    let env = rough(&v);
    let p = solve(&v, &t, &env, cfg(0.9));
    assert!(p.converged && p.env == env);
    assert!((-0.001..0.004).contains(&(p.total / ipopt("rough") - 1.0)), "{}", p.total);
    let (across, end) = replay(&v, &t, &p);
    assert_eq!(across.len(), 8);
    assert!((end / p.total - 1.0).abs() < 0.005, "{end} {}", p.total);
    let most = |i: usize| p.x.chunks(NX).map(|x| x[F + i]).fold(0.0, Real::max) * env.eta[i];
    assert!((0..4).all(|i| most(i) <= 0.9 * env.eta[i] * v.f_max));
    assert!(most(2) > 0.71 * v.f_max && most(2) < 0.721 * v.f_max, "{}", most(2));
}

#[test]
fn follows_other_conditions() {
    let (v, t) = (kingfisher(), split_s(8));
    let env = rough(&v);
    let mut p = Planner::new(&v, &t, &Env::nominal(&v), PlanCfg::default());
    let calm = p.iterate(200).total;
    p.set_env(&env);
    let q = p.iterate(15);
    assert!(q.env == env && flies(q), "{} {}", q.defect, q.violation);
    p.release();
    let q = p.iterate(u32::MAX);
    let cold = solve(&v, &t, &env, PlanCfg::default()).total;
    assert!(q.converged && (q.total / cold - 1.0).abs() < 0.001, "{} {cold}", q.total);

    let iters = q.iters;
    p.set_env(&env);
    let q = p.iterate(5);
    assert!(q.converged && q.iters == iters);
    for (next, n) in [(Env { wind: [4.3, 0.0, 0.0], ..env }, 4), (Env { f_max: [0.95 * v.f_max; 4], ..env }, 8)] {
        p.set_env(&next);
        let q = p.iterate(n);
        assert!(q.env == next && flies(q), "{:?} {} {}", q.env, q.defect, q.violation);
    }

    p.set_env(&Env::default());
    p.release();
    let q = p.iterate(u32::MAX);
    assert!(q.converged && q.env == Env::nominal(&v));
    assert!((q.total / calm - 1.0).abs() < 0.001, "{} {calm}", q.total);
}

#[test]
fn any_conditions_to_any_others() {
    let (v, t, mut p) = settled();
    let mut r = Rng::new(4);
    let mut lost = 0;
    for n in 0..40 {
        let env = Env {
            wind: core::array::from_fn(|_| r.range(-5.0, 5.0)),
            d_acc: core::array::from_fn(|_| r.range(-1.0, 1.0)),
            eta: core::array::from_fn(|_| r.range(0.7, 1.0)),
            f_max: [v.f_max * r.range(0.9, 1.05); 4],
        };
        p.set_env(&env);
        p.release();
        let q = p.iterate(u32::MAX);
        if q.converged {
            assert!(q.env == env && spare(&v, &t, q) > -5e-3, "{n}: {}", spare(&v, &t, q));
        } else {
            assert!(!solve(&v, &t, &env, cfg(0.9)).converged, "{n}: {} {}", q.defect, q.violation);
            lost += 1;
        }
    }
    assert!(lost <= 1, "{lost} of 40 not converged");
}

#[test]
fn no_line_without_a_rotor() {
    let (v, _, mut p) = settled();
    let env = Env::nominal(&v);
    p.set_env(&Env { eta: [1.0, 1.0, 0.0, 1.0], ..env });
    p.release();
    let q = p.iterate(400);
    assert!(!q.converged && q.x.iter().chain(&q.u).chain(&q.t).all(|a| a.is_finite()));
    p.set_env(&env);
    p.release();
    assert!(p.iterate(200).converged);
    p.set_env(&Env { wind: [Real::NAN, 0.0, 0.0], ..env });
    assert!(p.iterate(1).converged);
}

#[test]
fn one_iteration_per_event_holds_the_line() {
    let (_, mut t, mut p) = settled();
    let best = p.plan().total;
    let path = (1..=20).chain((0..20).rev()).map(|i| [0.0, 0.1 * i as Real, 0.0]);
    let (late, _) = drag(&mut p, &mut t, 2, path, 1);
    assert!(late <= 1, "{late} of 40 steps without a line");
    p.release();
    let q = p.iterate(u32::MAX);
    assert!(q.converged && (q.total / best - 1.0).abs() < 0.0005, "{} {best}", q.total);
}

#[test]
fn a_drag_ends_where_a_fresh_plan_does() {
    let (v, mut t) = (kingfisher(), split_s(8));
    let env = Env::nominal(&v);
    let mut p = Planner::new(&v, &t, &env, PlanCfg::default());
    p.iterate(200);
    let path = (1..=40).map(|i| [0.0, 0.05 * i as Real, 0.0]);
    let (late, row) = drag(&mut p, &mut t, 2, path, 1);
    assert!(late <= 10 && row <= 6, "{late} of 40 steps without a line, {row} in a row");
    p.release();
    let q = p.iterate(u32::MAX);
    let fresh = solve(&v, &t, &env, PlanCfg::default());
    assert!(q.converged && q.total < fresh.total + 1e-3, "{} {}", q.total, fresh.total);
}

#[test]
fn settles_after_a_jump() {
    let (_, t, mut p) = settled();
    let mut g = t.gates[2].clone();
    g.p[1] += 0.5;
    let before = p.plan().iters;
    p.move_gate(2, &g);
    p.release();
    let q = p.iterate(100);
    assert!(q.converged && q.iters - before <= 12, "{}", q.iters - before);
    assert!(as_fast(q, "moved"), "{}", q.total);
}

#[test]
fn random_moves_end_in_a_line() {
    let (v, t, base) = settled();
    let mut r = Rng::new(1);
    let mut lost = 0;
    for n in 0..200 {
        let i = (r.uniform() * 7.0) as usize;
        let mut g = t.gates[i].clone();
        let d = loop {
            let d = [r.range(-4.0, 4.0), r.range(-4.0, 4.0), r.range(-4.0, 4.0)];
            if norm(&d) < 4.0 {
                break d;
            }
        };
        for j in 0..3 {
            g.p[j] += d[j];
        }
        g.p[2] = g.p[2].max(1.0);
        g.yaw += r.range(-1.05, 1.05);
        let mut p = base.clone();
        p.move_gate(i, &g);
        p.release();
        let q = p.iterate(u32::MAX);
        assert!(q.x.iter().chain(&q.u).chain(&q.t).all(|a| a.is_finite()));
        let mut moved = t.clone();
        moved.gates[i] = g;
        if q.converged {
            assert!(spare(&v, &moved, q) > -5e-3, "move {n}: {}", spare(&v, &moved, q));
        } else {
            let cold = solve(&v, &moved, &Env::nominal(&v), cfg(0.9));
            assert!(!cold.converged, "move {n}: gate {i} by {d:?}, {} {}", q.defect, q.violation);
            lost += 1;
        }
    }
    assert!(lost <= 1, "{lost} of 200 without a line");
}

#[test]
fn keeps_away_from_every_frame() {
    let v = kingfisher();
    let mut r = Rng::new(5);
    for n in 0..40 {
        let mut t = split_s(8);
        for g in &mut t.gates {
            g.p = [g.p[0] + r.range(-1.5, 1.5), g.p[1] + r.range(-1.5, 1.5), (g.p[2] + r.range(-0.6, 1.0)).max(0.9)];
            g.yaw += r.range(-0.6, 0.6);
        }
        let p = solve(&v, &t, &Env::nominal(&v), PlanCfg::default());
        assert!(p.converged, "track {n}: {} {}", p.defect, p.violation);
        assert_eq!(p.gate_node.len(), 8);
        assert!(spare(&v, &t, &p) > -5e-3, "track {n}: {}", spare(&v, &t, &p));
    }
}

/// three gates in a row, the one in the middle moved and turned
fn row(y: Real, degrees: Real, order: &[usize]) -> Track {
    let gate = |x: Real, y: Real, yaw: Real| Gate { p: [x, y, 1.8], yaw, ..split_s(8).gates[0].clone() };
    Track {
        gates: vec![gate(6.0, 0.0, 0.0), gate(14.0, y, degrees.to_radians()), gate(22.0, 0.0, 0.0)],
        order: order.to_vec(),
        start_p: [0.0, 0.0, 1.8],
        ..split_s(8)
    }
}

#[test]
fn gates_across_the_line_and_against_it() {
    let v = kingfisher();
    for degrees in [60.0, 90.0, 120.0, 180.0] {
        let t = row(0.0, degrees, &[0, 1, 2]);
        let p = solve(&v, &t, &Env::nominal(&v), PlanCfg::default());
        assert!(p.converged && spare(&v, &t, &p) > -5e-3, "{degrees}: {} {}", p.violation, spare(&v, &t, &p));
    }
}

#[test]
fn past_a_gate_that_is_not_flown() {
    let v = kingfisher();
    for (y, degrees) in [(0.0, 0.0), (1.2, 0.0), (0.0, 90.0), (1.2, 90.0), (0.3, 80.0), (0.9, 45.0)] {
        let t = row(y, degrees, &[0, 2]);
        let p = solve(&v, &t, &Env::nominal(&v), PlanCfg::default());
        assert!(p.converged && spare(&v, &t, &p) > -5e-3, "{y} {degrees}: {} {}", p.violation, spare(&v, &t, &p));
        assert!(p.total < 1.1 * solve(&v, &row(9.0, 0.0, &[0, 2]), &Env::nominal(&v), PlanCfg::default()).total);
    }
}

#[test]
fn not_through_a_post() {
    let v = kingfisher();
    let gate = |p: [Real; 3], degrees: Real| Gate { p, yaw: degrees.to_radians(), ..split_s(8).gates[0].clone() };
    let aslant = vec![gate([2.0, -8.0, 2.0], 0.0)];
    let along = vec![gate([20.0, 0.0, 1.5], 0.0), gate([10.0, 0.1, 1.5], 90.0)];
    for gates in [aslant, along] {
        let t = Track { gates, order: vec![0], start_p: [0.0, 0.0, 1.5], ..split_s(8) };
        let p = solve(&v, &t, &Env::nominal(&v), PlanCfg::default());
        assert!(p.converged && spare(&v, &t, &p) > -5e-3, "{} {}", p.violation, spare(&v, &t, &p));
    }
}

#[test]
fn line_gives_way_to_a_frame() {
    let v = kingfisher();
    for step in [0.05, -0.05] {
        let mut t = split_s(8);
        let mut p = Planner::new(&v, &t, &Env::nominal(&v), PlanCfg::default());
        p.iterate(200);
        let path = (1..=30).map(|i| [step * i as Real, 0.0, 0.0]);
        let (late, row) = drag(&mut p, &mut t, 4, path, 2);
        assert!(late <= 22 && row <= 10, "{step}: {late} of 30 steps without a line, {row} in a row");
        p.release();
        let q = p.iterate(u32::MAX);
        assert!(q.converged && spare(&v, &t, q) > -5e-3);
    }
}

#[test]
fn says_which_gate_is_in_the_way() {
    let (_, t, mut p) = settled();
    let mut g = t.gates[2].clone();
    g.p[2] = -2.0;
    p.move_gate(2, &g);
    p.release();
    let q = p.iterate(200);
    assert_eq!((q.converged, q.infeasible_gate), (false, Some(2)));
    p.move_gate(2, &t.gates[2]);
    p.release();
    let q = p.iterate(200);
    assert_eq!((q.converged, q.infeasible_gate), (true, None));

    let mut turned = t.gates[5].clone();
    turned.yaw += core::f64::consts::PI as Real;
    p.move_gate(5, &turned);
    p.release();
    let q = p.iterate(400);
    assert!(q.converged || q.infeasible_gate.is_some());

    let total = q.total;
    turned.p[0] = Real::NAN;
    p.move_gate(5, &turned);
    p.move_gate(99, &t.gates[0]);
    assert_eq!(p.iterate(10).total, total);
}

#[test]
fn says_so_only_when_it_is_over() {
    let (v, t) = (kingfisher(), split_s(8));
    let mut base = Planner::new(&v, &t, &Env::nominal(&v), PlanCfg::default());
    base.iterate(200);
    for way in [[0.0, -3.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]] {
        let (mut p, mut g) = (base.clone(), t.gates[4].clone());
        g.p = add(&g.p, &way);
        p.move_gate(4, &g);
        p.iterate(1);
        p.release();
        while !p.plan().converged {
            assert_eq!(p.iterate(1).infeasible_gate, None, "gate moved by {way:?}");
        }
    }
}

#[test]
fn stops_at_the_end() {
    let v = kingfisher();
    let mut t = split_s(2);
    t.end = Some(End { p: [9.0, 0.0, 1.5], yaw: 0.0, r: 0.05, rest: true });
    let p = solve(&v, &t, &Env::nominal(&v), cfg(0.9));
    assert!(p.converged);
    assert_eq!(p.gate_node.len(), 3);
    let x = &p.x[p.x.len() - NX..];
    assert!(norm(&sub(&[x[0], x[1], x[2]], &[9.0, 0.0, 1.5])) < 0.051 && norm(&[x[V], x[V + 1], x[V + 2]]) < 0.051);
}

#[test]
fn track_without_gates() {
    let (v, t) = (kingfisher(), split_s(8));
    let env = Env::nominal(&v);
    let p = solve(&v, &Track { gates: vec![], ..split_s(8) }, &env, cfg(0.9));
    assert!(p.converged && p.total < 0.1, "{}", p.total);
    let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
    p.sample(&v, 0.0, &mut x, &mut u);
    assert_eq!([x[0], x[1], x[2]], t.start_p);

    let p = solve(&v, &Track { order: vec![0, 9], ..t }, &env, cfg(0.9));
    assert_eq!((p.gate_node.len(), p.converged), (1, true));
}

#[test]
fn nose_ahead() {
    let (v, t) = (kingfisher(), split_s(8));
    let p = solve(&v, &t, &Env::nominal(&v), PlanCfg::default());
    assert!(p.converged && p.total < 1.02 * ipopt("kingfisher"), "{}", p.total);
    let (mut slip, mut n) = (0.0, 0.0);
    for x in p.x.chunks(NX) {
        let b = rot_t(&[x[Q], x[Q + 1], x[Q + 2], x[Q + 3]], &[x[V], x[V + 1], x[V + 2]]);
        if norm(&b) > 2.0 {
            slip += (b[1].abs() / norm(&b)).asin().to_degrees();
            n += 1.0;
        }
    }
    assert!(slip / n < 10.0, "{}", slip / n);
}

#[cfg(feature = "json")]
#[test]
fn long_way_against_the_wind() {
    let v = kingfisher();
    let t = gatecrash::json::track(include_str!("../../../data/tracks/alphapilot.json")).unwrap();
    for (rotor, wind) in [(0.9, [2.5, -7.6, 0.0]), (0.7, [1.2, -3.8, 0.0]), (0.7, [-6.5, -4.7, 0.0])] {
        let env = Env { wind, eta: [1.0, 1.0, rotor, 1.0], ..Env::nominal(&v) };
        let p = solve(&v, &t, &env, PlanCfg::default());
        assert!(p.converged, "{rotor} {wind:?}: {} {}", p.defect, p.violation);
        assert!(spare(&v, &t, &p) > -5e-3);
    }
}

#[cfg(feature = "json")]
#[test]
fn room_for_the_body_on_every_track() {
    let v = kingfisher();
    for text in [
        include_str!("../../../data/tracks/split-s.json"),
        include_str!("../../../data/tracks/figure8.json"),
        include_str!("../../../data/tracks/oval.json"),
        include_str!("../../../data/tracks/alphapilot.json"),
    ] {
        let t = gatecrash::json::track(text).unwrap();
        let p = solve(&v, &t, &Env::nominal(&v), PlanCfg::default());
        assert!(p.converged && spare(&v, &t, &p) > -5e-3, "{}: {}", t.name, spare(&v, &t, &p));
    }
}
