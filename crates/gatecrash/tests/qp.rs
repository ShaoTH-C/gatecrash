#![cfg(not(feature = "f32"))]

mod cases;

use cases::{read, Case};
use gatecrash::qp::{Dims, Qp, QpStatus, Solver, INF};
use gatecrash::types::{Real, Rng};

fn cases() -> Vec<Case> {
    read(include_bytes!("data/qp_cases.bin"))
}

fn case(name: &str) -> Case {
    cases().into_iter().find(|c| c.name == name).unwrap()
}

fn solver(c: &Case, tol: Real) -> Solver {
    let mut s = Solver::new(c.dims);
    *s.qp() = c.qp.clone();
    s.tol = tol;
    s
}

fn dot(a: &[Real], b: &[Real]) -> Real {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn column(m: &[Real], cols: usize, j: usize, v: &[Real]) -> Real {
    v.iter().enumerate().map(|(i, v)| m[i * cols + j] * v).sum()
}

fn size(v: &[Real]) -> Real {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[Real], b: &[Real]) -> Real {
    a.iter().zip(b).fold(0.0, |m: Real, (a, b)| m.max((a - b).abs())) / (1.0 + size(b))
}

/// largest violation of the optimality conditions
fn kkt(d: Dims, p: &Qp, s: &Solver) -> Real {
    let Dims { n, nx, nu, ng } = d;
    let (x, u, pi, lam) = (s.x(), s.u(), s.pi(), s.lam());
    let mut v = vec![distance(&x[..nx], &p.x0)];
    for k in 0..=n {
        let xk = &x[k * nx..][..nx];
        let lk = &lam[k * ng..][..ng];
        let (uk, pk) = if k < n { (&u[k * nu..][..nu], &pi[k * nx..][..nx]) } else { (&[][..], &[][..]) };
        for i in 0..nx {
            let at = k * nx + i;
            if k > 0 {
                let mut g =
                    p.q[at] + dot(&p.qq[at * nx..][..nx], xk) - pi[at - nx] + column(&p.cg[k * ng * nx..], nx, i, lk);
                if k < n {
                    g += column(&p.ss[k * nu * nx..], nx, i, uk) + column(&p.a[k * nx * nx..], nx, i, pk);
                }
                v.push(g.abs());
            }
            if k < n {
                v.push((dot(&p.a[at * nx..][..nx], xk) + dot(&p.b[at * nu..][..nu], uk) + p.c[at] - x[at + nx]).abs());
            }
        }
        for j in 0..uk.len() {
            let at = k * nu + j;
            let (below, above) = (uk[j] - p.lbu[at], p.ubu[at] - uk[j]);
            v.extend([-below, -above]);
            if p.lbu[at] < p.ubu[at] {
                let g = p.r[at]
                    + dot(&p.ss[at * nx..][..nx], xk)
                    + dot(&p.rr[at * nu..][..nu], uk)
                    + column(&p.b[k * nx * nu..], nu, j, pk)
                    + column(&p.dg[k * ng * nu..], nu, j, lk);
                v.extend([g * below.min(1.0), -g * above.min(1.0)]);
            }
        }
        for (i, l) in lk.iter().enumerate() {
            let at = k * ng + i;
            let g = dot(&p.cg[at * nx..][..nx], xk) + if k < n { dot(&p.dg[at * nu..][..nu], uk) } else { 0.0 };
            let (below, above) = (g - p.lg[at], p.ug[at] - g);
            let out = (-below).max(-above).max(0.0);
            if p.soft1[at] >= INF {
                v.push(out);
            } else {
                let rest = p.soft1[at] + p.soft2[at] * out - l.abs();
                v.extend([-rest, rest * out]);
            }
            v.extend([-l * below.clamp(0.0, 1.0), l * above.clamp(0.0, 1.0)]);
        }
    }
    v.into_iter().fold(0.0, Real::max)
}

#[test]
fn agrees_with_clarabel() {
    let all = cases();
    assert!(all.len() > 60);
    for c in &all {
        let mut s = solver(c, 1e-10);
        let i = s.solve(false, 60, false);
        assert_eq!(i.status, QpStatus::Solved, "{} {i:?}", c.name);
        assert!((i.objective - c.objective).abs() < 1e-6 * (1.0 + c.objective.abs()), "{} {i:?}", c.name);
        if c.unique {
            assert!(distance(s.x(), &c.x) < 1e-6 && distance(s.u(), &c.u) < 1e-6, "{}", c.name);
        }
        let r = kkt(c.dims, &c.qp, &s);
        assert!(r < 1e-8 * (1.0 + size(s.lam()) + size(s.pi())), "{} {r}", c.name);
    }
}

#[test]
fn dynamics_and_gate_planes_hold_to_rounding() {
    for name in ["planner", "planner loose"] {
        let c = case(name);
        let mut s = solver(&c, 1e-8);
        let i = s.solve(false, 60, false);
        assert_eq!(i.status, QpStatus::Solved);
        assert!(i.res_eq < 1e-11, "{i:?}");
        for k in 0..(c.dims.n + 1) * c.dims.ng {
            if c.qp.lg[k] == c.qp.ug[k] {
                let x = &s.x()[k / c.dims.ng * c.dims.nx..][..c.dims.nx];
                assert!((dot(&c.qp.cg[k * c.dims.nx..][..c.dims.nx], x) - c.qp.lg[k]).abs() < 1e-11);
            }
        }
        for (j, u) in s.u().iter().enumerate() {
            assert!(c.qp.lbu[j] < c.qp.ubu[j] || *u == c.qp.lbu[j]);
        }
    }
}

#[test]
fn soft_rows_equal_hard_ones_above_the_multiplier() {
    let mut tried = 0;
    for mut c in cases() {
        if !c.unique || c.dims.ng == 0 || c.qp.soft1.iter().any(|v| *v < INF) {
            continue;
        }
        let mut hard = solver(&c, 1e-10);
        assert_eq!(hard.solve(false, 60, false).status, QpStatus::Solved);
        c.qp.soft1.fill(2.0 * size(hard.lam()) + 1.0);
        let mut soft = solver(&c, 1e-10);
        let i = soft.solve(false, 60, false);
        assert_eq!(i.status, QpStatus::Solved, "{} {i:?}", c.name);
        assert!(distance(soft.x(), hard.x()) < 1e-6 && distance(soft.lam(), hard.lam()) < 1e-5, "{}", c.name);
        tried += 1;
    }
    assert!(tried >= 8);
}

fn shake(v: &mut [Real], rng: &mut Rng, by: Real) {
    for v in v.iter_mut().filter(|v| v.abs() < INF) {
        *v *= 1.0 + by * rng.normal();
    }
}

#[test]
fn warm_start_saves_iterations() {
    let mut rng = Rng::new(5);
    for (name, by) in [("mpc", 0.03), ("planner", 0.001)] {
        let c = case(name);
        let (mut warm, mut cold) = (0, 0);
        let mut s = solver(&c, 1e-8);
        s.solve(false, 60, false);
        for _ in 0..10 {
            let p = s.qp();
            for v in [&mut p.a, &mut p.b, &mut p.c, &mut p.q, &mut p.ubu, &mut p.lbu] {
                shake(v, &mut rng, by);
            }
            let mut t = Solver::new(c.dims);
            *t.qp() = p.clone();
            let (a, b) = (s.solve(true, 60, false), t.solve(false, 60, false));
            assert_eq!((a.status, b.status), (QpStatus::Solved, QpStatus::Solved));
            assert!((a.objective - b.objective).abs() < 1e-6 * (1.0 + b.objective.abs()));
            warm += a.iters;
            cold += b.iters;
        }
        assert!(warm < cold, "{name}: {warm} warm, {cold} cold");
    }
}

#[test]
fn realtime_runs_a_fixed_number_of_iterations() {
    let c = case("mpc");
    let mut s = solver(&c, 1e-8);
    s.solve(false, 60, false);
    let (x1, u1) = (s.x()[c.dims.nx..2 * c.dims.nx].to_vec(), s.u()[c.dims.nu..2 * c.dims.nu].to_vec());
    s.shift();
    assert_eq!((&s.x()[..c.dims.nx], &s.u()[..c.dims.nu]), (&x1[..], &u1[..]));
    s.qp().x0.copy_from_slice(&x1);
    for iters in [1, 4, 25] {
        let i = s.solve(true, iters, true);
        assert_eq!(i.iters, iters);
        assert!(s.u().iter().all(|u| u.is_finite()));
    }
    assert_eq!(s.solve(true, 6, true).status, QpStatus::Solved);
}

#[test]
fn rows_of_the_fixed_start_do_not_block() {
    let mut c = case("mpc");
    let Dims { nx, nu, .. } = c.dims;
    c.qp.cg[..nx].fill(0.0);
    c.qp.dg[..nu].fill(0.0);
    c.qp.cg[2] = 1.0;
    (c.qp.lg[0], c.qp.ug[0], c.qp.soft1[0]) = (-INF, c.qp.x0[2], INF);
    let mut s = solver(&c, 1e-10);
    assert_eq!((s.solve(false, 60, false).status, s.lam()[0]), (QpStatus::Solved, 0.0));
    let u = s.u().to_vec();
    s.qp().ug[0] -= 0.1;
    let i = s.solve(false, 60, false);
    assert_eq!((i.status, i.iters), (QpStatus::MaxIter, 60));
    assert!((i.res_ineq - 0.1).abs() < 1e-12 && distance(s.u(), &u) < 1e-6, "{i:?}");
}

#[test]
fn infeasible_problem_is_reported() {
    let mut c = case("mpc");
    c.qp.soft1.fill(INF);
    let row = 7 * c.dims.ng;
    c.qp.lg[row] = 500.0;
    c.qp.ug[row] = 510.0;
    let mut s = solver(&c, 1e-8);
    let i = s.solve(false, 60, false);
    assert_ne!(i.status, QpStatus::Solved);
    assert!(i.res_eq.max(i.res_ineq) > 1.0 && i.objective.is_finite());
    assert!([s.x(), s.u(), s.pi(), s.lam()].iter().all(|v| v.iter().all(|v| v.is_finite())));

    *s.qp() = case("mpc").qp;
    assert_eq!(s.solve(true, 60, false).status, QpStatus::Solved);

    s.qp().c[3] = Real::NAN;
    assert_eq!(s.solve(false, 60, false).status, QpStatus::Failed);
}
