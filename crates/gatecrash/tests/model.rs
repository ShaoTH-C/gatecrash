use gatecrash::{math::*, model::*, presets, types::*};
use std::time::Instant;

fn vehicles() -> [Vehicle; 2] {
    [presets::cpc(), presets::kingfisher()]
}

type Case = (Env, [Real; NX], [Real; NU]);

fn random(v: &Vehicle, r: &mut Rng) -> Case {
    let mut e = Env::nominal(v);
    e.wind = scale(&r.normal3(), 4.0);
    e.d_acc = r.normal3();
    e.eta = core::array::from_fn(|_| r.range(0.5, 1.1));
    let mut x = [0.0; NX];
    let q = qexp(&scale(&unit(&r.normal3()), r.range(0.0, 3.1)));
    for i in 0..3 {
        x[P + i] = r.range(-10.0, 10.0);
        x[V + i] = r.range(-15.0, 15.0);
        x[W + i] = v.omega_max[i] * r.range(-1.0, 1.0);
    }
    x[Q..W].copy_from_slice(&q);
    for i in 0..4 {
        x[F + i] = r.range(v.f_min, v.f_max);
    }
    (e, x, core::array::from_fn(|_| r.range(v.f_min, v.f_max)))
}

fn next(v: &Vehicle, e: &Env, x: &[Real; NX], u: &[Real; NU], h: Real, n: u32) -> [Real; NX] {
    let mut xn = [0.0; NX];
    step(v, e, x, u, h, n, &mut xn);
    xn
}

#[test]
fn hover_is_an_equilibrium() {
    for v in vehicles() {
        let e = Env::nominal(&v);
        let x = hover(&v, [1.0, 2.0, 3.0], 0.7);
        let u = [x[F], x[F + 1], x[F + 2], x[F + 3]];
        let mut dx = [1.0; NE];
        deriv(&v, &e, &x, &u, &mut dx);
        assert!(dx.iter().all(|d| d.abs() < 1e-13), "{dx:?}");
        let xn = next(&v, &e, &x, &u, 0.05, 2);
        assert!((0..NX).all(|i| (xn[i] - x[i]).abs() < 1e-13), "{xn:?}");
    }
}

#[test]
fn tumbling_keeps_energy_and_momentum() {
    let mut v = presets::kingfisher();
    v.drag = [0.0; 3];
    let e = Env::nominal(&v);
    let mut x = hover(&v, [0.0; 3], 0.0);
    x[V..Q].copy_from_slice(&[3.0, -2.0, 5.0]);
    x[W..F].copy_from_slice(&[9.0, -7.0, 3.5]);
    x[F..].fill(0.0);
    let look = |x: &[Real; NX]| {
        let w = [x[W], x[W + 1], x[W + 2]];
        let l: V3 = core::array::from_fn(|i| v.inertia[i] * w[i]);
        let vel = [x[V], x[V + 1], x[V + 2]];
        (0.5 * v.mass * dot(&vel, &vel) + v.mass * G * x[2], 0.5 * dot(&w, &l), rot(&[x[6], x[7], x[8], x[9]], &l))
    };
    let (e0, k0, l0) = look(&x);
    for _ in 0..1000 {
        x = next(&v, &e, &x, &[0.0; 4], 1e-3, 1);
    }
    let (e1, k1, l1) = look(&x);
    let err = [(e1 / e0 - 1.0).abs(), (k1 / k0 - 1.0).abs(), norm(&sub(&l1, &l0)) / norm(&l0)];
    println!("tumbling 1 s: energy {:.1e}, spin energy {:.1e}, angular momentum {:.1e}", err[0], err[1], err[2]);
    assert!(err.iter().all(|&d| d < 1e-9));
}

#[test]
fn jacobians_match_central_differences() {
    let mut r = Rng::new(11);
    for v in vehicles() {
        let mut worst = [0.0 as Real; 3];
        for case in 0..400 {
            let (e, x, u) = random(&v, &mut r);
            let n = 1 + case % 2;
            let h = r.range(0.005, 0.08);
            let (mut xn, mut a, mut b, mut fh) = ([0.0; NX], [0.0; NE * NE], [0.0; NE * NU], [0.0; NE]);
            step_jac(&v, &e, &x, &u, h, n, &mut xn, &mut a, &mut b, &mut fh);
            assert_eq!(xn, next(&v, &e, &x, &u, h, n));

            let column = |hi: [Real; NX], lo: [Real; NX], eps: Real| {
                let (mut p, mut m) = ([0.0; NE], [0.0; NE]);
                boxminus(&hi, &xn, &mut p);
                boxminus(&lo, &xn, &mut m);
                core::array::from_fn::<Real, NE, _>(|i| (p[i] - m[i]) / (2.0 * eps))
            };
            let gap = |num: &[Real; NE], ana: &dyn Fn(usize) -> Real| {
                let size = num.iter().fold(0.0 as Real, |s, d| s.max(d.abs()));
                (0..NE).fold(0.0 as Real, |s, i| s.max((num[i] - ana(i)).abs())) / size.max(1e-9)
            };
            for j in 0..NE {
                let eps = 2e-5;
                let shifted = |s: Real| {
                    let (mut d, mut xs) = ([0.0; NE], [0.0; NX]);
                    d[j] = s;
                    boxplus(&x, &d, &mut xs);
                    next(&v, &e, &xs, &u, h, n)
                };
                let num = column(shifted(eps), shifted(-eps), eps);
                if v.motor_tau == 0.0 && j >= EF {
                    assert!((0..NE).all(|i| a[i * NE + j] == 0.0 && num[i] == 0.0));
                } else {
                    worst[0] = worst[0].max(gap(&num, &|i| a[i * NE + j]));
                }
            }
            for j in 0..NU {
                let eps = 1e-4;
                let shifted = |s: Real| {
                    let mut us = u;
                    us[j] += s;
                    next(&v, &e, &x, &us, h, n)
                };
                worst[1] = worst[1].max(gap(&column(shifted(eps), shifted(-eps), eps), &|i| b[i * NU + j]));
            }
            let eps = 1e-6;
            let num = column(next(&v, &e, &x, &u, h + eps, n), next(&v, &e, &x, &u, h - eps, n), eps);
            worst[2] = worst[2].max(gap(&num, &|i| fh[i]));
        }
        println!("{}: relative error A {:.1e}, B {:.1e}, fh {:.1e}", v.name, worst[0], worst[1], worst[2]);
        assert!(worst.iter().all(|&w| w < 1e-6));
    }
}

#[test]
fn boxplus_and_boxminus_are_inverse() {
    let v = presets::kingfisher();
    let mut r = Rng::new(5);
    for _ in 0..500 {
        let (_, x, _) = random(&v, &mut r);
        let (_, y, _) = random(&v, &mut r);
        let mut d = [0.0; NE];
        boxminus(&x, &y, &mut d);
        let mut back = [0.0; NX];
        boxplus(&y, &d, &mut back);
        let s = if back[Q] * x[Q] + back[Q + 1] * x[Q + 1] + back[Q + 2] * x[Q + 2] + back[Q + 3] * x[Q + 3] < 0.0 {
            -1.0
        } else {
            1.0
        };
        for i in 0..NX {
            let b = if (Q..W).contains(&i) { s * back[i] } else { back[i] };
            assert!((b - x[i]).abs() < 1e-12);
        }
        let mut again = [0.0; NE];
        boxminus(&back, &y, &mut again);
        assert!((0..NE).all(|i| (again[i] - d[i]).abs() < 1e-9));
    }
}

#[test]
fn halving_the_step_divides_the_error_by_16() {
    let v = presets::kingfisher();
    let mut r = Rng::new(8);
    let mut ratio = 0.0;
    let n = 40;
    for _ in 0..n {
        let (e, x, u) = random(&v, &mut r);
        let exact = next(&v, &e, &x, &u, 0.08, 512);
        let err = |k: u32| {
            let mut d = [0.0; NE];
            boxminus(&next(&v, &e, &x, &u, 0.08, k), &exact, &mut d);
            d.iter().map(|s| s * s).sum::<Real>().sqrt()
        };
        ratio += (err(8) / err(16)).log2() / n as Real;
    }
    println!("order of the integrator {ratio:.2}");
    assert!((ratio - 4.0).abs() < 0.15);
}

#[test]
fn dive_follows_the_closed_form() {
    let v = presets::kingfisher();
    let e = Env::nominal(&v);
    for (pitch, thrust) in [(0.0, 0.0), (0.0, 1.0), (core::f64::consts::FRAC_PI_2 as Real, 0.0)] {
        let mut x = hover(&v, [0.0, 0.0, 500.0], 0.0);
        x[Q..W].copy_from_slice(&qexp(&[0.0, pitch, 0.0]));
        let u = [thrust; 4];
        x[F..].copy_from_slice(&u);
        let s = 4.0 * thrust / v.mass;
        let c = if pitch == 0.0 { v.drag[2] + s / v.v_pitch } else { v.drag[0] };
        let end = (G - s) / c;
        for i in 1..=300 {
            x = next(&v, &e, &x, &u, 0.05, 2);
            let t = 0.05 * i as Real;
            assert!((-x[V + 2] - end * (1.0 - (-c * t).exp())).abs() < 1e-7 * end);
        }
        assert!((-x[V + 2] / end - 1.0).abs() < 0.03, "{} {end}", x[V + 2]);
    }
}

#[test]
fn allocation_and_its_inverse() {
    let mut v = presets::kingfisher();
    v.rotor_xy[2] = [-0.09, -0.12];
    let (g, inv) = (alloc(&v), alloc_inv(&v));
    for i in 0..4 {
        for j in 0..4 {
            let s: Real = (0..4).map(|k| g[4 * i + k] * inv[4 * k + j]).sum();
            assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
        }
    }
    // front right pushes up at x > 0, y < 0: rolls left, noses up
    assert!(g[4] < 0.0 && g[8] < 0.0 && g[12] < 0.0);
}

/// Gradient of lam . (step(x [+] d) [-] xn) in d, moved by s along coordinate j.
fn gradient(
    v: &Vehicle,
    e: &Env,
    (x, u, h, n): (&[Real; NX], &[Real; NU], Real, u32),
    lam: &[Real; NE],
    j: usize,
    s: Real,
) -> [Real; NZ] {
    let (mut d, mut us, mut hs, mut xs) = ([0.0; NE], *u, h, [0.0; NX]);
    match j {
        0..NE => d[j] = s,
        NE => hs += s,
        _ => us[j - NE - 1] += s,
    }
    boxplus(x, &d, &mut xs);
    let (mut y, mut a, mut b, mut fh) = ([0.0; NX], [0.0; NE * NE], [0.0; NE * NU], [0.0; NE]);
    step_jac(v, e, &xs, &us, hs, n, &mut y, &mut a, &mut b, &mut fh);
    // the Jacobians live in the tangent spaces at the moved points
    let mut err = [0.0; NE];
    boxminus(&y, &next(v, e, x, u, h, n), &mut err);
    let mut l = *lam;
    let part = |z: &[Real]| [z[ETH], z[ETH + 1], z[ETH + 2]];
    let turn = cross(&part(lam), &part(&err));
    for i in 0..3 {
        l[ETH + i] += 0.5 * turn[i];
    }
    let mut g = [0.0; NZ];
    for i in 0..NE {
        for k in 0..NE {
            g[k] += l[i] * a[i * NE + k];
        }
        g[NE] += l[i] * fh[i];
        for k in 0..NU {
            g[NE + 1 + k] += l[i] * b[i * NU + k];
        }
    }
    let turn = cross(&part(&d), &part(&g));
    for i in 0..3 {
        g[ETH + i] += 0.5 * turn[i];
    }
    g
}

#[test]
fn hessian_matches_differences_of_the_gradient() {
    let mut r = Rng::new(23);
    for v in vehicles() {
        let mut worst = 0.0 as Real;
        for case in 0..200 {
            let (e, x, u) = random(&v, &mut r);
            let n = 1 + case % 2;
            let h = r.range(0.005, 0.08);
            let lam: [Real; NE] = core::array::from_fn(|_| r.normal());
            let mut hess = [0.0; NZ * NZ];
            step_hess(&v, &e, &x, &u, h, n, &lam, &mut hess);
            for j in 0..NZ {
                let eps = match j {
                    0..ETH => 1e-3,
                    ETH..EW => 2e-5,
                    NE => 1e-6,
                    _ => 1e-4,
                };
                let at = (&x, &u, h, n);
                let (up, down) = (gradient(&v, &e, at, &lam, j, eps), gradient(&v, &e, at, &lam, j, -eps));
                let num: [Real; NZ] = core::array::from_fn(|i| (up[i] - down[i]) / (2.0 * eps));
                let size = num.iter().fold(1e-9 as Real, |s, d| s.max(d.abs()));
                for i in 0..NZ {
                    worst = worst.max((num[i] - hess[i * NZ + j]).abs() / size);
                    assert_eq!(hess[i * NZ + j], hess[j * NZ + i]);
                }
            }
        }
        println!("{}: relative error of the Hessian {worst:.1e}", v.name);
        assert!(worst < 1e-6);
    }
}

// short bursts, the best one had the core to itself
fn fastest(cases: &[Case], mut f: impl FnMut(&Env, &[Real; NX], &[Real; NU])) -> f64 {
    let burst = |_| {
        let t = Instant::now();
        for (e, x, u) in cases {
            f(e, std::hint::black_box(x), u);
        }
        t.elapsed().as_secs_f64() / cases.len() as f64 * 1e6
    };
    (0..500).map(burst).fold(f64::INFINITY, f64::min)
}

#[test]
fn derivative_times() {
    let v = presets::kingfisher();
    let mut r = Rng::new(2);
    let cases: Vec<_> = (0..10).map(|_| random(&v, &mut r)).collect();
    let lam: [Real; NE] = core::array::from_fn(|_| r.normal());
    let (mut xn, mut a, mut b, mut fh) = ([0.0; NX], [0.0; NE * NE], [0.0; NE * NU], [0.0; NE]);
    let mut hess = [0.0; NZ * NZ];
    for n in [1, 2] {
        let plain = fastest(&cases, |e, x, u| {
            step(&v, e, x, u, 0.05, n, &mut xn);
            std::hint::black_box(&xn);
        });
        let jac = fastest(&cases, |e, x, u| {
            step_jac(&v, e, x, u, 0.05, n, &mut xn, &mut a, &mut b, &mut fh);
            std::hint::black_box((&xn, &a, &b, &fh));
        });
        let hes = fastest(&cases, |e, x, u| {
            step_hess(&v, e, x, u, 0.05, n, &lam, &mut hess);
            std::hint::black_box(&hess);
        });
        println!("{n} substeps: step {plain:.2} us, step_jac {jac:.2} us, step_hess {hes:.2} us");
    }
}
