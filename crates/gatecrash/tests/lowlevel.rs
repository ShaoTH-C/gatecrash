mod rig;
use gatecrash::{lowlevel::*, math::*, model::*, presets, sim::*, types::*};
use rig::*;

struct Wish {
    thrust: Real,
    torque: V3,
    hi: [Real; 4],
}

fn wish(v: &Vehicle, r: &mut Rng) -> Wish {
    let [x, y] = v.rotor_xy[3];
    let f = 2.0 * v.f_max;
    let size = r.range(0.0, 1.5);
    Wish {
        thrust: r.range(-0.1, 1.2) * 2.0 * f,
        torque: [
            size * y * f * r.range(-1.0, 1.0),
            size * x * f * r.range(-1.0, 1.0),
            size * v.kappa * f * r.range(-1.0, 1.0),
        ],
        hi: core::array::from_fn(|_| v.f_max * r.range(0.75, 1.05)),
    }
}

fn thrusts(v: &Vehicle, w: &Wish, lam: [Real; 3]) -> [Real; 4] {
    let g = alloc_inv(v);
    let want = [w.thrust + lam[2], lam[0] * w.torque[0], lam[0] * w.torque[1], lam[1] * w.torque[2]];
    core::array::from_fn(|i| (0..4).map(|j| g[4 * i + j] * want[j]).sum())
}

fn fits(f: &[Real; 4], hi: &[Real; 4], tol: Real) -> bool {
    (0..4).all(|i| f[i] >= -tol && f[i] <= hi[i] + tol)
}

/// thrust range that keeps this share of roll and pitch, over all shares of yaw
fn best_range(v: &Vehicle, w: &Wish, xy: Real) -> (Real, Real) {
    let (mut lo, mut hi) = (Real::INFINITY, Real::NEG_INFINITY);
    for n in 0..=2000 {
        let f = thrusts(v, w, [xy, n as Real / 2000.0, -w.thrust]);
        let a = (0..4).fold(Real::NEG_INFINITY, |s, i| s.max(-4.0 * f[i]));
        let b = (0..4).fold(Real::INFINITY, |s, i| s.min(4.0 * (w.hi[i] - f[i])));
        if a <= b {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    (lo, hi)
}

#[test]
fn mixer_keeps_the_priorities() {
    let mut r = Rng::new(17);
    let mut seen = [0; 4];
    for case in 0..6000 {
        let v = if case % 2 == 0 { presets::kingfisher() } else { presets::cpc() };
        let w = wish(&v, &mut r);
        let (f, lam) = mix(&v, w.thrust, &w.torque, &[0.0; 4], &w.hi);
        assert!(fits(&f, &w.hi, 0.0));
        assert!((0.0..=1.0).contains(&lam[0]) && (0.0..=1.0).contains(&lam[1]));
        let same = thrusts(&v, &w, lam);
        assert!((0..4).all(|i| (f[i] - same[i]).abs() < 1e-9), "{f:?} {same:?} {lam:?}");

        let plain = thrusts(&v, &w, [1.0, 1.0, 0.0]);
        if fits(&plain, &w.hi, 0.0) {
            seen[0] += 1;
            assert!((0..4).all(|i| (f[i] - plain[i]).abs() < 1e-12));
            continue;
        }
        let more = lam[1] + 1e-6 * v.kappa / w.torque[2].abs();
        if more < 1.0 {
            assert!(!fits(&thrusts(&v, &w, [lam[0], more, lam[2]]), &w.hi, 1e-9), "more yaw fits: {lam:?}");
        }
        if case % 4 > 1 {
            continue;
        }
        let (lo, hi) = best_range(&v, &w, 1.0);
        if lo <= hi {
            seen[if lam[2] == 0.0 { 1 } else { 2 }] += 1;
            assert!(lam[0] > 1.0 - 1e-12, "roll and pitch cut to {}", lam[0]);
            let t = w.thrust + lam[2];
            let step = 1e-3 * v.f_max;
            assert!(
                lam[2] <= (lo - w.thrust).max(0.0) + step && lam[2] >= (hi - w.thrust).min(0.0) - step,
                "{t} {lo} {hi}"
            );
        } else if lam[0] < 1.0 {
            seen[3] += 1;
            let (lo, hi) = best_range(&v, &w, lam[0] + 2e-3);
            assert!(lo > hi, "more roll and pitch fits: {}", lam[0]);
        }
    }
    println!(
        "mixer cases: all given {}, yaw cut {}, thrust moved {}, roll and pitch cut {}",
        seen[0], seen[1], seen[2], seen[3]
    );
    assert!(seen.iter().all(|&n| n > 100));
}

#[test]
fn mixer_is_continuous() {
    let mut r = Rng::new(23);
    let mut gain = 0.0 as Real;
    for case in 0..200_000 {
        let v = if case % 2 == 0 { presets::kingfisher() } else { presets::cpc() };
        let w = wish(&v, &mut r);
        let eps = 1e-7;
        let d = r.normal3();
        let t = w.thrust + eps * r.normal();
        let near: V3 = core::array::from_fn(|i| w.torque[i] + 0.1 * eps * d[i]);
        let (a, _) = mix(&v, w.thrust, &w.torque, &[0.0; 4], &w.hi);
        let (b, _) = mix(&v, t, &near, &[0.0; 4], &w.hi);
        gain = (0..4).fold(gain, |s, i| s.max((a[i] - b[i]).abs() / eps));
    }
    println!("mixer: largest change of a rotor per change of the wish {gain:.1}");
    assert!(gain < 50.0);
}

/// seconds to 90 % and overshoot in percent
fn step_response(rate: &[Real], goal: Real) -> (Real, Real) {
    let at = |s: Real| rate.iter().position(|w| *w > s * goal).unwrap_or(rate.len()) as Real * 1e-3;
    let top = rate.iter().fold(0.0 as Real, |s, w| s.max(*w));
    (at(0.9) - at(0.1), 100.0 * (top / goal - 1.0))
}

#[test]
fn rate_step() {
    for v in [presets::kingfisher(), presets::cpc()] {
        for (axis, goal) in [(0, 10.0), (1, 10.0), (2, 2.0)] {
            let x0 = hover(&v, [0.0, 0.0, 50.0], 0.0);
            let mut rig = Rig::clean(&v, &x0);
            let mut w_ref = [0.0; 3];
            w_ref[axis] = goal;
            let r = RateRef { w_ref, a_ref: [0.0; 3], thrust: v.mass * G };
            let log: Vec<Real> = (0..600).map(|_| rig.tick(|_| r).x[W + axis]).collect();
            let (rise, over) = step_response(&log, goal);
            println!(
                "{} axis {axis} step to {goal} rad/s: 10-90 % in {:.0} ms, overshoot {over:.1} %",
                v.name,
                1e3 * rise
            );
            assert!((log[599] - goal).abs() < 0.02 * goal && over < 15.0 && rise < if axis == 2 { 0.2 } else { 0.13 });
        }
    }
}

#[test]
fn wrong_inertia_and_a_torque_offset_leave_no_error() {
    // no inflow loss, it would change the offset while the vehicle falls
    let v = Vehicle { v_pitch: 0.0, ..presets::kingfisher() };
    for s in [0.7, 1.3] {
        let mut real = v.clone();
        real.inertia = real.inertia.map(|j| j * s);
        // centre of mass 1 cm off, 0.07 N m in hover
        for p in &mut real.rotor_xy {
            p[1] += 0.01;
        }
        let goal = [2.0, -1.0, 0.5];
        let mut rig = Rig::new(&v, &real, &hover(&v, [0.0, 0.0, 50.0], 0.0), Faults::none(), SensorCfg::perfect(), 1);
        let r = RateRef { w_ref: goal, a_ref: [0.0; 3], thrust: v.mass * G };
        let mut worst = [0.0 as Real; 2];
        for ms in 0..1500 {
            let w = part(&rig.tick(|_| r).x, W);
            let e = norm(&sub(&w, &goal));
            if ms < 300 {
                worst[0] = worst[0].max(norm(&w));
            } else if ms > 1000 {
                worst[1] = worst[1].max(e);
            }
        }
        println!("inertia x{s}, torque offset 0.07 N m: error left {:.1e} rad/s, peak rate {:.2}", worst[1], worst[0]);
        assert!(worst[1] < 0.01);
    }
}

#[test]
fn weak_rotor_is_compensated() {
    let v = presets::kingfisher();
    let mut rig = Rig::clean(&v, &hover(&v, [0.0, 0.0, 50.0], 0.0));
    let r = RateRef { w_ref: [0.0; 3], a_ref: [0.0; 3], thrust: v.mass * G };
    for _ in 0..200 {
        rig.tick(|_| r);
    }
    rig.plant.set_faults(Faults { rotor_scale: [0.7, 1.0, 1.0, 1.0], ..Faults::none() });
    let mut peak = 0.0 as Real;
    let mut end = 0.0;
    for _ in 0..1500 {
        end = norm(&part(&rig.tick(|_| r).x, W));
        peak = peak.max(end);
    }
    println!("rotor at 0.7: peak rate {peak:.3} rad/s, after 1.5 s {end:.1e} rad/s");
    assert!(peak < 1.0 && end < 0.01);
}

#[test]
fn rate_sine() {
    let v = presets::kingfisher();
    let om = 2.0 * core::f64::consts::TAU as Real;
    for (name, lead) in [("no feed-forward", [0.0, 0.0]), ("slope", [1.0, 0.0]), ("slope and lag", [1.0, v.motor_tau])]
    {
        for cfg in [SensorCfg::perfect(), SensorCfg::race()] {
            let mut rig = Rig::new(&v, &v, &hover(&v, [0.0, 0.0, 80.0], 0.0), Faults::none(), cfg, 3);
            let (mut sum, mut top) = (0.0, 0.0 as Real);
            for ms in 1..=2000 {
                let (s, c) = (om * ms as Real * 1e-3).sin_cos();
                let r = RateRef {
                    w_ref: [5.0 * s, 0.0, 0.0],
                    a_ref: [lead[0] * 5.0 * om * c - lead[1] * 5.0 * om * om * s, 0.0, 0.0],
                    thrust: v.mass * G,
                };
                let e = rig.tick(|_| r).x[W] - 5.0 * s;
                if ms > 500 {
                    sum += e * e / 1500.0;
                    top = top.max(e.abs());
                }
            }
            let kind = if cfg.gyro_sigma > 0.0 { "noisy" } else { "clean" };
            println!("5 rad/s at 2 Hz, {name}, {kind}: rms {:.3} rad/s, max {top:.3}", sum.sqrt());
            if lead[1] > 0.0 {
                assert!(sum.sqrt() < 0.25);
            }
        }
    }
}

#[test]
fn thrust_follows_the_lag_of_the_model() {
    let v = presets::kingfisher();
    let w = v.mass * G;
    for goal in [2.0 * w, 0.2 * w, 0.95 * 4.0 * v.f_max] {
        let mut rig = Rig::clean(&v, &hover(&v, [0.0, 0.0, 50.0], 0.0));
        let r = RateRef { w_ref: [0.0; 3], a_ref: [0.0; 3], thrust: goal };
        let (mut gap, mut reach) = (0.0 as Real, 0);
        for ms in 1..=200 {
            let x = rig.tick(|_| r).x;
            let f: Real = x[F..].iter().sum();
            let model = goal + (w - goal) * (-(ms - 1) as Real * 1e-3 / v.motor_tau).exp();
            gap = gap.max((f - model).abs() / (goal - w).abs());
            if (f - w) / (goal - w) < 1.0 - (-1.0 as Real).exp() {
                reach = ms;
            }
        }
        println!(
            "thrust {w:.1} to {goal:.1} N: 63 % after {} ms, off the first-order lag by {:.1} %",
            reach + 1,
            100.0 * gap
        );
        assert!(gap < if goal > 25.0 { 0.2 } else { 0.01 });
    }
}

#[test]
fn a_trajectory_of_the_model_is_flown() {
    let v = presets::kingfisher();
    let e = Env::nominal(&v);
    let mut x0 = hover(&v, [0.0, 0.0, 50.0], 0.0);
    x0[V..Q].copy_from_slice(&[15.0, 0.0, 3.0]);
    x0[Q..W].copy_from_slice(&qexp(&[0.0, 0.9, 0.0]));
    x0[F..].fill(4.0);
    let calm = Vehicle { v_pitch: 0.0, ..v.clone() };
    for (name, known, cfg, most) in [
        ("clean", &v, SensorCfg::perfect(), 0.3),
        ("noisy", &v, SensorCfg::race(), 0.3),
        ("clean, a_ref without the inflow loss", &calm, SensorCfg::perfect(), 2.0),
    ] {
        let (mut rig, mut x, mut u) = (Rig::new(&v, &v, &x0, Faults::none(), cfg, 5), x0, [4.0; 4]);
        let mut sum = 0.0;
        for ms in 1..=600 {
            let mut xn = [0.0; NX];
            step(&v, &e, &x, &u, 1e-3, 1, &mut xn);
            x = xn;
            let t = ms as Real * 1e-3;
            let (a, b, c) = (0.9 * (17.0 * t).sin(), 0.7 * (13.0 * t).cos(), 0.6 * (6.0 * t).sin());
            u = [4.0 - a - b - c, 4.0 + a + b - c, 4.0 - a + b + c, 4.0 + a - b + c];
            let (mut told, mut dx) = (x, [0.0; NE]);
            told[F..].copy_from_slice(&u);
            deriv(known, &e, &told, &u, &mut dx);
            let r = RateRef { w_ref: part(&x, W), a_ref: [dx[EW], dx[EW + 1], dx[EW + 2]], thrust: u.iter().sum() };
            let off = sub(&part(&rig.tick(|_| r).x, W), &part(&x, W));
            sum += dot(&off, &off);
        }
        let rms = (sum / 600.0).sqrt();
        println!("trajectory of the model at 15 m/s, {name}: rate error {rms:.3} rad/s rms");
        assert!(rms < most);
    }
}
