mod rig;
use gatecrash::{est::*, math::*, model::hover, presets, sim::*, types::*};
use rig::*;
use std::time::Instant;

/// circle at 12 m/s and 30 m/s^2, the body turns at up to 7.8 rad/s; returns the state and the specific force
fn motion(t: Real) -> ([Real; NX], V3) {
    let (s, c) = (2.5 * t).sin_cos();
    let (roll, yaw) = (2.0 * (3.0 * t).sin(), 5.0 * t);
    let q = qmul(&qexp(&[0.0, 0.0, yaw]), &qexp(&[roll, 0.0, 0.0]));
    let w = [6.0 * (3.0 * t).cos(), 5.0 * roll.sin(), 5.0 * roll.cos()];
    let mut x = [0.0; NX];
    x[P..V].copy_from_slice(&[4.8 * c, 4.8 * s, 3.0 + (1.7 * t).sin()]);
    x[V..Q].copy_from_slice(&[-12.0 * s, 12.0 * c, 1.7 * (1.7 * t).cos()]);
    x[Q..W].copy_from_slice(&q);
    x[W..F].copy_from_slice(&w);
    (x, rot_t(&q, &[-30.0 * c, -30.0 * s, G - 2.89 * (1.7 * t).sin()]))
}

fn jitter(r: &mut Rng, s: Real) -> V3 {
    scale(&r.normal3(), s)
}

/// e' cov^-1 e
fn distance(cov: &Cov, e: &[Real; NERR]) -> Real {
    let (mut l, mut y) = (*cov, *e);
    for i in 0..NERR {
        for j in 0..i {
            let k = l[i][j] / l[j][j];
            y[i] -= k * y[j];
            for m in 0..NERR {
                l[i][m] -= k * l[j][m];
            }
        }
    }
    (0..NERR).map(|i| y[i] * y[i] / l[i][i]).sum()
}

#[test]
fn covariance_tells_the_truth() {
    let v = presets::kingfisher();
    for (name, cfg) in [("race", SensorCfg::race()), ("vio", SensorCfg::vio())] {
        let mut nees = [0.0; 50];
        for seed in 0..50 {
            let mut r = Rng::new(1000 + seed);
            let rest = (1e-3 as Real).sqrt();
            let (mut bg, mut ba) = (jitter(&mut r, cfg.gyro_sigma * rest), jitter(&mut r, cfg.acc_sigma * rest));
            let mut x0 = motion(0.0).0;
            for (i, (a, b)) in jitter(&mut r, cfg.pos_sigma).iter().zip(jitter(&mut r, 0.1)).enumerate() {
                x0[P + i] += a;
                x0[V + i] += b;
            }
            let q0 = qmul(&quat(&x0), &qexp(&jitter(&mut r, cfg.att_sigma)));
            x0[Q..W].copy_from_slice(&q0);
            let mut f = Eskf::new(&v, &cfg, &x0);
            let mut late = std::collections::VecDeque::new();
            for ms in 1..=5000u32 {
                let t = ms as Real * 1e-3;
                let (x, force) = motion(t);
                bg = add(&bg, &jitter(&mut r, cfg.gyro_bias_rw * rest));
                ba = add(&ba, &jitter(&mut r, cfg.acc_bias_rw * rest));
                f.predict(&Imu {
                    gyro: add(&add(&part(&x, W), &bg), &jitter(&mut r, cfg.gyro_sigma)),
                    acc: add(&add(&force, &ba), &jitter(&mut r, cfg.acc_sigma)),
                    rotor_speed: [0.0; 4],
                });
                if ms % cfg.pose_period_ms == 0 {
                    let q = qmul(&quat(&x), &qexp(&jitter(&mut r, cfg.att_sigma)));
                    late.push_back(Pose { t_meas: t, p: add(&part(&x, P), &jitter(&mut r, cfg.pos_sigma)), q });
                    if late.len() as u32 > cfg.pose_delay_ms / cfg.pose_period_ms {
                        assert!(f.update(&late.pop_front().unwrap()));
                    }
                }
                if ms % 100 == 0 {
                    let (est, (g, a)) = (f.est().x, f.biases());
                    let turn = qlog(&qmul(&qconj(&quat(&est)), &quat(&x)));
                    let miss = |at| sub(&part(&x, at), &part(&est, at));
                    let parts = [miss(P), miss(V), turn, sub(&bg, &g), sub(&ba, &a)];
                    nees[ms as usize / 100 - 1] +=
                        distance(f.cov(), &core::array::from_fn(|i| parts[i / 3][i % 3])) / 50.0;
                }
            }
        }
        let mean = nees.iter().sum::<Real>() / 50.0;
        // chi square with 750 degrees of freedom
        let inside = nees.iter().filter(|&&n| (13.52..16.56).contains(&n)).count();
        println!("{name}: mean NEES {mean:.2}, {inside} of 50 instants inside the 95 % band 13.52 to 16.56");
        assert!((13.52..16.56).contains(&mean) && inside >= 44);
    }
}

#[test]
fn late_poses_give_the_same_estimate() {
    let v = presets::kingfisher();
    let mut rig = Rig::new(
        &v,
        &v,
        &hover(&v, [0.0, 0.0, 3.0], 0.0),
        Faults::none(),
        SensorCfg { pose_delay_ms: 0, ..SensorCfg::race() },
        3,
    );
    let (mut prompt, mut late) =
        (Eskf::new(&v, &SensorCfg::race(), &rig.est.x), Eskf::new(&v, &SensorCfg::race(), &rig.est.x));
    let mut wait = std::collections::VecDeque::new();
    for ms in 1..=3000 {
        rig.tick(|e| chase(&v, e, eight(1.2, e.t)));
        prompt.predict(&rig.imu);
        late.predict(&rig.imu);
        if let Some(pose) = rig.plant.pose() {
            if ms <= 2960 {
                assert!(prompt.update(&pose));
                wait.push_back((ms + 40, pose));
            }
        }
        if let Some((_, pose)) = wait.pop_front_if(|w| w.0 == ms) {
            assert!(late.update(&pose));
        }
    }
    assert_eq!(prompt.est(), late.est());
    assert_eq!(prompt.cov(), late.cov());
}

#[test]
fn flies_on_the_estimate() {
    let v = presets::kingfisher();
    for (name, cfg) in [("race", SensorCfg::race()), ("vio", SensorCfg::vio())] {
        let (mut sum, mut n, mut top, mut pull) = ([0.0; 4], 0.0, 0.0 as Real, 0.0 as Real);
        for seed in 0..10 {
            let x0 = hover(&v, [0.0, 0.0, 3.0], 0.9);
            let mut rig = Rig::new(&v, &v, &x0, Faults::none(), cfg, seed);
            rig.filter = Some(Eskf::new(&v, &cfg, &x0));
            for ms in 0..10_000 {
                let ramp = 1.2 * (rig.est.t / 2.0).min(1.0);
                rig.tick(|e| chase(&v, e, eight(ramp, e.t)));
                let (x, est) = (rig.plant.truth(), rig.est.x);
                if ms >= 2000 {
                    let turn = qlog(&qmul(&qconj(&quat(&est)), &quat(&x)));
                    let parts = [
                        sub(&part(&x, P), &part(&est, P)),
                        sub(&part(&x, V), &part(&est, V)),
                        turn,
                        sub(&part(&x, W), &part(&est, W)),
                    ];
                    for i in 0..4 {
                        sum[i] += dot(&parts[i], &parts[i]);
                    }
                    n += 1.0;
                    top = top.max(norm(&part(&x, V)));
                    pull = pull.max(norm(&rig.imu.acc));
                }
            }
            assert!(rig.filter.as_ref().unwrap().healthy());
        }
        let [p, vel, th, w] = sum.map(|s| (s / n).sqrt());
        println!(
            "{name}: rms error {:.1} mm, {:.1} cm/s, {:.2} deg, {w:.3} rad/s at up to {top:.0} m/s and {pull:.0} m/s2",
            1e3 * p,
            1e2 * vel,
            th.to_degrees()
        );
        let most = if name == "race" { [0.01, 0.06, 0.6] } else { [0.05, 0.2, 0.6] };
        assert!(p < most[0] && vel < most[1] && th.to_degrees() < most[2]);
    }
}

#[test]
fn says_when_it_is_lost() {
    let v = presets::kingfisher();
    let mut rig = Rig::new(&v, &v, &hover(&v, [0.0; 3], 0.0), Faults::none(), SensorCfg::race(), 5);
    let mut f = Eskf::new(&v, &SensorCfg::race(), &rig.est.x);
    let mut lost = 0;
    for ms in 1..=1500 {
        rig.tick(|e| chase(&v, e, eight(0.5, e.t)));
        f.predict(&rig.imu);
        if let Some(pose) = rig.plant.pose().filter(|_| ms <= 800) {
            f.update(&pose);
        }
        if !f.healthy() && lost == 0 {
            lost = ms;
        }
    }
    assert_eq!(lost, 1300);

    f.passthrough(&rig.plant.truth(), 1.5);
    assert!(f.healthy());
    for (a, b) in f.est().x.iter().zip(rig.plant.truth()) {
        assert!((a - b).abs() < 1e-9);
    }
    let stale = Pose { t_meas: 1.4, p: [0.0; 3], q: [1.0, 0.0, 0.0, 0.0] };
    assert!(!f.update(&stale) && !f.update(&Pose { t_meas: 1.6, ..stale }));
    f.update(&Pose { t_meas: 1.5, p: [Real::NAN; 3], ..stale });
    f.predict(&rig.imu);
    f.update(&Pose { t_meas: 1.501, ..stale });
    f.predict(&Imu { gyro: [Real::INFINITY; 3], ..rig.imu });
    assert!(!f.healthy());
}

#[test]
fn estimator_times() {
    let v = presets::kingfisher();
    let mut rig = Rig::new(&v, &v, &hover(&v, [0.0, 0.0, 3.0], 0.0), Faults::none(), SensorCfg::race(), 7);
    let mut f = Eskf::new(&v, &SensorCfg::race(), &rig.est.x);
    let (mut predict, mut update) = (f64::INFINITY, f64::INFINITY);
    for _ in 0..3000 {
        rig.tick(|e| chase(&v, e, eight(1.0, e.t)));
        let t = Instant::now();
        f.predict(&rig.imu);
        predict = predict.min(t.elapsed().as_secs_f64() * 1e6);
        if let Some(pose) = rig.plant.pose() {
            let t = Instant::now();
            f.update(&pose);
            update = update.min(t.elapsed().as_secs_f64() * 1e6);
        }
    }
    println!("predict {predict:.2} us, update with 30 ms to run again {update:.1} us");
}
