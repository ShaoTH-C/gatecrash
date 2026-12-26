mod rig;
use gatecrash::{lowlevel::*, math::*, model::*, presets, sim::*, types::*};
use rig::*;
use std::time::Instant;

fn speeds(v: &Vehicle, x: &[Real; NX]) -> [Real; 4] {
    core::array::from_fn(|i| (x[F + i] / v.k_f).sqrt())
}

fn quiet(v: &Vehicle, x0: &[Real; NX]) -> Plant {
    Plant::new(v, x0, Faults::none(), SensorCfg::perfect(), 1)
}

#[test]
fn battery() {
    let v = presets::kingfisher();
    let b = &v.battery;
    let mut x = hover(&v, [0.0; 3], 0.0);
    x[F..].fill((100.0 / (4.0 * b.k_power)).powf(2.0 / 3.0));
    let light = quiet(&v, &x).volt();
    x[F..].fill(v.f_max);
    let mut p = quiet(&v, &x);
    println!("fresh pack: {light:.2} V at 100 W, {:.2} V at full throttle", p.volt());
    assert!((light - 16.6).abs() < 0.1 && (p.volt() - b.v_nom).abs() < 0.1);

    let mut last = p.volt();
    for s in 1..=60 {
        for _ in 0..1000 {
            p.step(&[1e4; 4]);
        }
        let (volt, f) = (p.volt(), p.truth()[F]);
        if s % 20 == 0 {
            println!("after {s} s of full throttle: {volt:.2} V, {f:.2} N per rotor");
        }
        assert!(volt < last && (f / f_ceiling(&v, volt) - 1.0).abs() < 1e-3);
        last = volt;
    }
}

#[test]
fn hover_stays_put_without_thrust_loss() {
    for v in [presets::kingfisher(), presets::cpc()] {
        let x0 = hover(&v, [1.0, -2.0, 3.0], 0.4);
        let mut p = quiet(&v, &x0);
        let still = p.imu();
        assert!((still.acc[2] - G).abs() < 1e-12 && still.acc[0].abs() < 1e-12 && still.gyro == [0.0; 3]);
        for _ in 0..5000 {
            p.step(&speeds(&v, &x0));
        }
        let x = p.truth();
        assert!((0..NX).all(|i| (x[i] - x0[i]).abs() < 1e-9), "{x:?}");
    }
}

#[test]
fn dive_reaches_the_terminal_speed() {
    let v = presets::kingfisher();
    for (pitch, d) in [(0.0, v.drag[2]), (core::f64::consts::FRAC_PI_2 as Real, v.drag[0])] {
        let mut x0 = hover(&v, [0.0, 0.0, 800.0], 0.0);
        x0[Q..W].copy_from_slice(&qexp(&[0.0, pitch, 0.0]));
        x0[F..].fill(0.0);
        let mut p = quiet(&v, &x0);
        for ms in 1..=20_000 {
            p.step(&[0.0; 4]);
            let goal = G / d * (1.0 - (-d * ms as Real * 1e-3).exp());
            assert!((-p.truth()[V + 2] / goal - 1.0).abs() < 1e-9);
        }
        println!(
            "dive at pitch {:.0} deg: {:.2} m/s after 20 s, limit {:.2}",
            pitch.to_degrees(),
            -p.truth()[V + 2],
            G / d
        );
    }
}

#[test]
fn dive_energy_adds_up() {
    let v = presets::kingfisher();
    let mut x0 = hover(&v, [0.0, 0.0, 200.0], 0.0);
    x0[Q..W].copy_from_slice(&qexp(&[0.0, 1.8, 0.0]));
    x0[F..].fill(4.0);
    let mut p = quiet(&v, &x0);
    let energy = |x: &[Real; NX]| v.mass * (0.5 * dot(&part(x, V), &part(x, V)) + G * x[2]);
    // specific force along the path, all that is not gravity
    let power = |p: &mut Plant| {
        let (a, x) = (p.imu().acc, p.truth());
        v.mass * dot(&rot(&quat(&x), &a), &part(&x, V))
    };
    let (e0, mut work) = (energy(&x0), power(&mut p));
    for ms in 1..=3000 {
        p.step(&speeds(&v, &x0));
        work += power(&mut p) * if ms == 3000 { 1.0 } else { [2.0, 4.0][ms % 2] };
    }
    work *= 1e-3 / 3.0;
    let x = p.truth();
    let gap = (energy(&x) - e0 - work) / work;
    println!(
        "dive to {:.1} m/s: work of thrust and drag {work:.1} J, energy balance off by {gap:.1e}",
        norm(&part(&x, V))
    );
    assert!(gap.abs() < 1e-8);
}

#[test]
fn payload_and_weak_rotor_change_the_flight() {
    let v = presets::kingfisher();
    let x0 = hover(&v, [0.0; 3], 0.0);
    let faults = Faults { extra_mass: 0.1, rotor_scale: [1.0, 1.0, 0.8, 1.0], ..Faults::none() };
    let mut p = Plant::new(&v, &x0, faults, SensorCfg::perfect(), 1);
    assert!((p.imu().acc[2] - 0.95 * v.mass * G / 0.85).abs() < 1e-12);
    p.step(&speeds(&v, &x0));
    let w = part(&p.truth(), W);
    let lost = 0.2 * x0[F];
    let j = v.inertia[0] + 0.1 * 0.03 * 0.03;
    // back right gives less: rolls right, noses up
    assert!((w[0] - lost * 0.1 / j * 1e-3).abs() < 1e-5 && w[1] < 0.0);
    p.set_faults(Faults::none());
    let acc = p.imu().acc[2];
    assert!((acc - G).abs() < 0.01, "{acc}");
}

#[test]
fn wind_pushes_and_gusts_have_the_right_size() {
    let v = presets::kingfisher();
    let x0 = hover(&v, [0.0; 3], 0.0);
    let mut p = Plant::new(&v, &x0, Faults { wind: [5.0, 0.0, 0.0], ..Faults::none() }, SensorCfg::perfect(), 1);
    assert!((p.imu().acc[0] - 5.0 * v.drag[0]).abs() < 1e-12);

    let mut p = Plant::new(&v, &x0, Faults { gust: 2.0, ..Faults::none() }, SensorCfg::perfect(), 5);
    let (mut sum, n) = (0.0, 200_000);
    for _ in 0..n {
        p.step(&speeds(&v, &x0));
        let side = p.imu().acc[1] / v.drag[1] + rot_t(&quat(&p.truth()), &part(&p.truth(), V))[1];
        sum += side * side / n as Real;
    }
    println!("gusts asked 2 m/s, got {:.2} m/s", sum.sqrt());
    assert!((sum.sqrt() - 2.0).abs() < 0.2);
}

#[test]
fn pose_comes_late_with_its_own_time() {
    let v = presets::kingfisher();
    let mut x0 = hover(&v, [0.0; 3], 0.0);
    x0[V] = 10.0;
    let clean = SensorCfg { pose_delay_ms: 30, ..SensorCfg::perfect() };
    let mut p = Plant::new(&v, &x0, Faults::none(), clean, 1);
    let mut path = vec![x0];
    let mut count = 0;
    for ms in 1..=1000 {
        p.step(&speeds(&v, &x0));
        path.push(p.truth());
        if let Some(pose) = p.pose() {
            count += 1;
            assert!((pose.t_meas - (ms - 30) as Real * 1e-3).abs() < 1e-9);
            assert_eq!(pose.p, part(&path[ms - 30], P));
        }
    }
    assert_eq!(count, 97);
}

#[test]
fn sensor_noise_has_the_configured_size() {
    let v = presets::kingfisher();
    let x0 = hover(&v, [0.0; 3], 0.0);
    let c = SensorCfg::race();
    let mut p = Plant::new(&v, &x0, Faults::none(), c, 3);
    let (mut g, mut a, mut o, mut q, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for _ in 0..20_000 {
        p.step(&speeds(&v, &x0));
        let i = p.imu();
        g += i.gyro[0].powi(2) / 20_000.0;
        a += i.acc[1].powi(2) / 20_000.0;
        o += (i.rotor_speed[2] - speeds(&v, &x0)[2]).powi(2) / 20_000.0;
        if let Some(pose) = p.pose() {
            q += qlog(&pose.q)[1].powi(2);
            n += 1.0;
        }
    }
    let got = [g.sqrt(), a.sqrt(), o.sqrt(), (q / n as Real).sqrt()];
    let want = [c.gyro_sigma, c.acc_sigma, c.rpm_sigma, c.att_sigma];
    println!("sensor noise over 20 s {got:.4?}, configured {want:.4?}");
    assert!((0..4).all(|i| (got[i] / want[i] - 1.0).abs() < 0.05));
}

/// ten seconds of a lying eight with everything switched on
fn noisy_flight(seed: u64) -> Vec<Real> {
    let v = presets::kingfisher();
    let x0 = hover(&v, [0.0, 0.0, 20.0], 0.0);
    let faults = Faults { wind: [3.0, 1.0, 0.0], gust: 1.0, extra_mass: 0.05, rotor_scale: [1.0, 0.9, 1.0, 1.0] };
    let mut rig = Rig::new(&v, &v, &x0, faults, SensorCfg::race(), seed);
    let mut log = Vec::new();
    for ms in 0..10_000 {
        log.extend(rig.tick(|e| chase(&v, e, eight(0.8, ms as Real * 1e-3))).x);
        log.push(rig.est.volt);
        if let Some(pose) = rig.plant.pose() {
            log.extend(pose.p);
        }
    }
    log
}

#[test]
fn same_seed_same_log() {
    let bits = |s: u64| noisy_flight(s).iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(bits(7) == bits(7));
    assert!(bits(7) != bits(8));
}

/// from the fastest of ten flights of ten seconds, the others measure the load of the machine
fn minute(fly: impl Fn(u64)) -> f64 {
    let best = |best: f64, seed| {
        let t = Instant::now();
        fly(seed);
        best.min(t.elapsed().as_secs_f64())
    };
    6.0 * (0..10).fold(f64::INFINITY, best)
}

#[test]
fn a_minute_of_flight_takes_less_than_a_second() {
    let v = presets::kingfisher();
    let x0 = hover(&v, [0.0, 0.0, 20.0], 0.0);
    let plant = minute(|seed| {
        let mut p = Plant::new(&v, &x0, Faults { gust: 1.0, ..Faults::none() }, SensorCfg::race(), seed);
        for _ in 0..10_000 {
            p.step(&speeds(&v, &x0));
            std::hint::black_box((p.imu(), p.pose()));
        }
    });
    let all = minute(|seed| {
        std::hint::black_box(noisy_flight(seed));
    });
    println!(
        "60 s of flight: plant and sensors {:.0} ms, with rate loop and controller {:.0} ms",
        1e3 * plant,
        1e3 * all
    );
    assert!(all < 1.0);
}
