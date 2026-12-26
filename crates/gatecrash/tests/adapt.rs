mod rig;
use gatecrash::{adapt::*, est::*, math::*, model::*, presets, sim::*, types::*};
use rig::*;
use std::time::Instant;

struct Tick {
    x: [Real; NX],
    env: Env,
    true_acc: V3,
}

/// one record per tick, without the first second
fn fly(faults: Faults, w: Real, seconds: u32, seed: u64) -> Vec<Tick> {
    let v = presets::kingfisher();
    let x0 = hover(&v, [0.0, 0.0, 3.0], 0.9);
    let cfg = SensorCfg::race();
    let mut rig = Rig::new(&v, &v, &x0, faults, cfg, seed);
    rig.filter = Some(Eskf::new(&v, &cfg, &x0));
    let mut adapt = Adapt::new(&v);
    let mut out = Vec::new();
    for ms in 1..=1000 * seconds {
        let before = rig.plant.truth();
        rig.tick(|e| chase(&v, e, eight(w * (e.t / 2.0).min(1.0), e.t)));
        adapt.sample(&rig.est, &rig.imu);
        if ms % 10 == 0 {
            adapt.tick(true);
            if ms >= 1000 {
                let x = rig.plant.truth();
                let true_acc = scale(&sub(&part(&x, V), &part(&before, V)), 1000.0);
                out.push(Tick { x, env: adapt.env(&v, rig.est.volt), true_acc });
            }
        }
    }
    out
}

fn model_acc(e: &Env, x: &[Real; NX]) -> V3 {
    let mut d = [0.0; NE];
    deriv(&presets::kingfisher(), e, x, &core::array::from_fn(|i| x[F + i]), &mut d);
    [d[EV], d[EV + 1], d[EV + 2]]
}

fn rms(it: impl Iterator<Item = Real>) -> Real {
    let (mut s, mut n) = (0.0, 0.0);
    for x in it {
        s += x * x;
        n += 1.0;
    }
    (s / n).sqrt()
}

fn span(log: &[Tick]) -> ([Real; 4], [Real; 4]) {
    let (mut lo, mut hi) = ([9.0 as Real; 4], [0.0 as Real; 4]);
    for t in log {
        for i in 0..4 {
            lo[i] = lo[i].min(t.env.eta[i]);
            hi[i] = hi[i].max(t.env.eta[i]);
        }
    }
    (lo, hi)
}

fn misses(log: &[Tick]) -> (Real, Real) {
    let v = presets::kingfisher();
    let knows = rms(log.iter().map(|t| norm(&sub(&t.true_acc, &model_acc(&t.env, &t.x)))));
    let plain = rms(log.iter().map(|t| norm(&sub(&t.true_acc, &model_acc(&Env::nominal(&v), &t.x)))));
    (knows, plain)
}

/// rms error of the velocity half a second later if `env` were to stay
fn ahead(log: &[Tick], env: impl Fn(&Tick) -> Env) -> Real {
    rms(log.windows(50).step_by(5).map(|t| {
        let e = env(&t[0]);
        let gap = |s: &Tick| sub(&model_acc(&e, &s.x), &s.true_acc);
        norm(&t.iter().fold([0.0; 3], |sum, s| add(&sum, &scale(&gap(s), 0.01))))
    }))
}

#[test]
fn finds_the_weak_rotor() {
    for w in [0.6, 1.2] {
        let log = fly(Faults { rotor_scale: [1.0, 1.0, 1.0, 0.7], ..Faults::none() }, w, 10, 4);
        let (lo, hi) = span(&log);
        let (knows, plain) = misses(&log);
        println!("eight at {w}: eta from {lo:.3?} to {hi:.3?}, model off by {knows:.2} m/s2 instead of {plain:.2}");
        for i in 0..4 {
            let real = if i == 3 { 0.7 } else { 1.0 };
            assert!((log[0].env.eta[i] - real).abs() < 0.05);
            assert!(lo[i] > real - 0.05 && hi[i] < real + 0.05);
        }
    }
}

#[test]
fn a_rotor_that_weakens_in_flight_is_found_in_a_second() {
    let v = presets::kingfisher();
    let mut rig = Rig::new(&v, &v, &hover(&v, [0.0, 0.0, 3.0], 0.9), Faults::none(), SensorCfg::race(), 8);
    rig.filter = Some(Eskf::new(&v, &SensorCfg::race(), &rig.est.x));
    let mut adapt = Adapt::new(&v);
    let mut last_off = 0;
    for ms in 1..=6000 {
        if ms == 3000 {
            rig.plant.set_faults(Faults { rotor_scale: [1.0, 0.7, 1.0, 1.0], ..Faults::none() });
        }
        rig.tick(|e| chase(&v, e, eight((e.t / 2.0).min(1.0), e.t)));
        adapt.sample(&rig.est, &rig.imu);
        if ms % 10 == 0 {
            adapt.tick(true);
            let eta = adapt.env(&v, rig.est.volt).eta;
            let real = if ms < 3000 { 1.0 } else { 0.7 };
            if [1.0, real, 1.0, 1.0].iter().zip(eta).any(|(a, b)| (a - b).abs() > 0.05) {
                last_off = ms;
            }
        }
    }
    println!("all four within 0.05 again {} ms after the fault", last_off - 3000);
    assert!((3000..4000).contains(&last_off));
}

#[test]
fn extra_mass_looks_like_four_weak_rotors() {
    for w in [0.6, 1.2] {
        let log = fly(Faults { extra_mass: 0.1, ..Faults::none() }, w, 10, 5);
        let (lo, hi) = span(&log);
        let (knows, plain) = misses(&log);
        println!("eight at {w}: eta from {lo:.3?} to {hi:.3?}, model off by {knows:.2} m/s2 instead of {plain:.2}");
        for i in 0..4 {
            assert!(lo[i] > 0.84 && hi[i] < 0.92);
        }
    }
}

#[test]
fn knows_the_wind() {
    for w in [0.6, 1.2] {
        for wind in [[5.0, 0.0, 0.0], [0.0, -5.0, 0.0], [-3.5, 3.5, 0.0]] {
            let log = fly(Faults { wind, ..Faults::none() }, w, 10, 6);
            let off = rms(log.iter().map(|t| norm(&sub(&t.env.wind, &wind)))) / norm(&wind);
            let (lo, hi) = span(&log);
            let (knows, plain) = misses(&log);
            println!(
                "eight at {w}, wind {wind:?}: drag of the wind known to {:.1} %, model off by {knows:.2} m/s2 instead of {plain:.2}, eta from {lo:.2?} to {hi:.2?}",
                100.0 * off
            );
            assert!(off < 0.15);

            let as_push = |t: &Tick| {
                let still = Env { wind: [0.0; 3], ..t.env };
                let push = sub(&model_acc(&t.env, &t.x), &model_acc(&still, &t.x));
                Env { d_acc: add(&t.env.d_acc, &push), ..still }
            };
            let (wind, push) = (ahead(&log, |t| t.env), ahead(&log, as_push));
            println!("    velocity in half a second off by {wind:.2} m/s, {push:.2} with the wind as a constant acceleration");
            assert!(wind < push);
        }
    }
}

#[test]
fn stays_quiet_without_a_fault() {
    for w in [0.6, 1.2] {
        let log = fly(Faults::none(), w, 60, 7);
        let eta = rms(log.iter().flat_map(|t| t.env.eta).map(|e| e - 1.0));
        let wind = rms(log.iter().map(|t| norm(&t.env.wind)));
        let rest = rms(log.iter().map(|t| norm(&t.env.d_acc)));
        let (knows, plain) = misses(&log);
        println!("eight at {w}: rms of eta - 1 {eta:.3}, wind {wind:.2} m/s, rest {rest:.2} m/s2, model off by {knows:.2} m/s2 instead of {plain:.2}");
        assert!(eta < 0.03 && wind < 0.5 && knows < plain);
    }
}

#[test]
fn switched_off_it_is_the_nominal_model() {
    let v = presets::kingfisher();
    let mut rig = Rig::clean(&v, &hover(&v, [0.0, 0.0, 3.0], 0.9));
    let mut adapt = Adapt::new(&v);
    let mut cost = [f64::INFINITY; 2];
    for ms in 1..=2000 {
        rig.tick(|e| chase(&v, e, eight(1.0, e.t)));
        let t = Instant::now();
        adapt.sample(&rig.est, &rig.imu);
        cost[0] = cost[0].min(t.elapsed().as_secs_f64() * 1e6);
        if ms % 10 == 0 {
            let t = Instant::now();
            adapt.tick(true);
            cost[1] = cost[1].min(t.elapsed().as_secs_f64() * 1e6);
        }
    }
    adapt.tick(false);
    println!("sample {:.2} us, tick {:.2} us", cost[0], cost[1]);
    let want = Env { f_max: adapt.env(&v, rig.est.volt).f_max, ..Env::nominal(&v) };
    assert_eq!(adapt.env(&v, rig.est.volt), want);
}

#[test]
fn a_vehicle_that_feels_no_wind_can_hover_for_ten_minutes() {
    let v = Vehicle { drag: [0.0; 3], v_pitch: 0.0, ..presets::kingfisher() };
    let est = Est { t: 0.0, x: hover(&v, [0.0, 0.0, 2.0], 0.0), volt: 15.5 };
    let imu = Imu { gyro: [0.0; 3], acc: [0.0, 0.0, G], rotor_speed: [0.0; 4] };
    let mut adapt = Adapt::new(&v);
    for _ in 0..60_000 {
        for _ in 0..10 {
            adapt.sample(&est, &imu);
        }
        adapt.tick(true);
    }
    let e = adapt.env(&v, est.volt);
    assert!(e.eta.iter().all(|eta| (eta - 1.0).abs() < 1e-6) && e.wind == [0.0; 3], "{e:?}");
}
