use gatecrash::geo::GeoCfg;
use gatecrash::math::{dot, norm, scale, sub, V3};
use gatecrash::mpc::{Mpc, MpcCfg};
use gatecrash::plan::{solve, Plan, PlanCfg};
use gatecrash::presets::{kingfisher, split_s};
use gatecrash::race::{Driver, Race, RaceCfg, RaceState};
use gatecrash::sim::{Faults, SensorCfg};
use gatecrash::types::*;
use std::time::Instant;

const SEEDS: u64 = 20;

fn tick_times(v: &Vehicle, plan: &Plan) {
    let mut est = Est { t: 0.0, x: [0.0; NX], volt: v.battery.v_nom };
    let mut u = [0.0; NU];
    let mut ms = Vec::new();
    for _ in 0..10 {
        let mut mpc = Mpc::new(v, plan, MpcCfg::default());
        for i in 0..(100.0 * plan.total) as usize {
            plan.sample(v, 0.01 * i as Real, &mut est.x, &mut u);
            let t = Instant::now();
            mpc.tick(&est, &Env::nominal(v));
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    ms.sort_by(f64::total_cmp);
    let at = |share: f64| ms[(share * ms.len() as f64) as usize];
    println!("MPC tick: fastest {:.3} ms, median {:.3} ms, p99 {:.3} ms", ms[0], at(0.5), at(0.99));
}

fn way(v: &Vehicle, plan: &Plan) -> Vec<V3> {
    let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
    let mut at = |i| {
        plan.sample(v, 2e-3 * i as Real, &mut x, &mut u);
        [x[P], x[P + 1], x[P + 2]]
    };
    (0..(500.0 * plan.total) as usize).map(&mut at).collect()
}

/// cm to the nearest point of the plan, root mean square from one second after the start
fn rms(way: &[V3], race: &Race) -> Real {
    let log = race.log();
    let (mut sum, mut n) = (0.0, 0.0);
    for (theta, x) in log.theta.iter().zip(log.x_true.chunks(NX)).skip(100) {
        let p = [x[P] as Real, x[P + 1] as Real, x[P + 2] as Real];
        let k = (500.0 * theta) as usize;
        let to = |w: &[V3]| {
            let (d, e) = (sub(&w[1], &w[0]), sub(&p, &w[0]));
            norm(&sub(&e, &scale(&d, (dot(&d, &e) / dot(&d, &d)).clamp(0.0, 1.0))))
        };
        let near = &way[k.saturating_sub(200).min(way.len() - 2)..(k + 200).min(way.len())];
        sum += near.windows(2).map(to).fold(Real::INFINITY, Real::min).powi(2);
        n += 1.0;
    }
    100.0 * (sum / n).sqrt()
}

fn main() {
    let v = kingfisher();
    let track = split_s(8);
    let plan = solve(&v, &track, &Env::nominal(&v), PlanCfg { rho: 0.9, ..PlanCfg::default() });
    tick_times(&v, &plan);

    let fly = |driver: Driver, faults: Faults, adapt: bool, seed: u64| {
        let cfg = RaceCfg { sensors: SensorCfg::race(), faults, adapt, estimator: true, mpc: MpcCfg::default(), seed };
        let mut race = Race::new(&v, &track, driver, cfg);
        while race.step(10) == RaceState::Racing && race.log().t.len() < 1500 {}
        race
    };
    let speed = |seed| {
        let t = Instant::now();
        let race = fly(Driver::Mpc(&plan), Faults::none(), true, seed);
        0.01 * race.log().t.len() as f64 / t.elapsed().as_secs_f64()
    };
    println!("race: {:.0} times real time", (0..10).map(speed).fold(0.0, f64::max));

    let none = Faults::none();
    let wind = |seed| {
        let a = core::f64::consts::TAU as Real * seed as Real / SEEDS as Real;
        Faults { wind: [5.0 * a.cos(), 5.0 * a.sin(), 0.0], ..Faults::none() }
    };
    let cases: [(&str, &dyn Fn(u64) -> Faults); 4] = [
        ("none", &|_| none),
        ("rotor 3 at 0.8", &|_| Faults { rotor_scale: [1.0, 1.0, 0.8, 1.0], ..none }),
        ("100 g more", &|_| Faults { extra_mass: 0.1, ..none }),
        ("wind 5 m/s", &wind),
    ];
    let geometric = Driver::Geometric(&plan, GeoCfg::default());
    println!("{:<18}{:>22}{:>22}{:>22}", "fault", "MPC", "without adaptation", "geometric");
    for (name, faults) in cases {
        let cell = |driver, adapt| {
            let runs = (0..SEEDS).map(|seed| fly(driver, faults(seed), adapt, seed));
            let laps: Vec<Real> =
                runs.filter(|r| r.state() == RaceState::Finished).map(|r| r.splits()[r.splits().len() - 1]).collect();
            let mean = laps.iter().sum::<Real>() / laps.len().max(1) as Real;
            if laps.is_empty() {
                "none".into()
            } else {
                format!("{} of {SEEDS}, {mean:.3} s", laps.len())
            }
        };
        println!(
            "{name:<18}{:>22}{:>22}{:>22}",
            cell(Driver::Mpc(&plan), true),
            cell(Driver::Mpc(&plan), false),
            cell(geometric, true)
        );
    }

    let way = way(&v, &plan);
    let tilts = [4.0, 6.0, 8.0, 12.0, 16.0];
    println!("geometric, cm from the plan or finished of 10; position loop in rad/s, its damping, tilt gain in 1/s");
    println!("{:>9}{}", "", tilts.map(|t| format!("{t:>9}")).concat());
    for speed in [2.0, 2.5, 3.16, 4.0, 5.0] {
        for damping in [0.7, 1.0, 1.4] {
            let cells = tilts.map(|tilt| {
                let gains = GeoCfg { kp: speed * speed, kv: 2.0 * damping * speed, tilt, ..GeoCfg::default() };
                let runs: Vec<Race> =
                    (0..10).map(|seed| fly(Driver::Geometric(&plan, gains), Faults::none(), true, seed)).collect();
                match runs.iter().filter(|r| r.state() == RaceState::Finished).count() {
                    10 => format!("{:>9.2}", runs.iter().map(|r| rms(&way, r)).sum::<Real>() / 10.0),
                    n => format!("{n:>6}/10"),
                }
            });
            println!("{speed:>5}{damping:>4}{}", cells.concat());
        }
    }
}
