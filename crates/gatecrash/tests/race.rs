use gatecrash::geo::{Geo, GeoCfg};
use gatecrash::lowlevel::RateRef;
use gatecrash::math::{add, dot, norm, qconj, qlog, qmul, scale, sub, V3};
use gatecrash::model::hover;
use gatecrash::mpc::{Mpc, MpcCfg, MpcStatus};
use gatecrash::plan::{solve, Plan, PlanCfg};
use gatecrash::presets::{kingfisher, split_s};
use gatecrash::race::{Driver, Race, RaceCfg, RaceState};
use gatecrash::sim::{Faults, SensorCfg};
use gatecrash::types::*;

fn cfg(seed: u64) -> RaceCfg {
    RaceCfg {
        sensors: SensorCfg::race(),
        faults: Faults::none(),
        adapt: false,
        estimator: false,
        mpc: MpcCfg::default(),
        seed,
    }
}

fn geometric(plan: &Plan) -> Driver<'_> {
    Driver::Geometric(plan, GeoCfg::default())
}

fn split_s_plan() -> (Track, Plan) {
    let plan = Plan::from_bytes(include_bytes!("data/split-s-090.bin")).unwrap();
    (split_s(plan.gate_node.len()), plan)
}

fn waiting(v: &Vehicle, p: [Real; 3], total: Real) -> Plan {
    let x = hover(v, p, 0.0);
    let twice = |a: &[Real]| [a, a].concat();
    Plan { t: vec![0.0, total], x: twice(&x), u: twice(&x[F..]), total, converged: true, ..Plan::default() }
}

fn part(r: &Race, at: usize) -> V3 {
    core::array::from_fn(|i| r.truth()[at + i])
}

fn to_the_end(r: &mut Race) -> RaceState {
    for _ in 0..1200 {
        let s = r.step(10);
        if s != RaceState::Racing {
            return s;
        }
    }
    r.state()
}

#[test]
fn hovers_and_steps_two_metres() {
    let v = kingfisher();
    let mut track = split_s(1);
    track.start_p = [-5.0, 4.5, 1.2];
    for goal in [track.start_p, [-3.0, 4.5, 1.2]] {
        let plan = waiting(&v, goal, 5.0);
        for driver in [Driver::Mpc(&plan), geometric(&plan)] {
            let mut race = Race::new(&v, &track, driver, cfg(1));
            assert_eq!(race.step(3000), RaceState::Racing);
            let (away, speed) = (norm(&sub(&part(&race, P), &goal)), norm(&part(&race, V)));
            assert!(away < 0.05 && speed < 0.2, "{away} m away at {speed} m/s");
        }
    }
}

#[test]
fn geometric_controller_flies_a_slow_eight_and_the_split_s() {
    let v = kingfisher();
    let gate = |x, y, yaw| Gate { p: [x, y, 2.0], yaw, ..split_s(1).gates[0].clone() };
    let quarter = core::f64::consts::FRAC_PI_2 as Real;
    let eight = Track {
        start_p: [-4.0, -4.0, 1.5],
        start_yaw: 0.5 * quarter,
        gates: vec![gate(0.0, 0.0, 0.5 * quarter), gate(8.0, 0.0, -quarter), gate(-8.0, 0.0, -quarter)],
        order: vec![0, 1, 0, 2, 0],
        ..split_s(1)
    };
    let c = |seed| RaceCfg { adapt: true, estimator: true, ..cfg(seed) };

    let plan = solve(&v, &eight, &Env::nominal(&v), PlanCfg { rho: 0.5, ..PlanCfg::default() });
    let mut race = Race::new(&v, &eight, geometric(&plan), c(0));
    assert_eq!(to_the_end(&mut race), RaceState::Finished);
    let log = race.log();
    let mut x = [0.0; NX];
    for (theta, now) in log.theta.iter().zip(log.x_true.chunks(NX)) {
        plan.sample(&v, *theta as Real, &mut x, &mut [0.0; NU]);
        let away = norm(&core::array::from_fn(|i| now[i] as Real - x[i]));
        assert!(away < 0.05, "{away} m off after {theta} s");
    }

    let plan = solve(&v, &split_s(8), &Env::nominal(&v), PlanCfg { rho: 0.7, ..PlanCfg::default() });
    for seed in 0..10 {
        let mut race = Race::new(&v, &split_s(8), geometric(&plan), c(seed));
        assert_eq!(to_the_end(&mut race), RaceState::Finished, "seed {seed}, passes {:?}", race.splits());
    }
}

#[test]
fn finishes_the_split_s_with_every_seed() {
    let (track, plan) = split_s_plan();
    let v = kingfisher();
    for seed in 0..50 {
        let mut race = Race::new(&v, &track, Driver::Mpc(&plan), cfg(seed));
        assert_eq!(to_the_end(&mut race), RaceState::Finished, "seed {seed}, passes {:?}", race.splits());
        let lap = race.splits()[track.order.len() - 1];
        assert!(lap < 1.03 * plan.total, "seed {seed}: {lap} s");
        assert!(race.log().mpc_status.iter().all(|s| *s == 0.0));
    }
}

#[test]
fn hits_a_frame_that_has_moved_and_misses_a_gate() {
    let (mut track, plan) = split_s_plan();
    let v = kingfisher();
    track.gates[2].p[2] += 1.9;
    let mut race = Race::new(&v, &track, Driver::Mpc(&plan), cfg(0));
    assert_eq!(to_the_end(&mut race), RaceState::Crashed { gate: Some(2) });
    assert_eq!(race.splits().len(), 2);

    track.gates[2].p[2] += 1.5;
    let mut race = Race::new(&v, &track, Driver::Mpc(&plan), cfg(0));
    assert_eq!(race.step(5000), RaceState::Racing);
    assert_eq!(race.splits().len(), 2);
    assert_eq!(race.step(4000), RaceState::Missed);
}

#[test]
fn a_point_hits_a_frame_as_well() {
    let (mut track, plan) = split_s_plan();
    let v = Vehicle { radius: 0.0, ..kingfisher() };
    let pass = plan.x[NX * plan.gate_node[2] + P + 2];
    track.gates[2].p[2] = pass + 1.2 + 0.5 * RIM;
    let mut race = Race::new(&v, &track, Driver::Mpc(&plan), cfg(0));
    assert_eq!(to_the_end(&mut race), RaceState::Crashed { gate: Some(2) });
}

#[test]
fn hits_the_posts_of_a_gate_seen_from_the_side() {
    let (mut track, plan) = split_s_plan();
    let v = kingfisher();
    let mut x = [0.0; NX];
    plan.sample(&v, 1.2, &mut x, &mut [0.0; NU]);
    let along = x[V + 1].atan2(x[V]);
    for (turn, end) in [(1.0, RaceState::Crashed { gate: Some(7) }), (0.0, RaceState::Finished)] {
        let yaw = along + turn * core::f64::consts::FRAC_PI_2 as Real;
        track.gates.truncate(7);
        track.gates.push(Gate { p: [x[P], x[P + 1], x[P + 2]], yaw, ..track.gates[0].clone() });
        let mut race = Race::new(&v, &track, Driver::Mpc(&plan), cfg(0));
        assert_eq!(to_the_end(&mut race), end);
        assert_eq!(race.gap() < 0.0, turn == 1.0, "{}", race.gap());
    }
}

#[test]
fn a_ball_is_passed_where_it_is_closest() {
    let (track, plan) = split_s_plan();
    let mut x = [0.0; NX];
    plan.sample(&kingfisher(), 1.2, &mut x, &mut [0.0; NU]);
    let mut on_the_way = track.clone();
    on_the_way.gates.push(Gate {
        p: [x[P], x[P + 1], x[P + 2] + 0.2],
        shape: GateShape::Ball { r: 0.3 },
        ..track.gates[0].clone()
    });
    on_the_way.order = vec![0, 7, 1];
    let mut race = Race::new(&kingfisher(), &on_the_way, Driver::Mpc(&plan), cfg(0));
    assert_eq!(to_the_end(&mut race), RaceState::Finished);
    assert!((race.splits()[1] - 1.2).abs() < 0.02, "{:?}", race.splits());
}

#[test]
fn a_gate_that_moves_over_the_vehicle_is_passed() {
    let (mut track, plan) = split_s_plan();
    let mut race = Race::new(&kingfisher(), &track, Driver::Mpc(&plan), cfg(0));
    let g = track.gates[0].clone();
    let along = [g.yaw.cos(), g.yaw.sin(), 0.0];
    while dot(&along, &sub(&part(&race, P), &g.p)) < -0.03 {
        race.step(1);
    }
    assert!(race.splits().is_empty());
    track.gates[0].p = add(&g.p, &scale(&along, -0.1));
    race.set_plan(&track, &plan);
    race.step(1);
    assert_eq!(race.splits().len(), 1);

    let ahead = add(&part(&race, P), &scale(&along, -0.2));
    track.gates[3] = Gate { p: ahead, ..g };
    track.order[1] = 3;
    race.set_plan(&track, &plan);
    race.step(1);
    assert_eq!(race.splits().len(), 1, "a gate that is behind the vehicle when it becomes the next one");
}

#[test]
fn same_seed_same_log() {
    let (track, plan) = split_s_plan();
    let run = |seed| {
        let mut race = Race::new(&kingfisher(), &track, Driver::Mpc(&plan), cfg(seed));
        race.step(1500);
        race.log().columns().map(|c| c.2.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
    };
    assert_eq!(run(4), run(4));
    assert_ne!(run(4), run(5));
}

#[test]
fn log_shows_what_estimator_and_mpc_think() {
    let (track, plan) = split_s_plan();
    let sensors = SensorCfg { pose_period_ms: 20, ..SensorCfg::race() };
    let mut race = Race::new(&kingfisher(), &track, Driver::Mpc(&plan), RaceCfg { sensors, estimator: true, ..cfg(0) });
    race.step(2000);
    let log = race.log();
    let rows = log.t.len();
    for (name, width, data) in log.columns() {
        assert_eq!(data.len(), width * rows, "{name}");
    }
    let poses = log.pose.chunks(3).filter(|p| p[0].is_finite()).count();
    assert!((97..=100).contains(&poses), "{poses} poses in {rows} rows");
    assert!(log.sigma.iter().all(|s| *s > 0.0 && *s < 0.11));
    for k in 0..rows - 4 {
        let ahead = &log.horizon[60 * k..60 * k + 3];
        let then = &log.x_true[17 * (k + 4)..17 * (k + 4) + 3];
        let away = norm(&core::array::from_fn(|i| (ahead[i] - then[i]) as Real));
        assert!(away < 0.05, "{away} m off 40 ms after row {k}");
    }
    let mut race = Race::new(&kingfisher(), &track, geometric(&plan), cfg(0));
    race.step(100);
    let log = race.log();
    assert!(log.horizon.len() == 600 && log.horizon.iter().chain(&log.sigma).all(|x| x.is_nan()));
}

#[test]
fn believes_a_state_with_errors() {
    let (track, plan) = split_s_plan();
    let mut race = Race::new(&kingfisher(), &track, Driver::Mpc(&plan), RaceCfg { estimator: true, ..cfg(0) });
    race.set_errors(vec![[0.0; 10], [1.0, 0.04, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.06]]);
    let q = |x: &[Real; NX]| [x[Q], x[Q + 1], x[Q + 2], x[Q + 3]];
    for (ms, share) in [(250, 0.25), (250, 0.5), (1000, 1.0)] {
        assert_eq!(race.step(ms), RaceState::Racing);
        let (e, x) = (&race.est().x, race.truth());
        let turn = qlog(&qmul(&qconj(&q(x)), &q(e)));
        assert!((e[P] - x[P] - 0.04 * share).abs() < 1e-9 && (e[V + 1] - x[V + 1] + 0.2 * share).abs() < 1e-9);
        assert!(norm(&sub(&turn, &[0.0, 0.0, 0.06 * share])) < 1e-9, "{turn:?}");
        assert_eq!((e[P + 2], e[W], e[F]), (x[P + 2], x[W], x[F]));
    }
}

#[test]
fn gives_up_when_the_poses_stop() {
    let (track, plan) = split_s_plan();
    let sensors = SensorCfg { pose_period_ms: 60_000, ..SensorCfg::race() };
    let c = RaceCfg { sensors, estimator: true, ..cfg(0) };
    let mut race = Race::new(&kingfisher(), &track, Driver::Mpc(&plan), c);
    assert_eq!(race.step(450), RaceState::Racing);
    assert_eq!(race.step(100), RaceState::Failsafe);
}

#[test]
fn gives_up_when_the_pack_is_empty() {
    let mut v = kingfisher();
    v.battery.capacity_ah = 0.005;
    let track = Track { start_p: [0.0, 0.0, 2.0], ..split_s(1) };
    let plan = waiting(&v, track.start_p, 20.0);
    let mut race = Race::new(&v, &track, Driver::Mpc(&plan), cfg(0));
    assert_eq!(race.step(1000), RaceState::Racing);
    assert_eq!(race.step(9000), RaceState::Failsafe);
    assert!((race.log().volt.last().unwrap() - 12.0).abs() < 0.1);
}

#[test]
fn waits_for_the_first_step() {
    let (track, plan) = split_s_plan();
    let mut race = Race::new(&kingfisher(), &track, Driver::Mpc(&plan), cfg(0));
    assert_eq!(race.step(0), RaceState::Ready);
    assert!(race.log().t.is_empty() && part(&race, P) == track.start_p);
    assert_eq!(race.step(1), RaceState::Racing);
}

#[test]
fn flies_what_it_is_told() {
    let v = kingfisher();
    let track = Track { gates: Vec::new(), order: Vec::new(), ..split_s(8) };
    let c = RaceCfg { estimator: true, ..cfg(0) };
    let mut race = Race::new(&v, &track, Driver::Rates, c);
    race.step(300);
    assert!(norm(&sub(&part(&race, P), &track.start_p)) < 0.05);
    race.command(RateRef { w_ref: [0.0, 0.0, 2.0], a_ref: [0.0; 3], thrust: 1.5 * v.mass * G });
    assert_eq!(race.step(400), RaceState::Racing);
    assert!((race.est().x[W + 2] - 2.0).abs() < 0.1 && race.truth()[V + 2] > 1.5, "{:?}", race.truth());
    race.command(RateRef { w_ref: [0.0; 3], a_ref: [0.0; 3], thrust: 0.0 });
    assert_eq!(race.step(3000), RaceState::Crashed { gate: None });
}

#[test]
fn stops_at_the_end_point() {
    let v = kingfisher();
    let end = End { p: [4.0, 0.0, 2.0], yaw: 0.0, r: 0.05, rest: true };
    let track = Track { order: vec![0, 1], end: Some(end), ..split_s(8) };
    let plan = solve(&v, &track, &Env::nominal(&v), PlanCfg::default());
    let mut race = Race::new(&v, &track, Driver::Mpc(&plan), RaceCfg { adapt: true, estimator: true, ..cfg(0) });
    assert_eq!(to_the_end(&mut race), RaceState::Finished);
    assert!(race.splits().len() == 2 && norm(&sub(&part(&race, P), &end.p)) < 0.2 && norm(&part(&race, V)) < 0.5);
}

#[test]
fn stays_where_the_plan_has_stopped() {
    let v = kingfisher();
    let track = Track { order: vec![], ..split_s(1) };
    let goal = add(&track.start_p, &[1.0, 0.0, 0.5]);
    let (plan, env) = (waiting(&v, goal, 1.0), Env::nominal(&v));
    let mut mpc = Mpc::new(&v, &plan, MpcCfg::default());
    let mut geo = Geo::new(&v, &plan, GeoCfg::default());
    for with_mpc in [true, false] {
        let mut race = Race::new(&v, &track, Driver::Rates, RaceCfg { estimator: true, ..cfg(1) });
        for ms in 0..5000 {
            if with_mpc && ms % 10 == 0 {
                mpc.tick(race.est(), &env);
            }
            let since = (ms % 10) as Real * 1e-3;
            race.command(if with_mpc { mpc.rate_ref(since) } else { geo.tick(race.est(), &env) });
            assert_eq!(race.step(1), RaceState::Racing);
        }
        let (away, speed) = (norm(&sub(&part(&race, P), &goal)), norm(&part(&race, V)));
        assert!(away < 0.05 && speed < 0.1, "{away} m away at {speed} m/s, MPC {with_mpc}");
    }
}

#[test]
fn the_clock_keeps_its_place_in_a_new_plan() {
    let (_, plan) = split_s_plan();
    let v = kingfisher();
    let mut slower = plan.clone();
    slower.t.iter_mut().for_each(|t| *t *= 1.25);
    slower.total *= 1.25;
    let mut mpc = Mpc::new(&v, &plan, MpcCfg::default());
    let mut est = Est { t: 0.0, x: [0.0; NX], volt: 15.5 };
    let mut u = [0.0; NU];
    for i in 0..=150 {
        plan.sample(&v, 0.01 * i as Real, &mut est.x, &mut u);
        mpc.tick(&est, &Env::nominal(&v));
    }
    let before = mpc.theta();
    mpc.set_plan(&slower);
    assert!((mpc.theta() - 1.25 * before).abs() < 1e-9 && (before - 1.5).abs() < 0.01);
}

#[test]
fn follows_a_track_that_moves_in_flight() {
    let (track, plan) = split_s_plan();
    let slow = Plan::from_bytes(include_bytes!("data/split-s-085.bin")).unwrap();
    let v = kingfisher();
    let mut race = Race::new(&v, &track, Driver::Mpc(&plan), cfg(3));
    for i in 0..400 {
        let mut near = if i / 25 % 2 == 0 { plan.clone() } else { slow.clone() };
        let mut moved = track.clone();
        let shift = [0.0, 0.004 * i as Real, 0.2 * (0.03 * i as Real).sin()];
        for j in 0..3 {
            near.x.iter_mut().skip(j).step_by(NX).for_each(|p| *p += shift[j]);
            moved.gates.iter_mut().for_each(|g| g.p[j] += shift[j]);
        }
        race.set_plan(&moved, &near);
        if race.step(20) == RaceState::Finished {
            break;
        }
    }
    assert_eq!(race.state(), RaceState::Finished);
    assert!(race.log().mpc_status.iter().all(|s| *s == 0.0));
}

#[test]
fn gives_up_after_five_ticks_without_a_solution() {
    let (_, plan) = split_s_plan();
    let v = kingfisher();
    let mut mpc = Mpc::new(&v, &plan, MpcCfg::default());
    let mut est = Est { t: 0.0, x: hover(&v, [-5.0, 4.5, 1.2], 0.0), volt: 15.5 };
    let env = Env::nominal(&v);
    assert_eq!(mpc.tick(&est, &env), MpcStatus::Ok);
    let good = est.x;
    est.x[V] = Real::NAN;
    assert_eq!(mpc.tick(&est, &env), MpcStatus::Held);
    est.x = good;
    assert_eq!(mpc.tick(&est, &env), MpcStatus::Ok);
    assert!(mpc.rate_ref(0.005).thrust.is_finite());
    est.x[V] = Real::NAN;
    let s: Vec<_> = (0..5).map(|_| mpc.tick(&est, &env)).collect();
    assert_eq!(s[3..], [MpcStatus::Held, MpcStatus::Failsafe]);
}

#[test]
fn commands_stay_calm_with_a_rotor_at_its_limit() {
    let v = kingfisher();
    let plan = solve(&v, &split_s(8), &Env::nominal(&v), PlanCfg { rho: 0.9, ..PlanCfg::default() });
    let faults = Faults { rotor_scale: [1.0, 1.0, 0.8, 1.0], wind: [4.0, 0.0, 0.0], ..Faults::none() };
    let c = RaceCfg { faults, adapt: true, estimator: true, ..cfg(1) };
    let mut race = Race::new(&v, &split_s(8), Driver::Mpc(&plan), c);
    assert_eq!(to_the_end(&mut race), RaceState::Finished);
    let u = &race.log().u_cmd;
    let jumps: Vec<Real> = (8..u.len()).map(|i| (u[i] - 2.0 * u[i - 4] + u[i - 8]) as Real).collect();
    let rms = (jumps.iter().map(|j| j * j).sum::<Real>() / jumps.len() as Real).sqrt();
    assert!(rms < 0.5, "{rms} N from tick to tick");
}

#[test]
fn flies_a_vehicle_that_differs_from_its_model() {
    let (track, plan) = split_s_plan();
    let v = kingfisher();
    let heavier = Vehicle { mass: 1.05 * v.mass, drag: v.drag.map(|d| 1.2 * d), ..v.clone() };
    let c = RaceCfg { adapt: true, estimator: true, ..cfg(0) };
    let mut race = Race::flying(&heavier, &v, &track, Driver::Mpc(&plan), c);
    assert_eq!(race.step(0), RaceState::Ready);
    let hover: Real = race.truth()[F..].iter().sum();
    assert!((hover - heavier.mass * G).abs() < 1e-9);
    assert_eq!(to_the_end(&mut race), RaceState::Finished);
    let eta = &race.log().eta;
    let seen = eta[eta.len() - 400..].iter().map(|e| *e as Real).sum::<Real>() / 400.0;
    assert!((1.05 * seen - 1.0).abs() < 0.02, "{seen}");
}

#[test]
fn estimator_and_adaptation_carry_a_damaged_vehicle_round() {
    let (track, plan) = split_s_plan();
    let v = kingfisher();
    let weak = Faults { rotor_scale: [1.0, 1.0, 0.8, 1.0], ..Faults::none() };
    let heavy = Faults { extra_mass: 0.1, ..Faults::none() };
    let windy = |a: Real| Faults { wind: [5.0 * a.cos(), 5.0 * a.sin(), 0.0], ..Faults::none() };
    for (faults, most) in [
        (Faults::none(), 1.01),
        (weak, 1.08),
        (heavy, 1.04),
        (windy(0.0), 1.02),
        (windy(2.0), 1.02),
        (windy(4.0), 1.02),
    ] {
        for seed in 0..4 {
            let c = RaceCfg { faults, adapt: true, estimator: true, ..cfg(seed) };
            let mut race = Race::new(&v, &track, Driver::Mpc(&plan), c);
            assert_eq!(
                to_the_end(&mut race),
                RaceState::Finished,
                "{faults:?}, seed {seed}, passes {:?}",
                race.splits()
            );
            assert!(race.splits()[7] < most * plan.total, "{faults:?}: {}", race.splits()[7]);
        }
    }
}
