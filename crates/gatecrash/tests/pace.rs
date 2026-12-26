use gatecrash::math::*;
use gatecrash::model::deriv;
use gatecrash::pace::Clock;
use gatecrash::plan::Plan;
use gatecrash::presets::kingfisher;
use gatecrash::types::*;

const TICK: Real = 0.01;

struct Tick {
    theta: Real,
    pace: Real,
    slope: Real,
    /// of the four rotors, slowed down and at a pace of 1
    thrusts: [Real; 4],
    unslowed: [Real; 4],
    push: Real,
}

fn split_s_plan() -> Plan {
    Plan::from_bytes(include_bytes!("data/split-s-090.bin")).unwrap()
}

fn damaged(rotor: usize, eta: Real, wind: V3) -> Env {
    let mut env = Env { wind, ..Env::nominal(&kingfisher()) };
    env.eta[rotor] = eta;
    env
}

fn quat(x: &[Real; NX]) -> Quat {
    core::array::from_fn(|i| x[Q + i])
}

fn triple(x: &[Real], at: usize) -> V3 {
    core::array::from_fn(|i| x[at + i])
}

/// Tilts the plan until the thrust points where the acceleration needs it, then solves the model for the thrusts.
fn thrusts(v: &Vehicle, env: &Env, plan: &Plan, theta: Real, pace: Real, slope: Real) -> [Real; 4] {
    let (mut x, mut u, mut d) = ([0.0; NX], [0.0; NU], [0.0; NE]);
    plan.sample(v, theta, &mut x, &mut u);
    deriv(v, &plan.env, &x, &u, &mut d);
    let goal = |of: usize, at: usize| add(&scale(&triple(&d, of), pace * pace), &scale(&triple(&x, at), slope));
    let (dv, dw) = (goal(EV, V), goal(EW, W));

    let start = quat(&x);
    for i in 0..3 {
        x[V + i] *= pace;
        x[W + i] *= pace;
    }
    let moves = |x: &[Real; NX], f: [Real; 4]| {
        let (mut x, mut d) = (*x, [0.0; NE]);
        x[F..].copy_from_slice(&f);
        deriv(v, env, &x, &f, &mut d);
        d
    };
    for _ in 0..5 {
        let up = unit(&sub(&dv, &triple(&moves(&x, [0.0; 4]), EV)));
        let from = rot(&start, &[0.0, 0.0, 1.0]);
        let axis = cross(&from, &up);
        let turn = qnormalize(&[1.0 + dot(&from, &up), axis[0], axis[1], axis[2]]);
        x[Q..W].copy_from_slice(&qmul(&turn, &start));
    }

    let up = rot(&quat(&x), &[0.0, 0.0, 1.0]);
    let row = |d: &[Real; NE]| [dot(&up, &triple(d, EV)), d[EW], d[EW + 1], d[EW + 2]];
    let rest = row(&moves(&x, [0.0; 4]));
    let mut m = [[0.0; 5]; 4];
    for i in 0..4 {
        let one = row(&moves(&x, core::array::from_fn(|j| if i == j { 1.0 } else { 0.0 })));
        for j in 0..4 {
            m[j][i] = one[j] - rest[j];
        }
        m[i][4] = [dot(&up, &dv), dw[0], dw[1], dw[2]][i] - rest[i];
    }
    for i in 0..4 {
        let row = m[i].map(|a| a / m[i][i]);
        for r in &mut m {
            let old = *r;
            *r = core::array::from_fn(|c| old[c] - old[i] * row[c]);
        }
        m[i] = row;
    }
    let f = core::array::from_fn(|i| m[i][4]);
    assert!(norm(&sub(&triple(&moves(&x, f), EV), &dv)) < 1e-3);
    f
}

/// The clock along the plan, with a vehicle that is where it should be.
fn run(plan: &Plan, env: &Env) -> Vec<Tick> {
    let v = kingfisher();
    let mut clock = Clock::new(&v, plan, 4.0);
    let (mut x, mut out) = ([0.0; NX], Vec::new());
    while clock.theta < plan.total && out.len() < 10_000 {
        plan.sample(&v, clock.theta + TICK * clock.pace, &mut x, &mut [0.0; NU]);
        clock.advance(env, &x, TICK);
        let (theta, pace, slope) = (clock.theta, clock.pace, clock.slope);
        out.push(Tick {
            theta,
            pace,
            slope,
            thrusts: thrusts(&v, env, plan, theta, pace, slope),
            unslowed: thrusts(&v, env, plan, theta, 1.0, 0.0),
            push: slope * norm(&triple(&x, V)),
        });
    }
    out
}

fn share(f: &[Real; 4], env: &Env) -> Real {
    (0..4).map(|i| f[i] / env.f_max[i]).fold(0.0, Real::max)
}

fn most(all: impl Iterator<Item = Real>) -> Real {
    all.fold(0.0, Real::max)
}

#[test]
fn a_whole_vehicle_in_still_air_flies_the_plan_as_it_is() {
    for t in run(&split_s_plan(), &damaged(0, 1.0, [0.0; 3])) {
        assert_eq!((t.pace, t.slope), (1.0, 0.0), "at {} s", t.theta);
    }
}

#[test]
fn no_rotor_is_asked_for_more_than_it_has() {
    let plan = split_s_plan();
    let flat = Env { f_max: [7.2; 4], ..damaged(0, 1.0, [0.0; 3]) };
    let mut cases = vec![flat, damaged(2, 0.8, [0.0; 3]), damaged(1, 0.5, [0.0; 3])];
    for i in 0..5 {
        let (sin, cos) = (1.2566 * i as Real).sin_cos();
        cases.push(damaged(2, 0.8, [4.0 * cos, 4.0 * sin, 0.0]));
        cases.push(damaged(0, 1.0, [5.0 * cos, 5.0 * sin, 0.0]));
    }
    for env in cases {
        let ticks = run(&plan, &env);
        assert!(most(ticks.iter().map(|t| share(&t.unslowed, &env))) > 1.0, "{env:?}");
        let used = most(ticks.iter().map(|t| share(&t.thrusts, &env)));
        assert!(used < 1.0 && used > 0.95, "{used} with {env:?}");
        let push = most(ticks.iter().map(|t| t.push.abs()));
        assert!(push < 4.3, "{push} with {env:?}");
        let fade = (-TICK / kingfisher().motor_tau).exp();
        let ask = |w: &[Tick]| core::array::from_fn(|i| (w[1].thrusts[i] - fade * w[0].thrusts[i]) / (1.0 - fade));
        let asked = most(ticks.windows(2).map(|w| share(&ask(w), &env)));
        assert!(asked < 1.2, "{asked} with {env:?}");
    }
}

#[test]
fn brakes_before_the_place_that_needs_it() {
    let env = damaged(2, 0.8, [0.0, 4.0, 0.0]);
    let ticks = run(&split_s_plan(), &env);
    let at = |from: Real| ticks.iter().position(|t| t.theta > from).unwrap();
    for t in &ticks[at(1.15)..at(1.3)] {
        assert!(share(&t.unslowed, &env) < 0.97 && t.slope < -0.2, "{} at {} s", t.slope, t.theta);
    }
    let slow = &ticks[at(1.6)];
    assert!(share(&slow.unslowed, &env) > 1.2 && slow.pace < 0.87, "{}", slow.pace);
}

#[test]
fn slows_down_to_its_limit_if_nothing_helps() {
    let plan = split_s_plan();
    let mut cases = vec![damaged(3, 0.1, [0.0; 3]), damaged(3, 0.0, [0.0; 3]), damaged(0, 1.0, [40.0, 0.0, 0.0])];
    cases.push(Env { d_acc: [0.0, 0.0, -80.0], ..damaged(0, 1.0, [0.0; 3]) });
    let v = kingfisher();
    for env in cases {
        let mut clock = Clock::new(&v, &plan, 4.0);
        let mut x = [0.0; NX];
        for _ in 0..1000 {
            let before = clock.theta;
            plan.sample(&v, clock.theta, &mut x, &mut [0.0; NU]);
            clock.advance(&env, &x, TICK);
            assert!(clock.theta > before && clock.pace >= 0.2 - 1e-9 && clock.pace <= 1.0, "{} {env:?}", clock.pace);
        }
    }
}
