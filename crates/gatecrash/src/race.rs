use crate::adapt::Adapt;
use crate::est::Eskf;
use crate::frame;
use crate::geo::{Geo, GeoCfg};
use crate::lowlevel::{f_ceiling, Indi, RateRef};
use crate::math::*;
use crate::model::hover;
use crate::mpc::{Mpc, MpcCfg, MpcStatus};
use crate::plan::Plan;
use crate::sim::{Faults, Imu, Plant, SensorCfg};
use crate::types::*;

const DT: Real = 1e-3;
const TICK_MS: u64 = 10;
const GROUND: Real = 0.05;
/// m and m/s, this is as good as at the end point and at rest
const THERE: [Real; 2] = [0.2, 0.5];
/// s of plan time after its end
const OVERTIME: Real = 0.3;
/// m, a body without a size touches a frame as well
const POINT: Real = 0.01;
/// V per cell
const EMPTY: Real = 3.0;
const MINUTE_OF_ROWS: usize = 6000;

/// Who gives the rate loop its commands.
#[derive(Clone, Copy, Debug)]
pub enum Driver<'a> {
    Mpc(&'a Plan),
    Geometric(&'a Plan, GeoCfg),
    /// whoever calls `Race::command`
    Rates,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaceState {
    Ready,
    Racing,
    Finished,
    /// into the frame of a gate or into the ground
    Crashed {
        gate: Option<usize>,
    },
    /// the plan is over, a pass is missing
    Missed,
    /// estimator or controller have given up, or the pack is empty
    Failsafe,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaceCfg {
    pub sensors: SensorCfg,
    pub faults: Faults,
    pub adapt: bool,
    pub estimator: bool,
    pub mpc: MpcCfg,
    pub seed: u64,
}

/// One row per 10 ms, `columns` tells how many numbers each has.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Log {
    pub t: Vec<f32>,
    pub x_true: Vec<f32>,
    pub x_est: Vec<f32>,
    pub u_cmd: Vec<f32>,
    pub volt: Vec<f32>,
    pub theta: Vec<f32>,
    pub thrust_frac: Vec<f32>,
    pub mpc_iters: Vec<f32>,
    pub mpc_status: Vec<f32>,
    pub lam_z: Vec<f32>,
    pub eta: Vec<f32>,
    pub d_acc: Vec<f32>,
    pub wind: Vec<f32>,
    pub wind_true: Vec<f32>,
    /// of position, velocity and attitude
    pub sigma: Vec<f32>,
    pub w_cmd: Vec<f32>,
    pub pose: Vec<f32>,
    pub horizon: Vec<f32>,
    nodes: usize,
}

impl Log {
    /// name, numbers per row, data
    pub fn columns(&self) -> [(&'static str, usize, &Vec<f32>); 18] {
        [
            ("t", 1, &self.t),
            ("x_true", NX, &self.x_true),
            ("x_est", NX, &self.x_est),
            ("u_cmd", NU, &self.u_cmd),
            ("volt", 1, &self.volt),
            ("theta", 1, &self.theta),
            ("thrust_frac", 1, &self.thrust_frac),
            ("mpc_iters", 1, &self.mpc_iters),
            ("mpc_status", 1, &self.mpc_status),
            ("lam_z", 1, &self.lam_z),
            ("eta", 4, &self.eta),
            ("d_acc", 3, &self.d_acc),
            ("wind", 3, &self.wind),
            ("wind_true", 3, &self.wind_true),
            ("sigma", 9, &self.sigma),
            ("w_cmd", 3, &self.w_cmd),
            ("pose", 3, &self.pose),
            ("horizon", 3 * self.nodes, &self.horizon),
        ]
    }

    fn reserved(nodes: usize) -> Self {
        let mut log = Log { nodes, ..Log::default() };
        let widths = log.columns().map(|c| c.1);
        let all = [
            &mut log.t,
            &mut log.x_true,
            &mut log.x_est,
            &mut log.u_cmd,
            &mut log.volt,
            &mut log.theta,
            &mut log.thrust_frac,
            &mut log.mpc_iters,
            &mut log.mpc_status,
            &mut log.lam_z,
            &mut log.eta,
            &mut log.d_acc,
            &mut log.wind,
            &mut log.wind_true,
            &mut log.sigma,
            &mut log.w_cmd,
            &mut log.pose,
            &mut log.horizon,
        ];
        for (v, width) in all.into_iter().zip(widths) {
            v.reserve(width * MINUTE_OF_ROWS);
        }
        log
    }
}

/// Seconds, then what the estimate is off by: m and m/s along the axes of the world and a rotation vector in body axes.
pub type StateError = [Real; 10];

enum Control {
    Mpc(Box<Mpc>),
    Geometric(Box<Geo>),
    Rates(RateRef),
}

/// Simulator, sensors, estimator and controller, in steps of 1 ms.
pub struct Race {
    v: Vehicle,
    real: Vehicle,
    cfg: RaceCfg,
    track: Track,
    plant: Plant,
    eskf: Eskf,
    adapt: Adapt,
    indi: Indi,
    control: Control,
    mpc_status: MpcStatus,
    state: RaceState,
    ms: u64,
    x: [Real; NX],
    est: Est,
    errors: Vec<StateError>,
    pose: V3,
    gyro_bias: V3,
    env: Env,
    omega: [Real; 4],
    due: Real,
    splits: Vec<Real>,
    /// from the next gate, a gate that moves passes the vehicle as well
    before: V3,
    gap: Real,
    log: Log,
}

fn position(x: &[Real; NX]) -> V3 {
    [x[P], x[P + 1], x[P + 2]]
}

fn speed(x: &[Real; NX]) -> Real {
    norm(&[x[V], x[V + 1], x[V + 2]])
}

fn next(track: &Track, passed: usize) -> Option<&Gate> {
    track.order.get(passed).map(|&i| &track.gates[i])
}

fn seen_from(g: &Gate, p: &V3) -> V3 {
    mtv3(&gate_rot(g.yaw, g.pitch), &sub(p, &g.p))
}

/// The share of a step from `a` to `b`, seen from the gate, at which the centre goes through the opening.
fn pass(g: &Gate, a: &V3, b: &V3) -> Option<Real> {
    match g.shape {
        GateShape::Ball { r } => {
            let d = sub(b, a);
            let s = -dot(a, &d) / dot(&d, &d);
            let closest = add(a, &scale(&d, s));
            ((0.0..1.0).contains(&s) && norm(&closest) <= r).then_some(s)
        }
        GateShape::Rect { w, h } => {
            let s = a[0] / (a[0] - b[0]);
            let inside = |i: usize, size: Real| 2.0 * (a[i] + s * (b[i] - a[i])).abs() < size;
            (a[0] < 0.0 && b[0] >= 0.0 && inside(1, w) && inside(2, h)).then_some(s)
        }
    }
}

/// The first and the last row hold beyond them.
fn misread(x: &[Real; NX], rows: &[StateError], t: Real) -> [Real; NX] {
    let mut x = *x;
    let k = rows.partition_point(|r| r[0] < t);
    let (Some(a), Some(b)) = (rows.get(k.saturating_sub(1)), rows.get(k).or(rows.last())) else { return x };
    let s = if b[0] > a[0] { ((t - a[0]) / (b[0] - a[0])).max(0.0) } else { 0.0 };
    let e: StateError = core::array::from_fn(|i| a[i] + s * (b[i] - a[i]));
    for i in 0..6 {
        x[P + i] += e[1 + i];
    }
    let q = qmul(&[x[Q], x[Q + 1], x[Q + 2], x[Q + 3]], &qexp(&[e[7], e[8], e[9]]));
    x[Q..Q + 4].copy_from_slice(&q);
    x
}

fn append(v: &mut Vec<f32>, x: &[Real]) {
    v.extend(x.iter().map(|x| *x as f32));
}

impl Race {
    pub fn new(v: &Vehicle, track: &Track, driver: Driver, cfg: RaceCfg) -> Self {
        Race::flying(v, v, track, driver, cfg)
    }

    /// `real` flies, plan, controller and estimator are made for `v`.
    pub fn flying(real: &Vehicle, v: &Vehicle, track: &Track, driver: Driver, cfg: RaceCfg) -> Self {
        let x = hover(real, track.start_p, track.start_yaw);
        let believed = hover(v, track.start_p, track.start_yaw);
        let plant = Plant::new(real, &x, cfg.faults, cfg.sensors, cfg.seed);
        let (control, due) = match driver {
            Driver::Mpc(p) => (Control::Mpc(Box::new(Mpc::new(v, p, cfg.mpc))), p.total),
            Driver::Geometric(p, c) => (Control::Geometric(Box::new(Geo::new(v, p, c))), p.total),
            Driver::Rates => {
                let idle = RateRef { w_ref: [0.0; 3], a_ref: [0.0; 3], thrust: v.mass * G };
                (Control::Rates(idle), Real::INFINITY)
            }
        };
        Race {
            cfg,
            control,
            mpc_status: MpcStatus::Ok,
            indi: Indi::new(v),
            state: RaceState::Ready,
            ms: 0,
            est: Est { t: 0.0, x: believed, volt: plant.volt() },
            errors: Vec::new(),
            eskf: Eskf::new(v, &cfg.sensors, &believed),
            pose: [Real::NAN; 3],
            gyro_bias: [0.0; 3],
            adapt: Adapt::new(v),
            env: Env::nominal(v),
            omega: core::array::from_fn(|i| (x[F + i] / real.k_f).sqrt()),
            due,
            splits: Vec::with_capacity(track.order.len()),
            before: next(track, 0).map_or([0.0; 3], |g| seen_from(g, &track.start_p)),
            gap: Real::INFINITY,
            log: Log::reserved(cfg.mpc.n),
            v: v.clone(),
            real: real.clone(),
            track: track.clone(),
            plant,
            x,
        }
    }

    pub fn set_plan(&mut self, track: &Track, plan: &Plan) {
        let passed = self.splits.len();
        if track.order.get(passed) != self.track.order.get(passed) {
            self.before = next(track, passed).map_or([0.0; 3], |g| seen_from(g, &position(&self.x)));
        }
        self.track.clone_from(track);
        self.due = plan.total;
        match &mut self.control {
            Control::Mpc(m) => m.set_plan(plan),
            Control::Geometric(g) => g.set_plan(plan),
            Control::Rates(_) => {}
        }
    }

    /// From now on the controller sees the true state with these errors, linear between the rows, instead of an estimate.
    pub fn set_errors(&mut self, rows: Vec<StateError>) {
        self.cfg.estimator = false;
        self.errors = rows;
        self.est.x = misread(&self.x, &self.errors, self.ms as Real * DT);
    }

    pub fn set_faults(&mut self, f: Faults) {
        self.cfg.faults = f;
        self.plant.set_faults(f);
    }

    /// What `Driver::Rates` flies from now on.
    pub fn command(&mut self, r: RateRef) {
        if let Control::Rates(now) = &mut self.control {
            *now = r;
        }
    }

    /// Goes on until the race is over.
    pub fn step(&mut self, ms: u32) -> RaceState {
        for _ in 0..ms {
            if !matches!(self.state, RaceState::Ready | RaceState::Racing) {
                break;
            }
            self.tick();
        }
        self.state
    }

    fn tick(&mut self) {
        self.state = RaceState::Racing;
        self.plant.step(&self.omega);
        self.x = self.plant.truth();
        let (imu, volt) = (self.plant.imu(), self.plant.volt());
        self.observe(&imu, volt);
        self.adapt.sample(&self.est, &imu);

        let since = self.ms % TICK_MS;
        if since == 0 {
            self.adapt.tick(self.cfg.adapt);
            self.env = self.adapt.env(&self.v, volt);
            if let Control::Mpc(m) = &mut self.control {
                self.mpc_status = m.tick(&self.est, &self.env);
            }
        }
        let lost = self.cfg.estimator && !self.eskf.healthy();
        let pack = &self.real.battery;
        let empty = pack.enabled && volt < EMPTY * pack.cells as Real;
        if lost || empty || self.mpc_status == MpcStatus::Failsafe {
            self.state = RaceState::Failsafe;
            return;
        }
        if self.theta().is_some_and(|now| now > self.due + OVERTIME) {
            self.state = RaceState::Missed;
            return;
        }
        let r = match &mut self.control {
            Control::Mpc(m) => m.rate_ref(since as Real * DT),
            Control::Geometric(g) => g.tick(&self.est, &self.env),
            Control::Rates(r) => *r,
        };
        self.omega = self.indi.tick(&r, &imu, &self.gyro_bias, &[f_ceiling(&self.v, volt); 4]);
        if since == 0 {
            self.record(&r.w_ref);
        }
        self.judge();
        self.ms += 1;
    }

    fn observe(&mut self, imu: &Imu, volt: Real) {
        if !self.cfg.estimator {
            let t = (self.ms + 1) as Real * DT;
            self.est = Est { t, x: misread(&self.x, &self.errors, t), volt };
            return;
        }
        self.eskf.set_volt(volt);
        self.eskf.predict(imu);
        if let Some(pose) = self.plant.pose() {
            self.eskf.update(&pose);
            self.pose = pose.p;
        }
        self.est = self.eskf.est();
        self.gyro_bias = self.eskf.biases().0;
    }

    fn judge(&mut self) {
        let to = position(&self.x);
        if let Some(g) = next(&self.track, self.splits.len()) {
            if let Some(s) = pass(g, &self.before, &seen_from(g, &to)) {
                self.splits.push((self.ms as Real + s) * DT);
            }
        }
        if let Some(g) = next(&self.track, self.splits.len()) {
            self.before = seen_from(g, &to);
        }
        let mut hit = None;
        for (i, g) in self.track.gates.iter().enumerate() {
            let distance = frame::distance(g, &to);
            self.gap = self.gap.min(distance - self.real.radius);
            if distance < self.real.radius.max(POINT) {
                hit = Some(i);
            }
        }
        let there = match &self.track.end {
            Some(e) => norm(&sub(&to, &e.p)) < e.r.max(THERE[0]) && !(e.rest && speed(&self.x) > THERE[1]),
            None => !self.track.order.is_empty(),
        };
        if hit.is_some() || to[2] < GROUND {
            self.state = RaceState::Crashed { gate: hit };
        } else if there && self.splits.len() == self.track.order.len() {
            self.state = RaceState::Finished;
        }
    }

    fn record(&mut self, w_cmd: &V3) {
        let top = f_ceiling(&self.real, self.est.volt);
        let t = (self.ms + 1) as Real * DT;
        let theta = self.theta().unwrap_or(t);
        let log = &mut self.log;
        append(&mut log.t, &[t]);
        append(&mut log.x_true, &self.x);
        append(&mut log.x_est, &self.est.x);
        append(&mut log.volt, &[self.est.volt]);
        append(&mut log.thrust_frac, &[self.x[F..].iter().sum::<Real>() / (4.0 * top)]);
        append(&mut log.lam_z, &[self.indi.lam[1]]);
        append(&mut log.eta, &self.env.eta);
        append(&mut log.d_acc, &self.env.d_acc);
        append(&mut log.wind, &self.env.wind);
        append(&mut log.wind_true, &self.plant.wind());
        append(&mut log.mpc_status, &[self.mpc_status as u32 as Real]);
        let mpc = if let Control::Mpc(m) = &self.control { Some(m) } else { None };
        let (u, iters) = match mpc {
            Some(m) => (m.u(), m.info().iters),
            None => (core::array::from_fn(|i| self.v.k_f * self.omega[i] * self.omega[i]), 0),
        };
        append(&mut log.u_cmd, &u);
        append(&mut log.theta, &[theta]);
        append(&mut log.mpc_iters, &[iters as Real]);
        append(&mut log.w_cmd, w_cmd);
        append(&mut log.pose, &self.pose);
        self.pose = [Real::NAN; 3];
        let cov = self.eskf.cov();
        let seen = self.cfg.estimator;
        append(&mut log.sigma, &core::array::from_fn::<_, 9, _>(|i| if seen { cov[i][i].sqrt() } else { Real::NAN }));
        for x in mpc.map_or(&[][..], |m| m.horizon()) {
            append(&mut log.horizon, &x[P..V]);
        }
        log.horizon.resize(3 * log.nodes * log.t.len(), f32::NAN);
    }

    /// time on the plan
    pub fn theta(&self) -> Option<Real> {
        match &self.control {
            Control::Mpc(m) => Some(m.theta()),
            Control::Geometric(g) => Some(g.theta()),
            Control::Rates(_) => None,
        }
    }

    /// s after the start, one per pass so far
    pub fn splits(&self) -> &[Real] {
        &self.splits
    }

    /// least room between the body and the frames so far, m
    pub fn gap(&self) -> Real {
        self.gap
    }

    /// what the controller sees
    pub fn est(&self) -> &Est {
        &self.est
    }

    pub fn truth(&self) -> &[Real; NX] {
        &self.x
    }

    pub fn log(&self) -> &Log {
        &self.log
    }

    pub fn state(&self) -> RaceState {
        self.state
    }
}
