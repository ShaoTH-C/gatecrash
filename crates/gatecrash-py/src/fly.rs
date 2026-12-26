use crate::data::{PyTrack, PyVehicle};
use crate::plan::PyPlan;
use crate::{bad, environment, finite, not_negative, rows, vector, Any, Vector};
use gatecrash::geo::GeoCfg;
use gatecrash::lowlevel::RateRef;
use gatecrash::mpc::{Mpc, MpcCfg, MpcStatus};
use gatecrash::plan::Plan;
use gatecrash::race::{Driver, Race, RaceCfg, RaceState};
use gatecrash::sim::{Faults, SensorCfg};
use gatecrash::types::*;
use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

const OPTIONS: &str = "n, h, qp, qv, qth, qw, r, k_theta, qp_iters";

fn mpc_cfg(options: Option<&Bound<PyDict>>) -> PyResult<MpcCfg> {
    let mut c = MpcCfg::default();
    for (k, v) in options.into_iter().flatten() {
        match k.extract::<String>()?.as_str() {
            "n" => c.n = v.extract()?,
            "h" => c.h = v.extract()?,
            "qp" => c.qp = finite("qp", &v)?,
            "qv" => c.qv = finite("qv", &v)?,
            "qth" => c.qth = finite("qth", &v)?,
            "qw" => c.qw = finite("qw", &v)?,
            "r" => c.r = v.extract()?,
            "k_theta" => c.k_theta = v.extract()?,
            "qp_iters" => c.qp_iters = v.extract()?,
            other => return Err(PyTypeError::new_err(format!("unknown option {other}, there are {OPTIONS}"))),
        }
    }
    if c.n == 0 || !(c.h > 0.0 && c.h.is_finite()) {
        return Err(bad(format!("n and h have to be positive, are {} and {}", c.n, c.h)));
    }
    Ok(c)
}

fn finite_plan(p: &PyPlan) -> PyResult<&Plan> {
    let p = &p.plan;
    if p.total.is_finite() && p.t.iter().chain(&p.x).chain(&p.u).all(|a| a.is_finite()) {
        Ok(p)
    } else {
        Err(bad("the plan has no finite line, look at plan.flyable"))
    }
}

fn faults(wind: Option<&Any>, gust: f64, extra_mass: f64, rotor_scale: Option<&Any>) -> PyResult<Faults> {
    Ok(Faults {
        wind: wind.map_or(Ok([0.0; 3]), |a| finite("wind", a))?,
        gust: not_negative("gust", gust)?,
        extra_mass: not_negative("extra_mass", extra_mass)?,
        rotor_scale: rotor_scale.map_or(Ok([1.0; 4]), |a| finite("rotor_scale", a))?,
    })
}

/// Follows a plan from its start with a nonlinear MPC, one tick per 10 ms.
///
/// option    default
/// n         20                stages of the horizon
/// h         0.05              length of a stage, s, the first one has 0.03
/// qp        100, 100, 100     weight on the position error, per m2, world axes
/// qv        2, 2, 2           velocity, per (m/s)2, world axes
/// qth       10, 10, 10        attitude, per rad2, body axes
/// qw        0.05, 0.05, 0.05  body rates, per (rad/s)2
/// r         0.05              thrust of every rotor against the plan, per N2
/// k_theta   4                 how fast the plan waits for a vehicle behind it, 1/s
/// qp_iters  4                 iterations of the QP per tick
///
/// The body rate limits of the vehicle are soft in here.
#[pyclass(name = "Mpc", module = "gatecrash")]
pub struct PyMpc {
    mpc: Mpc,
    vehicle: Vehicle,
    status: MpcStatus,
}

#[pymethods]
impl PyMpc {
    #[new]
    #[pyo3(signature = (vehicle, plan, **options))]
    fn new(vehicle: &PyVehicle, plan: &PyPlan, options: Option<&Bound<PyDict>>) -> PyResult<Self> {
        let mpc = Mpc::new(&vehicle.0, finite_plan(plan)?, mpc_cfg(options)?);
        Ok(PyMpc { mpc, vehicle: vehicle.0.clone(), status: MpcStatus::Ok })
    }

    /// Static rotor thrusts for the next 10 ms in N, from the present state x of 17 numbers. Call
    /// it every 10 ms.
    ///
    /// f_max: limits of the four rotors right now, N. The rest is what `Race.estimate` tells:
    /// `tick(x, **race.estimate)`.
    #[pyo3(signature = (x, *, f_max = None, wind = None, d_acc = None, rotor_scale = None))]
    fn tick<'py>(
        &mut self,
        py: Python<'py>,
        x: &Any,
        f_max: Option<&Any>,
        wind: Option<&Any>,
        d_acc: Option<&Any>,
        rotor_scale: Option<&Any>,
    ) -> PyResult<Vector<'py>> {
        let est = Est { t: 0.0, x: vector("x", x)?, volt: self.vehicle.battery.v_nom };
        let env = environment(&self.vehicle, wind, d_acc, rotor_scale, f_max)?;
        self.status = py.detach(|| self.mpc.tick(&est, &env));
        Ok(self.mpc.u().to_vec().into_pyarray(py))
    }

    /// The same command for a rate controller, s seconds after the tick: body rates in rad/s,
    /// static thrust of all rotors in N and angular accelerations in rad/s2, in the order of
    /// `Race.command`: `race.command(*mpc.rates())`.
    #[pyo3(signature = (s = 0.0))]
    fn rates(&self, s: f64) -> ([f64; 3], f64, [f64; 3]) {
        let r = self.mpc.rate_ref(s);
        (r.w_ref, r.thrust, r.a_ref)
    }

    /// Goes over to another plan at the same place between the gates.
    fn set_plan(&mut self, plan: &PyPlan) -> PyResult<()> {
        self.mpc.set_plan(finite_plan(plan)?);
        Ok(())
    }

    /// Time on the plan, s.
    #[getter]
    fn theta(&self) -> f64 {
        self.mpc.theta()
    }

    /// ok, held (the last solution goes on) or failsafe.
    #[getter]
    fn status(&self) -> &'static str {
        match self.status {
            MpcStatus::Ok => "ok",
            MpcStatus::Held => "held",
            MpcStatus::Failsafe => "failsafe",
        }
    }
}

/// A flight in the simulator: quadrotor, sensors, estimator and controller in steps of 1 ms.
///
/// driver       "mpc" follows the plan with `Mpc`, "geometric" with the controller of Lee et al.
///              (2010), "rates" flies what `command` says and hovers at the start until then
/// seed         of the sensor noise and the gusts, the same seed is the same flight
/// sensors      standard deviations:
///              "race"     position 5 mm and attitude 0.5 deg, every 10 ms and 30 ms late. Every
///                         ms gyro 0.02 rad/s and accelerometer 1 m/s2, both with offsets that
///                         wander, rotor speed 10 rad/s
///              "vio"      position 50 mm, 40 ms late, the rest as "race"
///              "perfect"  the pose every 10 ms, no noise, no delay
/// estimator    False: controller and `x` get the true state
/// state_error  errors on top of the true state in place of the estimator, such as those another
///              estimator has made in flight: rows of t in s, position in m, velocity in m/s, both
///              in world axes, and a rotation vector in rad, body axes. Linear between the rows
/// adapt        False: the controller believes in still air and whole rotors
/// wind         m/s, world axes
/// gust         m/s, standard deviation per axis on top of the wind, correlation time 0.5 s
/// extra_mass   kg, hangs 3 cm below the centre of mass
/// rotor_scale  what the rotors really give, 1 = as in the vehicle
/// mpc          options of `Mpc` as a dict
/// real         the vehicle that really flies, if plan and controller are to know a different one
///
/// A pass counts when the centre goes through the opening that is next, along its +x. The wrong
/// way round does not count. The body, a ball of vehicle.radius and at least 1 cm, crashes when it
/// touches a frame, the next one or any other, and when its centre is less than 5 cm above the
/// ground.
#[pyclass(name = "Race", module = "gatecrash")]
pub struct PyRace {
    race: Race,
    commanded: bool,
}

#[pymethods]
impl PyRace {
    #[new]
    #[pyo3(signature = (vehicle, track, plan = None, driver = "mpc", *, seed = 0, sensors = "race", estimator = true,
        state_error = None, adapt = true, wind = None, gust = 0.0, extra_mass = 0.0, rotor_scale = None, mpc = None,
        real = None),
        text_signature = "(vehicle, track, plan=None, driver='mpc', *, seed=0, sensors='race', estimator=True, \
        state_error=None, adapt=True, wind=(0, 0, 0), gust=0.0, extra_mass=0.0, rotor_scale=(1, 1, 1, 1), mpc=None, real=None)")]
    fn new(
        vehicle: &PyVehicle,
        track: &PyTrack,
        plan: Option<&PyPlan>,
        driver: &str,
        seed: u64,
        sensors: &str,
        estimator: bool,
        state_error: Option<&Any>,
        adapt: bool,
        wind: Option<&Any>,
        gust: f64,
        extra_mass: f64,
        rotor_scale: Option<&Any>,
        mpc: Option<&Bound<PyDict>>,
        real: Option<&PyVehicle>,
    ) -> PyResult<Self> {
        let commanded = driver == "rates";
        let driver = match (driver, plan) {
            ("mpc", Some(p)) => Driver::Mpc(finite_plan(p)?),
            ("geometric", Some(p)) => Driver::Geometric(finite_plan(p)?, GeoCfg::default()),
            ("rates", _) => Driver::Rates,
            ("mpc" | "geometric", None) => return Err(bad(format!("the driver {driver} needs a plan"))),
            _ => return Err(bad(format!("unknown driver {driver}, there are mpc, geometric and rates"))),
        };
        let sensors = match sensors {
            "race" => SensorCfg::race(),
            "vio" => SensorCfg::vio(),
            "perfect" => SensorCfg::perfect(),
            other => return Err(bad(format!("unknown sensors {other}, there are race, vio and perfect"))),
        };
        let faults = faults(wind, gust, extra_mass, rotor_scale)?;
        let cfg = RaceCfg { sensors, faults, adapt, estimator, mpc: mpc_cfg(mpc)?, seed };
        let real = real.unwrap_or(vehicle);
        let mut race = Race::flying(&real.0, &vehicle.0, &track.0, driver, cfg);
        if let Some(a) = state_error {
            let errors = rows("state_error", a)?;
            if !errors.is_sorted_by(|a, b| a[0] < b[0]) {
                return Err(bad("the times of state_error have to rise"));
            }
            race.set_errors(errors);
        }
        Ok(PyRace { race, commanded })
    }

    /// Goes on for ms milliseconds or until the race is over, returns the state.
    fn step(&mut self, py: Python, ms: u32) -> &'static str {
        py.detach(|| self.race.step(ms));
        self.state()
    }

    /// Goes on until the race is over or for max_s seconds, returns the state.
    #[pyo3(signature = (max_s = 60.0))]
    fn run(&mut self, py: Python, max_s: f64) -> &'static str {
        py.detach(|| {
            for _ in 0..(max_s * 100.0) as u32 {
                if !matches!(self.race.step(10), RaceState::Ready | RaceState::Racing) {
                    break;
                }
            }
        });
        self.state()
    }

    /// What the rate loop does until the next command, for the driver "rates".
    ///
    /// rates   body rates, rad/s
    /// thrust  N, static: the sum of what the rotors give at rest, below 0 counts as 0. At v m/s
    ///         along their axis they give less, by the share v / v_pitch at full command and by
    ///         more below it.
    /// accel   angular accelerations, rad/s2, the feed-forward of the rate loop
    ///
    /// By itself the loop needs 92 ms to 63 % of a step in roll or pitch and 115 ms in yaw
    /// (kingfisher). accel takes that lag away. Without it ask for the rates of 70 ms later.
    #[pyo3(signature = (rates, thrust, accel = None), text_signature = "($self, rates, thrust, accel=(0, 0, 0))")]
    fn command(&mut self, rates: &Any, thrust: f64, accel: Option<&Any>) -> PyResult<()> {
        if !self.commanded {
            return Err(bad("this race flies its plan by itself, command needs driver=\"rates\""));
        }
        if !thrust.is_finite() {
            return Err(bad(format!("thrust has to be finite, is {thrust}")));
        }
        let r = RateRef {
            w_ref: finite("rates", rates)?,
            a_ref: accel.map_or(Ok([0.0; 3]), |a| finite("accel", a))?,
            thrust: thrust.max(0.0),
        };
        self.race.command(r);
        Ok(())
    }

    /// The state of 17 numbers as the estimator sees it: position, velocity, quaternion wxyz from
    /// body to world, body rates, static rotor thrusts.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Vector<'py> {
        self.race.est().x.to_vec().into_pyarray(py)
    }

    /// s since the start.
    #[getter]
    fn t(&self) -> f64 {
        self.race.est().t
    }

    /// What the vehicle has learnt about itself in flight, with every driver: `rotor_scale`, the
    /// strength of the four rotors, `wind`, horizontal in m/s, and `d_acc`, the acceleration in
    /// m/s2 the model still misses, world axes. These are arguments of `Mpc.tick`, `solve`, `step`
    /// and `step_jac`. Whole rotors and still air with adapt=False.
    #[getter]
    fn estimate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let log = self.race.log();
        let last = |a: &[f32], idle: &[f64]| -> Vector<'py> {
            let now = a.len().checked_sub(idle.len()).map(|at| a[at..].iter().map(|x| *x as f64).collect());
            now.unwrap_or_else(|| idle.to_vec()).into_pyarray(py)
        };
        let d = PyDict::new(py);
        d.set_item("rotor_scale", last(&log.eta, &[1.0; 4]))?;
        d.set_item("wind", last(&log.wind, &[0.0; 3]))?;
        d.set_item("d_acc", last(&log.d_acc, &[0.0; 3]))?;
        Ok(d)
    }

    /// Other disturbances from now on, as in `Race`. What is not given ends.
    #[pyo3(signature = (*, wind = None, gust = 0.0, extra_mass = 0.0, rotor_scale = None),
        text_signature = "($self, *, wind=(0, 0, 0), gust=0.0, extra_mass=0.0, rotor_scale=(1, 1, 1, 1))")]
    fn disturb(&mut self, wind: Option<&Any>, gust: f64, extra_mass: f64, rotor_scale: Option<&Any>) -> PyResult<()> {
        self.race.set_faults(faults(wind, gust, extra_mass, rotor_scale)?);
        Ok(())
    }

    /// Other gates and another plan from now on, at the same place between two passes. With the
    /// driver "rates" only the gates count.
    fn set_plan(&mut self, track: &PyTrack, plan: &PyPlan) -> PyResult<()> {
        self.race.set_plan(&track.0, finite_plan(plan)?);
        Ok(())
    }

    /// ready      before the first step
    /// racing
    /// finished   every pass done, and at rest near the end point if the track has one
    /// crashed    into a frame or the ground, see `crashed_at`
    /// missed     the plan is over and a pass or the end point is missing, never with the driver
    ///            "rates"
    /// failsafe   the estimator or the controller has given up, or a cell is below 3 V
    #[getter]
    fn state(&self) -> &'static str {
        match self.race.state() {
            RaceState::Ready => "ready",
            RaceState::Racing => "racing",
            RaceState::Finished => "finished",
            RaceState::Missed => "missed",
            RaceState::Crashed { .. } => "crashed",
            RaceState::Failsafe => "failsafe",
        }
    }

    /// Index of the gate that was hit, None for the ground and without a crash.
    #[getter]
    fn crashed_at(&self) -> Option<usize> {
        match self.race.state() {
            RaceState::Crashed { gate } => gate,
            _ => None,
        }
    }

    /// Least room between the body and the frames so far, m. Infinite on a track of waypoints.
    #[getter]
    fn gap(&self) -> f64 {
        self.race.gap()
    }

    /// Time of every pass so far, s. The end point is no pass, there `t` is the time of the race.
    #[getter]
    fn splits(&self) -> Vec<f64> {
        self.race.splits().to_vec()
    }

    /// The flight so far as a dict of arrays, one row per 10 ms.
    ///
    /// t                 s
    /// x_true       17   position m, velocity m/s, quaternion wxyz, body rates rad/s, thrusts N
    /// x_est        17   the same as the estimator sees it
    /// u_cmd        4    static thrust asked of every rotor, N
    /// w_cmd        3    body rates asked of the rate loop, rad/s
    /// theta             time on the plan, s; t with the driver "rates"
    /// volt              battery, V
    /// thrust_frac       sum of the rotor thrusts, 1 = all four at their limit
    /// eta          4    estimated strength of every rotor, with every driver, as in `estimate`
    /// wind         3    estimated wind, m/s, world axes
    /// d_acc        3    estimated acceleration the model misses, m/s2, world axes
    /// wind_true    3    wind and gust, m/s, world axes
    /// pose         3    measured position, m, NaN in a row without a new one
    /// sigma        9    standard deviations the estimator expects of position m, velocity m/s and
    ///                   attitude rad about the body axes, NaN without the estimator
    /// lam_z             share of the yaw torque left when the rotors run into their limits
    /// mpc_iters         iterations of the QP
    /// mpc_status        0 ok, 1 held, 2 failsafe
    /// horizon      3 n  positions the MPC expects 40, 90, 140, ... ms after t, m, NaN without it
    #[getter]
    fn log<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, width, data) in self.race.log().columns() {
            let a = data.clone().into_pyarray(py);
            if width == 1 {
                d.set_item(name, a)?;
            } else {
                d.set_item(name, a.reshape([data.len() / width, width])?)?;
            }
        }
        Ok(d)
    }
}
