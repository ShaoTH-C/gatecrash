use crate::data::{no_gate, PyGate, PyTrack, PyVehicle};
use crate::{bad, environment, matrix, Any, Matrix, Vector};
use gatecrash::frame::distance;
use gatecrash::math::{gate_rot, mtv3, sub};
use gatecrash::model::hover;
use gatecrash::plan::{Plan, PlanCfg, Planner};
use gatecrash::types::*;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyUserWarning};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyType};
use std::ffi::CString;
use std::fmt::Write;
use std::path::PathBuf;
use std::time::Instant;

const COLUMNS: &str = "t,px,py,pz,vx,vy,vz,qw,qx,qy,qz,wx,wy,wz,f1,f2,f3,f4,u1,u2,u3,u4";

pyo3::create_exception!(
    gatecrash,
    PlanError,
    PyRuntimeError,
    "`solve` found no line and says why. `plan` is where it stopped, nothing to fly."
);

/// A line through the gates: nodes with times, states and rotor thrust commands.
///
/// Limits and the model hold at the nodes, the commands are constant between two of them. Plans
/// with the same nodes, conditions and vehicle are equal, however long they took.
#[pyclass(name = "Plan", module = "gatecrash", eq)]
pub struct PyPlan {
    pub plan: Plan,
    pub vehicle: Vehicle,
}

impl PartialEq for PyPlan {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (&self.plan, &other.plan);
        self.vehicle == other.vehicle
            && (&a.t, &a.x, &a.u, &a.gate_node, a.env) == (&b.t, &b.x, &b.u, &b.gate_node, b.env)
    }
}

impl PyPlan {
    fn rows(&self, dt: f64) -> PyResult<Vec<f64>> {
        if dt <= 0.0 {
            return Err(bad("dt has to be positive"));
        }
        let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
        let n = (self.plan.total / dt + 1e-6) as usize + 1;
        let mut out = Vec::with_capacity(n * (1 + NX + NU));
        for t in (0..n).map(|i| i as f64 * dt) {
            self.plan.sample(&self.vehicle, t, &mut x, &mut u);
            out.push(t);
            out.extend(x);
            out.extend(u);
        }
        Ok(out)
    }
}

type Made<'py> = (PyVehicle, Bound<'py, PyBytes>);

#[pymethods]
impl PyPlan {
    /// The way back from `to_bytes`, for the vehicle the plan was made for.
    #[classmethod]
    fn from_bytes(_cls: &Bound<PyType>, vehicle: &PyVehicle, data: &[u8]) -> PyResult<Self> {
        let plan = Plan::from_bytes(data).ok_or_else(|| bad("not a plan"))?;
        Ok(PyPlan { plan, vehicle: vehicle.0.clone() })
    }

    /// All but the vehicle, `iters` and `solve_ms`.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.plan.to_bytes())
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Any<'py>, Made<'py>, (u32, f64))> {
        let make = py.get_type::<PyPlan>().getattr("from_bytes")?;
        let given = (PyVehicle(self.vehicle.clone()), self.to_bytes(py));
        Ok((make, given, (self.plan.iters, self.plan.solve_ms)))
    }

    fn __setstate__(&mut self, effort: (u32, f64)) {
        (self.plan.iters, self.plan.solve_ms) = effort;
    }

    /// Node times, s.
    #[getter]
    fn t<'py>(&self, py: Python<'py>) -> Vector<'py> {
        self.plan.t.clone().into_pyarray(py)
    }

    /// One row per node, the 17 numbers of `step`: position, velocity, quaternion wxyz, body rates
    /// and static rotor thrusts. A weak rotor gives `rotor_scale` times the thrust in here.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> PyResult<Matrix<'py>> {
        matrix(py, &self.plan.x, NX)
    }

    /// Commanded static rotor thrusts from one node to the next, N, the last row twice.
    #[getter]
    fn u<'py>(&self, py: Python<'py>) -> PyResult<Matrix<'py>> {
        matrix(py, &self.plan.u, NU)
    }

    /// Wind the line was made for, m/s.
    #[getter]
    fn wind(&self) -> [f64; 3] {
        self.plan.env.wind
    }

    /// Strength of the four rotors the line was made for.
    #[getter]
    fn rotor_scale(&self) -> [f64; 4] {
        self.plan.env.eta
    }

    /// Node of every pass, and of the end point if there is one.
    #[getter]
    fn gate_node(&self) -> Vec<usize> {
        self.plan.gate_node.clone()
    }

    /// Time of every pass, s, and of the end point if there is one.
    #[getter]
    fn splits(&self) -> Vec<f64> {
        self.plan.gate_node.iter().map(|&k| self.plan.t[k]).collect()
    }

    /// Time from the start to the last pass or the end point, s.
    #[getter]
    fn total(&self) -> f64 {
        self.plan.total
    }

    /// Iterations of the solver. A Planner counts all since it was made, but not those of the new
    /// solution after `release`.
    #[getter]
    fn iters(&self) -> u32 {
        self.plan.iters
    }

    /// Time of the solver in ms, of a Planner since a gate or the conditions last changed.
    #[getter]
    fn solve_ms(&self) -> f64 {
        self.plan.solve_ms
    }

    /// Largest gap between a node and the model integrated from the node before, in m, m/s and
    /// rad. Body rates and thrusts count a tenth.
    #[getter]
    fn defect(&self) -> f64 {
        self.plan.defect
    }

    /// The most by which a pass or the end point misses its opening, or a margin falls short, m.
    #[getter]
    fn violation(&self) -> f64 {
        self.plan.violation
    }

    /// True for a finished optimum: every limit and opening holds, every margin to 5 mm, and no
    /// neighbouring line is faster. False while a Planner follows a gate, there `flyable` counts.
    #[getter]
    fn converged(&self) -> bool {
        self.plan.converged
    }

    /// True if the line can be flown: `defect` is below 1e-3 and `violation` below 1 cm.
    #[getter]
    fn flyable(&self) -> bool {
        self.plan.flyable()
    }

    /// Least room between the body and a frame on the whole line, m, infinite without frames.
    #[getter]
    fn gap(&self) -> f64 {
        self.plan.gap
    }

    /// Index of the gate that kept the planner from a line, None otherwise.
    #[getter]
    fn infeasible_gate(&self) -> Option<usize> {
        self.plan.infeasible_gate
    }

    /// State and commanded thrusts at time t, on the model between the nodes. Before 0 it is the
    /// start, behind the end it goes straight on, after a stop it hovers there.
    fn sample<'py>(&self, py: Python<'py>, t: f64) -> (Vector<'py>, Vector<'py>) {
        let (mut x, mut u) = ([0.0; NX], [0.0; NU]);
        self.plan.sample(&self.vehicle, t, &mut x, &mut u);
        (x.to_vec().into_pyarray(py), u.to_vec().into_pyarray(py))
    }

    /// Time, state and commanded thrusts every dt seconds, 22 columns.
    #[pyo3(signature = (dt = 0.01))]
    fn table<'py>(&self, py: Python<'py>, dt: f64) -> PyResult<Matrix<'py>> {
        matrix(py, &self.rows(dt)?, 1 + NX + NU)
    }

    /// Writes `table` as CSV.
    #[pyo3(signature = (path, dt = 0.01))]
    fn save(&self, path: PathBuf, dt: f64) -> PyResult<()> {
        let mut text = String::from(COLUMNS);
        for row in self.rows(dt)?.chunks(1 + NX + NU) {
            for (i, v) in row.iter().enumerate() {
                let _ = write!(text, "{}{v:.6}", if i == 0 { '\n' } else { ',' });
            }
        }
        Ok(std::fs::write(path, text + "\n")?)
    }

    fn __repr__(&self) -> String {
        let p = &self.plan;
        let state = if p.converged { "converged" } else { "not converged" };
        format!(
            "Plan({:.3} s, {} passes, {} nodes, {state} after {} iterations)",
            p.total,
            p.gate_node.len(),
            p.t.len(),
            p.iters
        )
    }
}

const OPTIONS: &str = "nodes_per_s, max_iter, v_pass, rate_frac, eps_side, eps_r, h_min, h_max, substeps";

fn plan_cfg(rho: f64, options: Option<&Bound<PyDict>>) -> PyResult<PlanCfg> {
    if !(rho > 0.0 && rho <= 1.0) {
        return Err(bad(format!("rho is the share of f_max to use, above 0 and at most 1, not {rho}")));
    }
    let mut c = PlanCfg { rho, ..Default::default() };
    for (k, v) in options.into_iter().flatten() {
        match k.extract::<String>()?.as_str() {
            "rate_frac" => c.rate_frac = v.extract()?,
            "eps_r" => c.eps_r = v.extract()?,
            "eps_side" => c.eps_side = v.extract()?,
            "h_min" => c.h_min = v.extract()?,
            "h_max" => c.h_max = v.extract()?,
            "v_pass" => c.v_pass = v.extract()?,
            "nodes_per_s" => c.nodes_per_s = v.extract()?,
            "substeps" => c.substeps = v.extract()?,
            "max_iter" => c.max_iter = v.extract()?,
            other => return Err(PyTypeError::new_err(format!("unknown option {other}, there are {OPTIONS}"))),
        }
    }
    let sizes = [
        ("nodes_per_s", c.nodes_per_s),
        ("h_min", c.h_min),
        ("h_max", c.h_max),
        ("rate_frac", c.rate_frac),
        ("substeps", c.substeps as f64),
    ];
    match sizes.iter().find(|s| !(s.1 > 0.0 && s.1.is_finite())) {
        Some((name, a)) => Err(bad(format!("{name} has to be positive, is {a}"))),
        None => Ok(c),
    }
}

/// Keeps a line and bends it when a gate moves or the conditions change.
///
///     planner = Planner(vehicle, track)
///     plan = planner.iterate()
///     planner.set_gate(2, gate)  # whenever gate 2 has moved
///     plan = planner.iterate(1)
///     planner.release()  # it stays there
///     plan = planner.iterate()
///
/// After a move of a few cm one iteration is mostly enough. If it is not, the plan is still the
/// last line that could be flown: `violation` says by how much it misses the gates as they are
/// now, and `flyable` is False until the next iterations have caught up. The line always starts at
/// the start of the track. Arguments and options are those of `solve`, but it never raises
/// PlanError.
#[pyclass(name = "Planner", module = "gatecrash")]
pub struct PyPlanner {
    planner: Planner,
    vehicle: Vehicle,
    track: Track,
    cfg: PlanCfg,
    ms: f64,
}

impl PyPlanner {
    /// Why there can be no line at all, as far as it can be seen before the first iteration.
    fn hopeless(&self) -> Option<String> {
        let (v, p) = (&self.vehicle, self.planner.plan());
        let need = hover(v, [0.0; 3], 0.0);
        for i in 0..NU {
            let (share, top) = (p.env.eta[i], p.env.f_max[i]);
            let (f, most) = (need[F + i] * (1.0 - p.env.d_acc[2] / G), self.cfg.rho * share * top);
            if f > most {
                let strength = if share == 1.0 { String::new() } else { format!(" x {share} (rotor_scale)") };
                return Some(format!(
                    "cannot hover: rotor {i} has to give {f:.2} N and may give {} (rho){strength} x {top} N = {most:.2} N",
                    self.cfg.rho
                ));
            }
        }
        if let Some(w) = self.track.order.windows(2).find(|w| w[0] == w[1]) {
            let i = w[0];
            return Some(format!(
                "gate {i} comes twice in a row: say where to turn, with a waypoint in between, Gate(p, r=1)"
            ));
        }
        let ends = [("start", self.track.start_p, 0.0)];
        for (what, at, r) in ends.into_iter().chain(self.track.end.map(|e| ("end point", e.p, e.r))) {
            for (i, g) in self.track.gates.iter().enumerate() {
                let d = distance(g, &at);
                if d + r < v.radius + g.margin - 0.01 {
                    return Some(format!(
                        "the {what} is {d:.2} m from the frame of gate {i}, a body of {} m radius with {} m margin takes \
                         {:.2} m",
                        v.radius,
                        g.margin,
                        v.radius + g.margin
                    ));
                }
            }
        }
        let i = p.infeasible_gate?;
        let (g, z_min) = (&self.track.gates[i], self.track.z_min);
        let (half, up) = match g.shape {
            GateShape::Rect { w, h } => {
                let gap = v.radius + g.margin;
                if w.min(h) <= 2.0 * gap {
                    return Some(format!(
                        "gate {i} is too small: {w} x {h} m, but a body of {} m radius with {} m margin takes {:.2} m",
                        v.radius,
                        g.margin,
                        2.0 * gap
                    ));
                }
                (0.5 * h - gap, g.pitch.cos().abs())
            }
            GateShape::Ball { r } if r <= g.margin => {
                return Some(format!("gate {i} is too small: a ball of {r} m with {} m margin", g.margin));
            }
            GateShape::Ball { r } => (r - g.margin, 1.0),
        };
        let top = g.p[2] + half * up;
        Some(if top <= z_min {
            format!("gate {i} is too low: the centre can pass at z = {top:.2} m at most, z_min is {z_min} m")
        } else {
            format!("gate {i} is out of reach, {:?} m", g.p)
        })
    }

    fn unfinished(&self) -> String {
        let (p, c) = (self.planner.plan(), &self.cfg);
        let gate = match p.infeasible_gate {
            Some(i) if p.violation > 1e-2 => format!("at gate {i} it is {:.2} m off, ", p.violation),
            Some(i) => format!("gate {i} is not reached, "),
            None => String::new(),
        };
        let gaps = if p.defect < 0.1 { format!("{:.0e}", p.defect) } else { format!("{:.1}", p.defect) };
        let nodes = 2.0 * c.nodes_per_s;
        let help = if p.iters < c.max_iter {
            format!("nodes_per_s={nodes} may help, or a waypoint where the line should go, Gate(p, r=1)")
        } else {
            format!("max_iter={} or nodes_per_s={nodes} may help", (2 * c.max_iter).max(PlanCfg::default().max_iter))
        };
        format!("no line after {} iterations: {gate}the motion has gaps of {gaps}. {help}", p.iters)
    }
}

/// The first pass before which the line goes through the same opening against its x axis.
fn backwards(plan: &Plan, track: &Track) -> Option<usize> {
    let mut last = 0;
    track.order.iter().zip(&plan.gate_node).position(|(&i, &node)| {
        let (g, from) = (&track.gates[i], std::mem::replace(&mut last, node));
        let GateShape::Rect { w, h } = g.shape else { return false };
        let m = gate_rot(g.yaw, g.pitch);
        let seen = |k: usize| mtv3(&m, &sub(&[0, 1, 2].map(|j| plan.x[k * NX + j]), &g.p));
        (from..node).any(|k| {
            let (a, b) = (seen(k), seen(k + 1));
            let s = a[0] / (a[0] - b[0]);
            let [y, z] = [1, 2].map(|j| a[j] + s * (b[j] - a[j]));
            // the turn can be shorter than the last interval
            let through = a[0] > 1e-6 && (b[0] < -1e-6 || k + 1 == node);
            through && y.abs() < 0.5 * w && z.abs() < 0.5 * h
        })
    })
}

#[pymethods]
impl PyPlanner {
    #[new]
    #[pyo3(signature = (vehicle, track, rho = 0.9, *, wind = None, rotor_scale = None, d_acc = None, f_max = None,
        **options))]
    pub fn new(
        vehicle: &PyVehicle,
        track: &PyTrack,
        rho: f64,
        wind: Option<&Any>,
        rotor_scale: Option<&Any>,
        d_acc: Option<&Any>,
        f_max: Option<&Any>,
        options: Option<&Bound<PyDict>>,
    ) -> PyResult<Self> {
        let cfg = plan_cfg(rho, options)?;
        let v = &vehicle.0;
        let env = environment(v, wind, d_acc, rotor_scale, f_max)?;
        let t0 = Instant::now();
        let planner = Planner::new(v, &track.0, &env, cfg);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(PyPlanner { planner, vehicle: v.clone(), track: track.0.clone(), cfg, ms })
    }

    /// Improves the line by at most n iterations and returns `plan`. Without n it goes on until
    /// the line has converged or the planner gives up.
    #[pyo3(signature = (n = None))]
    pub fn iterate(&mut self, py: Python, n: Option<u32>) -> PyPlan {
        let t0 = Instant::now();
        py.detach(|| self.planner.iterate(n.unwrap_or(u32::MAX)));
        self.ms += t0.elapsed().as_secs_f64() * 1e3;
        self.plan()
    }

    /// The last line that can be flown. Before there is one, the line as far as it has come.
    #[getter]
    fn plan(&self) -> PyPlan {
        PyPlan { plan: Plan { solve_ms: self.ms, ..self.planner.plan().clone() }, vehicle: self.vehicle.clone() }
    }

    /// Moves one gate, the next iterations start from the present line. What is not given stays.
    #[pyo3(signature = (gate, p, yaw = None, pitch = None))]
    fn move_gate(&mut self, gate: usize, p: &Any, yaw: Option<f64>, pitch: Option<f64>) -> PyResult<()> {
        let gates = &self.track.gates;
        let g = gates.get(gate).ok_or_else(|| no_gate(gate, gates.len()))?.clone();
        self.set_gate(gate, PyGate(g).with_pose(Some(p), yaw, pitch)?)
    }

    /// Another gate in place of one, the next iterations start from the present line.
    fn set_gate(&mut self, gate: usize, to: PyGate) -> PyResult<()> {
        let n = self.track.gates.len();
        *self.track.gates.get_mut(gate).ok_or_else(|| no_gate(gate, n))? = to.0;
        self.planner.move_gate(gate, &self.track.gates[gate]);
        self.ms = 0.0;
        Ok(())
    }

    /// Other wind, rotors or limits, as in `solve`: still air and whole rotors where nothing is
    /// given. The next iterations start from the present line.
    #[pyo3(signature = (*, wind = None, rotor_scale = None, d_acc = None, f_max = None))]
    fn set_conditions(
        &mut self,
        wind: Option<&Any>,
        rotor_scale: Option<&Any>,
        d_acc: Option<&Any>,
        f_max: Option<&Any>,
    ) -> PyResult<()> {
        self.planner.set_env(&environment(&self.vehicle, wind, d_acc, rotor_scale, f_max)?);
        self.ms = 0.0;
        Ok(())
    }

    /// Says that gates and conditions stay as they are now. While they move the planner keeps the
    /// line close to the optimum but never finishes it, `converged` stays False. After `release`
    /// `iterate` finishes it, then solves the track anew and keeps the faster line, so the plan
    /// can jump once more.
    fn release(&mut self) {
        self.planner.release();
    }
}

/// Time-optimal line through the gates, from rest at the start to the last pass or the end point.
/// Raises PlanError if there is none. Warns if the line can be flown but was not finished within
/// max_iter iterations, and if it first has to go through a gate the wrong way round.
///
/// rho          share of f_max to use, above 0 and at most 1. What is left is for the controller,
///              for the MPC 0.9 leaves enough.
/// wind         m/s, world axes
/// rotor_scale  strength of the four rotors, 1 as in the vehicle
/// d_acc        constant acceleration on top of the model, m/s2, world axes
/// f_max        static limits of the four rotors in N, vehicle.f_max if not given
///
/// option       default
/// nodes_per_s  16      nodes per second. Limits hold at the nodes. Between them body rates can go
///                      beyond theirs, up to 17 % on the built-in tracks and 0.4 % with 50 nodes
/// max_iter     250     iterations at most, it gives up earlier when nothing gets better
/// v_pass       1       least speed along the axis of a gate, m/s
/// rate_frac    1       share of omega_max to use
/// eps_side     1e-4    price of flying sideways and backwards, s per node and (m/s)2. It keeps
///                      the nose on the path and costs 0.3 to 2.3 % of the time, 0 = the nose is
///                      free
/// eps_r        1e-4    price of a thrust that is not yet at its command, s per node and N2
/// h_min        0.005   shortest time between two nodes, s
/// h_max        0.08    longest time between two nodes, s
/// substeps     2       steps of the integration between two nodes
#[pyfunction]
#[pyo3(signature = (vehicle, track, rho = 0.9, *, wind = None, rotor_scale = None, d_acc = None, f_max = None,
    **options))]
pub fn solve(
    py: Python,
    vehicle: &PyVehicle,
    track: &PyTrack,
    rho: f64,
    wind: Option<&Any>,
    rotor_scale: Option<&Any>,
    d_acc: Option<&Any>,
    f_max: Option<&Any>,
    options: Option<&Bound<PyDict>>,
) -> PyResult<PyPlan> {
    let mut p = PyPlanner::new(vehicle, track, rho, wind, rotor_scale, d_acc, f_max, options)?;
    let hopeless = p.hopeless();
    let plan = p.iterate(py, hopeless.as_ref().map(|_| 0));
    if hopeless.is_none() && plan.plan.flyable() {
        let more = (!plan.plan.converged).then(|| {
            let n = plan.plan.iters;
            format!("the line can be flown but was not finished after {n} iterations, max_iter={} may help", 2 * n)
        });
        let turned = backwards(&plan.plan, &p.track).map(|i| {
            format!(
                "the line goes backwards through gate {} before pass {i}: a gate is passed along its +x, yaw + pi turns \
                 it round",
                p.track.order[i]
            )
        });
        for text in more.into_iter().chain(turned) {
            PyErr::warn(py, &py.get_type::<PyUserWarning>(), &CString::new(text)?, 1)?;
        }
        return Ok(plan);
    }
    let e = PlanError::new_err(hopeless.unwrap_or_else(|| p.unfinished()));
    e.value(py).setattr("plan", Py::new(py, plan)?)?;
    Err(e)
}
