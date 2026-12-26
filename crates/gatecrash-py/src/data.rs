use crate::{bad, finite, Any};
use gatecrash::json;
use gatecrash::model;
use gatecrash::types::*;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyFileNotFoundError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use std::fmt::Debug;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::ErrorKind;
use std::path::PathBuf;

macro_rules! files {
    ($dir:literal, $($name:literal),*) => {
        &[$(($name, include_str!(concat!("../../../data/", $dir, "/", $name, ".json")))),*]
    };
}

type Files = &'static [(&'static str, &'static str)];
const VEHICLES: Files = files!("vehicles", "kingfisher", "cpc");
const TRACKS: Files = files!("tracks", "split-s", "figure8", "oval", "alphapilot", "split-s-19wp", "split-s-19g");

/// Names of the built-in vehicles and tracks.
#[pyfunction]
pub fn names() -> (Vec<&'static str>, Vec<&'static str>) {
    (VEHICLES.iter().map(|v| v.0).collect(), TRACKS.iter().map(|t| t.0).collect())
}

fn load<T>(name: PathBuf, what: &str, known: Files, parse: fn(&str) -> Result<T, json::Error>) -> PyResult<T> {
    if let Some(k) = known.iter().find(|k| name.to_str() == Some(k.0)) {
        return parse(k.1).map_err(bad);
    }
    let shown = name.display();
    match std::fs::read_to_string(&name) {
        Ok(text) => parse(&text).map_err(|e| bad(format!("{shown}: {e}"))),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let names: Vec<_> = known.iter().map(|k| k.0).collect();
            let text = format!("no {what} '{shown}': neither a file nor one of {}", names.join(", "));
            Err(PyFileNotFoundError::new_err(text))
        }
        Err(e) => Err(e.into()),
    }
}

/// JSON of a dict, what is None is left out.
fn to_text(d: &Bound<PyDict>) -> PyResult<String> {
    let py = d.py();
    let json = py.import("json")?;
    let how = PyDict::new(py);
    how.set_item("default", py.import("operator")?.call_method1("methodcaller", ("tolist",))?)?;
    how.set_item("allow_nan", false)?;
    let mut fields = Vec::new();
    for (k, v) in d.iter().filter(|(_, v)| !v.is_none()) {
        let Ok(text) = json.call_method("dumps", (&v,), Some(&how)) else {
            return Err(bad(format!("{k} has to be made of finite numbers, is {}", v.repr()?)));
        };
        fields.push(format!("{:?}: {text}", k.to_string()));
    }
    Ok(format!("{{{}}}", fields.join(", ")))
}

fn to_dict<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    Ok(py.import("json")?.call_method1("loads", (text,))?.cast_into()?)
}

fn hash(x: &impl Debug) -> u64 {
    let mut h = DefaultHasher::new();
    format!("{x:?}").replace("-0.0", "0.0").hash(&mut h);
    h.finish()
}

type Pair = (f64, f64);
type Triple = (f64, f64, f64);

/// A quadrotor in SI units.
///
/// field      unit   default       meaning
/// mass       kg     needed
/// inertia    kg m2  needed        about x, y and z through the centre of mass
/// rotor_xy   m      needed        place of every rotor from the centre of mass, x forward, y left
/// kappa      m      needed        yaw torque of a rotor per thrust
/// f_max      N      needed        static thrust of one rotor at full command
/// omega_max  rad/s  needed        body rates about x, y and z the planner and the MPC stay below,
///                                 the simulator has no limit of its own
/// spin              -1, -1, 1, 1  sign of the yaw torque of every rotor on the body, in the order
///                                 of rotor_xy: 1 if the propeller turns clockwise from above
/// f_min      N      0             least static thrust of one rotor
/// motor_tau  s      0             time constant of the thrust, 0 = follows the command at once
/// k_f        N s2   1.5e-6        thrust / (rotor speed in rad/s)^2, only a Race needs it
/// drag       1/s    0, 0, 0       along body x, y and z per mass: a measured N s/m divided by the
///                                 mass, 0 = none
/// v_pitch    m/s    0             speed along the rotor axis at which the thrust is gone, about
///                                 pitch times top speed of the propeller, 0 = never drops
/// radius     m      0.2           of the ball around the body that has to fit through a gate
/// battery           None          a dict, None = f_max never sags, see below
/// name              ''
///
/// Any order of the rotors is good as long as spin follows it. The default belongs to front right,
/// back left, back right, front left. Betaflight counts back right, front right, back left, front
/// left, with its usual directions that is spin=(1, -1, -1, 1).
///
/// Fields of battery and their defaults: enabled False, cells 4, capacity_ah 1.5, r_cell 0 (ohm),
/// u0 4, 0, 0, 0 (open-circuit volts of a cell, cubic in the energy drawn, in kJ per Ah and
/// cell), k_power 0 (W per N^1.5, needed if enabled), v_nom 16 (volts of the pack at which f_max
/// holds), thrust_a 0 and thrust_b 1 (f_max goes with 1 / (thrust_a V + thrust_b), between 0.75
/// and 1.05 of its value). Only a Race drains it, `solve` plans with f_max.
///
/// A vehicle does not change, `replace` returns another one.
#[pyclass(name = "Vehicle", module = "gatecrash", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyVehicle(pub Vehicle);

#[pymethods]
impl PyVehicle {
    #[new]
    #[pyo3(signature = (**fields), text_signature = "(*, mass, inertia, rotor_xy, kappa, f_max, omega_max, name='', \
        spin=(-1, -1, 1, 1), f_min=0, motor_tau=0, k_f=1.5e-6, drag=(0, 0, 0), v_pitch=0, radius=0.2, battery=None)")]
    fn new(py: Python, fields: Option<&Bound<PyDict>>) -> PyResult<Self> {
        let given = fields.cloned().unwrap_or_else(|| PyDict::new(py));
        let known: Vec<String> = to_dict(py, &json::vehicle_text(&Vehicle::default()))?.keys().extract()?;
        for k in given.keys() {
            let k: String = k.extract()?;
            if !known.contains(&k) {
                return Err(PyTypeError::new_err(format!("a vehicle has no {k}, there are {}", known.join(", "))));
            }
        }
        Ok(PyVehicle(json::vehicle(&to_text(&given)?).map_err(bad)?))
    }

    /// A built-in vehicle by name (see `names`) or a JSON file with the fields above.
    #[staticmethod]
    fn load(name: PathBuf) -> PyResult<Self> {
        Ok(PyVehicle(load(name, "vehicle", VEHICLES, json::vehicle)?))
    }

    /// Writes a JSON file for `load`.
    fn save(&self, path: PathBuf) -> PyResult<()> {
        Ok(std::fs::write(path, json::vehicle_text(&self.0) + "\n")?)
    }

    /// All fields. Vehicle(**d) is the way back.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        to_dict(py, &json::vehicle_text(&self.0))
    }

    /// Another vehicle with new values for some fields. The others stay, also drag, which is per
    /// mass, and the fields of battery that are not named.
    #[pyo3(signature = (**fields))]
    fn replace(&self, py: Python, fields: Option<&Bound<PyDict>>) -> PyResult<Self> {
        let all = self.to_dict(py)?;
        for (k, new) in fields.into_iter().flatten() {
            let old = all.get_item(&k)?;
            match (old.as_ref().map(|old| old.cast::<PyDict>()), new.cast::<PyDict>()) {
                (Some(Ok(old)), Ok(new)) => old.update(new.as_mapping())?,
                _ => all.set_item(&k, &new)?,
            }
        }
        Self::new(py, Some(&all))
    }

    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    #[getter]
    fn mass(&self) -> f64 {
        self.0.mass
    }

    #[getter]
    fn inertia(&self) -> Triple {
        self.0.inertia.into()
    }

    #[getter]
    fn rotor_xy(&self) -> (Pair, Pair, Pair, Pair) {
        self.0.rotor_xy.map(Pair::from).into()
    }

    #[getter]
    fn spin(&self) -> (f64, f64, f64, f64) {
        self.0.spin.into()
    }

    #[getter]
    fn kappa(&self) -> f64 {
        self.0.kappa
    }

    #[getter]
    fn f_min(&self) -> f64 {
        self.0.f_min
    }

    #[getter]
    fn f_max(&self) -> f64 {
        self.0.f_max
    }

    #[getter]
    fn omega_max(&self) -> Triple {
        self.0.omega_max.into()
    }

    #[getter]
    fn motor_tau(&self) -> f64 {
        self.0.motor_tau
    }

    #[getter]
    fn k_f(&self) -> f64 {
        self.0.k_f
    }

    #[getter]
    fn drag(&self) -> Triple {
        self.0.drag.into()
    }

    #[getter]
    fn v_pitch(&self) -> f64 {
        self.0.v_pitch
    }

    #[getter]
    fn radius(&self) -> f64 {
        self.0.radius
    }

    #[getter]
    fn battery<'py>(&self, py: Python<'py>) -> PyResult<Option<Any<'py>>> {
        self.to_dict(py)?.get_item("battery")
    }

    /// The state at rest at p with heading yaw: position, velocity, quaternion wxyz from body to
    /// world, body rates, static rotor thrusts.
    #[pyo3(signature = (p, yaw = 0.0))]
    fn hover(&self, py: Python, p: &Any, yaw: f64) -> PyResult<Py<PyArray1<f64>>> {
        Ok(model::hover(&self.0, finite("p", p)?, yaw).to_vec().into_pyarray(py).unbind())
    }

    fn __hash__(&self) -> u64 {
        hash(&self.0)
    }

    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        Ok((PyTuple::empty(py), self.to_dict(py)?))
    }

    fn __repr__(&self) -> String {
        let v = &self.0;
        let twr = 4.0 * v.f_max / (v.mass * G);
        format!("Vehicle({:?}, {} kg, thrust to weight {twr:.1})", v.name, v.mass)
    }
}

/// An opening to fly through, or with r a point to pass.
///
/// p           centre in m, world axes, z up
/// yaw, pitch  rad. The x axis of the gate goes through the opening, y to its left, z up. It is
///             turned by yaw about z, then by pitch about its y: with a positive pitch the
///             direction of flight points down. There is no roll.
/// w, h        width along y and height along z of the free opening, m. The frame around it is a
///             flat ring 0.15 m wide.
/// margin      m, least gap between the body, a ball of vehicle.radius, and the frame. It holds on
///             the whole line, not only in the opening. 0.25 if not given.
/// r           m, a waypoint in place of an opening: it counts when the centre of the vehicle is
///             within r of p, in any direction, and there is no frame. The line comes within
///             r - margin, margin is r / 3 if not given.
///
/// An opening is flown through along +x only, yaw + pi turns it round. A gate does not change,
/// `with_pose` returns another one.
#[pyclass(name = "Gate", module = "gatecrash", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyGate(pub Gate);

#[pymethods]
impl PyGate {
    #[new]
    #[pyo3(signature = (p, yaw = 0.0, pitch = 0.0, *, w = None, h = None, r = None, margin = None),
        text_signature = "(p, yaw=0.0, pitch=0.0, *, w=2.4, h=2.4, r=None, margin=None)")]
    fn new(
        p: &Any,
        yaw: f64,
        pitch: f64,
        w: Option<f64>,
        h: Option<f64>,
        r: Option<f64>,
        margin: Option<f64>,
    ) -> PyResult<Self> {
        let doc = json::GateDoc { p: finite("p", p)?, yaw, pitch, shape: None, w, h, r, margin };
        Ok(PyGate(json::gate_of(doc).map_err(bad)?))
    }

    #[getter]
    fn p(&self) -> Triple {
        self.0.p.into()
    }

    #[getter]
    fn yaw(&self) -> f64 {
        self.0.yaw
    }

    #[getter]
    fn pitch(&self) -> f64 {
        self.0.pitch
    }

    /// (w, h), or (r,) of a waypoint.
    #[getter]
    fn size<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        match self.0.shape {
            GateShape::Rect { w, h } => PyTuple::new(py, [w, h]),
            GateShape::Ball { r } => PyTuple::new(py, [r]),
        }
    }

    #[getter]
    fn margin(&self) -> f64 {
        self.0.margin
    }

    /// The same gate somewhere else, what is not given stays.
    #[pyo3(signature = (p = None, yaw = None, pitch = None))]
    pub fn with_pose(&self, p: Option<&Any>, yaw: Option<f64>, pitch: Option<f64>) -> PyResult<Self> {
        let g = self.0.clone();
        let p = p.map_or(Ok(g.p), |p| finite("p", p))?;
        let g = Gate { p, yaw: yaw.unwrap_or(g.yaw), pitch: pitch.unwrap_or(g.pitch), ..g };
        json::check_angles(&g).map_err(bad)?;
        Ok(PyGate(g))
    }

    fn __hash__(&self) -> u64 {
        hash(&self.0)
    }

    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<((Triple, f64, f64), Bound<'py, PyDict>)> {
        let g = &self.0;
        let rest = PyDict::new(py);
        match g.shape {
            GateShape::Rect { w, h } => {
                rest.set_item("w", w)?;
                rest.set_item("h", h)?;
            }
            GateShape::Ball { r } => rest.set_item("r", r)?,
        }
        rest.set_item("margin", g.margin)?;
        Ok(((g.p.into(), g.yaw, g.pitch), rest))
    }

    fn __repr__(&self) -> String {
        let g = &self.0;
        match g.shape {
            GateShape::Rect { w, h } => {
                format!("Gate({:?}, yaw={:.3}, pitch={:.3}, w={w}, h={h}, margin={})", g.p, g.yaw, g.pitch, g.margin)
            }
            GateShape::Ball { r } => format!("Gate({:?}, r={r}, margin={})", g.p, g.margin),
        }
    }
}

/// Gates, the order to pass them in and where the vehicle starts from rest.
///
/// gates  a list of Gate
/// start  position in m, world axes
/// yaw    heading at the start, rad
/// order  gate index per pass, counted from 0. Every gate once if not given.
/// z_min  m, the line stays above
///
/// The clock stops at the last pass, or with `with_end` at rest at a point behind it.
/// A track does not change, the methods return another one.
#[pyclass(name = "Track", module = "gatecrash", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyTrack(pub Track);

impl PyTrack {
    fn checked(t: Track) -> PyResult<Self> {
        Ok(PyTrack(json::track(&json::track_text(&t)).map_err(bad)?))
    }
}

#[pymethods]
impl PyTrack {
    #[new]
    #[pyo3(signature = (gates, start, yaw = 0.0, *, order = None, z_min = 0.3, name = ""))]
    fn new(
        gates: Vec<PyGate>,
        start: &Any,
        yaw: f64,
        order: Option<Vec<usize>>,
        z_min: f64,
        name: &str,
    ) -> PyResult<Self> {
        let order = order.unwrap_or_else(|| (0..gates.len()).collect());
        let (gates, start_p) = (gates.into_iter().map(|g| g.0).collect(), finite("start", start)?);
        Self::checked(Track { name: name.into(), start_p, start_yaw: yaw, gates, order, z_min, end: None })
    }

    /// A built-in track by name (see `names`) or a JSON file:
    ///
    ///     {"start": {"p": [0, 0, 1], "yaw": 0},
    ///      "gates": [{"p": [6, 0, 1.5], "w": 1.8, "h": 1.8}, {"p": [9, 4, 1.5], "r": 0.3}],
    ///      "order": [0, 1, 0]}
    ///
    /// Gates have the arguments of Gate, name, order and z_min are as in Track, with the same
    /// defaults. What `with_end` adds is saved as `end`.
    #[staticmethod]
    fn load(name: PathBuf) -> PyResult<Self> {
        Ok(PyTrack(load(name, "track", TRACKS, json::track)?))
    }

    /// Writes a JSON file for `load`.
    fn save(&self, path: PathBuf) -> PyResult<()> {
        Ok(std::fs::write(path, json::track_text(&self.0) + "\n")?)
    }

    /// Everything as numbers, `from_dict` is the way back.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        to_dict(py, &json::track_text(&self.0))
    }

    /// The way back from `to_dict`.
    #[classmethod]
    fn from_dict(_cls: &Bound<PyType>, d: &Bound<PyDict>) -> PyResult<Self> {
        Ok(PyTrack(json::track(&to_text(d)?).map_err(bad)?))
    }

    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    #[getter]
    fn gates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.gates.iter().cloned().map(PyGate))
    }

    /// Gate index per pass.
    #[getter]
    fn order<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.0.order)
    }

    /// Position and heading.
    #[getter]
    fn start(&self) -> (Triple, f64) {
        (self.0.start_p.into(), self.0.start_yaw)
    }

    /// Another gate in place of one, the order stays.
    fn with_gate(&self, gate: usize, to: PyGate) -> PyResult<Self> {
        let mut t = self.0.clone();
        *t.gates.get_mut(gate).ok_or_else(|| no_gate(gate, self.0.gates.len()))? = to.0;
        Ok(PyTrack(t))
    }

    /// The same gates in another order, a gate index per pass.
    fn with_order(&self, order: Vec<usize>) -> PyResult<Self> {
        Self::checked(Track { order, ..self.0.clone() })
    }

    /// n times round in the order of the track, the clock stops where the lap began: for n = 2 the
    /// order [0, 1, 2] becomes [0, 1, 2, 0, 1, 2, 0]. So does [0, 1, 2, 0], a lap that ends with
    /// its first gate is closed already.
    fn laps(&self, n: usize) -> PyResult<Self> {
        let order = &self.0.order;
        let round = match order.len() {
            m if m > 1 && order[0] == order[m - 1] => m - 1,
            m => m,
        };
        if n == 0 {
            return Err(bad("n has to be 1 or more"));
        }
        self.with_order((0..=n * round).map(|i| order[i % round]).collect())
    }

    /// The same track from rest at p with heading yaw.
    #[pyo3(signature = (p, yaw = 0.0))]
    fn with_start(&self, p: &Any, yaw: f64) -> PyResult<Self> {
        Self::checked(Track { start_p: finite("p", p)?, start_yaw: yaw, ..self.0.clone() })
    }

    /// The clock stops when the vehicle is at rest at p with heading yaw instead of at the last
    /// pass. r is the tolerance of the plan in m, m/s, rad, rad/s and N. A race is finished below
    /// 0.5 m/s and within 0.2 m of p, or within r if that is more.
    #[pyo3(signature = (p, r = 0.05, yaw = 0.0))]
    fn with_end(&self, p: &Any, r: f64, yaw: f64) -> PyResult<Self> {
        if !(r > 0.0 && r.is_finite()) {
            return Err(bad(format!("r has to be positive, is {r}")));
        }
        let end = Some(End { p: finite("p", p)?, yaw, r, rest: true });
        Self::checked(Track { end, ..self.0.clone() })
    }

    fn __hash__(&self) -> u64 {
        hash(&self.0)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Any<'py>, (Bound<'py, PyDict>,))> {
        Ok((py.get_type::<PyTrack>().getattr("from_dict")?, (self.to_dict(py)?,)))
    }

    fn __repr__(&self) -> String {
        format!("Track({:?}, {} gates, {} passes)", self.0.name, self.0.gates.len(), self.0.order.len())
    }
}

pub fn no_gate(i: usize, n: usize) -> PyErr {
    bad(format!("there is no gate {i}, the last of the {n} gates is {}", n - 1))
}
