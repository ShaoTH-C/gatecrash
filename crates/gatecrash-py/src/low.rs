use crate::data::PyVehicle;
use crate::{bad, environment, matrix, vector, Any, Matrix, Vector};
use gatecrash::model;
use gatecrash::qp::{Dims, QpStatus, Solver, INF};
use gatecrash::types::*;
use numpy::{AllowTypeChange, IntoPyArray, PyArrayLikeDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The state h seconds later for constant commanded thrusts.
///
/// x         17 numbers: position m, velocity m/s, quaternion wxyz from body to world, body rates
///           rad/s, static rotor thrusts N
/// u         commanded static thrust of every rotor, N, not held between f_min and f_max here
/// substeps  steps of the integration, fourth order each
///
/// wind, d_acc and rotor_scale as in `solve`.
#[pyfunction]
#[pyo3(signature = (vehicle, x, u, h, substeps = 1, *, wind = None, d_acc = None, rotor_scale = None))]
pub fn step<'py>(
    py: Python<'py>,
    vehicle: &PyVehicle,
    x: &Any,
    u: &Any,
    h: f64,
    substeps: u32,
    wind: Option<&Any>,
    d_acc: Option<&Any>,
    rotor_scale: Option<&Any>,
) -> PyResult<Vector<'py>> {
    let v = &vehicle.0;
    let mut xn = [0.0; NX];
    let e = environment(v, wind, d_acc, rotor_scale, None)?;
    model::step(v, &e, &vector("x", x)?, &vector("u", u)?, h, substeps, &mut xn);
    Ok(xn.to_vec().into_pyarray(py))
}

/// `step` with its derivatives: (x, A 16 x 16, B 16 x 4, d/dh 16).
///
/// The 16 are position, velocity, rotation about the body axes in rad, body rates and rotor
/// thrusts: a small dx in front of the step becomes A dx behind it, with the quaternion q changed
/// to q * (1, dx[6:9] / 2).
#[pyfunction]
#[pyo3(signature = (vehicle, x, u, h, substeps = 1, *, wind = None, d_acc = None, rotor_scale = None))]
pub fn step_jac<'py>(
    py: Python<'py>,
    vehicle: &PyVehicle,
    x: &Any,
    u: &Any,
    h: f64,
    substeps: u32,
    wind: Option<&Any>,
    d_acc: Option<&Any>,
    rotor_scale: Option<&Any>,
) -> PyResult<(Vector<'py>, Matrix<'py>, Matrix<'py>, Vector<'py>)> {
    let v = &vehicle.0;
    let e = environment(v, wind, d_acc, rotor_scale, None)?;
    let (mut xn, mut a, mut b, mut fh) = ([0.0; NX], [0.0; NE * NE], [0.0; NE * NU], [0.0; NE]);
    model::step_jac(v, &e, &vector("x", x)?, &vector("u", u)?, h, substeps, &mut xn, &mut a, &mut b, &mut fh);
    Ok((xn.to_vec().into_pyarray(py), matrix(py, &a, NE)?, matrix(py, &b, NU)?, fh.to_vec().into_pyarray(py)))
}

fn array<'py>(k: &str, a: &Any<'py>) -> PyResult<PyArrayLikeDyn<'py, f64, AllowTypeChange>> {
    a.extract().map_err(|_| bad(format!("{k} has to be an array of numbers")))
}

/// Optimal control QP over N stages, solved by a Riccati interior point method.
///
///     minimise    sum of 1/2 x'Q x + u'S x + 1/2 u'R u + q'x + r'u
///     subject to  x[0] = x0,  x[k+1] = A x[k] + B u[k] + c
///                 lbu <= u <= ubu
///                 lg - e <= C x + D u <= ug + e,  e >= 0 costs soft1 e + 1/2 soft2 e^2
///
/// data holds the arrays. b is needed, the others are 0 or without a limit if they are missing. An
/// inf is no limit either.
///
/// a      N, nx, nx     b      N, nx, nu    c   N, nx
/// qq     N+1, nx, nx   ss     N, nu, nx    rr  N, nu, nu    q  N+1, nx    r  N, nu
/// x0     nx            lbu    N, nu        ubu N, nu
/// cg     N+1, ng, nx   dg     N, ng, nu    lg  N+1, ng      ug N+1, ng
/// soft1  N+1, ng       soft2  N+1, ng      a row is hard where soft1 is missing or inf
///
/// Returns x (N+1, nx), u (N, nu) and a dict: status ("solved", "max_iter", "failed"), iters,
/// objective, res_eq, res_ineq, gap and pi (N, nx), the multipliers of the dynamics.
#[pyfunction]
#[pyo3(signature = (data, max_iter = 100))]
pub fn qp_solve<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyDict>,
    max_iter: u32,
) -> PyResult<(Matrix<'py>, Matrix<'py>, Bound<'py, PyDict>)> {
    let shape = |k: &str| -> PyResult<Option<Vec<usize>>> {
        Ok(data.get_item(k)?.map(|a| array(k, &a)).transpose()?.map(|a| a.shape().to_vec()))
    };
    let b = shape("b")?.ok_or_else(|| PyKeyError::new_err("b"))?;
    let (n, nx, nu) = match b[..] {
        [n, nx, nu] if n * nx * nu > 0 => (n, nx, nu),
        _ => return Err(bad(format!("b has to be [N, nx, nu], is {b:?}"))),
    };
    let ng = match shape("cg")?.as_deref() {
        Some([_, ng, _]) => *ng,
        Some(c) => return Err(bad(format!("cg has to be [N+1, ng, nx], is {c:?}"))),
        None => 0,
    };
    let mut s = Solver::new(Dims { n, nx, nu, ng });
    let q = s.qp();
    let mut all = [
        ("a", &mut q.a, vec![n, nx, nx]),
        ("b", &mut q.b, vec![n, nx, nu]),
        ("c", &mut q.c, vec![n, nx]),
        ("qq", &mut q.qq, vec![n + 1, nx, nx]),
        ("ss", &mut q.ss, vec![n, nu, nx]),
        ("rr", &mut q.rr, vec![n, nu, nu]),
        ("q", &mut q.q, vec![n + 1, nx]),
        ("r", &mut q.r, vec![n, nu]),
        ("x0", &mut q.x0, vec![nx]),
        ("lbu", &mut q.lbu, vec![n, nu]),
        ("ubu", &mut q.ubu, vec![n, nu]),
        ("cg", &mut q.cg, vec![n + 1, ng, nx]),
        ("dg", &mut q.dg, vec![n, ng, nu]),
        ("lg", &mut q.lg, vec![n + 1, ng]),
        ("ug", &mut q.ug, vec![n + 1, ng]),
        ("soft1", &mut q.soft1, vec![n + 1, ng]),
        ("soft2", &mut q.soft2, vec![n + 1, ng]),
    ];
    let names = all.each_ref().map(|a| a.0).join(", ");
    for (k, given) in data {
        let k: String = k.extract()?;
        let Some((_, to, size)) = all.iter_mut().find(|a| a.0 == k) else {
            return Err(bad(format!("the QP has no array {k}, there are {names}")));
        };
        let from = array(&k, &given)?;
        if from.shape() != size.as_slice() {
            return Err(bad(format!("{k} has to be {size:?}, is {:?}", from.shape())));
        }
        to.iter_mut().zip(from.as_array()).for_each(|(t, f)| *t = f.clamp(-INF, INF));
    }
    let i = s.solve(false, max_iter, false);
    let info = PyDict::new(py);
    let status = match i.status {
        QpStatus::Solved => "solved",
        QpStatus::MaxIter => "max_iter",
        QpStatus::Failed => "failed",
    };
    info.set_item("status", status)?;
    info.set_item("iters", i.iters)?;
    info.set_item("objective", i.objective)?;
    info.set_item("res_eq", i.res_eq)?;
    info.set_item("res_ineq", i.res_ineq)?;
    info.set_item("gap", i.gap)?;
    info.set_item("pi", matrix(py, s.pi(), nx)?)?;
    Ok((matrix(py, s.x(), nx)?, matrix(py, s.u(), nu)?, info))
}
