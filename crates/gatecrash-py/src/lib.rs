#![allow(clippy::too_many_arguments)]

mod data;
mod fly;
mod low;
mod plan;

use gatecrash::types::*;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Any<'py> = Bound<'py, PyAny>;
type Vector<'py> = Bound<'py, PyArray1<f64>>;
type Matrix<'py> = Bound<'py, PyArray2<f64>>;

fn bad(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// N entries of a list, a tuple or an array.
fn vector<const N: usize>(what: &str, a: &Any) -> PyResult<[f64; N]> {
    let Ok(given) = a.extract::<PyArrayLike1<f64, AllowTypeChange>>() else {
        return Err(bad(format!("{what} has to be {N} numbers, is {}", a.repr()?)));
    };
    let given = given.as_array();
    if given.len() != N {
        return Err(bad(format!("{what} has to be {N} numbers, not {}", given.len())));
    }
    Ok(std::array::from_fn(|i| given[i]))
}

fn finite<const N: usize>(what: &str, a: &Any) -> PyResult<[f64; N]> {
    let x = vector(what, a)?;
    if x.iter().all(|x: &f64| x.is_finite()) {
        Ok(x)
    } else {
        Err(bad(format!("{what} has to be finite, is {x:?}")))
    }
}

/// Rows of N numbers, a list of lists or an array.
fn rows<const N: usize>(what: &str, a: &Any) -> PyResult<Vec<[f64; N]>> {
    let given = a.extract::<PyArrayLike2<f64, AllowTypeChange>>();
    let Some(given) = given.ok().filter(|g| g.as_array().ncols() == N) else {
        return Err(bad(format!("{what} has to be rows of {N} numbers")));
    };
    let given = given.as_array();
    if given.iter().any(|x| !x.is_finite()) {
        return Err(bad(format!("{what} has to be finite")));
    }
    Ok(given.rows().into_iter().map(|r| std::array::from_fn(|i| r[i])).collect())
}

fn not_negative(what: &str, x: f64) -> PyResult<f64> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(bad(format!("{what} has to be 0 or more, is {x}")))
    }
}

fn matrix<'py>(py: Python<'py>, a: &[f64], cols: usize) -> PyResult<Matrix<'py>> {
    a.to_vec().into_pyarray(py).reshape([a.len() / cols, cols])
}

fn environment(
    v: &Vehicle,
    wind: Option<&Any>,
    d_acc: Option<&Any>,
    rotor_scale: Option<&Any>,
    f_max: Option<&Any>,
) -> PyResult<Env> {
    let mut e = Env::nominal(v);
    if let Some(a) = wind {
        e.wind = finite("wind", a)?;
    }
    if let Some(a) = d_acc {
        e.d_acc = finite("d_acc", a)?;
    }
    if let Some(a) = rotor_scale {
        e.eta = finite("rotor_scale", a)?;
    }
    if let Some(a) = f_max {
        e.f_max = finite("f_max", a)?;
    }
    Ok(e)
}

#[pymodule]
#[pyo3(name = "_core")]
fn exports(m: &Bound<PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PlanError", m.py().get_type::<plan::PlanError>())?;
    m.add_class::<data::PyVehicle>()?;
    m.add_class::<data::PyGate>()?;
    m.add_class::<data::PyTrack>()?;
    m.add_class::<plan::PyPlan>()?;
    m.add_class::<plan::PyPlanner>()?;
    m.add_class::<fly::PyMpc>()?;
    m.add_class::<fly::PyRace>()?;
    m.add_function(wrap_pyfunction!(plan::solve, m)?)?;
    m.add_function(wrap_pyfunction!(low::step, m)?)?;
    m.add_function(wrap_pyfunction!(low::step_jac, m)?)?;
    m.add_function(wrap_pyfunction!(low::qp_solve, m)?)?;
    m.add_function(wrap_pyfunction!(data::names, m)?)
}
