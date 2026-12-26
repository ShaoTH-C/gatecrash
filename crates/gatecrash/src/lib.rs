#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::unnecessary_cast)]
// NaN has to end up on the bad side of a comparison
#![allow(clippy::neg_cmp_op_on_partial_ord)]

#[cfg(feature = "json")]
pub mod json;
pub mod math;
pub mod presets;
pub mod types;

pub mod adapt;
pub mod est;
pub mod frame;
pub mod geo;
pub mod lowlevel;
pub mod model;
pub mod mpc;
pub mod pace;
pub mod plan;
pub mod qp;
pub mod race;
pub mod sim;
