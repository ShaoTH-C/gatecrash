mod data;
mod frames;
mod guess;
mod ipm;
mod ocp;
mod planner;
mod riccati;

pub use data::{Plan, PlanCfg, PLAN_ROW};
pub use planner::Planner;

use crate::types::*;

pub fn solve(v: &Vehicle, track: &Track, env: &Env, cfg: PlanCfg) -> Plan {
    let mut p = Planner::new(v, track, env, cfg);
    p.iterate(u32::MAX).clone()
}
