#[path = "../tests/cases/mod.rs"]
mod cases;

use cases::read;
use gatecrash::qp::{Dims, Qp, Solver};
use gatecrash::types::{Real, Rng};
use std::time::Instant;

fn main() {
    println!("{:9}{:>10}{:>12}{:>12}{:>12}{:>16}", "", "", "iterations", "min ms", "median ms", "per iteration");
    for name in ["planner", "mpc"] {
        let c = read(include_bytes!("../tests/data/qp_cases.bin")).into_iter().find(|c| c.name == name).unwrap();
        let near = nudge(c.dims, &c.qp, 0.03);
        for (mode, warm, iters, realtime) in
            [("cold", false, 60, false), ("warm", true, 60, false), ("4 warm", true, 4, true)]
        {
            let mut s = Solver::new(c.dims);
            let mut total = 0;
            let mut ms: Vec<f64> = (0..300)
                .map(|i| {
                    *s.qp() = if i % 2 == 0 { c.qp.clone() } else { near.clone() };
                    let t = Instant::now();
                    total += s.solve(warm, iters, realtime).iters;
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            let mean = total as f64 / ms.len() as f64;
            println!("{name:9}{mode:>10}{mean:12.1}{:12.3}{:12.3}{:16.4}", ms[0], ms[150], ms[150] / mean);
        }
    }
}

/// the same problem with every coupling, offset and gradient changed by a random few percent
fn nudge(d: Dims, qp: &Qp, by: Real) -> Qp {
    let mut rng = Rng::new(1);
    let mut p = qp.clone();
    for (i, v) in p.a.iter_mut().enumerate() {
        let (row, col) = (i / d.nx % d.nx, i % d.nx);
        if row != col {
            *v *= 1.0 + by * rng.normal();
        }
    }
    for v in [&mut p.b, &mut p.c, &mut p.q, &mut p.r, &mut p.x0] {
        for v in v {
            *v *= 1.0 + by * rng.normal();
        }
    }
    p
}
