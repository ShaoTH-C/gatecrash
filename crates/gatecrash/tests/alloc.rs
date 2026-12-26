mod cases;

use gatecrash::geo::GeoCfg;
use gatecrash::mpc::MpcCfg;
use gatecrash::plan::Plan;
use gatecrash::presets::{kingfisher, split_s};
use gatecrash::qp::{QpStatus, Solver};
use gatecrash::race::{Driver, Race, RaceCfg, RaceState};
use gatecrash::sim::{Faults, SensorCfg};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        COUNT.set(COUNT.get() + 1);
        System.alloc(l)
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn solve_does_not_allocate() {
    for c in cases::read(include_bytes!("data/qp_cases.bin")) {
        let before = COUNT.get();
        let mut s = Solver::new(c.dims);
        assert!(COUNT.get() > before);
        *s.qp() = c.qp;
        let before = COUNT.get();
        assert_eq!(s.solve(false, 60, false).status, QpStatus::Solved);
        s.shift();
        s.solve(true, 4, true);
        assert_eq!(COUNT.get(), before, "{}", c.name);
    }
}

#[test]
fn race_does_not_allocate() {
    let plan = Plan::from_bytes(include_bytes!("data/split-s-090.bin")).unwrap();
    let cfg = RaceCfg {
        sensors: SensorCfg::race(),
        faults: Faults::none(),
        adapt: true,
        estimator: true,
        mpc: MpcCfg::default(),
        seed: 0,
    };
    for driver in [Driver::Mpc(&plan), Driver::Geometric(&plan, GeoCfg::default())] {
        let mut race = Race::new(&kingfisher(), &split_s(plan.gate_node.len()), driver, cfg);
        let before = COUNT.get();
        assert_eq!(race.step(3000), RaceState::Racing);
        assert_eq!(COUNT.get(), before);
    }
}
