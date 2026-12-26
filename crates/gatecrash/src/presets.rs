use crate::types::*;

/// Vehicle of the CPC paper: thrust and rate limits only, no lag, no drag.
pub fn cpc() -> Vehicle {
    let a = 0.15 * core::f64::consts::FRAC_1_SQRT_2 as Real;
    Vehicle {
        name: "cpc".into(),
        mass: 0.85,
        inertia: [0.001, 0.001, 0.0017],
        rotor_xy: [[a, -a], [-a, a], [-a, -a], [a, a]],
        spin: [-1.0, -1.0, 1.0, 1.0],
        kappa: 0.05,
        f_min: 0.0,
        f_max: 6.879,
        omega_max: [15.0, 15.0, 3.0],
        motor_tau: 0.0,
        k_f: 1.562522e-6,
        drag: [0.0; 3],
        v_pitch: 0.0,
        radius: 0.0,
        battery: Battery { enabled: false, ..kingfisher().battery },
    }
}

pub fn kingfisher() -> Vehicle {
    Vehicle {
        name: "kingfisher".into(),
        mass: 0.75,
        inertia: [0.0025, 0.0021, 0.0043],
        rotor_xy: [[0.0775, -0.10], [-0.0775, 0.10], [-0.0775, -0.10], [0.0775, 0.10]],
        spin: [-1.0, -1.0, 1.0, 1.0],
        kappa: 0.022,
        f_min: 0.0,
        f_max: 8.5,
        omega_max: [10.0, 10.0, 4.0],
        motor_tau: 0.033,
        k_f: 1.562522e-6,
        drag: [0.3467, 0.3467, 0.4],
        v_pitch: 48.0,
        radius: 0.19,
        battery: Battery {
            enabled: true,
            cells: 4,
            capacity_ah: 1.8,
            r_cell: 0.0045,
            u0: [4.2, -0.1102178, 0.0103368, -4.3778e-4],
            thrust_a: -0.099478,
            thrust_b: 2.638588,
            v_nom: 15.5,
            k_power: 11.0,
        },
    }
}

/// Split-S track of the CPC paper, gates numbered from 0.
pub fn split_s(passes: usize) -> Track {
    let g = |x: Real, y: Real, z: Real, deg: Real| Gate {
        p: [x, y, z],
        yaw: deg.to_radians(),
        pitch: 0.0,
        shape: GateShape::Rect { w: 2.4, h: 2.4 },
        margin: 0.25,
    };
    let gates = vec![
        g(-1.1, -1.6, 3.6, 0.0),
        g(9.2, 6.6, 1.0, -20.0),
        g(9.2, -4.0, 1.2, -130.0),
        g(-4.5, -6.0, 3.5, 180.0),
        g(-4.5, -6.0, 0.8, 0.0),
        g(4.75, -0.9, 1.2, 70.0),
        g(-2.8, 6.8, 1.2, 200.0),
    ];
    Track {
        name: "split-s".into(),
        start_p: [-5.0, 4.5, 1.2],
        start_yaw: 0.0,
        order: (0..passes).map(|i| i % 7).collect(),
        gates,
        z_min: 0.3,
        end: None,
    }
}
