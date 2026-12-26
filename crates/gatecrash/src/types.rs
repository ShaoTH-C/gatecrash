#[cfg(not(feature = "f32"))]
pub type Real = f64;
#[cfg(feature = "f32")]
pub type Real = f32;

pub const NX: usize = 17;
pub const NE: usize = 16;
pub const NU: usize = 4;
/// error state, step length, input
pub const NZ: usize = NE + 1 + NU;
pub const G: Real = 9.8066;

pub const P: usize = 0;
pub const V: usize = 3;
pub const Q: usize = 6;
pub const W: usize = 10;
pub const F: usize = 13;

pub const EP: usize = 0;
pub const EV: usize = 3;
pub const ETH: usize = 6;
pub const EW: usize = 9;
pub const EF: usize = 12;

/// SI units. Rotor order front-right, back-left, back-right, front-left.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json", derive(serde::Deserialize, serde::Serialize), serde(default))]
pub struct Vehicle {
    pub name: String,
    pub mass: Real,
    pub inertia: [Real; 3],
    pub rotor_xy: [[Real; 2]; 4],
    pub spin: [Real; 4],
    /// torque per thrust, m
    pub kappa: Real,
    /// static thrust per rotor, N, at `battery.v_nom`
    pub f_min: Real,
    pub f_max: Real,
    pub omega_max: [Real; 3],
    /// 0 = thrust follows the command at once
    pub motor_tau: Real,
    /// N s^2, f = k_f * speed^2
    pub k_f: Real,
    /// 1/s, body axes, divided by mass
    pub drag: [Real; 3],
    /// axial speed at which the thrust is gone, m/s, 0 = off
    pub v_pitch: Real,
    pub radius: Real,
    pub battery: Battery,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json", derive(serde::Deserialize, serde::Serialize), serde(default))]
pub struct Battery {
    pub enabled: bool,
    pub cells: u32,
    pub capacity_ah: Real,
    /// ohm per cell
    pub r_cell: Real,
    /// open-circuit volts per cell, cubic in the energy drawn, kJ per Ah and cell
    pub u0: [Real; 4],
    /// commanded thrust is multiplied by (a V + b), 1/V and 1
    pub thrust_a: Real,
    pub thrust_b: Real,
    /// pack volts at which `f_max` holds
    pub v_nom: Real,
    /// W per N^1.5
    pub k_power: Real,
}

/// Ideal where nothing is given: no lag, no drag, a battery that never sags. The first six numbers have to be set.
impl Default for Vehicle {
    fn default() -> Self {
        Vehicle {
            name: String::new(),
            mass: 0.0,
            inertia: [0.0; 3],
            rotor_xy: [[0.0; 2]; 4],
            kappa: 0.0,
            f_max: 0.0,
            omega_max: [0.0; 3],
            spin: [-1.0, -1.0, 1.0, 1.0],
            f_min: 0.0,
            motor_tau: 0.0,
            k_f: 1.5e-6,
            drag: [0.0; 3],
            v_pitch: 0.0,
            radius: 0.2,
            battery: Battery::default(),
        }
    }
}

impl Default for Battery {
    fn default() -> Self {
        Battery {
            enabled: false,
            cells: 4,
            capacity_ah: 1.5,
            r_cell: 0.0,
            u0: [4.0, 0.0, 0.0, 0.0],
            thrust_a: 0.0,
            thrust_b: 1.0,
            v_nom: 16.0,
            k_power: 0.0,
        }
    }
}

/// m, width of the frame around an opening
pub const RIM: Real = 0.15;

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "json",
    derive(serde::Deserialize, serde::Serialize),
    serde(tag = "shape", rename_all = "lowercase")
)]
pub enum GateShape {
    Rect { w: Real, h: Real },
    Ball { r: Real },
}

/// Gate frame: x pass direction, y left, z up. R = Rz(yaw) Ry(pitch).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json", derive(serde::Deserialize, serde::Serialize))]
pub struct Gate {
    pub p: [Real; 3],
    pub yaw: Real,
    #[cfg_attr(feature = "json", serde(default))]
    pub pitch: Real,
    #[cfg_attr(feature = "json", serde(flatten))]
    pub shape: GateShape,
    /// per side, m
    #[cfg_attr(feature = "json", serde(default))]
    pub margin: Real,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub name: String,
    pub start_p: [Real; 3],
    pub start_yaw: Real,
    pub gates: Vec<Gate>,
    /// gate index per pass
    pub order: Vec<usize>,
    pub z_min: Real,
    /// where the clock stops instead of at the last gate
    pub end: Option<End>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "json", derive(serde::Deserialize, serde::Serialize))]
pub struct End {
    pub p: [Real; 3],
    #[cfg_attr(feature = "json", serde(default))]
    pub yaw: Real,
    /// tolerance, m, with `rest` also m/s, rad and rad/s
    pub r: Real,
    /// hover there instead of flying by
    pub rest: bool,
}

/// What the control model is told about the world, constant over one solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Env {
    pub wind: [Real; 3],
    pub d_acc: [Real; 3],
    pub eta: [Real; 4],
    /// already scaled by the pack voltage
    pub f_max: [Real; 4],
}

/// Still air and whole rotors, without a limit of their own.
impl Default for Env {
    fn default() -> Self {
        Env { wind: [0.0; 3], d_acc: [0.0; 3], eta: [1.0; 4], f_max: [Real::INFINITY; 4] }
    }
}

impl Env {
    pub fn nominal(v: &Vehicle) -> Self {
        Env { f_max: [v.f_max; 4], ..Default::default() }
    }
}

/// `x[F..]` holds the measured static rotor thrusts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Est {
    pub t: Real,
    pub x: [Real; NX],
    pub volt: Real,
}

/// xoshiro256++
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
    spare: Option<Real>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut a = z;
            a = (a ^ (a >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            a = (a ^ (a >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            a ^ (a >> 31)
        };
        Rng { s: [next(), next(), next(), next()], spare: None }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// [0, 1)
    pub fn uniform(&mut self) -> Real {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) as Real
    }

    pub fn range(&mut self, lo: Real, hi: Real) -> Real {
        lo + (hi - lo) * self.uniform()
    }

    pub fn normal(&mut self) -> Real {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        let a = 2.0 * core::f64::consts::PI as Real * self.uniform();
        self.spare = Some(r * a.sin());
        r * a.cos()
    }

    pub fn normal3(&mut self) -> [Real; 3] {
        [self.normal(), self.normal(), self.normal()]
    }
}
