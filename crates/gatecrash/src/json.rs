use crate::model::{alloc, hover};
use crate::types::*;
use serde::de::{Error as _, IgnoredAny};
use serde::{Deserialize, Serialize};
use serde_json::{to_value, Map, Value};
use std::slice::from_ref;

pub use serde_json::Error;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Start {
    p: [Real; 3],
    #[serde(default)]
    yaw: Real,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TrackDoc<G> {
    #[serde(default)]
    name: String,
    #[serde(default, rename = "source", skip_serializing)]
    _source: IgnoredAny,
    start: Start,
    #[serde(default = "z_min")]
    z_min: Real,
    gates: Vec<G>,
    order: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    end: Option<End>,
}

fn z_min() -> Real {
    0.3
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Rect,
    Ball,
}

/// A gate as it is written down, see `gate_of` for what is left out.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateDoc {
    pub p: [Real; 3],
    #[serde(default)]
    pub yaw: Real,
    #[serde(default)]
    pub pitch: Real,
    pub shape: Option<Kind>,
    pub w: Option<Real>,
    pub h: Option<Real>,
    pub r: Option<Real>,
    pub margin: Option<Real>,
}

/// m, width and height of an opening and the margin on every side
const SIDE: Real = 2.4;
const MARGIN: Real = 0.25;
const NEEDED: [&str; 6] = ["mass", "inertia", "rotor_xy", "kappa", "f_max", "omega_max"];
/// kg per kg, beyond it the thrust was given in grams
const MOST_LIFT: Real = 100.0;
const FULL_TURN: Real = 6.3;

fn show(a: &[Real]) -> String {
    if let [a] = a {
        a.to_string()
    } else {
        format!("{a:?}")
    }
}

/// 1 for rotors on a cross, 0 if one of thrust, roll, pitch and yaw always comes with another.
fn independence(v: &Vehicle) -> Real {
    let (mut g, mut all) = (alloc(v), 1.0);
    let size = |g: &[Real; 16], i: usize| g[4 * i..][..4].iter().map(|a| a * a).sum::<Real>().sqrt();
    for i in 0..4 {
        let before = size(&g, i);
        for j in 0..i {
            let part: Real = (0..4).map(|k| g[4 * i + k] * g[4 * j + k]).sum();
            (0..4).for_each(|k| g[4 * i + k] -= part * g[4 * j + k]);
        }
        let left = size(&g, i);
        g[4 * i..][..4].iter_mut().for_each(|a| *a /= left);
        all *= left / before;
    }
    all
}

/// Why it cannot fly.
fn flaw(v: &Vehicle) -> Option<String> {
    let above: [(&str, &[Real]); 6] = [
        ("mass", from_ref(&v.mass)),
        ("inertia", &v.inertia),
        ("kappa", from_ref(&v.kappa)),
        ("f_max", from_ref(&v.f_max)),
        ("omega_max", &v.omega_max),
        ("k_f", from_ref(&v.k_f)),
    ];
    if let Some((name, a)) = above.iter().find(|p| !p.1.iter().all(|a| *a > 0.0)) {
        return Some(format!("{name} has to be positive, is {}", show(a)));
    }
    let least: [(&str, &[Real]); 5] = [
        ("f_min", from_ref(&v.f_min)),
        ("motor_tau", from_ref(&v.motor_tau)),
        ("drag", &v.drag),
        ("v_pitch", from_ref(&v.v_pitch)),
        ("radius", from_ref(&v.radius)),
    ];
    if let Some((name, a)) = least.iter().find(|p| !p.1.iter().all(|a| *a >= 0.0)) {
        return Some(format!("{name} cannot be negative, is {}", show(a)));
    }
    let Vehicle { mass, rotor_xy, spin, f_max, .. } = v;
    if spin.iter().any(|s| s.abs() != 1.0) {
        return Some(format!("spin has to be 1 or -1 for every rotor, is {spin:?}"));
    }
    let arms = rotor_xy.map(|[x, y]| x.hypot(y));
    if arms.contains(&0.0) {
        return Some(format!("rotor_xy: a rotor sits on the centre of mass, {rotor_xy:?}"));
    }
    let apart = independence(v) > 0.05;
    if !apart {
        return Some(format!(
            "spin {spin:.0?} does not belong to rotor_xy {rotor_xy:.3?}: rotors across from each other have to turn the \
             same way and neighbours against each other, or yaw comes with roll or pitch"
        ));
    }
    let b = &v.battery;
    if b.enabled && !(b.k_power > 0.0 && b.capacity_ah > 0.0) {
        let (k, c) = (b.k_power, b.capacity_ah);
        return Some(format!("battery: enabled it needs k_power and capacity_ah above 0, they are {k} and {c}"));
    }
    let lift = 4.0 * f_max / G;
    if lift <= *mass {
        return Some(format!("cannot hover: 4 x {f_max} N lift {lift:.2} kg, mass is {mass} kg"));
    }
    if lift > MOST_LIFT * mass {
        return Some(format!("f_max is in N: 4 x {f_max} N lift {lift:.0} kg, mass is {mass} kg"));
    }
    let x = hover(v, [0.0; 3], 0.0);
    if x[F..].iter().any(|f| f < &v.f_min || f > f_max) {
        return Some(format!("cannot hover: that takes {:.2?} N, f_min is {} N, f_max {f_max} N", &x[F..], v.f_min));
    }
    let arm = arms.into_iter().fold(0.0, Real::max);
    let swing = |i: &Real| (i / mass).sqrt();
    v.inertia.iter().find(|i| !(0.05 * arm..4.0 * arm).contains(&swing(i))).map(|i| {
        let at = swing(i);
        format!("inertia is in kg m2: {i} means {mass} kg at {at:.3} m from the axis, the rotors sit at {arm:.3} m")
    })
}

fn known<'a>(what: &str, mut given: impl Iterator<Item = &'a String>, usual: &Value) -> Result<(), Error> {
    match given.find(|k| usual.get(k.as_str()).is_none()) {
        Some(k) => {
            let names: Vec<&str> = usual.as_object().into_iter().flat_map(Map::keys).map(String::as_str).collect();
            Err(Error::custom(format!("a {what} has no {k}, there are {}", names.join(", "))))
        }
        None => Ok(()),
    }
}

/// Names nobody reads are refused, `source` is free text.
pub fn vehicle(text: &str) -> Result<Vehicle, Error> {
    let mut doc: Map<String, Value> = serde_json::from_str(text)?;
    doc.remove("source");
    let usual = to_value(Vehicle::default())?;
    known("vehicle", doc.keys(), &usual)?;
    let battery = doc.get("battery").and_then(Value::as_object);
    known("battery", battery.into_iter().flat_map(Map::keys), &usual["battery"])?;
    let missing: Vec<&str> = NEEDED.into_iter().filter(|k| !doc.contains_key(*k)).collect();
    if !missing.is_empty() {
        return Err(Error::custom(format!("not given: {}", missing.join(", "))));
    }
    for (name, value) in &doc {
        let alone = Map::from_iter([(name.clone(), value.clone())]);
        if let Err(e) = Vehicle::deserialize(Value::Object(alone)) {
            return Err(Error::custom(format!("{name}: {e}")));
        }
    }
    let v = Vehicle::deserialize(Value::Object(doc))?;
    flaw(&v).map_or(Ok(v), |e| Err(Error::custom(e)))
}

pub fn vehicle_text(v: &Vehicle) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}

pub fn gate(text: &str) -> Result<Gate, Error> {
    gate_of(serde_json::from_str(text)?)
}

/// With `r` a waypoint, else an opening of 2.4 m x 2.4 m. The margin is r / 3 or 0.25 m if nothing is said.
pub fn gate_of(d: GateDoc) -> Result<Gate, Error> {
    let fail = |s: String| Err(Error::custom(s));
    if d.r.is_some() && d.w.or(d.h).is_some() {
        return fail("r makes a waypoint, it has no w and h".into());
    }
    if d.shape.is_some_and(|s| (s == Kind::Ball) != d.r.is_some()) {
        return fail("a ball has r, a rect has w and h".into());
    }
    let (w, h) = (d.w.unwrap_or(SIDE), d.h.unwrap_or(SIDE));
    let (shape, half, size, usual) = match d.r {
        Some(r) => (GateShape::Ball { r }, r, format!("a ball of {r} m"), r / 3.0),
        None => (GateShape::Rect { w, h }, 0.5 * w.min(h), format!("{w} x {h} m"), MARGIN),
    };
    let margin = d.margin.unwrap_or(usual);
    if !(half > 0.0 && (w + h + half).is_finite()) {
        return fail(format!("there is no way through {size}"));
    }
    if margin >= half {
        return fail(format!("a margin of {margin} m on every side leaves nothing of {size}"));
    }
    if !(0.0..half).contains(&margin) {
        return fail(format!("margin has to be 0 or more, is {margin}"));
    }
    let g = Gate { p: d.p, yaw: d.yaw, pitch: d.pitch, shape, margin };
    check_angles(&g).map(|()| g)
}

/// Refuses angles that can only be degrees.
pub fn check_angles(g: &Gate) -> Result<(), Error> {
    match [("yaw", g.yaw), ("pitch", g.pitch)].iter().find(|a| !(-FULL_TURN..FULL_TURN).contains(&a.1)) {
        Some((name, a)) => Err(Error::custom(format!("{name} is in radians, {a} is more than a full turn"))),
        None => Ok(()),
    }
}

/// Without `order` every gate once, in the order of the list.
pub fn track(text: &str) -> Result<Track, Error> {
    let d: TrackDoc<GateDoc> = serde_json::from_str(text)?;
    let n = d.gates.len();
    if n == 0 {
        return Err(Error::custom("a track needs a gate"));
    }
    let named = |(i, g): (usize, GateDoc)| gate_of(g).map_err(|e| Error::custom(format!("gate {i}: {e}")));
    let gates = d.gates.into_iter().enumerate().map(named).collect::<Result<_, _>>()?;
    let order = d.order.unwrap_or_else(|| (0..n).collect());
    if let Some(i) = order.iter().find(|i| **i >= n) {
        return Err(Error::custom(format!("order has gate {i}, the last of the {n} gates is {}", n - 1)));
    }
    if order.is_empty() {
        return Err(Error::custom("order is empty"));
    }
    Ok(Track { name: d.name, start_p: d.start.p, start_yaw: d.start.yaw, gates, order, z_min: d.z_min, end: d.end })
}

pub fn track_text(t: &Track) -> String {
    let doc = TrackDoc {
        name: t.name.clone(),
        _source: IgnoredAny,
        start: Start { p: t.start_p, yaw: t.start_yaw },
        z_min: t.z_min,
        gates: t.gates.clone(),
        order: Some(t.order.clone()),
        end: t.end,
    };
    serde_json::to_string_pretty(&doc).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::gate_rot;
    use crate::presets;

    macro_rules! data {
        ($f:literal) => {
            include_str!(concat!("../../../data/", $f))
        };
    }

    #[test]
    fn files_match_the_presets() {
        assert_eq!(vehicle(data!("vehicles/kingfisher.json")).unwrap(), presets::kingfisher());
        let (file, preset) = (track(data!("tracks/split-s.json")).unwrap(), presets::split_s(8));
        assert_eq!((file.start_p, &file.order), (preset.start_p, &preset.order));
        for (a, b) in file.gates.iter().zip(&preset.gates) {
            assert_eq!((a.p, a.shape, a.margin), (b.p, b.shape, b.margin));
            for (x, y) in gate_rot(a.yaw, a.pitch).iter().zip(gate_rot(b.yaw, b.pitch)) {
                assert!((x - y).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn every_track_loads_and_comes_back() {
        for text in [
            data!("tracks/split-s-19wp.json"),
            data!("tracks/split-s-19g.json"),
            data!("tracks/figure8.json"),
            data!("tracks/oval.json"),
            data!("tracks/alphapilot.json"),
        ] {
            let t = track(text).unwrap();
            assert!(t.order.len() > 3);
            assert_eq!(track(&track_text(&t)).unwrap(), t);
        }
        let v = presets::kingfisher();
        assert_eq!(vehicle(&vehicle_text(&v)).unwrap(), v);
    }

    #[test]
    fn what_is_wrong_with_a_vehicle() {
        let good = r#"{"mass":0.7,"inertia":[2e-3,2e-3,4e-3],"kappa":0.02,"omega_max":[9,9,3],"f_max":9,
            "rotor_xy":[[0.1,-0.1],[-0.1,0.1],[-0.1,-0.1],[0.1,0.1]]}"#;
        assert!(vehicle(good).is_ok());
        for (from, to, says) in [
            (r#","f_max":9"#, "", "not given: f_max"),
            (r#""mass":0.7"#, r#""mass":0"#, "mass has to be positive, is 0"),
            ("[2e-3,2e-3,4e-3]", "[2e-3,2e-3]", "inertia: invalid length 2"),
            ("[2e-3,2e-3,4e-3]", "[2e-3,-1,4e-3]", "inertia has to be positive, is [0.002, -1.0, 0.004]"),
            ("[2e-3,2e-3,4e-3]", "[2,2,4]", "inertia is in kg m2: 2 means 0.7 kg at 1.690 m"),
            (r#""f_max":9"#, r#""f_max":1"#, "cannot hover: 4 x 1 N lift 0.41 kg, mass is 0.7 kg"),
            (r#""f_max":9"#, r#""f_max":900"#, "f_max is in N: 4 x 900 N lift 367 kg"),
            (r#""f_max":9"#, r#""f_max":9,"v_pitch":-1"#, "v_pitch cannot be negative, is -1"),
            (r#""f_max":9"#, r#""f_max":9,"spin":[1,1,1,2]"#, "spin has to be 1 or -1"),
            (r#""f_max":9"#, r#""f_max":9,"spin":[-1,1,1,-1]"#, "spin [-1, 1, 1, -1] does not belong"),
            (r#""f_max":9"#, r#""f_max":9,"battery":{"enabled":true}"#, "battery: enabled it needs k_power"),
            (r#""f_max":9"#, r#""f_max":9,"battery":{"volts":16}"#, "a battery has no volts, there are capacity_ah"),
            (r#""f_max":9"#, r#""f_max":9,"battery":16"#, "battery: invalid type: integer `16`"),
            (r#""f_max":9"#, r#""f_max":9,"v_pich":45"#, "a vehicle has no v_pich, there are battery, drag"),
            ("[0.1,-0.1]", "[0,0]", "a rotor sits on the centre of mass"),
            ("[-0.1,0.1],[-0.1,-0.1],[0.1,0.1]", "[0.3,0.1],[0.3,-0.1],[0.1,0.1]", "cannot hover: that takes"),
        ] {
            assert!(good.contains(from));
            let e = vehicle(&good.replace(from, to)).unwrap_err().to_string();
            assert!(e.contains(says), "{e}");
        }
    }

    #[test]
    fn what_is_wrong_with_a_track() {
        let good = r#"{"start":{"p":[0,0,1]},"gates":[{"p":[4,0,1],"yaw":0,"shape":"ball","r":0.3}]}"#;
        let t = track(good).unwrap();
        assert_eq!((&t.order[..], t.z_min, t.gates[0].margin), (&[0][..], 0.3, 0.3 / 3.0));
        let plain = gate(r#"{"p":[4,0,1]}"#).unwrap();
        assert_eq!((plain.shape, plain.margin), (GateShape::Rect { w: 2.4, h: 2.4 }, 0.25));
        for (from, to, says) in [
            (r#"{"p":[4,0,1],"yaw":0,"shape":"ball","r":0.3}"#, "", "a track needs a gate"),
            (r#""yaw":0"#, r#""yaw":90"#, "gate 0: yaw is in radians, 90 is more than a full turn"),
            (r#"}]"#, r#"}],"order":[0,1]"#, "order has gate 1, the last of the 1 gates is 0"),
            (r#"}]"#, r#"}],"order":[]"#, "order is empty"),
            (r#"}]"#, r#"}],"ordr":[0]"#, "unknown field `ordr`, expected one of"),
            (r#""r":0.3"#, r#""r":0.3,"marign":0"#, "unknown field `marign`"),
            (r#""r":0.3"#, r#""r":0.3,"margin":0.4"#, "gate 0: a margin of 0.4 m on every side leaves nothing"),
            (r#""r":0.3"#, r#""w":1"#, "gate 0: a ball has r, a rect has w and h"),
            (r#""r":0.3"#, r#""r":-1"#, "gate 0: there is no way through a ball of -1 m"),
            (r#"[0,0,1]"#, r#"[0,0,1],"jaw":1"#, "unknown field `jaw`, expected `p` or `yaw`"),
        ] {
            assert!(good.contains(from));
            let e = track(&good.replace(from, to)).unwrap_err().to_string();
            assert!(e.contains(says), "{e}");
        }
    }
}
