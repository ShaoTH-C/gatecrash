use super::data::known;
use super::frames::{close, keep, Detour, Line, Near};
use super::guess::{node_count, spline, FEWEST};
use super::ipm::{Cut, Ipm, Outcome, MU_END};
use super::ocp::{Aim, Ocp};
use super::{Plan, PlanCfg};
use crate::math::*;
use crate::types::*;
use core::f64::consts::PI;

const MU_START: Real = 1e-3;
/// barrier while a gate moves, and where it goes when steps get cut short
const MU_DRAG: Real = 3e-5;
const MU_LOOSE: Real = 1e-4;
const CUT: Real = 0.5;
const CAUGHT: Real = 0.1;
const FULL: Real = 0.8;
const SLACK: Real = 0.1;
/// m and rad per iteration for a gate that jumps, a long way takes STRIDES at most
const STRIDE: Real = 0.5;
const SWING: Real = 0.25;
const STRIDES: Real = 12.0;
const FAR: Real = 1.0;
const STARTS: u32 = 3;
/// `eps_side` until the line stands, without it a cold start turns the nose anywhere
const SIDE: Real = 1e-4;
const FLAT: u32 = 12;
const HOLD: Real = 1e-3;
/// a flown line takes about this much less time than the spline it came from
const SHRINK: Real = 1.5;
/// iterations without progress before a cold start gets more stages, before it gives up, before a detour does
const STALLED: u32 = 5;
const PATIENCE: u32 = 25;
const TRIED: u32 = 10;
/// iterations for a released line before a fresh one has to do
const RELEASED: u32 = 60;
/// all in m from here on. A detour goes when the line stays this far beside it
const CLEAR: Real = 0.3;
/// gaps are settled to the first, more than the second missing is no line
const TIGHT: Real = 2e-3;
const SHORT: Real = 5e-3;
/// what the bend of the line may take from a gap, more than that needs a detour
const BENT: Real = 0.05;
const MORE: Real = 0.4;
const SAME: Real = 1.0;
/// how far ahead a detour goes in while a gate moves
const EARLY: Real = 0.25;
const IN_A_ROW: u32 = 5;
const ROUNDS: u32 = 12;
/// s between two nodes that stand somewhere, and how far a detour goes along the line per iteration of a drag
const APART: Real = 0.02;
const PULL: Real = 2e-3;
/// s a line has to be faster than a fresh plan to stay
const LAP: Real = 1e-3;

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
enum Phase {
    Cold,
    Drag,
    Settle,
    Done,
    /// out of iterations with a line that can be flown
    Short,
    Failed,
}

#[derive(Clone, Debug)]
enum Leg {
    /// gate, extra gap for the bend of the line
    Pass(usize, Real),
    End(End),
    Past(Detour),
}

/// Plans a line through the gates and keeps it while gates are moved. `iterate` does the work, a few steps per call.
#[derive(Clone)]
pub struct Planner {
    v: Vehicle,
    track: Track,
    env: Env,
    cfg: PlanCfg,
    legs: Vec<Leg>,
    goal: Vec<Aim>,
    /// on their way to `track.gates`
    near: Vec<Gate>,
    ipm: Ipm,
    phase: Phase,
    travel: Real,
    reach: Real,
    good: bool,
    fits: bool,
    taken: bool,
    at_rest: bool,
    blocked: Option<usize>,
    hit: Option<usize>,
    rounds: u32,
    starts: u32,
    stuck: u32,
    spent: u32,
    idle: u32,
    late: u32,
    best: Real,
    plan: Plan,
    /// `plan` could be flown when it was made
    flies: bool,
    next: Plan,
    /// the plan from a cold start that a release asks for
    fresh: Option<Box<Planner>>,
}

impl Leg {
    fn more(&self) -> Real {
        match self {
            Leg::Pass(_, more) => *more,
            Leg::Past(d) => d.more,
            Leg::End(_) => 0.0,
        }
    }

    fn widen(&mut self, to: Real) {
        match self {
            Leg::Pass(_, more) => *more = to,
            Leg::Past(d) => d.more = to,
            Leg::End(_) => {}
        }
    }
}

fn passes(track: &Track) -> Vec<Leg> {
    track.order.iter().map(|&i| Leg::Pass(i, 0.0)).chain(track.end.map(Leg::End)).collect()
}

fn aims(v: &Vehicle, env: &Env, gates: &[Gate], legs: &[Leg]) -> Vec<Aim> {
    let aim = |leg: &Leg| match leg {
        Leg::Pass(i, more) => Aim::gate(v, &gates[*i], *more),
        Leg::End(e) => Aim::end(v, env, e),
        Leg::Past(d) => d.aim(v, &gates[d.gate]),
    };
    legs.iter().map(aim).collect()
}

fn first(cfg: &PlanCfg, starts: u32) -> PlanCfg {
    let nodes_per_s = cfg.nodes_per_s * (0.5 + 0.5 * starts as Real);
    PlanCfg { nodes_per_s, eps_side: cfg.eps_side.max(SIDE), ..*cfg }
}

fn cold(v: &Vehicle, track: &Track, env: &Env, cfg: &PlanCfg, legs: &[Leg], mu: Real) -> Ipm {
    let spot = |leg: &Leg| match leg {
        Leg::Pass(i, _) => track.gates[*i].p,
        Leg::End(e) => e.p,
        Leg::Past(d) => d.spot(v, &track.gates[d.gate]),
    };
    let aims = aims(v, env, &track.gates, legs);
    let axis = |(leg, aim): (&Leg, &Aim)| if let Leg::Pass(..) = leg { aim.normal() } else { [0.0; 3] };
    let via: Vec<_> = legs.iter().zip(&aims).map(|a| (spot(a.0), axis(a))).collect();
    let t = spline(v, track, &via, env, cfg);
    let o = Ocp::new(v, env, cfg, track.z_min, aims, &t.nodes);
    Ipm::new(o, t, mu, SLACK)
}

fn line(ipm: &Ipm) -> Line<'_> {
    let mut t = Vec::new();
    ipm.times(&mut t);
    Line { t, x: &ipm.traj().x }
}

fn apart(line: &Line, n: &Near, a: Real, b: Real) -> Option<Near> {
    if b - a < 2.0 * APART {
        return None;
    }
    let at = n.at.max(a + APART).min(b - APART);
    let (p, v) = line.look(at);
    Some(Near { at, p, v, ..*n })
}

fn toward(from: &Gate, to: &Gate) -> (Gate, Real) {
    let d = [to.p[0] - from.p[0], to.p[1] - from.p[1], to.p[2] - from.p[2]];
    let turn = |a: Real, b: Real| {
        let full = 2.0 * PI as Real;
        let t = (b - a) % full;
        t - full * (t / full).round()
    };
    let (yaw, pitch) = (turn(from.yaw, to.yaw), turn(from.pitch, to.pitch));
    let way = norm(&d);
    let angle = yaw.abs().max(pitch.abs());
    let steps = (way / STRIDE).min(STRIDES).max(angle / SWING);
    if steps <= 1.0 {
        return (to.clone(), way + angle);
    }
    let w = 1.0 / steps;
    let p = [from.p[0] + w * d[0], from.p[1] + w * d[1], from.p[2] + w * d[2]];
    (Gate { p, yaw: from.yaw + w * yaw, pitch: from.pitch + w * pitch, ..to.clone() }, w * (way + angle))
}

fn limited(v: &Vehicle, env: &Env) -> Env {
    Env { f_max: env.f_max.map(|f| if f == Real::INFINITY { v.f_max } else { f }), ..*env }
}

impl Planner {
    pub fn new(v: &Vehicle, track: &Track, env: &Env, cfg: PlanCfg) -> Self {
        let mut track = track.clone();
        track.order.retain(|&i| i < track.gates.len());
        if track.order.is_empty() && track.end.is_none() {
            track.end = Some(End { p: track.start_p, yaw: track.start_yaw, r: 0.1, rest: true });
        }
        let legs = passes(&track);
        let env = limited(v, env);
        let mut p = Planner {
            v: v.clone(),
            env,
            cfg,
            goal: aims(v, &env, &track.gates, &legs),
            near: track.gates.clone(),
            ipm: cold(v, &track, &env, &first(&cfg, 1), &legs, MU_START),
            track,
            legs,
            phase: Phase::Cold,
            travel: 0.0,
            reach: 1.0,
            good: false,
            fits: false,
            taken: false,
            at_rest: false,
            blocked: None,
            hit: None,
            rounds: 0,
            starts: 1,
            stuck: 0,
            spent: 0,
            idle: 0,
            late: 0,
            best: Real::INFINITY,
            plan: Plan::default(),
            flies: false,
            next: Plan::default(),
            fresh: None,
        };
        p.look();
        p.publish();
        p
    }

    /// The last line that can be flown. `violation` and `gap` are against the gates as they are now, `env` is what it
    /// was made for.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn iterate(&mut self, n: u32) -> &Plan {
        for _ in 0..n {
            if self.at_rest || self.blocked.is_some() {
                break;
            }
            if self.phase < Phase::Done {
                self.advance();
            } else if !self.compare() {
                break;
            }
        }
        self.publish();
        &self.plan
    }

    /// a cold start for the gates as they are now
    fn again(&self) -> Box<Planner> {
        let mut fresh = Box::new(Planner { fresh: None, ..self.clone() });
        fresh.legs = passes(&self.track);
        fresh.restart(1);
        fresh
    }

    fn take_over(&mut self, other: Planner) {
        let (plan, next) = (core::mem::take(&mut self.plan), core::mem::take(&mut self.next));
        *self = Planner { plan, next, flies: self.flies, ..other };
    }

    /// One iteration for the fresh plan. It takes the place of the line unless that is faster.
    fn compare(&mut self) -> bool {
        let Some(mut fresh) = self.fresh.take() else { return false };
        fresh.advance();
        let done = self.phase == Phase::Done;
        self.plan.iters += !done as u32;
        if fresh.phase < Phase::Done {
            self.fresh = Some(fresh);
        } else if fresh.phase == Phase::Done && !(done && self.total() < fresh.total() - LAP) {
            self.take_over(*fresh);
        }
        true
    }

    fn total(&self) -> Real {
        self.ipm.o.total(&self.ipm.traj().h)
    }

    /// The line follows during the next iterations. Call `release` when the gate stays where it is.
    pub fn move_gate(&mut self, i: usize, g: &Gate) {
        let known = |a: &Gate| (a.p.iter().sum::<Real>() + a.yaw + a.pitch + a.margin).is_finite();
        if i >= self.track.gates.len() || !known(g) {
            return;
        }
        let other = core::mem::discriminant(&g.shape) != core::mem::discriminant(&self.near[i].shape);
        self.track.gates[i] = g.clone();
        self.look();
        self.change();
        if other || self.phase == Phase::Failed {
            self.legs = passes(&self.track);
            self.restart(1);
        } else if self.phase != Phase::Cold {
            self.phase = Phase::Drag;
        }
        self.goal = aims(&self.v, &self.env, &self.track.gates, &self.legs);
    }

    /// Other wind, rotors or limits, the line follows like behind a gate that moves.
    pub fn set_env(&mut self, env: &Env) {
        let env = limited(&self.v, env);
        if !known(&env) || env == self.env {
            return;
        }
        self.env = env;
        self.change();
        if self.phase == Phase::Failed {
            self.legs = passes(&self.track);
            self.restart(1);
        } else if self.phase != Phase::Cold {
            self.phase = Phase::Drag;
        }
    }

    /// The gates stay where they are now. The line converges within a few iterations, after that `iterate` makes a
    /// fresh plan, not counted in `iters`, and takes it unless the line is faster.
    pub fn release(&mut self) {
        if self.phase == Phase::Drag {
            self.phase = Phase::Settle;
            self.change();
            let fresh = self.again();
            self.straighten();
            self.fresh = Some(fresh);
        }
    }

    fn look(&mut self) {
        let shut = |i: &&usize| !Aim::gate(&self.v, &self.track.gates[**i], 0.0).open(self.track.z_min);
        self.blocked = self.track.order.iter().find(shut).copied();
    }

    fn change(&mut self) {
        self.at_rest = false;
        self.stuck = 0;
        self.spent = 0;
        if self.phase != Phase::Drag {
            self.idle = 0;
        }
        self.fresh = None;
        self.late = 0;
        self.rounds = 0;
        self.best = Real::INFINITY;
    }

    fn restart(&mut self, starts: u32) {
        self.legs.iter_mut().for_each(|leg| leg.widen(0.0));
        self.starts = starts;
        let mu = MU_START * (3 * starts - 2) as Real;
        self.ipm = cold(&self.v, &self.track, &self.env, &first(&self.cfg, starts), &self.legs, mu);
        self.goal = aims(&self.v, &self.env, &self.track.gates, &self.legs);
        self.near = self.track.gates.clone();
        self.reach = 1.0;
        self.hit = None;
        self.phase = Phase::Cold;
        self.stuck = 0;
        self.idle = 0;
        self.late = 0;
        self.best = Real::INFINITY;
    }

    fn there(&self) -> bool {
        self.near == self.track.gates && self.ipm.o.env == self.env
    }

    fn follow(&mut self) {
        let there = self.there();
        let mut mu = self.ipm.mu;
        if self.phase != Phase::Cold {
            if self.reach < CUT && !self.good {
                let caught = self.reach < CAUGHT && self.new_way();
                mu = (4.0 * mu).min(if caught { MU_START } else { MU_LOOSE.max(mu) });
            } else if self.phase == Phase::Drag || !there {
                mu = if self.reach > FULL { 0.25 * mu } else { mu }.max(MU_DRAG);
            }
        }
        let free = self.phase == Phase::Drag || !there;
        if !free && mu <= self.ipm.mu {
            self.ipm.mu = mu;
            return;
        }
        let mut most: Real = 0.0;
        for (near, to) in self.near.iter_mut().zip(&self.track.gates) {
            let (g, d) = toward(near, to);
            *near = g;
            most = most.max(d);
        }
        self.travel += most;
        if free {
            self.slide();
        }
        self.ipm.retarget(&aims(&self.v, &self.env, &self.near, &self.legs), &self.env, mu);
    }

    fn new_way(&self) -> bool {
        self.phase == Phase::Settle && self.rounds > 0
    }

    /// While a gate moves the detours stay with the line, next to their frame if that is between their neighbours.
    fn slide(&mut self) {
        let beside = |leg: &Leg| matches!(leg, Leg::Past(d) if !d.through());
        if !self.legs.iter().any(beside) {
            return;
        }
        let most = if self.phase == Phase::Drag { PULL } else { 1.0 };
        let least = 2.0 * self.cfg.h_min;
        let room = |span: Real, n: usize| (0.25 * span).min(span - least * n as Real).clamp(0.0, most);
        let line = line(&self.ipm);
        let near = close(&line, &self.near, |g| keep(&self.v, g) + MORE);
        let count = &self.ipm.o.count;
        let mut k = 0;
        for (j, leg) in self.legs.iter_mut().enumerate() {
            k += count[j];
            let Leg::Past(d) = leg else { continue };
            if d.through() {
                continue;
            }
            let (g, at) = (&self.near[d.gate], line.t[k]);
            d.slide(g, &line.look(at));
            let mine = near.iter().filter(|n| n.gate == d.gate && d.sees(g, n)).map(|n| n.at);
            let next = mine.min_by(|a, b| (a - at).abs().total_cmp(&(b - at).abs()));
            if let Some(to) = next {
                let back = room(at - line.t[k - count[j]], count[j]);
                let on = room(line.t[k + count[j + 1]] - at, count[j + 1]);
                d.slide(g, &line.look(to.max(at - back).min(at + on)));
            }
        }
        self.goal = aims(&self.v, &self.env, &self.track.gates, &self.legs);
    }

    fn owner(&self, leg: usize) -> Option<usize> {
        match &self.legs[leg] {
            Leg::Pass(i, _) => Some(*i),
            Leg::End(_) => None,
            Leg::Past(d) => Some(d.gate),
        }
    }

    fn counts(&self, spans: impl Iterator<Item = Real>) -> Vec<usize> {
        let past = |i: usize| matches!(self.legs[i], Leg::Past(_));
        let fewest = |i: usize| if past(i) || i > 0 && past(i - 1) { 2 } else { FEWEST };
        let per_s = first(&self.cfg, self.starts).nodes_per_s;
        spans.enumerate().map(|(i, s)| node_count(SHRINK * s, per_s, fewest(i))).collect()
    }

    /// A count of 0 stands for as many stages as the segment needs.
    fn mesh(&mut self, legs: Vec<Leg>, mut cuts: Vec<Cut>) {
        self.legs = legs;
        let counts = self.counts(cuts.iter().map(|c| c.b - c.a));
        for (c, n) in cuts.iter_mut().zip(counts) {
            c.count = if c.count == 0 { n } else { c.count };
        }
        let aims = aims(&self.v, &self.ipm.o.env, &self.near, &self.legs);
        self.ipm = self.ipm.remesh(&cuts, aims, self.ipm.mu.max(MU_DRAG));
        self.anew();
    }

    fn uncut(&self) -> Vec<Cut> {
        let mut t = Vec::new();
        self.ipm.times(&mut t);
        let mut to = 0;
        let cut = |&n: &usize| {
            to += n;
            Cut { from: to - n, to, a: t[to - n], b: t[to], count: n }
        };
        self.ipm.o.count.iter().map(cut).collect()
    }

    /// True if leg j can see to the gap here: same side of the frame, or inside the opening all the way.
    fn cares(&self, line: &Line, n: &Near, j: usize) -> bool {
        let g = &self.near[n.gate];
        let (GateShape::Rect { w, h }, true) = (g.shape, self.owner(j) == Some(n.gate)) else { return false };
        let k = self.ipm.o.count[..=j].iter().sum::<usize>();
        match &self.legs[j] {
            Leg::Past(d) if !d.through() => norm(&sub(&n.p, &line.node(k))) < SAME && d.sees(g, n),
            _ => {
                let r = gate_rot(g.yaw, g.pitch);
                let inside = |p: &V3| {
                    let d = mtv3(&r, &sub(p, &g.p));
                    d[0].abs() < w.max(h) && d[1].abs() < 0.5 * w && d[2].abs() < 0.5 * h
                };
                let at = line.stage(n.at);
                inside(&n.p) && (k.min(at + 1)..=k.max(at)).all(|k| inside(&line.node(k)))
            }
        }
    }

    fn detour(&self, i: usize, n: &Near) -> Option<Detour> {
        let same = |aim: &Aim| matches!(aim, Aim::Open { .. }) && dot(&aim.normal(), &n.v) > 0.0;
        let beside = |j: usize| self.owner(j) == Some(n.gate) && same(&self.ipm.o.aims[j]);
        let roomy = n.gap > keep(&self.v, &self.near[n.gate]) - TIGHT;
        Detour::new(&self.v, &self.near, self.track.z_min, n, roomy || beside(i) || i > 0 && beside(i - 1))
    }

    /// Wider gaps where the line bends towards a frame it passes, detours where one is in the way.
    fn avoid(&mut self) -> bool {
        let drag = self.phase == Phase::Drag;
        let early = if drag { EARLY } else { 0.0 };
        let within = |g: &Gate| if keep(&self.v, g) > 0.0 { keep(&self.v, g) + MORE } else { 0.0 };
        let (line, cuts) = (line(&self.ipm), self.uncut());
        let mut short = vec![-MORE; self.legs.len()];
        let (mut new, mut worst) = (Vec::new(), SHORT);
        self.hit = None;
        for n in close(&line, &self.near, within) {
            let lack = keep(&self.v, &self.near[n.gate]) - n.gap;
            if lack > worst {
                (worst, self.hit) = (lack, Some(n.gate));
            }
            let i = cuts.partition_point(|c| c.b <= n.at).min(cuts.len() - 1);
            let mine: Vec<usize> = (i.saturating_sub(1)..=i).filter(|&j| self.cares(&line, &n, j)).collect();
            let more = mine.iter().map(|&j| self.legs[j].more()).fold(0.0, Real::max);
            let alone = lack > TIGHT - early && mine.is_empty() || lack > TIGHT && lack + more > BENT;
            let place = apart(&line, &n, cuts[i].a, cuts[i].b).filter(|_| alone && n.at > APART);
            match place.filter(|n| self.detour(i, n).is_some()) {
                Some(n) => new.push((i, n)),
                None => mine.iter().for_each(|&j| short[j] = short[j].max(lack)),
            }
        }
        if self.rounds >= ROUNDS {
            return false;
        }
        let (mut wider, last) = (false, self.ipm.mu <= MU_END);
        for (leg, short) in self.legs.iter_mut().zip(short).filter(|_| self.taken) {
            let more = leg.more();
            let next = (more + short + 0.5 * TIGHT).clamp(0.0, MORE);
            if next > more && short > TIGHT || last && next < more - TIGHT {
                leg.widen(next);
                wider = true;
            }
        }
        let (mut legs, mut all) = (Vec::new(), Vec::new());
        let mut row = 0;
        for (i, (leg, mut c)) in self.legs.iter().zip(cuts).enumerate() {
            for (_, n) in new.iter().filter(|n| n.0 == i) {
                let node = drag.then(|| line.nearest(n.at));
                let place = match node {
                    None => apart(&line, n, c.a, c.b),
                    Some(k) if k > c.from && k < c.to => {
                        let (p, v) = line.look(line.t[k]);
                        Some(Near { at: line.t[k], p, v, ..*n })
                    }
                    _ => None,
                };
                let Some(n) = place else { continue };
                if let (Some(d), true) = (self.detour(i, &n), row < IN_A_ROW) {
                    legs.push(Leg::Past(d));
                    let (to, left, right) = node.map_or((c.to, 0, 0), |k| (k, k - c.from, c.to - k));
                    all.push(Cut { b: n.at, to, count: left, ..c });
                    c = Cut { a: n.at, from: node.unwrap_or(c.from), count: right, ..c };
                    row += 1;
                }
            }
            row = if let Leg::Past(_) = leg { row + 1 } else { 0 };
            legs.push(leg.clone());
            all.push(c);
        }
        if legs.len() > self.legs.len() {
            self.mesh(legs, all);
        } else if wider {
            let env = self.ipm.o.env;
            self.ipm.retarget(&aims(&self.v, &env, &self.near, &self.legs), &env, self.ipm.mu.max(MU_DRAG));
            self.anew();
        } else {
            return false;
        }
        self.rounds += 1;
        true
    }

    fn anew(&mut self) {
        self.goal = aims(&self.v, &self.env, &self.track.gates, &self.legs);
        self.reach = 1.0;
        self.best = Real::INFINITY;
        self.idle = 0;
        self.late = 0;
    }

    fn straighten(&mut self) -> bool {
        let x = &self.ipm.traj().x;
        let (mut legs, mut cuts) = (Vec::new(), Vec::<Cut>::new());
        let mut start = None;
        for ((leg, aim), c) in self.legs.iter().zip(&self.ipm.o.aims).zip(self.uncut()) {
            let (from, a, count) = start.take().unwrap_or((c.from, c.a, c.count));
            if matches!(leg, Leg::Past(_)) && aim.spare(&x[c.to]) > CLEAR {
                start = Some((from, a, 0));
                continue;
            }
            legs.push(leg.clone());
            cuts.push(Cut { from, a, count, ..c });
        }
        let gone = legs.len() < self.legs.len();
        if gone {
            self.mesh(legs, cuts);
        }
        gone
    }

    /// Another side of the frame that is in the way.
    fn turn(&mut self) -> bool {
        let past = |i: &usize| matches!(self.legs[*i], Leg::Past(_));
        let (miss, leg) = self.miss();
        let worst = Some(leg).filter(|i| miss > 1e-2 && past(i));
        let hit = (0..self.legs.len()).rev().find(|i| past(i) && self.owner(*i) == self.hit);
        let Some(i) = worst.or(hit).or_else(|| (0..self.legs.len()).rev().find(past)) else { return false };
        let Leg::Past(d) = &self.legs[i] else { return false };
        let Some(next) = d.next(&self.v, &self.track.gates, self.track.z_min) else { return false };
        let gate = d.gate;
        self.legs[i] = Leg::Past(next);
        let pass = |leg: &Leg| !matches!(leg, Leg::Past(_));
        let from = self.legs[..i].iter().rposition(pass).map_or(0, |k| k + 1);
        let to = i + self.legs[i..].iter().position(pass).unwrap_or(1);
        let mut k = 0;
        self.legs.retain(|leg| {
            k += 1;
            k == i + 1 || k <= from || k > to || !matches!(leg, Leg::Past(d) if d.gate == gate)
        });
        self.restart(self.starts);
        true
    }

    fn remesh(&mut self) -> bool {
        let (h, count) = (&self.ipm.traj().h, &self.ipm.o.count);
        let new = self.counts(h.iter().zip(count).map(|(h, &n)| h * n as Real));
        let long = h.iter().zip(count).zip(&new).any(|((&h, n), new)| h > 0.9 * self.cfg.h_max && new > n);
        let uneven = new.iter().zip(count).any(|(&new, &n)| 2 * new > 3 * n || 3 * new < 2 * n);
        if !(long || uneven && self.phase == Phase::Settle) {
            return false;
        }
        let cuts = self.uncut().into_iter().map(|c| Cut { count: 0, ..c }).collect();
        self.mesh(self.legs.clone(), cuts);
        true
    }

    fn advance(&mut self) {
        let due = if self.phase == Phase::Cold { self.idle == STALLED } else { self.spent.is_multiple_of(8) };
        let mut new_mesh = due && self.remesh();
        let there = self.there();
        if self.phase == Phase::Cold && self.good && !there {
            self.phase = Phase::Drag;
        }
        let steady = if self.phase == Phase::Drag { self.fits } else { there && self.good && self.ipm.mu <= MU_LOOSE };
        if steady && self.avoid() {
            new_mesh = true;
            if self.phase == Phase::Cold {
                self.phase = Phase::Settle;
            }
        }
        if self.good && self.ipm.mu <= MU_LOOSE {
            self.ipm.hold_nose(self.cfg.eps_side);
        }
        let other = self.ipm.o.env != self.env;
        self.follow();
        let stands = there && self.spent > 1;
        let kept = self.phase == Phase::Drag && self.good && self.stuck == 0 && self.travel <= FAR;
        let fresh = !kept || stands || new_mesh || other;
        self.ipm.linearise(fresh);
        if fresh {
            self.travel = 0.0;
        }
        if there {
            match self.phase {
                Phase::Cold | Phase::Settle if self.ipm.mu <= MU_END && self.settled() => {
                    let another = self.rounds < 2 && self.straighten() || self.phase == Phase::Cold && self.remesh();
                    if !another && self.hit.is_none() {
                        self.phase = Phase::Done;
                        return;
                    }
                    if !another {
                        return self.give_up();
                    }
                    self.rounds += 1;
                    self.phase = Phase::Settle;
                    self.ipm.linearise(true);
                }
                Phase::Drag if self.ipm.error(self.ipm.mu) < 1e-7 => {
                    self.at_rest = true;
                    return;
                }
                Phase::Cold => self.ipm.lower(),
                Phase::Settle if self.reach > CUT && !new_mesh => {
                    self.ipm.mu = (0.2 * self.ipm.mu).max(MU_END);
                    self.ipm.clear_filter();
                }
                _ => {}
            }
        }
        self.late = if there && self.ipm.mu <= MU_END { self.late + 1 } else { 0 };
        self.ipm.hold = if self.late > FLAT { HOLD } else { 0.0 };
        let out = self.ipm.advance();
        self.reach = if let Outcome::Moved(a) = out { a } else { 0.0 };
        self.spent += 1;
        self.plan.iters += 1;
        self.watch(out);
    }

    fn watch(&mut self, out: Outcome) {
        self.good = self.ipm.defect().0 < 1e-3 && self.miss().0 < 1e-2;
        let near = self.ipm.o.nodes.iter().zip(&self.ipm.traj().x);
        let off = near.filter_map(|(n, x)| n.aim.map(|i| self.ipm.o.aims[i].miss(x))).fold(0.0, Real::max);
        self.fits = self.ipm.defect().0 < 1e-2 && off < 1e-2;
        let near = if self.phase == Phase::Drag { SHORT } else { 0.5 * TIGHT };
        self.taken = self.ipm.defect().0 < 1e-3 && off < near;
        self.idle += 1;
        let closer = self.phase != Phase::Drag && self.ipm.gaps() < 0.9 * self.best;
        if self.good || !self.there() || closer {
            self.best = self.ipm.gaps();
            self.idle = 0;
        }
        if out == Outcome::Stuck {
            self.stuck += 1;
        }
        let lost = out == Outcome::NoStep || !self.ipm.finite();
        let patience = if self.new_way() { TRIED } else { PATIENCE };
        let most = if self.fresh.is_some() { RELEASED } else { self.cfg.max_iter };
        if self.spent >= most {
            self.phase = if self.good && !lost { Phase::Short } else { Phase::Failed };
        } else if lost || self.stuck > 3 || self.idle > patience {
            self.give_up();
        }
    }

    fn give_up(&mut self) {
        if self.phase == Phase::Drag {
            self.legs = passes(&self.track);
            self.restart(1);
        } else if self.fresh.is_some() {
            self.phase = Phase::Failed;
        } else if self.rounds < ROUNDS && self.turn() {
            self.rounds += 1;
        } else if self.starts < STARTS {
            self.legs = passes(&self.track);
            self.rounds = 0;
            self.restart(self.starts + 1);
        } else {
            self.phase = Phase::Failed;
        }
    }

    fn miss(&self) -> (Real, usize) {
        let (nodes, x) = (&self.ipm.o.nodes, &self.ipm.traj().x);
        let mut worst = (0.0, 0);
        for (node, x) in nodes.iter().zip(x) {
            if let Some(i) = node.aim {
                let d = self.goal[i].miss(x);
                if d > worst.0 || d.is_nan() {
                    worst = (d, i);
                }
            }
        }
        worst
    }

    fn settled(&self) -> bool {
        let tol = if self.ipm.hold > 0.0 { HOLD } else { 1e-5 };
        self.ipm.defect().0 < 1e-6 && self.miss().0 < 1e-4 && self.ipm.error(0.0) < tol
    }

    /// Largest miss of the passes and gaps, least room beside a frame, and the gate that is missed.
    fn check(&self, p: &Plan) -> (Real, Real, Option<usize>) {
        let (gates, x) = (&self.track.gates, p.x.as_chunks().0);
        let pass = |&i: &usize| (Some(i), Aim::gate(&self.v, &gates[i], 0.0));
        let end = self.track.end.iter().map(|e| (None, Aim::end(&self.v, &self.env, e)));
        let (mut miss, mut gap, mut bad) = (0.0, Real::INFINITY, None);
        for ((gate, aim), &k) in self.track.order.iter().map(pass).chain(end).zip(&p.gate_node) {
            let d = aim.miss(&x[k]);
            if d > miss || d.is_nan() {
                (miss, bad) = (d, gate);
            }
        }
        let open = self.track.order.iter().map(|&i| match gates[i].shape {
            GateShape::Rect { w, h } => 0.5 * w.min(h),
            GateShape::Ball { .. } => Real::INFINITY,
        });
        let most = open.fold(Real::INFINITY, Real::min);
        for n in close(&Line { t: p.t.clone(), x }, gates, |g| keep(&self.v, g).max(most)) {
            let lack = keep(&self.v, &gates[n.gate]) - n.gap;
            gap = gap.min(n.gap - self.v.radius);
            if lack > miss {
                (miss, bad) = (lack, Some(n.gate));
            }
        }
        (miss, gap, bad)
    }

    fn publish(&mut self) {
        let mut p = core::mem::take(&mut self.next);
        let t = self.ipm.traj();
        self.ipm.times(&mut p.t);
        p.gate_node.clear();
        let mut at = 0;
        for (leg, n) in self.legs.iter().zip(&t.nodes) {
            at += n;
            if !matches!(leg, Leg::Past(_)) {
                p.gate_node.push(at);
            }
        }
        p.x.clear();
        p.x.extend(t.x.iter().flatten());
        p.u.clear();
        p.u.extend(t.u.iter().chain(t.u.last()).flatten());
        p.env = self.ipm.o.env;
        p.total = p.t[at];
        p.iters = self.plan.iters;
        let ((defect, seg), (miss, gap, bad)) = (self.ipm.defect(), self.check(&p));
        (p.defect, p.violation, p.gap) = (defect, miss, gap);
        let bad = if miss > 1e-2 { bad } else { self.owner(seg) };
        if p.flyable() || !self.flies {
            self.flies = p.flyable();
            core::mem::swap(&mut self.plan, &mut p);
        } else {
            (self.plan.violation, self.plan.gap, _) = self.check(&self.plan);
        }
        self.next = p;
        self.plan.converged = self.phase == Phase::Done && self.blocked.is_none();
        let over = self.phase == Phase::Failed && self.fresh.is_none();
        self.plan.infeasible_gate = self.blocked.or(bad.filter(|_| over));
    }
}
