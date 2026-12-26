# How gatecrash works

One Rust library holds everything that flies: model, planner, QP solver, controllers, estimator, simulator. The Python package is a thin layer on top.

    crates/gatecrash      the library, optional serde support for JSON
    crates/gatecrash-py   Python bindings
    python/gatecrash      command line, plots, type stubs
    ref                   the same model and the same optimisation problem in CasADi and IPOPT, for checks
    bench                 the scripts behind every number in the README
    data                  vehicles and tracks as JSON, with their sources

## Conventions

SI units. World frame z up, body frame x forward, y left, z along the thrust. Quaternions are (w, x, y, z), Hamilton, body to world.
Attitude errors are rotations in the body frame. Rotors: 0 front right, 1 back left, 2 back right, 3 front left.
A gate frame has x in the direction of flight, y left, z up.

## The model for planning and control

17 states: position p, velocity v, quaternion q, body rates ω and the static thrust f of each rotor. 4 inputs: commanded thrusts u.

    ṗ = v
    v̇ = g + (1/m) R(q) (T e_z − m D R(q)ᵀ (v − w)) + d
    q̇ = ½ q ⊗ (0, ω)
    J ω̇ = τ − ω × J ω
    ḟ = (u − f) / τ_m

    λ = 1 − v_ax / v_pitch
    T = λ Σ η_i f_i
    τ = λ (Σ y_i η_i f_i, −Σ x_i η_i f_i, κ Σ s_i η_i f_i)

D is linear rotor drag, w the wind, d a disturbance acceleration, η the effectiveness of each rotor. λ is the thrust a propeller loses
when it moves along its own axis at v_ax. A racing quad at 15 m/s and 60° of pitch loses about a quarter of its thrust this way, more than any
sensible margin would cover, so planner and controller both know it.

One step integrates the rigid body with RK4 and the thrust lag exactly. Its first and second derivatives are written out by hand, in the tangent
space of the attitude. The step and its Jacobian are checked against CasADi, the second derivatives against finite differences.

## The planner

A lap is a chain of segments, one per gate. Every segment has its own free step length, and the pass through a gate is the last node of a segment.
That makes a gate a few constraints on one state: in the plane of the opening, moving forward, and so that the straight line along the velocity
keeps the radius of the body and the margin from all four edges. A line that goes through at an angle has less of the opening. A waypoint is a ball
around a point. Fixed nodes at the waypoints with a step length per segment are the idea of Zhou et al.
([arXiv 2305.02772](https://arxiv.org/abs/2305.02772)), who hand the problem to a general solver.

    minimise    Σ h_k + ε_r |u − f|² + ε_s (sideways speed)²
    subject to  x_{k+1} = F(x_k, u_k, h_k)
                f_min ≤ u ≤ ρ f_max,  |ω| ≤ ω_max,  z ≥ z_min
                gate constraints at the end of each segment

ρ is the share of the motor limit the plan may use, the rest belongs to the controller. ε_r picks one solution where the fastest input is not unique.
ε_s keeps the nose near the path, without this term the quad flies parts of the lap sideways or backwards. The time optimum is the plan with ε_s = 0,
which is what the comparison with published times uses. The default costs 0.3 to 2.3 % of lap time on the four tracks. Both small terms count once per node,
so a finer mesh gives them more weight.

The problem is solved with a primal-dual interior point method directly on the nonlinear program. Each iteration

1. linearises the dynamics and takes the exact Hessian of the Lagrangian at every stage,
2. eliminates the inequality constraints into the stage Hessians,
3. runs one Riccati recursion over the lap, in which the step length of a segment is a free scalar that is eliminated where the segment begins,
4. picks a step length with a filter line search and a second-order correction.

The exact Hessian is what makes it converge in a few dozen iterations. It also makes the cost to go indefinite far from the solution, so a stage whose
pivot is not positive gets a diagonal term and the recursion runs again. The first guess is a Catmull-Rom spline through the gate centres with a speed
profile from a forward and a backward pass. Where it would cross an opening at a flat angle it is led in and out along the axis of the gate.

**Frames.** Between the nodes the line bends, and on its way to the next gate it may come close to the frame of another one. The planner looks for every
place where the body is closer to a frame than the margin allows. Next to a pass it asks for a wider gap there, as much as the bend costs. Anywhere else it
splits the segment at the closest place and ends the first half beside, above, below or inside that opening, whichever is closest. If that does not
converge, the next closest way is tried. A detour is dropped again when the line keeps clear of the frame without it. A line counts as solved when the
gap holds everywhere to within 5 mm.

**Moving gates.** `move_gate` changes the problem and `iterate` takes steps of the same method towards the new one, with the barrier parameter kept
between 3e-5 and 1e-4. The last line is a good guess for the next, and the ends of its detours slide along with it, so a gate that is dragged often needs
one iteration per position. While the new line does not obey model and gaps yet, `plan` returns the last one that did, and `Plan::flyable` says whether
that one still clears the gates where they are now. When nothing helps, the planner starts again from the spline. After `release` the barrier goes down,
segments that became much longer or shorter get a new number of nodes, and a handful of iterations finish the job. A line that was pulled along may have
ended on the slow side of a frame, so the planner then solves the track once more from the spline and keeps the faster of the two. A gate that cannot be
flown is reported with its number.

The whole line belongs to the start of the track. During a race its part behind the vehicle bends as well, and the vehicle goes on at the same clock.

## The controllers

    100 Hz   MPC, adaptation
    1 kHz    estimator, rate loop, mixer

**Estimator.** Error-state Kalman filter with 15 states. A pose arrives 30 ms late, so the filter goes back to the moment it was taken, corrects there
and runs the IMU samples since then again.

**MPC.** Tracks the plan 1 s ahead with one step of 30 ms and 19 of 50 ms on the same model, one linearisation and a few interior point iterations per
tick. It may use the full thrust, not only the share the plan was given. The solution is applied one tick later, and the solve starts from the state
predicted for that moment. The clock of the plan is not wall time: a vehicle that falls behind slows the plan down instead of cutting the corner.

**Pace.** With a weak rotor, a load or wind the plan may ask for more than the rotors have. The balance of forces and torques along the line, with the
rotors and the wind the adaptation sees, says how fast every point of it can be flown. A backward pass over the next 2 s finds where to brake, a forward
step how fast to go now. Speed, thrusts and tilt of the reference follow, so a fault costs time and not distance from the line.

**Geometric controller.** The baseline: attitude from the wanted acceleration, tilt before yaw, body rates and angular acceleration of the plan as
feedforward, at 1 kHz. It gets the same clock, the same drag and thrust loss, and the same estimates as the MPC.

**Rate loop.** Incremental nonlinear dynamic inversion. Rates, angular acceleration and the torque computed from the measured rotor speeds pass through the
same 40 Hz filter, so model errors cancel in the difference.

**Mixer.** When the wanted thrust and torque do not fit into the motor limits, yaw torque goes first, then collective thrust, roll and pitch last.

**Adaptation.** Recursive least squares on the force and torque balance estimates the effectiveness of each rotor and the horizontal wind. Both go into
the model of the controller.

## The QP solver

The MPC problem is a quadratic program with stages. `qp` solves it with a Mehrotra predictor-corrector method in which every Newton step is a square-root
Riccati recursion. Inequality rows are hard or soft, soft rows have linear and quadratic penalties. No memory is allocated after construction, and in the
real-time mode the number of iterations is fixed.

## The simulator

The simulator runs at 1 kHz and differs from the control model on purpose. Rotors have speed as their state, the inflow loss is computed per rotor from
the local velocity and the actual rotor speed, the battery sags with load and discharge, and the thrust ceiling sags with it. Wind with gusts,
extra mass and a weak rotor can be switched on in flight, and the vehicle that flies may differ from the one the controllers know. The body is a ball,
the frame of a gate a flat ring 0.15 m wide around the opening; when the two touch at any millisecond, the race is over. So it is at 3 V per cell. Another
controller can take the place of the MPC: it reads the estimated state and commands body rates and collective thrust. The estimator can be left out:
controllers then get the true state, or the true state plus errors that another estimator has made in flight.

Sensors: gyro, accelerometer and rotor speed at 1 kHz with noise and drifting bias, position and attitude at 100 Hz, 30 ms late.
