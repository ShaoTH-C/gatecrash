# Gatecrash

**Quadrotor trajectory optimization and closed-loop simulation in Rust and Python.** Gatecrash plans a path through a sequence of gates, then simulates how closely a controller can follow it with delayed measurements, a weak rotor or moving gates. The planner and simulator use different motor and aerodynamic models.

![Split-S lap](docs/profile.png)

*Figure 1. A 6.181 s Split-S plan with 10% of the nominal motor limit reserved for tracking. The vehicle crosses gate 0 twice. Gates 3 and 4 share a horizontal position but have different heights. Dots mark the eight crossings.*

## Plan and fly a lap

From a source checkout, use Python 3.10+, Rust 1.88+ and a native linker. NumPy is the only Python runtime dependency for the solver. Install the `plot` extra for figures.

```sh
python -m pip install ".[plot]"
gatecrash show
gatecrash plan split-s --rho 0.9 --csv lap.csv --plot lap.png
gatecrash fly split-s --rotors 1 1 0.8 1 --seeds 1
```

The `plan` command incorporates the specified conditions. The `fly` command starts from a nominal plan and applies the disturbance in the simulation. The third rotor in the command above is the back-right rotor.

```python
import gatecrash as gc

quad = gc.Vehicle.load("kingfisher")
track = gc.Track.load("split-s")
plan = gc.solve(quad, track, rho=0.9)
print(f"Plan {plan.total:.3f} s, minimum clearance {plan.gap:.3f} m")

race = gc.Race(quad, track, plan, seed=1, rotor_scale=[1, 1, 0.8, 1])
status = race.run()
print(status, race.splits, race.gap)
positions = race.log["x_true"][:, :3]
```

`gc.solve` raises `PlanError` if it cannot find a flyable solution. A successful solve gives a planned trajectory. Check `race.state` and `race.gap` separately for the simulated outcome.

| Task | Interface | Example |
|---|---|---|
| Define a vehicle or course | `Vehicle.load`, `Track.load`, `Track.with_gate`, `Track.with_start` | [Vehicle parameters](examples/own_vehicle.py) |
| Sample and export a plan | `plan.sample(t)`, `plan.table(dt)`, `plan.save(path)` | [CSV and figure](examples/plan_a_track.py) |
| Replan after a gate moves | `Planner.set_gate`, `Planner.iterate(1)`, `Race.set_plan` | [Two swinging gates](examples/replan_in_flight.py) |
| Add a controller | `step_jac`, `Race.step`, `Race.command` | [Time-varying LQR](examples/own_controller.py) |
| Run MPC with another dynamics engine | `Mpc` | [MuJoCo example](examples/mujoco_flight.py), requires `mujoco` |

The 17-state vector contains world position and velocity, a body-to-world quaternion in `wxyz` order, body rates and four static rotor thrusts. Use SI units, world z up and body axes forward, left, up. The rotor order is front right, back left, back right, front left. See [Python signatures](python/gatecrash/_core.pyi) and [track and vehicle formats](data/).

## From gate constraints to feedback

Each segment ends at a gate crossing and has its own time step. The planner optimizes the state $x_k$, commanded static thrusts $u_k$ and step lengths $h_k$. With rotor states $f_k$ and body-frame velocity $v^b_k$, the objective is

$$
\min \sum_k \left[h_k+\epsilon_r\|u_k-f_k\|^2+
\epsilon_s\left((v^b_{y,k})^2+\min(0,v^b_{x,k})^2\right)\right].
$$

Dynamics link adjacent states. The constraints bound thrust by $\rho f_{\max}$, limit body rates and enforce forward passage through each opening. The clearance calculation accounts for the body radius and crossing angle. A separate check searches for frame collisions between nodes and along segments that pass close to other gates.

A primal–dual interior-point method solves each Newton system by a Riccati recursion. Each segment's free time step is eliminated at the segment boundary. Changing a gate allows the planner to start from the previous solution. During a replan, check `plan.flyable` before adopting the new reference.

![Flight control loop](docs/loop.png)

*Figure 2. Control and simulation rates. The 100 Hz MPC can use thrust held in reserve by the planner. A 1 kHz error-state filter applies delayed pose corrections at their measurement time and propagates the stored IMU samples again.*

The controller estimates wind and rotor effectiveness, then adjusts the speed along the path. The simulator models battery sag, rotor speed, inflow and gusts. A spherical body touching the gate frame at any 1 ms simulation step ends the race. [Model equations and solver details](ARCHITECTURE.md).

## Experiments

### Planning and tracking

The reference comparison uses the CPC vehicle, a terminal rest constraint and the 866-node mesh. The planner and a separate [CasADi/IPOPT implementation](ref/nlp.py) solve the same discretized problem. These courses differ from the short Split-S lap in Figure 1.

| Course | Gatecrash | IPOPT |
|---|---:|---:|
| 19 waypoint regions, 0.30 m radius | 17.610 s | 17.610 s |
| 19 gate openings, 1.60 m clear width | 16.525 s | 16.525 s |

The closed-loop study uses the Kingfisher model on Split-S, Figure Eight, Oval and AlphaPilot. With 50 starts per track, two thrust fractions (0.90 and 0.95) and two controllers, all 800 simulations finished. Mean cross-track RMS ranged from 1.3 to 1.9 cm for MPC and 1.9 to 2.3 cm for geometric control. The start perturbations have standard deviations of 3 cm in position and 2° in heading.

On Split-S with a 20% reduction in one rotor's thrust, the default plan finished 50/50 times with either adaptive or fixed-model MPC. Adaptation reduced mean cross-track RMS from 12.8 to 1.5 cm and increased mean lap time from 6.487 to 6.576 s. With the sideslip penalty disabled, fixed-model MPC finished 0/50 and adaptive MPC finished 50/50.

### Clearance and gate motion

![Gate clearance](docs/experiments.png)

*Figure 3. A. Eight recorded estimator error sequences replayed across four simulated tracks, 160 races per controller and clearance. B. Two gates on Split-S oscillate with a 3 s period. Each strategy uses 50 random phases per swing distance. Bars show finish rates with 95% Wilson intervals.*

| Planned clearance | MPC | Geometric | Example LQR |
|---|---:|---:|---:|
| 5 cm | 57/160 | 37/160 | 65/160 |
| 10 cm | 117/160 | 85/160 | 111/160 |
| 20 cm | 155/160 | 146/160 | 141/160 |
| 35 cm | 160/160 | 160/160 | 144/160 |

At 35 cm the clock-driven LQR missed 16 finishes, seven with flight 17A errors and nine with 18A. This example follows elapsed time while the other controllers adjust progress along the path. With the true state at 5 cm, all three finished every race. The historical replay uses GateFusion errors derived from [TII drone racing flights](data/SOURCES.md). Only race statistics are included. [Replay protocol and user input](docs/replay.md).

For moving gates, linear extrapolation up to 0.4 s ahead yielded 50, 48 and 32 finishes out of 50 at swings of 1, 2 and 3 m. Keeping the original plan yielded 24, 7 and 2. At 3 m the planner reused an earlier line on 20.3% of ticks.

### Reproduce

```sh
python -m pip install ".[test]"
python -m pytest -q
cargo test -p gatecrash --release --features json --locked
python bench/closed_loop.py --track split-s --rho 0.9 --seeds 2
python bench/state_errors.py --track split-s --seeds 1 --margin 0.20
python bench/plots.py
```

These short runs use simulated sensors and a synthetic error trace. New results go to `bench/local/` or the directory set by `BENCH_OUT`. Set `BENCH_THREADS=1` for serial trials. [All experiment commands and tables](bench/README.md) use [archived summaries](bench/out/). `bench/report.py` and `bench/figures.py` rebuild the appendix. `bench/plots.py` computes the trajectory in Figure 1 and reads the summaries for Figure 3.

## Interpretation and limits

- The optimizer solves a nonconvex discretized problem. The initial guess, mesh and penalties affect convergence and lap time. Body-rate limits apply at nodes and can be exceeded between them.
- A geometric margin is a planning constraint. A simulated race can consume that clearance through estimation error, model mismatch or a stale reference.
- Sensor noise and thrust-loss coefficients are modeling assumptions. Replaying errors on another course changes their relation to the vehicle's motion. Reused traces do not constitute independent flight recordings.
- These experiments use a simulation clock. Computation time and command deadlines depend on the machine and integration.

## License and sources

[MIT](LICENSE). [Parameter sources and attribution](data/SOURCES.md) cover the published course geometry, vehicle parameters and TII comparison. The Rust tests use numerical regression fixtures, including quadratic programs generated by [Clarabel](crates/gatecrash/tests/gen_qp_cases.py).
