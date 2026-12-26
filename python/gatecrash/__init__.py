"""Time-optimal quadrotor trajectories through gates, with MPC, estimator and simulator.

    vehicle, track = Vehicle.load("kingfisher"), Track.load("split-s")
    plan = solve(vehicle, track)
    race = Race(vehicle, track, plan)
    race.run()

SI units and radians. World axes have z up, body axes x forward, y left and z up. A state is 17
numbers: position and velocity in world axes, quaternion wxyz from body to world, body rates,
static thrusts of the four rotors. Values that make no sense raise ValueError, names of fields
and options that do not exist TypeError.
"""

from ._core import (
    Gate,
    Mpc,
    Plan,
    PlanError,
    Planner,
    Race,
    Track,
    Vehicle,
    __version__,
    names,
    qp_solve,
    solve,
    step,
    step_jac,
)

__all__ = [
    "Gate",
    "Mpc",
    "Plan",
    "PlanError",
    "Planner",
    "Race",
    "Track",
    "Vehicle",
    "__version__",
    "names",
    "qp_solve",
    "solve",
    "step",
    "step_jac",
]
