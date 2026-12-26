from collections.abc import Sequence
from os import PathLike
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__version__: str

Array = NDArray[np.float64]
Vec = Sequence[float] | NDArray[Any]
Path = str | PathLike[str]
Pair = tuple[float, float]
Triple = tuple[float, float, float]
State = Literal["ready", "racing", "finished", "missed", "crashed", "failsafe"]

class PlanError(RuntimeError):
    plan: Plan

class Vehicle:
    name: str
    mass: float
    inertia: Triple
    rotor_xy: tuple[Pair, Pair, Pair, Pair]
    spin: tuple[float, float, float, float]
    kappa: float
    f_min: float
    f_max: float
    omega_max: Triple
    motor_tau: float
    k_f: float
    drag: Triple
    v_pitch: float
    radius: float
    battery: dict[str, Any]
    def __init__(
        self,
        *,
        mass: float,
        inertia: Vec,
        rotor_xy: Sequence[Vec] | NDArray[Any],
        kappa: float,
        f_max: float,
        omega_max: Vec,
        name: str = "",
        spin: Vec = (-1, -1, 1, 1),
        f_min: float = 0,
        motor_tau: float = 0,
        k_f: float = 1.5e-6,
        drag: Vec = (0, 0, 0),
        v_pitch: float = 0,
        radius: float = 0.2,
        battery: dict[str, Any] | None = None,
    ) -> None: ...
    @staticmethod
    def load(name: Path) -> Vehicle: ...
    def save(self, path: Path) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    def replace(self, **fields: Any) -> Vehicle: ...
    def hover(self, p: Vec, yaw: float = 0.0) -> Array: ...

class Gate:
    p: Triple
    yaw: float
    pitch: float
    size: tuple[float, ...]
    margin: float
    def __init__(
        self,
        p: Vec,
        yaw: float = 0.0,
        pitch: float = 0.0,
        *,
        w: float = 2.4,
        h: float = 2.4,
        r: float | None = None,
        margin: float | None = None,
    ) -> None: ...
    def with_pose(self, p: Vec | None = None, yaw: float | None = None, pitch: float | None = None) -> Gate: ...

class Track:
    name: str
    gates: tuple[Gate, ...]
    order: tuple[int, ...]
    start: tuple[Triple, float]
    def __init__(
        self,
        gates: Sequence[Gate],
        start: Vec,
        yaw: float = 0.0,
        *,
        order: Sequence[int] | None = None,
        z_min: float = 0.3,
        name: str = "",
    ) -> None: ...
    @staticmethod
    def load(name: Path) -> Track: ...
    def save(self, path: Path) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Track: ...
    def laps(self, n: int) -> Track: ...
    def with_gate(self, gate: int, to: Gate) -> Track: ...
    def with_order(self, order: Sequence[int]) -> Track: ...
    def with_start(self, p: Vec, yaw: float = 0.0) -> Track: ...
    def with_end(self, p: Vec, r: float = 0.05, yaw: float = 0.0) -> Track: ...

class Plan:
    t: Array
    x: Array
    u: Array
    wind: list[float]
    rotor_scale: list[float]
    gate_node: list[int]
    splits: list[float]
    total: float
    iters: int
    solve_ms: float
    defect: float
    violation: float
    converged: bool
    flyable: bool
    gap: float
    infeasible_gate: int | None
    def sample(self, t: float) -> tuple[Array, Array]: ...
    def table(self, dt: float = 0.01) -> Array: ...
    def save(self, path: Path, dt: float = 0.01) -> None: ...
    def to_bytes(self) -> bytes: ...
    @classmethod
    def from_bytes(cls, vehicle: Vehicle, data: bytes) -> Plan: ...

class Planner:
    plan: Plan
    def __init__(
        self,
        vehicle: Vehicle,
        track: Track,
        rho: float = 0.9,
        *,
        wind: Vec | None = None,
        rotor_scale: Vec | None = None,
        d_acc: Vec | None = None,
        f_max: Vec | None = None,
        **options: float,
    ) -> None: ...
    def iterate(self, n: int | None = None) -> Plan: ...
    def move_gate(self, gate: int, p: Vec, yaw: float | None = None, pitch: float | None = None) -> None: ...
    def set_gate(self, gate: int, to: Gate) -> None: ...
    def set_conditions(
        self,
        *,
        wind: Vec | None = None,
        rotor_scale: Vec | None = None,
        d_acc: Vec | None = None,
        f_max: Vec | None = None,
    ) -> None: ...
    def release(self) -> None: ...

class Mpc:
    theta: float
    status: Literal["ok", "held", "failsafe"]
    def __init__(self, vehicle: Vehicle, plan: Plan, **options: Any) -> None: ...
    def tick(
        self,
        x: Vec,
        *,
        f_max: Vec | None = None,
        wind: Vec | None = None,
        d_acc: Vec | None = None,
        rotor_scale: Vec | None = None,
    ) -> Array: ...
    def rates(self, s: float = 0.0) -> tuple[list[float], float, list[float]]: ...
    def set_plan(self, plan: Plan) -> None: ...

class Race:
    state: State
    crashed_at: int | None
    gap: float
    splits: list[float]
    estimate: dict[str, Array]
    log: dict[str, NDArray[np.float32]]
    x: Array
    t: float
    def __init__(
        self,
        vehicle: Vehicle,
        track: Track,
        plan: Plan | None = None,
        driver: Literal["mpc", "geometric", "rates"] = "mpc",
        *,
        seed: int = 0,
        sensors: Literal["race", "vio", "perfect"] = "race",
        estimator: bool = True,
        state_error: ArrayLike | None = None,
        adapt: bool = True,
        wind: Vec = (0, 0, 0),
        gust: float = 0.0,
        extra_mass: float = 0.0,
        rotor_scale: Vec = (1, 1, 1, 1),
        mpc: dict[str, Any] | None = None,
        real: Vehicle | None = None,
    ) -> None: ...
    def run(self, max_s: float = 60.0) -> State: ...
    def step(self, ms: int) -> State: ...
    def command(self, rates: Vec, thrust: float, accel: Vec = (0, 0, 0)) -> None: ...
    def disturb(
        self,
        *,
        wind: Vec = (0, 0, 0),
        gust: float = 0.0,
        extra_mass: float = 0.0,
        rotor_scale: Vec = (1, 1, 1, 1),
    ) -> None: ...
    def set_plan(self, track: Track, plan: Plan) -> None: ...

def solve(
    vehicle: Vehicle,
    track: Track,
    rho: float = 0.9,
    *,
    wind: Vec | None = None,
    rotor_scale: Vec | None = None,
    d_acc: Vec | None = None,
    f_max: Vec | None = None,
    **options: float,
) -> Plan: ...
def step(
    vehicle: Vehicle,
    x: Vec,
    u: Vec,
    h: float,
    substeps: int = 1,
    *,
    wind: Vec | None = None,
    d_acc: Vec | None = None,
    rotor_scale: Vec | None = None,
) -> Array: ...
def step_jac(
    vehicle: Vehicle,
    x: Vec,
    u: Vec,
    h: float,
    substeps: int = 1,
    *,
    wind: Vec | None = None,
    d_acc: Vec | None = None,
    rotor_scale: Vec | None = None,
) -> tuple[Array, Array, Array, Array]: ...
def qp_solve(data: dict[str, ArrayLike], max_iter: int = 100) -> tuple[Array, Array, dict[str, Any]]: ...
def names() -> tuple[list[str], list[str]]: ...
