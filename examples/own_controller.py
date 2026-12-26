"""An LQR in Python follows a plan in the simulator, next to the two controllers of the package."""

import gatecrash as gc
import numpy as np

DT = 0.01
# m, m/s, rad, rad/s and N of error that weigh as much as a correction of 4 N
ERROR, CORRECTION = np.repeat([0.12, 1.0, 0.25, 4.0, 8.0], [3, 3, 3, 3, 4]), 4.0


def minus(x, goal):
    """x - goal in the 16 numbers of gc.step_jac"""
    w, v, a, b = goal[6], goal[7:10], x[6], x[7:10]
    turn = 2 * np.sign(w * a + v @ b) * (w * b - a * v - np.cross(v, b))
    return np.concatenate([x[:6] - goal[:6], turn, x[10:] - goal[10:]])


def gains(vehicle, plan):
    """what every rotor adds per error, one matrix every 10 ms"""
    q, r = np.diag(ERROR**-2.0), np.eye(4) / CORRECTION**2
    p, out = q, []
    for t in np.arange(0, plan.total + 1, DT)[::-1]:
        _, a, b, _ = gc.step_jac(vehicle, *plan.sample(t), DT)
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        p = q + a.T @ p @ (a - b @ k)
        out.append(k)
    return out[::-1]


def control(vehicle, plan, feedback, t, x):
    """body rates, collective thrust and angular accelerations"""
    goal, u = plan.sample(t)
    u = np.clip(u - feedback[round(t / DT)] @ minus(x, goal), vehicle.f_min, vehicle.f_max)
    now = np.concatenate([x[:13], u])
    soon = gc.step(vehicle, now, u, DT)
    return (now + soon)[10:13] / 2, u.sum(), (soon - now)[10:13] / DT


def fly(vehicle, track, plan, driver):
    race = gc.Race(vehicle, track, plan, driver, seed=1)
    feedback = gains(vehicle, plan) if driver == "rates" else None
    while race.step(10) == "racing" and race.t < plan.total + 1:
        if feedback:
            race.command(*control(vehicle, plan, feedback, race.t, race.x))
    return race


def main():
    vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s")
    for rho in (0.7, 0.9):
        plan = gc.solve(vehicle, track, rho)
        line = plan.table(0.002)[:, 1:4]
        print(f"rho {rho}: {plan.total:.2f} s")
        for driver in ("rates", "geometric", "mpc"):
            race = fly(vehicle, track, plan, driver)
            off = [np.linalg.norm(line - x[:3], axis=1).min() for x in race.log["x_true"]]
            lap = f"{race.splits[-1]:.2f} s" if race.state == "finished" else race.state
            print(f"  {driver:<10} {lap:<14} {100 * np.sqrt(np.mean(np.square(off))):.1f} cm")


if __name__ == "__main__":
    main()
