import copy
import pickle
import warnings

import gatecrash as gc
import numpy as np
import pytest


@pytest.fixture(scope="module")
def setup():
    vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s")
    return vehicle, track, gc.solve(vehicle, track)


def test_plan_goes_through_the_gates(setup):
    vehicle, track, plan = setup
    assert plan.converged and plan.infeasible_gate is None
    assert plan.violation < 5e-3 and plan.defect < 1e-6
    assert len(plan.splits) == len(track.order) and plan.splits[-1] == plan.total
    for k, i in zip(plan.gate_node, track.order, strict=True):
        assert np.abs(plan.x[k, :3] - track.gates[i].p).max() < 1.2 - vehicle.radius - 0.25 + 5e-3
    assert plan.u.max() <= 0.9 * vehicle.f_max + 1e-6


def test_table_and_bytes(setup, tmp_path):
    vehicle, _, plan = setup
    table = plan.table(0.01)
    assert table.shape[1] == 22 and abs(table[-1, 0] - plan.total) < 0.011
    x, u = plan.sample(table[100, 0])
    assert np.array_equal(table[100, 1:18], x) and np.array_equal(table[100, 18:], u)
    plan.save(tmp_path / "line.csv")
    assert np.allclose(np.loadtxt(tmp_path / "line.csv", delimiter=",", skiprows=1), table, atol=1e-6)
    again = gc.Plan.from_bytes(vehicle, plan.to_bytes())
    assert again == plan and again.converged and (again.defect, again.gap) == (plan.defect, plan.gap)


def test_line_follows_a_gate(setup):
    vehicle, track, plan = setup
    planner = gc.Planner(vehicle, track)
    planner.iterate()
    p = np.array(track.gates[2].p)
    lines = []
    for d in np.linspace(0.05, 1, 20):
        planner.move_gate(2, p + [0, d, 0])
        lines.append(planner.iterate(1))
    late = [line for line in lines if not line.flyable]
    assert len(late) < 10 and all(line.violation > 0.01 and line.defect < 1e-3 for line in late)
    assert not any(line.converged for line in lines)
    planner.release()
    end = planner.iterate()
    fresh = gc.solve(vehicle, track.with_gate(2, track.gates[2].with_pose(p + [0, 1, 0])))
    assert end.converged and end.total < fresh.total + 1e-3


def test_wind_and_a_weak_rotor(setup):
    vehicle, track, plan = setup
    rough = dict(wind=(4, 0, 0), rotor_scale=(1, 1, 0.8, 1))
    line = gc.solve(vehicle, track, **rough)
    assert line.converged and line.total > plan.total + 0.3
    assert line.wind == [4, 0, 0] and line.rotor_scale == [1, 1, 0.8, 1]
    assert plan.wind == [0, 0, 0] and plan.rotor_scale == [1, 1, 1, 1]
    again = gc.Plan.from_bytes(vehicle, line.to_bytes())
    assert again.wind == line.wind and again.rotor_scale == line.rotor_scale

    planner = gc.Planner(vehicle, track)
    planner.iterate()
    planner.set_conditions(**rough)
    planner.release()
    assert abs(planner.iterate().total - line.total) < 1e-3
    planner.set_conditions()
    planner.release()
    end = planner.iterate()
    assert end.converged and abs(end.total - plan.total) < 1e-3


def test_plan_copies(setup):
    vehicle, track, plan = setup
    for again in (pickle.loads(pickle.dumps(plan)), copy.copy(plan), copy.deepcopy(plan)):
        assert again == plan and again.converged and (again.iters, again.solve_ms) == (plan.iters, plan.solve_ms)
    half_done = gc.Planner(vehicle, track).iterate(3)
    again = pickle.loads(pickle.dumps(half_done))
    assert again == half_done != plan and again.defect == half_done.defect and not (again.converged or again.flyable)


def test_room_to_the_frames(setup):
    vehicle, track, plan = setup
    assert 0.24 < plan.gap < 0.3
    wide = gc.Track([gc.Gate(g.p, g.yaw, g.pitch, margin=0.5) for g in track.gates], *track.start, order=track.order)
    assert gc.solve(vehicle, wide).gap > 0.49 and gc.solve(vehicle, wide).total > plan.total
    assert gc.solve(vehicle, gc.Track([gc.Gate([4, 0, 1.5], r=0.3)], [0, 0, 1.5])).gap == np.inf
    assert gc.solve(vehicle, track) == plan


def straight(*gates, **more):
    return gc.Track([gc.Gate([6 + 6 * i, 0, 2], **g) for i, g in enumerate(gates)], start=[0, 0, 1.5], **more)


@pytest.mark.parametrize(
    "track, options, says",
    [
        (
            straight({}, dict(w=0.7, margin=0.2)),
            {},
            "gate 1 is too small: 0.7 x 2.4 m, but a body of 0.19 m radius with 0.2 m",
        ),
        (straight({}, z_min=3.0), {}, "gate 0 is too low: the centre can pass at z = 2.76 m at most, z_min is 3 m"),
        (straight({}, {}), dict(rho=0.2), r"rotor 0 has to give 1.84 N and may give 0.2 \(rho\) x 8.5 N = 1.70 N"),
        (straight({}, {}), dict(rotor_scale=[1, 1, 0.2, 1]), r"rotor 2 .* 0.9 \(rho\) x 0.2 \(rotor_scale\) x 8.5 N"),
        (straight({}, {}), dict(max_iter=2), "no line after 2 iterations: .* max_iter=250 or nodes_per_s=32"),
        (
            straight(dict(w=1.2, h=1.2), {}).with_gate(1, gc.Gate([6.1, 0.6, 2], w=1.2, h=1.2)),
            dict(max_iter=5000),
            "at gate . it is .* m off, .* nodes_per_s=32 may help, or a waypoint",
        ),
        (straight({}).with_start([5.9, 1.3, 2]), {}, "the start is 0.10 m from the frame of gate 0, .* takes 0.44 m"),
        (straight({}).with_end([6, 1.3, 2]), {}, "the end point is 0.00 m from the frame of gate 0"),
    ],
)
def test_solve_says_why_there_is_no_line(setup, track, options, says):
    vehicle = setup[0]
    with pytest.raises(gc.PlanError, match=says) as e:
        gc.solve(vehicle, track, **options)
    assert isinstance(e.value, RuntimeError) and not e.value.plan.converged
    assert not gc.Planner(vehicle, track, **options).iterate().converged


def test_the_same_gate_twice_in_a_row(setup):
    track = gc.Track([gc.Gate([8, 0, 2]), gc.Gate([8, 6, 2], r=1)], start=[0, 0, 1])
    with pytest.raises(gc.PlanError, match=r"gate 0 comes twice in a row: .* Gate\(p, r=1\)"):
        gc.solve(setup[0], track.with_order([0, 0]))
    assert gc.solve(setup[0], track.with_order([0, 1, 0])).converged


def test_unfinished_line(setup):
    vehicle, track, plan = setup
    planner = gc.Planner(vehicle, track)
    n = next(n for n in range(1, 100) if planner.iterate(1).flyable)
    with pytest.warns(UserWarning, match=f"not finished after {n} iterations, max_iter={2 * n} may help"):
        rough = gc.solve(vehicle, track, max_iter=n)
    assert rough.flyable and not rough.converged and rough.total > plan.total


def test_a_gate_the_wrong_way_round(setup):
    vehicle = setup[0]
    with pytest.warns(UserWarning, match="backwards through gate 0 before pass 0: .* yaw . pi turns it round"):
        gc.solve(vehicle, straight(dict(yaw=np.pi)))
    with pytest.warns(UserWarning, match="backwards through gate 1 before pass 1"):
        gc.solve(vehicle, straight({}, dict(yaw=np.pi), {}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gc.solve(vehicle, straight(dict(yaw=0.6), dict(yaw=-0.6), {}))


def test_options_say_what_is_wrong(setup):
    vehicle, track, plan = setup
    with pytest.raises(TypeError, match="unknown option speed, there are nodes_per_s, max_iter"):
        gc.solve(vehicle, track, speed=3)
    with pytest.raises(TypeError, match="unknown option horizon, there are n, h, qp"):
        gc.Mpc(vehicle, plan, horizon=3)
    with pytest.raises(ValueError, match="not 90"):
        gc.solve(vehicle, track, rho=90)
    with pytest.raises(ValueError, match="nodes_per_s has to be positive"):
        gc.solve(vehicle, track, nodes_per_s=0)
    with pytest.raises(ValueError, match="wind has to be 3 numbers, is 4.0"):
        gc.solve(vehicle, track, wind=4.0)


def test_sample_outside_of_the_plan(setup):
    vehicle, track, plan = setup
    x, _ = plan.sample(-1)
    assert np.allclose(x, plan.x[0]) and np.allclose(x[:3], track.start[0])
    stop = gc.solve(vehicle, track.with_order([0, 1]).with_end([4, 0, 2]))
    x, u = stop.sample(stop.total + 2)
    assert np.linalg.norm(x[:3] - [4, 0, 2]) < 0.2 and np.linalg.norm(x[3:6]) < 0.1 and np.linalg.norm(x[10:13]) < 0.1
    assert np.allclose(u.sum(), vehicle.mass * 9.8066, rtol=0.02)


def test_limits_between_the_nodes(setup):
    vehicle, track, plan = setup
    over = [
        (np.abs(p.table(0.001)[:, 11:14]) / vehicle.omega_max).max()
        for p in (plan, gc.solve(vehicle, track, nodes_per_s=50))
    ]
    assert (np.abs(plan.x[:, 10:13]) <= np.array(vehicle.omega_max) + 1e-6).all()
    assert over[1] < over[0] < 1.1 and over[1] < 1.02


def test_race_keeps_the_time_of_the_plan(setup):
    vehicle, track, plan = setup
    race = gc.Race(vehicle, track, plan, seed=4)
    assert race.state == "ready"
    assert race.run() == "finished"
    assert abs(race.splits[-1] / plan.total - 1) < 0.02
    log = race.log
    assert log["x_true"].shape == (len(log["t"]), 17)


def test_new_line_while_flying(setup):
    vehicle, track, _ = setup
    ends = []
    for replan in (True, False):
        planner = gc.Planner(vehicle, track)
        plan = planner.iterate()
        race = gc.Race(vehicle, track, plan)
        while race.step(10) == "racing":
            gate = track.gates[2]
            gate = gate.with_pose(np.add(gate.p, [0, 1.5 * np.sin(2 * race.t), 0]))
            if replan:
                planner.set_gate(2, gate)
                plan = planner.iterate(1)
            race.set_plan(track.with_gate(2, gate), plan)
        ends.append((race.state, len(race.splits)))
    assert ends[0] == ("finished", 8) and ends[1][0] in ("crashed", "missed", "failsafe")


def test_same_seed_same_race(setup):
    a, b = (gc.Race(*setup, seed=7) for _ in range(2))
    a.run(), b.run()
    assert np.array_equal(a.log["x_true"], b.log["x_true"])


def test_race_says_what_is_wrong(setup):
    vehicle, track, plan = setup
    for wrong, says in [
        (lambda: gc.Race(vehicle, track), "driver mpc needs a plan"),
        (lambda: gc.Race(vehicle, track, plan, "lqr"), "unknown driver lqr, there are mpc, geometric and rates"),
        (lambda: gc.Race(vehicle, track, plan, sensors="gps"), "there are race, vio and perfect"),
        (lambda: gc.Race(vehicle, track, plan, wind=3), "wind has to be 3 numbers"),
        (lambda: gc.Race(vehicle, track, plan, gust=-1), "gust has to be 0 or more"),
        (lambda: gc.Race(vehicle, track, plan).command([0, 0, 0], 9), 'command needs driver="rates"'),
        (lambda: gc.Race(vehicle, track, driver="rates").command([np.nan, 0, 0], 9), "rates has to be finite"),
        (lambda: gc.Race(vehicle, track, driver="rates").command([0, 0, 0], np.nan), "thrust has to be finite"),
        (lambda: gc.Race(*setup, state_error=np.zeros((2, 9))), "state_error has to be rows of 10 numbers"),
        (lambda: gc.Race(*setup, state_error=[[0] * 9 + [np.nan]]), "state_error has to be finite"),
        (lambda: gc.Race(*setup, state_error=np.zeros((2, 10))), "the times of state_error have to rise"),
    ]:
        with pytest.raises(ValueError, match=says):
            wrong()


def test_how_a_race_ends_without_a_finish(setup):
    vehicle, track, plan = setup
    away = track.with_gate(6, track.gates[6].with_pose([-2.8, 6.8, 9]))
    race = gc.Race(vehicle, away, plan)
    assert race.run() == "missed" and len(race.splits) == 6 and race.crashed_at is None
    gate, at = track.gates[2], plan.x[plan.gate_node[2], :3]
    post = gate.with_pose(at + 1.27 * np.array([-np.sin(gate.yaw), np.cos(gate.yaw), 0]))
    race = gc.Race(vehicle, track.with_gate(2, post), plan)
    assert race.run() == "crashed" and race.crashed_at == 2 and race.gap < 0
    race = gc.Race(vehicle, track, driver="rates")
    race.command([0, 0, 0], 0)
    assert race.run(5) == "crashed" and race.crashed_at is None and race.gap > 0


def test_what_flies_is_another_vehicle(setup):
    vehicle, track, plan = setup
    race = gc.Race(vehicle, track, plan, real=vehicle.replace(mass=0.8))
    assert race.run() == "finished" and race.gap > 0
    assert np.allclose(race.estimate["rotor_scale"], 0.75 / 0.8, atol=0.05)


def test_estimate_in_flight(setup):
    race = gc.Race(*setup, rotor_scale=[1, 1, 0.8, 1], wind=[3, 0, 0], seed=3)
    assert {k: v.tolist() for k, v in race.estimate.items()} == dict(rotor_scale=[1] * 4, wind=[0] * 3, d_acc=[0] * 3)
    race.run()
    now, log = race.estimate, race.log
    assert np.allclose(now["rotor_scale"], [1, 1, 0.8, 1], atol=0.07) and np.allclose(now["wind"], [3, 0, 0], atol=0.8)
    assert np.array_equal(now["d_acc"], log["d_acc"][-1]) and np.array_equal(now["rotor_scale"], log["eta"][-1])
    nominal = gc.Race(*setup, rotor_scale=[1, 1, 0.9, 1], adapt=False)
    nominal.run()
    assert nominal.estimate["rotor_scale"].tolist() == [1] * 4


@pytest.mark.parametrize("driver", ["mpc", "geometric"])
def test_state_error_moves_the_line(setup, driver):
    def fly(error):
        race = gc.Race(*setup, driver, state_error=error, seed=1)
        assert race.run() == "finished"
        return race.log

    at = np.array([[0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0]])
    true, wrong = fly(np.zeros((1, 10))), fly(at)
    assert np.allclose((wrong["x_est"] - wrong["x_true"])[:, 1], 0.1, atol=1e-5)
    n = min(len(true["t"]), len(wrong["t"]))
    assert abs((wrong["x_true"][:n, 1] - true["x_true"][:n, 1])[100:].mean() + 0.1) < 0.02


def test_commands_from_outside(setup):
    vehicle, track, _ = setup
    ends = []
    for least in (0, -5):
        race = gc.Race(vehicle, track, driver="rates")
        race.command([0, 0, 1.5], 1.2 * 9.81 * vehicle.mass)
        assert race.step(500) == "racing"
        assert abs(race.x[12] - 1.5) < 0.1 and race.x[5] > 0.5 and abs(race.t - 0.5) < 1e-9
        race.command([0, 0, 0], least)
        assert race.run(5) == "crashed" and race.step(100) == "crashed"
        ends.append(race.x)
    assert np.array_equal(*ends)


def test_mpc_through_the_commands(setup):
    vehicle, track, plan = setup
    race, mpc = gc.Race(vehicle, track, driver="rates", rotor_scale=[1, 1, 0.9, 1], seed=1), gc.Mpc(vehicle, plan)
    while race.step(10) == "racing" and race.t < plan.total + 1:
        mpc.tick(race.x, **race.estimate)
        race.command(*mpc.rates())
    assert race.state == "finished" and abs(race.splits[-1] / plan.total - 1) < 0.05


@pytest.mark.parametrize("axis, size, ms", [(0, 3, 92), (1, 3, 92), (2, 1, 115)])
def test_lag_of_the_rate_loop(setup, axis, size, ms):
    vehicle, track, _ = setup
    race = gc.Race(vehicle, track.with_start([0, 0, 50]), driver="rates", sensors="perfect", estimator=False)
    race.step(100)
    rates = np.eye(3)[axis] * size
    race.command(rates, vehicle.mass * 9.8066)
    took = 0
    while race.x[10 + axis] < (1 - np.exp(-1)) * size:
        race.step(1)
        took += 1
    assert abs(took - ms) < 8


def test_race_ends_at_rest(setup):
    vehicle, track, _ = setup
    track = track.with_order([0, 1]).with_end([4, 0, 2])
    race = gc.Race(vehicle, track, gc.solve(vehicle, track))
    assert race.run() == "finished" and len(race.splits) == 2
    assert np.linalg.norm(race.x[:3] - [4, 0, 2]) < 0.25 and np.linalg.norm(race.x[3:6]) < 0.6


def test_mpc_in_another_loop(setup):
    vehicle, _, plan = setup
    mpc = gc.Mpc(vehicle, plan)
    x, _ = plan.sample(0)
    x[:3] += [0.05, -0.05, 0.03]
    off = []
    for _ in range(int(plan.total / 0.01)):
        x = gc.step(vehicle, x, mpc.tick(x), 0.01, 2)
        assert mpc.status == "ok"
        off.append(np.linalg.norm(x[:3] - plan.sample(mpc.theta + 0.01)[0][:3]))
    assert abs(mpc.theta - plan.total) < 0.05
    assert np.sqrt(np.mean(np.square(off))) < 0.05
    rates, thrust, accel = mpc.rates()
    assert len(rates) == len(accel) == 3 and 0 < thrust < 4 * vehicle.f_max


def test_geometric_controller_and_weights(setup):
    race = gc.Race(*setup, driver="geometric", seed=2)
    assert race.run() == "finished" and np.isnan(race.log["horizon"]).all()
    calm = gc.Race(*setup, seed=2, mpc={"r": 0.5, "qp_iters": 8})
    assert calm.run() == "finished"
    with pytest.raises(TypeError):
        gc.Race(*setup, mpc={"weight": 1})
