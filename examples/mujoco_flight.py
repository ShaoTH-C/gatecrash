"""The controller in somebody else's simulator: MuJoCo has the rigid body, the rotors and the drag, gatecrash only the MPC."""

import gatecrash as gc
import mujoco
import numpy as np

vehicle, track = gc.Vehicle.load("kingfisher"), gc.Track.load("split-s")
plan = gc.solve(vehicle, track, rho=0.9)
v = vehicle.to_dict()


def text(a):
    return " ".join(f"{b:.6g}" for b in np.atleast_1d(a))


sites = "".join(f'<site name="r{i}" pos="{text(p)} 0"/>' for i, p in enumerate(v["rotor_xy"]))
rotors = "".join(
    f'<general site="r{i}" gear="0 0 1 0 0 {s * v["kappa"]:.6g}" dyntype="filterexact" dynprm="{v["motor_tau"]}"'
    f' ctrllimited="true" ctrlrange="0 {v["f_max"]}"/>'
    for i, s in enumerate(v["spin"])
)
model = mujoco.MjModel.from_xml_string(f"""
<mujoco>
  <option timestep="0.001" integrator="RK4" gravity="0 0 -9.8066"/>
  <worldbody>
    <body name="quad">
      <freejoint/>
      <inertial pos="0 0 0" mass="{v["mass"]}" diaginertia="{text(v["inertia"])}"/>
      {sites}
    </body>
  </worldbody>
  <actuator>{rotors}</actuator>
</mujoco>""")
data = mujoco.MjData(model)
p, yaw = track.start
x = vehicle.hover(p, yaw)
data.qpos[:], data.act[:] = np.r_[x[:3], x[6:10]], x[13:]

arms = np.array(v["rotor_xy"])
wrench = np.array([np.ones(4), arms[:, 1], -arms[:, 0], v["kappa"] * np.array(v["spin"])])

mpc = gc.Mpc(vehicle, plan)
off, rot = [], np.zeros(9)
while mpc.theta < plan.total:
    x = np.r_[data.qpos[:3], data.qvel[:3], data.qpos[3:], data.qvel[3:], data.act]
    data.ctrl[:] = mpc.tick(x)
    for _ in range(10):
        mujoco.mju_quat2Mat(rot, data.qpos[3:])
        r = rot.reshape(3, 3)
        air = r.T @ data.qvel[:3]
        lost = -air[2] / v["v_pitch"] * wrench @ data.act
        data.xfrc_applied[1, :3] = r @ ([0, 0, lost[0]] - v["mass"] * np.array(v["drag"]) * air)
        data.xfrc_applied[1, 3:] = r @ lost[1:]
        mujoco.mj_step(model, data)
    off.append(np.linalg.norm(data.qpos[:3] - plan.sample(mpc.theta + 0.01)[0][:3]))

print(f"plan {plan.total:.3f} s, flown in {data.time:.3f} s")
print(f"distance from the plan: {100 * np.sqrt(np.mean(np.square(off))):.1f} cm rms, {100 * max(off):.1f} cm at most")
