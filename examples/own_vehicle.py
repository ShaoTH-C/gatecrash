"""A quadrotor from its data sheet and a track of waypoints: how much is a lighter battery worth?"""

import gatecrash as gc

quad = gc.Vehicle(
    name="5 inch",
    mass=0.68,
    inertia=[0.0028, 0.0025, 0.0045],
    rotor_xy=[[0.08, -0.08], [-0.08, 0.08], [-0.08, -0.08], [0.08, 0.08]],
    kappa=0.014,
    f_max=13.0,
    omega_max=[12, 12, 5],
    motor_tau=0.03,
    drag=[0.35, 0.35, 0.4],
    v_pitch=45,  # 4.3 inch of pitch, 25000 rpm
)
points = [[8, 0, 2], [12, 6, 3], [4, 9, 1.5], [-2, 5, 2.5]]
track = gc.Track([gc.Gate(p, r=0.3) for p in points], start=[0, 0, 1]).laps(2)

for mass in (0.74, 0.68, 0.62):
    drag = [d * quad.mass / mass for d in quad.drag]
    plan = gc.solve(quad.replace(mass=mass, drag=drag), track)
    print(f"{mass:.2f} kg  {plan.total:.3f} s")
