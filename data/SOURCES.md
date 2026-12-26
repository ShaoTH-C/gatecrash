# Sources of the values in `data/`

| File | Values | Repository, file | Commit | Licence |
|---|---|---|---|---|
| `vehicles/cpc.json` | mass, inertia, arm 0.15 m, thrust range, torque ratio | [uzh-rpg/rpg_time_optimal](https://github.com/uzh-rpg/rpg_time_optimal) `quads/quad.yaml` | f5541b6 | GPL-3.0, numbers only |
| `vehicles/cpc.json` | yaw rate 3 rad/s, arms at 45 degrees, 6.879 N per rotor | [FSC-Lab/TOGT-Planner](https://github.com/FSC-Lab/TOGT-Planner) `parameters/cpc/cpc_quad.yaml` | 0ed9afb | MIT |
| `vehicles/kingfisher.json` | mass, inertia, rotor positions, thrust range, torque ratio, motor time constant, body rate limits | [uzh-rpg/agile_flight](https://github.com/uzh-rpg/agile_flight) `envsim/parameters/quads/kingfisher.yaml` | 03dc117 | MIT |
| `vehicles/kingfisher.json` | thrust map, linear drag 0.26, 0.26, 0.30 N/(m/s) divided by 0.75 kg | same, `envsim/parameters/quads/blackbird.yaml` | 03dc117 | MIT |
| `vehicles/kingfisher.json` | open-circuit voltage, cell resistance | Bauersfeld and Scaramuzza, RA-L 2022, [arXiv 2109.04741](https://arxiv.org/abs/2109.04741), Table I | | |
| `vehicles/kingfisher.json` | thrust against pack voltage | [uzh-rpg/data_driven_mpc](https://github.com/uzh-rpg/data_driven_mpc) `colibri.yaml` | | GPL-3.0, numbers only |
| `vehicles/kingfisher.json` | power per thrust, 866 W at 29.16 N | Kaufmann et al., Nature 2023, Extended Data Table 1d | | |
| `vehicles/kingfisher.json` | thrust loss speed 48 m/s, pitch times top speed of a 5x4.3 inch propeller | estimate | | |
| `tracks/split-s.json` | gate centres, headings, opening 2.4 m; the margin of 0.25 m is ours | FSC-Lab/TOGT-Planner `resources/racetrack/race_uzh_19g.yaml` | 0ed9afb | MIT |
| `tracks/split-s-19g.json` | the same gates as published plans use them: the centre passes within 1.6 m, which is the opening less the margin of 0.8 m in the file | same | 0ed9afb | MIT |
| `tracks/split-s-19wp.json` | waypoints, tolerance 0.3 m | same, `resources/racetrack/race_uzh_19wp.yaml` | 0ed9afb | MIT |
| `tracks/alphapilot.json` | gate centres and headings; the file has no opening, 2.4 m and the margin of 0.25 m are ours | uzh-rpg/agile_flight `envsim/parameters/tracks/AlphaPilot.yaml` | 03dc117 | MIT |
| `tracks/figure8.json`, `tracks/oval.json` | | gatecrash | | |
| `../bench/out/state_errors.json` | Simulation statistics from replaying GateFusion errors against motion capture for eight flights. Each error trace was reduced to one median per 33 ms. Only summary statistics and race outcomes are included. | [tii-racing/drone-racing-dataset](https://github.com/tii-racing/drone-racing-dataset), Bosello et al. | v3.0.0 | CC BY 4.0 |

Drag is applied by both public simulators of the same group as a force in body axes, linear in the speed, divided by the mass:
`flightmare` `flightlib/src/objects/quadrotor.cpp` (commit 9707f45) and the Agilicious drag model patched by
`uzh-rpg/marl-racing` `patches/agilicious.patch` (acd93ad). `aero_coeff_1` in `uzh-rpg/dodgedrone_simulation` (565438b)
carries the unit N/(m/s) next to the same numbers.
