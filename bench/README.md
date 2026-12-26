# Benchmarks

These tables summarize the [recorded runs](out/). Run `python bench/report.py` to rebuild this page. New experiments write to `bench/local/` by default.
The simulator uses assumed sensor noise and thrust-loss coefficients. See the [model](../ARCHITECTURE.md).

The default configuration uses vehicle `kingfisher`, plans at rho 0.9, which is 90 % of the motor limit, and a simulator with
noisy, delayed sensors, the Kalman filter and the online estimate of rotor strength and wind in the loop. A race starts from a stand, 3 cm and
2 degrees off (one sigma). "Off the line" is the distance of the true position from the planned line, rms over the race. ± and the range behind
a finish count are 95 % intervals.

## Published plans

`python bench/plan_published.py --ipopt`

Split-S with the vehicle and the limits of the published plans, until the vehicle rests within 5 cm of the end point. IPOPT with
MUMPS and compiled derivatives gets the same problem on the same nodes, from the same kind of first guess, down to a tolerance of 1e-5. Times
are the median of three runs on one core of a Core i7-14650HX. The planner is asked for 16 and for 32 nodes per second and takes more by itself
when a start does not get through, which is what happened in the first row. The second table compares the last plan with the published laps: CPC
([arXiv 2108.04537](https://arxiv.org/abs/2108.04537)), Zhou et al. ([arXiv 2305.02772](https://arxiv.org/abs/2305.02772)) and AOS as given
in Table III of [arXiv 2407.17944](https://arxiv.org/abs/2407.17944), AOS-TOGT as given in the README of
[TOGT-Planner](https://github.com/FSC-Lab/TOGT-Planner). Their solve times are from other machines.

| through | nodes | lap | solved in | IPOPT | solved in |
| --- | --- | --- | --- | --- | --- |
| 19 waypoints of 0.3 m | 866 | 17.610 s | 5.74 s | 17.610 s | 10.6 s |
| 19 waypoints of 0.3 m | 866 | 17.610 s | 2.01 s | 17.610 s | 9.9 s |
| 19 gates of 1.6 m | 435 | 16.542 s | 1.84 s | 16.541 s | 6.0 s |
| 19 gates of 1.6 m | 866 | 16.525 s | 3.20 s | 16.525 s | 9.9 s |

| through | published by | lap | solved in | ours |
| --- | --- | --- | --- | --- |
| 19 waypoints of 0.3 m | CPC | 17.58 s | 2718 s | +0.2% |
| 19 waypoints of 0.3 m | Zhou et al. | 17.58 s | 61.32 s | +0.2% |
| 19 waypoints of 0.3 m | AOS | 17.89 s | 6.24 s | -1.6% |
| 19 gates of 1.6 m | AOS-TOGT | 16.83 s | not given | -1.8% |

## Four tracks

`python bench/closed_loop.py`

50 races per row. The least gap is the closest any of them came to a frame.

| track | rho | plan | controller | finished | flown | off the line | least gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| split-s | 0.90 | 6.181 s | mpc | 50/50 (93-100 %) | 6.183 s | 1.4 ±0.1 cm | 23 cm |
| split-s | 0.90 | 6.181 s | geometric | 50/50 (93-100 %) | 6.187 s | 2.1 ±0.1 cm | 19 cm |
| split-s | 0.95 | 6.012 s | mpc | 50/50 (93-100 %) | 6.014 s | 1.4 ±0.1 cm | 23 cm |
| split-s | 0.95 | 6.012 s | geometric | 50/50 (93-100 %) | 6.017 s | 2.2 ±0.1 cm | 19 cm |
| figure8 | 0.90 | 4.887 s | mpc | 50/50 (93-100 %) | 4.889 s | 1.3 ±0.1 cm | 23 cm |
| figure8 | 0.90 | 4.887 s | geometric | 50/50 (93-100 %) | 4.891 s | 1.9 ±0.1 cm | 22 cm |
| figure8 | 0.95 | 4.756 s | mpc | 50/50 (93-100 %) | 4.758 s | 1.3 ±0.1 cm | 23 cm |
| figure8 | 0.95 | 4.756 s | geometric | 50/50 (93-100 %) | 4.761 s | 2.0 ±0.1 cm | 22 cm |
| oval | 0.90 | 5.075 s | mpc | 50/50 (93-100 %) | 5.078 s | 1.7 ±0.1 cm | 23 cm |
| oval | 0.90 | 5.075 s | geometric | 50/50 (93-100 %) | 5.080 s | 2.3 ±0.1 cm | 19 cm |
| oval | 0.95 | 4.941 s | mpc | 50/50 (93-100 %) | 4.945 s | 1.9 ±0.1 cm | 23 cm |
| oval | 0.95 | 4.941 s | geometric | 50/50 (93-100 %) | 4.946 s | 2.3 ±0.1 cm | 20 cm |
| alphapilot | 0.90 | 9.734 s | mpc | 50/50 (93-100 %) | 9.736 s | 1.4 ±0.0 cm | 22 cm |
| alphapilot | 0.90 | 9.734 s | geometric | 50/50 (93-100 %) | 9.738 s | 2.0 ±0.1 cm | 22 cm |
| alphapilot | 0.95 | 9.472 s | mpc | 50/50 (93-100 %) | 9.499 s | 1.4 ±0.1 cm | 23 cm |
| alphapilot | 0.95 | 9.472 s | geometric | 50/50 (93-100 %) | 9.502 s | 2.2 ±0.1 cm | 22 cm |

## Weak rotor, wind, payload

`python bench/faults.py`

Split-S, 50 races per row. Neither plan nor controller know of the fault. The fastest line lets the vehicle fly
sideways (`eps_side=0`), the default one keeps its nose near the path.

| plan | fault | controller | finished | flown | off the line |
| --- | --- | --- | --- | --- | --- |
| 6.100 s | none | mpc, no adaptation | 50/50 (93-100 %) | 6.102 s | 1.3 ±0.1 cm |
| 6.100 s | none | mpc | 50/50 (93-100 %) | 6.100 s | 1.4 ±0.1 cm |
| 6.100 s | none | geometric | 50/50 (93-100 %) | 6.106 s | 1.8 ±0.1 cm |
| 6.100 s | rotor 3 at 0.8 | mpc, no adaptation | 0/50 (0-7 %) | - | 27.3 ±0.1 cm |
| 6.100 s | rotor 3 at 0.8 | mpc | 50/50 (93-100 %) | 6.523 s | 1.6 ±0.1 cm |
| 6.100 s | rotor 3 at 0.8 | geometric | 50/50 (93-100 %) | 6.530 s | 4.4 ±0.1 cm |
| 6.100 s | wind 5 m/s | mpc, no adaptation | 50/50 (93-100 %) | 6.169 s | 13.0 ±0.1 cm |
| 6.100 s | wind 5 m/s | mpc | 50/50 (93-100 %) | 6.181 s | 1.7 ±0.1 cm |
| 6.100 s | wind 5 m/s | geometric | 50/50 (93-100 %) | 6.189 s | 4.8 ±0.1 cm |
| 6.100 s | +100 g | mpc, no adaptation | 30/50 (46-72 %) | 6.359 s | 23.4 ±0.5 cm |
| 6.100 s | +100 g | mpc | 50/50 (93-100 %) | 6.279 s | 1.5 ±0.1 cm |
| 6.100 s | +100 g | geometric | 50/50 (93-100 %) | 6.283 s | 2.8 ±0.1 cm |
| 6.181 s | none | mpc, no adaptation | 50/50 (93-100 %) | 6.186 s | 1.2 ±0.1 cm |
| 6.181 s | none | mpc | 50/50 (93-100 %) | 6.183 s | 1.4 ±0.1 cm |
| 6.181 s | none | geometric | 50/50 (93-100 %) | 6.187 s | 2.1 ±0.1 cm |
| 6.181 s | rotor 3 at 0.8 | mpc, no adaptation | 50/50 (93-100 %) | 6.487 s | 12.8 ±0.1 cm |
| 6.181 s | rotor 3 at 0.8 | mpc | 50/50 (93-100 %) | 6.576 s | 1.5 ±0.1 cm |
| 6.181 s | rotor 3 at 0.8 | geometric | 50/50 (93-100 %) | 6.593 s | 5.1 ±0.1 cm |
| 6.181 s | wind 5 m/s | mpc, no adaptation | 50/50 (93-100 %) | 6.245 s | 11.6 ±0.1 cm |
| 6.181 s | wind 5 m/s | mpc | 50/50 (93-100 %) | 6.257 s | 1.5 ±0.1 cm |
| 6.181 s | wind 5 m/s | geometric | 50/50 (93-100 %) | 6.261 s | 3.3 ±0.1 cm |
| 6.181 s | +100 g | mpc, no adaptation | 50/50 (93-100 %) | 6.406 s | 21.2 ±0.1 cm |
| 6.181 s | +100 g | mpc | 50/50 (93-100 %) | 6.356 s | 1.5 ±0.1 cm |
| 6.181 s | +100 g | geometric | 50/50 (93-100 %) | 6.353 s | 2.5 ±0.1 cm |

## Wind

`python bench/wind.py`

Wind from 10 directions, 2 races each, flown on the line for no wind and whole rotors. The replanned lap assumes known wind and rotor strengths and uses the full motor limit.

![Wind sensitivity](../docs/wind.png)

| track | back right rotor | wind | replanned | mpc | flown | off the line | geometric | flown | off the line |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| split-s | 1 | 0 m/s | 5.859 s | 20/20 (84-100 %) | 6.180 s | 1.9 ±0.1 cm | 20/20 (84-100 %) | 6.184 s | 2.8 ±0.2 cm |
| split-s | 1 | 2 m/s | 5.867 s | 20/20 (84-100 %) | 6.181 s | 1.9 ±0.1 cm | 20/20 (84-100 %) | 6.185 s | 3.1 ±0.2 cm |
| split-s | 1 | 4 m/s | 5.886 s | 20/20 (84-100 %) | 6.225 s | 2.0 ±0.1 cm | 20/20 (84-100 %) | 6.234 s | 4.6 ±0.3 cm |
| split-s | 1 | 6 m/s | 5.922 s | 20/20 (84-100 %) | 6.302 s | 2.0 ±0.1 cm | 20/20 (84-100 %) | 6.321 s | 6.5 ±0.4 cm |
| split-s | 1 | 8 m/s | 5.972 s | 20/20 (84-100 %) | 6.403 s | 2.1 ±0.2 cm | 19/20 (76-99 %) | 6.437 s | 8.9 ±0.7 cm |
| split-s | 0.8 | 0 m/s | 6.407 s | 20/20 (84-100 %) | 6.574 s | 2.0 ±0.1 cm | 20/20 (84-100 %) | 6.595 s | 6.0 ±0.1 cm |
| split-s | 0.8 | 2 m/s | 6.415 s | 20/20 (84-100 %) | 6.595 s | 2.0 ±0.1 cm | 20/20 (84-100 %) | 6.621 s | 7.1 ±0.3 cm |
| split-s | 0.8 | 4 m/s | 6.440 s | 20/20 (84-100 %) | 6.659 s | 2.1 ±0.1 cm | 20/20 (84-100 %) | 6.695 s | 8.9 ±0.5 cm |
| split-s | 0.8 | 6 m/s | 6.483 s | 20/20 (84-100 %) | 6.776 s | 2.1 ±0.2 cm | 20/20 (84-100 %) | 6.820 s | 10.6 ±1.0 cm |
| split-s | 0.8 | 8 m/s | 6.547 s | 20/20 (84-100 %) | 6.935 s | 2.2 ±0.2 cm | 20/20 (84-100 %) | 6.988 s | 11.9 ±1.3 cm |
| alphapilot | 1 | 0 m/s | 9.233 s | 20/20 (84-100 %) | 9.728 s | 1.7 ±0.1 cm | 20/20 (84-100 %) | 9.733 s | 2.4 ±0.1 cm |
| alphapilot | 1 | 2 m/s | 9.246 s | 20/20 (84-100 %) | 9.749 s | 1.7 ±0.1 cm | 20/20 (84-100 %) | 9.754 s | 2.5 ±0.1 cm |
| alphapilot | 1 | 4 m/s | 9.287 s | 20/20 (84-100 %) | 9.861 s | 1.8 ±0.1 cm | 20/20 (84-100 %) | 9.866 s | 2.9 ±0.1 cm |
| alphapilot | 1 | 6 m/s | 9.356 s | 20/20 (84-100 %) | 10.015 s | 1.8 ±0.1 cm | 20/20 (84-100 %) | 10.020 s | 3.5 ±0.1 cm |
| alphapilot | 1 | 8 m/s | 9.457 s | 20/20 (84-100 %) | 10.214 s | 1.9 ±0.1 cm | 20/20 (84-100 %) | 10.220 s | 4.3 ±0.2 cm |
| alphapilot | 0.8 | 0 m/s | 10.186 s | 20/20 (84-100 %) | 10.483 s | 2.3 ±0.0 cm | 20/20 (84-100 %) | 10.498 s | 4.2 ±0.0 cm |
| alphapilot | 0.8 | 2 m/s | 10.204 s | 20/20 (84-100 %) | 10.513 s | 2.3 ±0.0 cm | 20/20 (84-100 %) | 10.528 s | 4.3 ±0.1 cm |
| alphapilot | 0.8 | 4 m/s | 10.258 s | 20/20 (84-100 %) | 10.617 s | 2.3 ±0.0 cm | 20/20 (84-100 %) | 10.631 s | 4.5 ±0.1 cm |
| alphapilot | 0.8 | 6 m/s | 10.351 s | 20/20 (84-100 %) | 10.820 s | 2.3 ±0.1 cm | 20/20 (84-100 %) | 10.832 s | 4.7 ±0.2 cm |
| alphapilot | 0.8 | 8 m/s | 10.487 s | 20/20 (84-100 %) | 11.106 s | 2.4 ±0.1 cm | 20/20 (84-100 %) | 11.117 s | 4.8 ±0.2 cm |

## Another vehicle than the model

`python bench/sensitivity.py`

Split-S, 20 races per row. Plan and controller believe the model, the simulator flies a vehicle that differs in one
number. The replanned lap is a plan for that vehicle up to its motor limit.

![Parameter sensitivity](../docs/sensitivity.png)

| real / model |  | replanned | mpc | flown | off the line | geometric | flown | off the line |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mass | 0.9 | 5.572 s | 20/20 (84-100 %) | 6.185 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.196 s | 2.6 ±0.2 cm |
| mass | 0.95 | 5.722 s | 20/20 (84-100 %) | 6.184 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.191 s | 2.3 ±0.2 cm |
| mass | 1 | 5.859 s | 20/20 (84-100 %) | 6.182 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.186 s | 2.1 ±0.2 cm |
| mass | 1.05 | 5.991 s | 20/20 (84-100 %) | 6.181 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.183 s | 2.1 ±0.2 cm |
| mass | 1.1 | 6.123 s | 20/20 (84-100 %) | 6.260 s | 1.5 ±0.1 cm | 20/20 (84-100 %) | 6.258 s | 2.2 ±0.2 cm |
| mass | 1.15 | 6.253 s | 20/20 (84-100 %) | 6.405 s | 1.7 ±0.1 cm | 20/20 (84-100 %) | 6.402 s | 2.6 ±0.2 cm |
| drag | 0 | 5.696 s | 20/20 (84-100 %) | 6.282 s | 4.4 ±0.1 cm | 20/20 (84-100 %) | 6.323 s | 7.4 ±0.1 cm |
| drag | 0.5 | 5.771 s | 20/20 (84-100 %) | 6.173 s | 2.2 ±0.1 cm | 20/20 (84-100 %) | 6.161 s | 5.3 ±0.1 cm |
| drag | 1 | 5.859 s | 20/20 (84-100 %) | 6.182 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.186 s | 2.1 ±0.2 cm |
| drag | 1.5 | 5.957 s | 20/20 (84-100 %) | 6.201 s | 2.1 ±0.1 cm | 20/20 (84-100 %) | 6.231 s | 4.9 ±0.2 cm |
| drag | 2 | 6.085 s | 20/20 (84-100 %) | 6.286 s | 4.5 ±0.1 cm | 20/20 (84-100 %) | 6.368 s | 11.2 ±0.2 cm |
| motor time constant | 0.5 | 5.840 s | 20/20 (84-100 %) | 6.179 s | 1.6 ±0.1 cm | 20/20 (84-100 %) | 6.188 s | 5.3 ±0.2 cm |
| motor time constant | 0.75 | 5.849 s | 20/20 (84-100 %) | 6.181 s | 1.5 ±0.1 cm | 20/20 (84-100 %) | 6.186 s | 3.1 ±0.2 cm |
| motor time constant | 1 | 5.859 s | 20/20 (84-100 %) | 6.182 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.186 s | 2.1 ±0.2 cm |
| motor time constant | 1.25 | 5.868 s | 20/20 (84-100 %) | 6.184 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.195 s | 4.8 ±0.2 cm |
| motor time constant | 1.5 | 5.877 s | 20/20 (84-100 %) | 6.187 s | 1.4 ±0.1 cm | 15/20 (53-89 %) | 6.259 s | 12.0 ±0.8 cm |
| motor time constant | 2 | 5.894 s | 20/20 (84-100 %) | 6.197 s | 1.9 ±0.1 cm | 0/20 (0-16 %) | - | 85.3 ±19.8 cm |
| thrust loss speed | 0.7 | 5.981 s | 20/20 (84-100 %) | 6.217 s | 2.0 ±0.1 cm | 20/20 (84-100 %) | 6.246 s | 5.9 ±0.3 cm |
| thrust loss speed | 0.85 | 5.915 s | 20/20 (84-100 %) | 6.184 s | 1.6 ±0.1 cm | 20/20 (84-100 %) | 6.191 s | 2.7 ±0.2 cm |
| thrust loss speed | 1 | 5.859 s | 20/20 (84-100 %) | 6.182 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.186 s | 2.1 ±0.2 cm |
| thrust loss speed | 1.2 | 5.816 s | 20/20 (84-100 %) | 6.181 s | 1.3 ±0.1 cm | 20/20 (84-100 %) | 6.182 s | 2.1 ±0.2 cm |
| thrust loss speed | 1.5 | 5.768 s | 20/20 (84-100 %) | 6.181 s | 1.4 ±0.1 cm | 20/20 (84-100 %) | 6.178 s | 3.0 ±0.2 cm |

## Estimator error replay

`python bench/state_errors.py recordings.json`

This section summarizes an earlier [replay experiment](../docs/replay.md). The controllers see the true state plus the recorded errors. The errors come from a Kalman filter on gate corners and
IMU, run on eight flights of the TII drone racing dataset and compared with its motion capture, between the first and the last moment above
2 m/s ([source](../data/SOURCES.md)). Body rates and rotor thrusts are the true ones, the rate loop has its noisy gyro.

Each recording starts at a random offset and reverses at the endpoints. Horizontal errors rotate with vehicle heading. Every recording has the same share of the 40 races per track. The room used is the least planned clearance minus the smallest simulated clearance. Values show the median, 95th percentile and maximum with a `margin` of 35 cm:

| flight | corners |  | position | velocity | attitude | room used, MPC |
| --- | --- | --- | --- | --- | --- | --- |
| 05a-ellipse | labels | 8 s | 5.0 cm | 0.18 m/s | 1.7° | 7 / 11 / 15 cm |
| 06a-ellipse | labels | 8 s | 4.8 cm | 0.17 m/s | 1.7° | 6 / 13 / 19 cm |
| 11a-lemniscate | labels | 10 s | 6.2 cm | 0.14 m/s | 2.5° | 7 / 13 / 14 cm |
| 12a-lemniscate | labels | 10 s | 5.0 cm | 0.12 m/s | 2.7° | 5 / 9 / 10 cm |
| 17a-trackRATM | labels | 18 s | 7.4 cm | 0.19 m/s | 1.5° | 10 / 17 / 18 cm |
| 18a-trackRATM | labels | 18 s | 10.5 cm | 0.27 m/s | 1.9° | 14 / 23 / 25 cm |
| 01p-ellipse | network | 100 s | 2.4 cm | 0.10 m/s | 1.0° | 4 / 12 / 16 cm |
| 07p-lemniscate | network | 98 s | 2.3 cm | 0.07 m/s | 1.0° | 2 / 6 / 6 cm |

Races finished on the four tracks, by the `margin` of the gates:

|  | 0 cm | 5 cm | 10 cm | 15 cm | 20 cm | 25 cm | 35 cm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MPC | 0/160 | 57/160 | 117/160 | 146/160 | 155/160 | 159/160 | 160/160 |
| geometric controller | 0/160 | 37/160 | 85/160 | 131/160 | 146/160 | 157/160 | 160/160 |
| LQR | 0/160 | 65/160 | 111/160 | 134/160 | 141/160 | 144/160 | 144/160 |
| the true state, all three | 0/480 | 480/480 | 480/480 |  |  |  |  |
| planned lap, Split-S | 5.97 s | 6.01 s | 6.05 s | 6.10 s | 6.14 s | 6.18 s | 6.27 s |

Room used by track:

| track | MPC | geometric controller | LQR |
| --- | --- | --- | --- |
| split-s | 7 / 14 / 19 cm | 8 / 24 / 25 cm | 6 / 17 / 36 cm |
| figure8 | 7 / 18 / 23 cm | 8 / 22 / 26 cm | 6 / 16 / 19 cm |
| oval | 6 / 17 / 19 cm | 9 / 19 / 22 cm | 6 / 35 / 37 cm |
| alphapilot | 6 / 20 / 25 cm | 8 / 21 / 26 cm | 6 / 20 / 36 cm |
| all four | 6 / 18 / 25 cm | 8 / 22 / 26 cm | 6 / 20 / 37 cm |

The same recordings laid on the tracks in other ways, MPC:

|  | finished, `margin` 15 cm | room used |
| --- | --- | --- |
| as above | 146/160 | 6 / 18 / 25 cm |
| errors keep their direction in the room | 143/160 | 6 / 16 / 24 cm |
| time stretched from gate to gate | 154/160 | 4 / 14 / 25 cm |
| rows in random order, white noise of the same size | 160/160 | 3 / 5 / 9 cm |

`eps_side`, the price of sideslip, against the same errors:

| `eps_side` | MPC, 10 cm | MPC, 25 cm | geometric controller, 10 cm | geometric controller, 25 cm | LQR, 10 cm | LQR, 25 cm |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 124/160 | 158/160 | 105/160 | 158/160 | 123/160 | 145/160 |
| 0.0001 | 117/160 | 159/160 | 85/160 | 157/160 | 111/160 | 144/160 |

## Random tracks

`python bench/random_tracks.py`

Variants of the built-in tracks: every gate up to 1.5 m aside, 1 m up or 0.6 m down and turned by up to 34 degrees. The random walk
has 3 to 11 gates of 1.4 to 3 m, a third of them tilted, some of them passed twice. The gap is the one between the body and the nearest frame,
looked at every millisecond. One race on every line.

| tracks | lines found | median time | margin | least gap | finished | least gap flown | flown / plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| split-s | 100/100 | 272 ms | 25 cm | 24.7 cm | 100/100 (96-100 %) | 22.6 cm | 1.0003 |
| figure8 | 100/100 | 136 ms | 25 cm | 24.7 cm | 100/100 (96-100 %) | 22.4 cm | 1.0004 |
| oval | 100/100 | 153 ms | 25 cm | 24.8 cm | 100/100 (96-100 %) | 20.8 cm | 1.0006 |
| alphapilot | 100/100 | 226 ms | 25 cm | 24.8 cm | 100/100 (96-100 %) | 22.2 cm | 1.0002 |
| random walk | 100/100 | 138 ms | 15 cm | 14.8 cm | 100/100 (96-100 %) | 11.2 cm | 1.0005 |

## Moving gates

`python bench/moving_gates.py`

Two gates of the Split-S swing with a period of 3 s, 50 races per cell. The planner gets one iteration
per control tick. For "where it will be" it assumes that the gate goes straight on, for 0.4 s at most. When the new line cannot be flown yet the
race goes on with the last one, the last column says how often.

| swing | up to | first line kept | new line for where the gate is | for where it will be | ticks on an old line |
| --- | --- | --- | --- | --- | --- |
| 1 m | 1.0 m/s | 24/50 (35-61 %) | 47/50 (84-98 %) | 50/50 (93-100 %) | 2.0% |
| 2 m | 2.1 m/s | 7/50 (7-26 %) | 28/50 (42-69 %) | 48/50 (87-99 %) | 11.3% |
| 3 m | 3.1 m/s | 2/50 (1-13 %) | 15/50 (19-44 %) | 32/50 (50-76 %) | 20.3% |

## Nodes and small cost terms

`python bench/plan_mesh.py`

Plan time and iterations, - where it did not converge. The other two options stay at 16 nodes per second, `eps_r` 1e-4 and
`eps_side` 0.

| `nodes_per_s` | 8 | 12 | 16 | 24 | 32 | 48 |
| --- | --- | --- | --- | --- | --- | --- |
| split-s | 6.1052 s, 47 | 6.1038 s, 45 | 6.1002 s, 45 | 6.0967 s, 45 | 6.0960 s, 41 | 6.0971 s, 47 |
| figure8 | 4.8719 s, 36 | 4.8719 s, 37 | 4.8704 s, 34 | 4.8653 s, 34 | 4.8662 s, 36 | 4.8672 s, 37 |
| oval | 4.9610 s, 98 | 4.9606 s, 60 | 4.9592 s, 62 | 4.9558 s, 172 | 4.9572 s, 182 | 4.9558 s, 60 |
| alphapilot | 9.6660 s, 56 | 9.6670 s, 58 | 9.6670 s, 32 | 9.6623 s, 42 | 9.6583 s, 45 | 9.6593 s, 40 |

| `eps_r` | 1e-05 | 0.0001 | 0.001 |
| --- | --- | --- | --- |
| split-s | - | 6.1002 s, 45 | 6.1304 s, 39 |
| figure8 | 4.8679 s, 34 | 4.8704 s, 34 | 4.8982 s, 35 |
| oval | - | 4.9592 s, 62 | 4.9852 s, 74 |
| alphapilot | 9.6664 s, 38 | 9.6670 s, 32 | 9.6930 s, 33 |

| `eps_side` | 0 | 3e-05 | 0.0001 | 0.0003 |
| --- | --- | --- | --- | --- |
| split-s | 6.1002 s, 45 | 6.1478 s, 34 | 6.1811 s, 25 | 6.2213 s, 32 |
| figure8 | 4.8704 s, 34 | 4.8815 s, 25 | 4.8866 s, 24 | 4.8900 s, 24 |
| oval | 4.9592 s, 62 | 5.0579 s, 32 | 5.0750 s, 30 | 5.2097 s, 28 |
| alphapilot | 9.6670 s, 32 | 9.7244 s, 25 | 9.7338 s, 25 | 9.7385 s, 33 |

## Time

`python bench/timing.py`

One core of a Core i7-14650HX, through the Python interface. The best of five runs for every step, median and 99 % over the
steps: 80 moves of the gate, the ticks of one lap. After a move the planner iterates until the line can be flown.

|  | median | 99 % |
| --- | --- | --- |
| split-s: plan, 25 iterations, 164 nodes | 119.96 ms | 119.96 ms |
| figure8: plan, 24 iterations, 125 nodes | 92.74 ms | 92.74 ms |
| oval: plan, 30 iterations, 130 nodes | 123.72 ms | 123.72 ms |
| alphapilot: plan, 25 iterations, 208 nodes | 172.14 ms | 172.14 ms |
| split-s: new line for a gate moved by 5 cm | 2.11 ms | 22.75 ms |
| split-s: one tick of the MPC | 0.82 ms | 0.85 ms |
| split-s: one race of 6.2 s | 549.04 ms | 549.04 ms |
