# Estimator error replay

The simulator accepts additive position and velocity errors in world axes and a right-multiplied attitude error in body axes. `Race(..., state_error=rows)` expects an array of shape `(n, 10)` with time in seconds, position error in metres, velocity error in m/s and a rotation vector in radians. Between rows the simulator interpolates errors linearly. Outside the input interval it holds the nearest row.

## Run without recordings

```sh
python examples/measured_errors.py
python bench/state_errors.py --track split-s --seeds 1 --margin 0.20
```

Both commands default to [an eight-second synthetic sequence](../examples/measured_errors.py). The first injects the trace directly at 5 and 25 cm. The second rotates and replays errors and compares three controllers. New runs write `bench/local/state_errors.json`. Set `BENCH_OUT` to choose another folder.

## Supply a recording

Pass a local file as the first argument to either command. The file uses compact units for storage. This small example illustrates the format.

```json
{
  "hz": 10,
  "flights": [
    {
      "flight": "example",
      "corners": "points",
      "passes": [100],
      "yaw": [0, 10, 20],
      "error": [10, 0, 0, 1, 0, 0, 0, 0, 0,
                15, 0, 0, 2, 0, 0, 0, 1, 0,
                20, 0, 0, 2, 0, 0, 0, 1, 0]
    }
  ]
}
```

- `hz` is the shared sample rate. Each trace begins at zero. `flight` and `corners` identify the recording and the source of visual observations.
- `yaw` contains one continuous heading per sample, in milliradians. `passes` contains increasing gate crossing times in milliseconds strictly inside the recording.
- `error` contains nine numbers per sample in order of position (mm), velocity (cm/s) and attitude (mrad), three components each. Use estimate minus reference for position and velocity, and the rotation from reference attitude to estimated attitude for orientation.

## Historical experiment

[GateFusion](../data/SOURCES.md) estimated state from inertial data and gate observations on eight TII flights. Six autonomous flights used corner labels and two piloted flights used detector output. The errors were taken against motion capture between the first and last instants above 2 m/s and reduced to 30 Hz by componentwise medians. The original recordings and detector are external to this project. The included [summary](../bench/out/state_errors.json) supports regenerating the tables and plots. Repeating those exact trials requires the original error sequences.

Each track uses 40 seeds starting at 20261224. Trial index modulo eight selects the flight. Each trace starts at a random phase and reverses at its ends. By default horizontal position and velocity errors rotate with the difference between the planned and recorded headings. The controller receives true body rates and rotor thrusts, with gyro noise in the rate loop. The simulation also tests fixed world axes, timing stretched between gate passes and randomly sampled error rows.

The recorded clearance loss is the minimum planned gap minus the minimum simulated gap. In the 35 cm MPC experiment, the 95th percentile was 18 cm with heading alignment, 16 cm in world axes, 14 cm with gate-time stretching and 5 cm with shuffled samples. Removing temporal structure therefore changes the result substantially.
