# Warp and CPU parity across the four registered robots

The MP-28 rows use the original P0 model, before the [front-wheel clearance update](../../models/mp28_hotRodimus/#front-wheel-clearance).

This check starts MuJoCo CPU and MuJoCo Warp from the same float32 `q`, `v`
and `ctrl`. Their maximum initial difference is exactly zero in every run.
Each backend then advances for 100 control frames, or 2,000 physics substeps,
without randomization. Stand holds the reset target. Drive ramps all wheel
targets from 1 to 10 rad/s over ten frames and then holds them.

The root error below is the largest Euclidean difference over the 100 frames.
Tilt error is the largest unsigned angle between the two root up vectors.
Joint error is the largest absolute difference in an actuated joint position;
the table names the joint that reached it. The linked JSON preserves all 800
frame records, including root positions and quaternions, per-frame errors,
rewards, finite checks and terminal flags.

| Robot | Task | Max root error (mm) | Max tilt error (deg) | Max joint error | CPU / Warp observations finite | CPU / Warp resets |
|---|---|---:|---:|---|---|---:|
| MP-10 | Stand | 0.000719 | 0.000182 | 0.000641° (`p_raiseL`) | yes / yes | 0 / 0 |
| MP-10 | Drive | 0.004872 | 0.000168 | 0.021876° (`v_axle_rearR0`) | yes / yes | 0 / 0 |
| MP-12 | Stand | 0.000160 | 0.000131 | 0.001158° (`p_armR`) | yes / yes | 0 / 0 |
| MP-12 | Drive | 0.003002 | 0.000401 | 0.029252° (`v_rearRollL`) | yes / yes | 0 / 0 |
| MP-17 | Stand | 0.002103 | 0.000752 | 0.001390° (`p_armL_ry`) | yes / yes | 0 / 0 |
| MP-17 | Drive | 6.596242 | 0.057771 | 18.664737° (`v_wheel_footL_rx`) | yes / yes | 0 / 0 |
| MP-28 | Stand | 0.004645 | 0.004295 | 0.001709° (`p_toeR`) | yes / yes | 0 / 0 |
| MP-28 | Drive | 0.003440 | 0.000073 | 0.016670° (`v_wheel_frontR`) | yes / yes | 0 / 0 |

MP-17 drive has the largest drift. After driving about 177 mm, its root paths
differ by at most 6.60 mm while root tilt differs by at most 0.058°. The largest
joint difference is an unwrapped driven-wheel angle. Both backends remain finite
and neither resets. The other seven comparisons keep root error below 0.005 mm.

## Reproduce

Run from `training/` with the Warp dependencies installed. The command rewrites
the checked-in [frame data](warp_parity.json) using
[the comparison script](warp_parity.py).

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m reports.warp_parity --output reports/warp_parity.json
```

The recorded run used an RTX 3070, seed 42, PyTorch 2.8.0, MuJoCo and MuJoCo
Warp 3.17.0, and Warp 1.20.1. The full invocation took about four minutes.
