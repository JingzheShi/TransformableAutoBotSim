# MP-10 transfer to Isaac Sim

The [trial summary](isaac.json) pairs 100 Isaac Sim 5.1 CPU PhysX episodes for the running, driving and T1 teachers with prior MuJoCo FULL results. The policies and weights were unchanged. Isaac Lab 2.3.2 used the v2.2 asset, a 1 ms physics step and 50 Hz control. The [release scenes](../../models/mp10_optimusPrime/isaac/) include the plain shoulder panel added after these runs.

| Test | MuJoCo passes | Isaac passes | What happened in Isaac |
|---|---:|---:|---|
| Run at 0.44 m/s | 20/20 | 14/20 | Six falls |
| 22.8 s of abrupt commands | 19/20 | 3/20 | 16 falls and two ground-contact violations, with overlap |
| Rolling start, flat | 20/20 | 20/20 | All met steering and speed gates |
| Rolling start, ±10° | 20/20 | 20/20 | Ten uphill and ten downhill |
| Hard T1 | 20/20 | 0/20 | One closure, 20 ground-contact violations |

## Why the shield catches

In all 20 Isaac T1 trials, the first disallowed contact was the right shin shield (`shieldSlideR`) at 4.727–4.750 s. The two engines agree on the height of its lowest point to within 0.06 µm across 47 matched poses. Differences in the executed motion explain the lost clearance.

The shield touches the right rear tyre (`wheel_rearR1`) at 3.96 s. MuJoCo allows about 0.065 mm penetration and the shield clears the tyre after 4.02 s. In a static replay of the same poses, PhysX detects about 0.066 mm. In dynamic PhysX simulation the shield stays against the tyre through the 38 samples from 3.96 to 4.70 s, penetrating at most 0.00082 mm. The slide cannot retract far enough. At 4.72 s replacing the two shield joint coordinates in the PhysX pose with their MuJoCo values increases ground clearance from 0.226 to 1.576 mm.

## Protocol differences

The MuJoCo switch baseline used Warp. The other baselines used CPU MuJoCo. Driving used v2.1 on MuJoCo. T1 paired one nominal exported-policy trial with 19 historical trials of the underlying policy. The source report is `isaac/SIM2SIM.md`, with measurements from `isaac/results/shield.json` and `isaac/results/summary.json`.
