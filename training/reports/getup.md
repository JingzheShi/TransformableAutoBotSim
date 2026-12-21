# Get-up · catch160

The released `getup_v2.ts` controls a robot that is already unfolded. The five families below each contribute 50 starts. After 200 ms of settling, a successful finish requires uninterrupted two-foot support, tilt below 10° and root height above 130 mm for the last 200 ms. At the endpoint the 23 active axes must have RMS error below 10° and every inactive position axis must be within 3° or 0.5 mm of nominal.

| Starting pose | Warp FULL at 8 s | CPU FULL at 6 s |
|---|---:|---:|
| Prone | 50/50 | 50/50 |
| Supine | 8/50 | 6/50 |
| Side | 27/50 | 18/50 |
| Random limb positions | 6/50 | 5/50 |
| Reconstructed from partial unfolding | 17/50 | 16/50 |
| **Stable finish** | **108/250** | **95/250** |

Both protocols use the same 250 starts. The time windows differ, so the totals mix the effects of simulation backend and recovery time. The unfolded family reconstructs a lying pose from an earlier trajectory. The [T2 composite](transform.md) instead runs continuously from truck mode.

The research team used 101 of these 250 starts to build a reference state initialization (RSI) library for subsequent training. Those starts had briefly met the stance criteria in the earlier short test. The released checkpoint is catch160, retained after comparison with the follow-up candidate. Its landing curriculum also drew from the 14 successful short-test trajectories. Treat these results as evaluation on reused starts.

The counts come from `train/getup/results/v2/paired_full/getup_catch160.jsonl` and both `catch6_*.jsonl` shards, grouped by family and seed as in `train/getup/report_v2.py`. The curriculum and protocols are documented in `train/getup/NOTES.md`.
