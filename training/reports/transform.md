# Truck → prone robot → stand

The released `transform_t2.ts` runs T2a for 799 control frames (15.98 s), then initializes catch160 on the incoming pose. It preserves the servo state and last target for the next 400 frames (8 s). This experiment allowed trunk, back and limb contact with the floor during unfolding and recovery. There was no external lifting force.

| Warp FULL, 30 paired perturbation seeds | Prone path, released | Supine comparison |
|---|---:|---:|
| Ready at handoff | 30 | 30 |
| Standing after 8 s of recovery | 30 | 3 |
| Held stance for the last 2 s | 30 | 3 |
| Stood with ≤0.5 mm self-penetration across both stages | 22 | 2 |
| Stood with zero self-contact throughout | 0 | 0 |

The robot started in truck mode with pose and velocity perturbations and received three horizontal pushes. Handoff required the correct lying orientation, root speeds below 20 mm/s and 0.2 rad/s, and joint errors below 3° and 0.5 mm for the final 200 ms. Standing required both feet continuously loaded and tilt below 5° over the last 200 ms, measured at 1 kHz.

**Where the tolerance matters.** In the prone trials, the unfolding stage peaked at 0.468 mm. The heels and shin shields accounted for most of the internal contact time. The recovery stage reached 0.604672 mm. Eight seeds exceeded 0.5 mm during recovery (8, 10, 12, 21, 22, 24, 27 and 29). All 30 stayed below the 80 N ground-force cap. The supine comparison used 913 unfolding frames and a separate branch of T2a.

Source files in the research project were `train/transform/REPORT.md`, `train/transform/NOTES.md` and `train/transform/t2a/results/transform_t2a_full.jsonl`. Counts use seeds 1–30 and the `v2_8s` field. The full-chain depth for each seed is the larger of its unfolding and recovery peaks. Seed 0 was a diagnostic.

---

## Earlier direct T2 and T1 experiments

The historical excerpt below concerns direct T2 with strict ground-contact limits. The composite above uses a different support strategy and test.

> Excerpts from the original MP-10 research report, `train/transform/REPORT.md`. Links to unpublished experiment files have been removed.

# MP-10 双向变形 · v2 Hard

**人→车严格通过。车→人仍未成功。** 平地自由基座、重力 9.81 m/s²、P0 电机、无辅助。人→车专家可用于蒸馏。车→人只有部分起点能恢复，整车起身失败，放宽电机也未解决。


## 验收

每组 63 个非零种子，另列标称 FULL 复核。主模型为 `cfaf220` 圆柱轮胎、髋 ±90°。v2.2 指 `3588225`，修正了 proxy 深屈髋碰撞。各版 FULL 物理定义相同。严格通过要求全程倾角 ≤45°、仅手脚和轮胎触地，最后 200 ms 持续六轮或双脚接地且倾角 <5°，末帧所有变形轴误差 <3° / 0.5 mm。

|方向与方法|严格 / 到位|最大倾角 ° 均 / 最坏|违规段数 / 秒|角 jerk|峰值 N 均 / 最坏|
|---|---:|---:|---:|---:|---:|
|人→车 v1，proxy|0 / 63|16.68 / 26.80|66 / 2.035|637|65 / 94|
|人→车 v2，proxy|63 / 63|22.33 / 29.42|0 / 0|500|45 / 60|
|人→车 v2，v2.2 proxy|63 / 63|24.53 / 28.38|0 / 0|498|52 / 74|
|人→车 v2，FULL|**63 / 63**|25.48 / 29.28|0 / 0|548|54 / 64|
|车→人 v1，proxy|0 / 0|95.57 / 95.60|199 / 15.828|535|61 / 111|
|车→人 v2，proxy|0 / 0|95.65 / 95.71|219 / 15.779|541|59 / 71|
|车→人 v2，v2.2 proxy|0 / 0|95.65 / 95.71|220 / 15.776|543|61 / 71|
|车→人放宽电机，proxy|0 / 0|95.49 / 95.52|129 / 16.046|587|68 / 84|

每次 25.32 s，1 kHz，末尾保留 1.5 s。初态姿态 ±0.004 rad、转轴 ±0.002 rad、滑轨 ±15 μm、水平初速 ±6 mm/s、抬高 0.6 mm。三次 0.12–0.22 N 随机水平推力各 35 ms，起点在 0.95–2.8、3.75–4.50、4.55–5.08 s。集中考验人→车的承重切换。违规段数与时长取每回合均值，峰值为地面总法向力，角 jerk 为实测转轴角每 20 ms 三阶差分的 RMS，单位 rad/s³。


## 车→人为何失败

辅助课程在原圆柱版 ±73° 和新版 ±90° 各用 32 条有辅助的站起轨迹做示范，再各跑 236 万步 P0 PPO。躯干上托至多 5.2α N，俯仰及侧倾校正各至多 0.32α N·m。每档 16 次真实车形起步，至少 10 次末段站稳闭合才减小辅助。以下为末轮的**站起数 / 严格数**，2 ms proxy 课程诊断。

|髋行程|α=2/3|0.60|0.40|0.325|0.300|≤0.275|
|---|---:|---:|---:|---:|---:|---:|
|±73°|16 / 16|16 / 8|16 / 0|12 / 0|14 / 0|0 / 0|
|±90°|16 / 16|16 / 2|16 / 0|11 / 0|15 / 0|0 / 0|

两组都停在 0.275。即使 α=0.30，常常也是翻倒后被扶起。FULL 单次 α=0.30 最大倾角 86.94°，违规 1.582 s，最后站起。α=0.275 最后仍倾 84.70°。α=2/3 在 FULL 也未重现 proxy 的成功，末倾角 10.93°。零辅助 9.6 s 时质心投影离双踝中点约 104 mm，对应重力矩约 0.41 N·m，到 10.5 s 仍差 100 mm。最终倾角 91.38°、违规 15.598 s。
