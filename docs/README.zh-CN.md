# TransformableAutoBotSim

[English](../README.md) · **简体中文** · [日本語](README.ja.md)

**AI Agent 从玩具评测视频中重建可变形机器人，并在 MuJoCo 物理仿真中为每台机器人训练一个策略，让它行走、奔跑、变形和驾驶。**

**Agents: check [docs/ReadmeAgents.md](ReadmeAgents.md)**

![四台机器人分别变成卡车和三辆汽车，仿真画面按原速播放](assets/transform_four.gif)

## 快速上手

把下面这句话发给 Codex、Claude Code 或其他编程助手。

> 请查看 https://github.com/JingzheShi/TransformableAutoBotSim 并按 docs/ReadmeAgents.md 的指引，带我试玩已有机器人，或从玩具评测视频中重建一台新机器人。

**试玩 MP-10** · [在 CPU 上运行](ReadmeAgents.md#try-a-model) · [原版 MP4](https://github.com/JingzheShi/TransformableAutoBotSim/releases/download/latest/release.mp4)

[![MP-10 在一次连续仿真中奔跑、停稳、变成卡车并驶离](assets/mp10-run-fold-drive.webp)](https://github.com/JingzheShi/TransformableAutoBotSim/releases/download/latest/release.mp4)

- **重建新机器人**。用 [Video2Sim](../.agents/skills/video2sim/SKILL.md) 从视频还原机械结构。先看[如何识别隐藏的铰链](../.agents/skills/video2sim/references/mp10.md)和[时间与费用估算](../.agents/skills/video2sim/references/budget.md)。
- **[训练控制器](../training/README.md#train)**。四款模型都能使用通用训练代码，目前仅公开 **MP-10** 的[预训练权重](https://github.com/JingzheShi/TransformableAutoBotSim/releases/tag/latest)。

## 现有转化的 Robots

| 仿真模型 | 车型 | 执行器数量 | 原型玩具 |
|---|---|---:|---|
| [MP-10](../models/mp10_optimusPrime/) | 卡车 | 111 | [MP-10 Convoy](https://tfwiki.net/wiki/Optimus_Prime_%28G1%29/toys#MP10) |
| [MP-12](../models/mp12_lambor/) | 跑车 | 71 | [MP-12 Lambor](https://tfwiki.net/wiki/Sideswipe_%28G1%29/toys#Masterpiece) |
| [MP-17](../models/mp17_prowl/) | 警车 | 101 | [MP-17 Prowl](https://tfwiki.net/wiki/Prowl_%28G1%29/toys#Masterpiece) |
| [MP-28](../models/mp28_hotRodimus/) | 跑车 | 75 | [MP-28 Hot Rodimus](https://tfwiki.net/wiki/Hot_Rod_%28G1%29/toys#MP28) |

动图选自 MuJoCo 仿真，按原速播放。部分画面中，手、脚和轮胎以外的部件也会触地。[MP-10 测试结果](../training/reports/student_gru_t2.md) · [仿真模型](../models/)

## 引用

```bibtex
@misc{transformableautorobotsim2026,
  author = {Jingzhe Shi and Qinwei Ma},
  title  = {{TransformersAutobotSim}: Simple Video2Sim Transformable Robots in Disguise},
  year   = {2026},
  url    = {https://github.com/JingzheShi/TransformableAutoBotSim}
}
```

<a name="参考资料"></a>
<details>
<summary>参考资料</summary>

- <https://threejs.org/manual/pages/custom-buffergeometry.html>
- <https://github.com/vlongle/articulate-anything>
- <https://mujoco.readthedocs.io/en/stable/modeling.html>
- <https://github.com/google-deepmind/mujoco_menagerie>
- <https://github.com/leggedrobotics/rsl_rl>
- <https://proceedings.mlr.press/v15/ross11a.html>
- <https://imitation.readthedocs.io/en/latest/algorithms/dagger.html>
- <https://github.com/LiZuchen/sunstreaker86-models>
- <https://github.com/itsPremkumar/Optimus_Prime>
- <https://github.com/gundam-global-challenge/gundam_robot>

</details>

## 许可

[代码许可](../LICENSE) · [模型与媒体许可](../LICENSE-MODELS.md) · [第三方软件](../training/THIRD_PARTY.md)

模型仅限非商业学术研究与教育用途，禁止制作实体模型。

<details>
<summary>免责声明</summary>

- 本项目为独立的非商业学术研究项目，与孩之宝、Takara Tomy 或其他权利人没有隶属、背书或赞助关系。“Transformers”“Masterpiece”等名称属于相应权利人，在此仅用于说明灵感来源。
- 机器人模型是原创仿真资产，运动结构参考了现有玩具。模型不含官方美术、标识、照片、说明书或产品数据。为适应仿真，我们简化了部分结构，调整了碰撞间隙，增加了执行器和驱动轮，并扩大了部分关节的活动范围。
- 模型仅供仿真研究。禁止以任何方式制造或组装实体模型，包括 3D 打印、数控加工、模塑和铸造。禁止将模型用于制作、销售或宣传任何实体产品或商业产品。
- 使用本仓库的风险由使用者自行承担。具体条款以仓库中的许可证为准。

</details>
