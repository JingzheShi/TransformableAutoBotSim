# TransformableAutoBotSim

**English** · [简体中文](docs/README.zh-CN.md) · [日本語](docs/README.ja.md)

**Use an AI agent to reconstruct transformable robots from toy review videos, then train one policy per robot in MuJoCo to walk, run, transform and drive.**

**Agents: check [docs/ReadmeAgents.md](docs/ReadmeAgents.md)**

![Four simulated robots fold into a truck and three cars in real time](docs/assets/transform_four.gif)

## Try it

Paste this into Codex, Claude Code or another coding agent.

> Check out https://github.com/JingzheShi/TransformableAutoBotSim and follow docs/ReadmeAgents.md to help me try a robot or build one from review videos.

**Try MP-10** · [Run on your CPU](docs/ReadmeAgents.md#try-a-model) · [Original MP4](https://github.com/JingzheShi/TransformableAutoBotSim/releases/download/latest/release.mp4)

[![MP-10 runs, folds into a truck and drives away in one continuous MuJoCo simulation](docs/assets/mp10-run-fold-drive.webp)](https://github.com/JingzheShi/TransformableAutoBotSim/releases/download/latest/release.mp4)

- **Build a new robot** with [Video2Sim](.agents/skills/video2sim/SKILL.md). See [how a hidden hinge works](.agents/skills/video2sim/references/mp10.md) and [estimate the cost](.agents/skills/video2sim/references/budget.md).
- **[Train a controller](training/README.md#train)** for any of the four robots. [Pretrained weights](https://github.com/JingzheShi/TransformableAutoBotSim/releases/tag/latest) are available for **MP-10 only**.

## Robots reconstructed from video

| Model | Vehicle | Actuators | Toy reference |
|---|---|---:|---|
| [MP-10](models/mp10_optimusPrime/) | Truck | 111 | [MP-10 Convoy](https://tfwiki.net/wiki/Optimus_Prime_%28G1%29/toys#MP10) |
| [MP-12](models/mp12_lambor/) | Sports car | 71 | [MP-12 Lambor](https://tfwiki.net/wiki/Sideswipe_%28G1%29/toys#Masterpiece) |
| [MP-17](models/mp17_prowl/) | Patrol car | 101 | [MP-17 Prowl](https://tfwiki.net/wiki/Prowl_%28G1%29/toys#Masterpiece) |
| [MP-28](models/mp28_hotRodimus/) | Sports car | 75 | [MP-28 Hot Rodimus](https://tfwiki.net/wiki/Hot_Rod_%28G1%29/toys#MP28) |

The GIF shows selected MuJoCo trials at 1× speed. In some trials, parts other than hands, feet and tyres touch the ground during the fold. [MP-10 results](training/reports/student_gru_t2.md) · [Simulation models](models/)

## Citation

```bibtex
@misc{transformableautorobotsim2026,
  author = {Jingzhe Shi and Qinwei Ma},
  title  = {{TransformersAutobotSim}: Simple Video2Sim Transformable Robots in Disguise},
  year   = {2026},
  url    = {https://github.com/JingzheShi/TransformableAutoBotSim}
}
```

<a name="references"></a>
<details>
<summary>References</summary>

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

## License

[Code](LICENSE) · [Models and media](LICENSE-MODELS.md) · [Third-party software](training/THIRD_PARTY.md)

The models are for non-commercial academic research and education only. Physical fabrication is prohibited.

<details>
<summary>Disclaimer</summary>

- This is an **independent, non-commercial academic research project**. It is **not affiliated with, endorsed by, or sponsored by** Hasbro, Takara Tomy, or any other rights holder. "Transformers", "Masterpiece" and related names are trademarks of their respective owners and are used here only descriptively, to credit the inspiration.
- The robot models are **original simulation assets whose kinematic structure is only loosely referenced from existing toys**. They contain no official artwork, logos, photographs, instruction sheets or product data, and they are simplified and altered for simulation (collision clearances, added actuators, driven wheels, extended joint ranges).
- The models are provided **for simulation and research only**. They must **not be fabricated or assembled in physical form by any means** — including 3D printing, CNC machining, moulding or casting — and must not be used to make, sell or advertise any physical or commercial product.
- Use of this repository is entirely at your own risk; see the licenses for details.

</details>
