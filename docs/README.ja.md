# TransformableAutoBotSim

[English](../README.md) · [简体中文](README.zh-CN.md) · **日本語**

**AI エージェントが玩具のレビュー動画から変形ロボットを再現します。物理シミュレータ MuJoCo で機体ごとに一つの制御方策を学習させ、人型での歩行や走行、変形、車両形態での走行を制御できます。**

**Agents: check [docs/ReadmeAgents.md](ReadmeAgents.md)**

![4 体のロボットがトラックと 3 台の乗用車に変形するシミュレーション映像。等速再生](assets/transform_four.gif)

## 使ってみる

次の一文を Codex や Claude Code などのコーディングエージェントに送ってください。

> https://github.com/JingzheShi/TransformableAutoBotSim を開き、docs/ReadmeAgents.md に沿って、既存のロボットを試すか、玩具のレビュー動画から新しいロボットを再現するのを手伝ってください。

**MP-10 を動かす** · [手元の CPU で実行](ReadmeAgents.md#try-a-model) · [元の動画（MP4）](https://github.com/JingzheShi/TransformableAutoBotSim/releases/download/latest/release.mp4)

[![MP-10 が走って立ち止まり、トラックに変形して走り出すまでの連続シミュレーション](assets/mp10-run-fold-drive.webp)](https://github.com/JingzheShi/TransformableAutoBotSim/releases/download/latest/release.mp4)

- **新しいロボットを再現する** — [Video2Sim](../.agents/skills/video2sim/SKILL.md) で動画から機構を読み取ります。[隠れたヒンジを見つけた例](../.agents/skills/video2sim/references/mp10.md)と[時間・費用の目安](../.agents/skills/video2sim/references/budget.md)をご覧ください。
- **[制御方策を学習させる](../training/README.md#train)** — 4 機種とも共通の学習コードを使えます。[学習済みの重み](https://github.com/JingzheShi/TransformableAutoBotSim/releases/tag/latest)を公開しているのは **MP-10 のみ**です。

## 動画から再現したロボット

| モデル | 車両形態 | アクチュエータ数 | 参考にした玩具 |
|---|---|---:|---|
| [MP-10](../models/mp10_optimusPrime/) | トラック | 111 | [MP-10 Convoy](https://tfwiki.net/wiki/Optimus_Prime_%28G1%29/toys#MP10) |
| [MP-12](../models/mp12_lambor/) | スポーツカー | 71 | [MP-12 Lambor](https://tfwiki.net/wiki/Sideswipe_%28G1%29/toys#Masterpiece) |
| [MP-17](../models/mp17_prowl/) | パトカー | 101 | [MP-17 Prowl](https://tfwiki.net/wiki/Prowl_%28G1%29/toys#Masterpiece) |
| [MP-28](../models/mp28_hotRodimus/) | スポーツカー | 75 | [MP-28 Hot Rodimus](https://tfwiki.net/wiki/Hot_Rod_%28G1%29/toys#MP28) |

GIF は MuJoCo での試行を抜粋し、等速で再生したものです。変形中に手、足、タイヤ以外の部品が地面に触れる場面もあります。[MP-10 の評価結果](../training/reports/student_gru_t2.md) · [シミュレーションモデル](../models/)

## 引用

```bibtex
@misc{transformableautorobotsim2026,
  author = {Jingzhe Shi and Qinwei Ma},
  title  = {{TransformersAutobotSim}: Simple Video2Sim Transformable Robots in Disguise},
  year   = {2026},
  url    = {https://github.com/JingzheShi/TransformableAutoBotSim}
}
```

<a name="参考資料"></a>
<details>
<summary>参考資料</summary>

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

## ライセンス

[コード](../LICENSE) · [モデルとメディア](../LICENSE-MODELS.md) · [サードパーティ製ソフトウェア](../training/THIRD_PARTY.md)

モデルは非営利の学術研究と教育に限り利用できます。実物の製作は禁止されています。

<details>
<summary>免責事項</summary>

- 本プロジェクトは独立した非営利の学術研究です。Hasbro、タカラトミー、その他の権利者との提携関係はなく、各社の公認や支援も受けていません。「Transformers」「Masterpiece」などの名称は各権利者の商標であり、着想の出所を示すためにのみ使用しています。
- ロボットモデルは既存の玩具の機構を参考に独自に制作したシミュレーション用データです。公式のイラスト、ロゴ、写真、説明書、製品データは含みません。シミュレーション用に機構の一部を簡略化し、部品間の隙間の調整、アクチュエータと駆動輪の追加、関節可動域の拡張を行っています。
- モデルはシミュレーションによる研究専用です。3D プリント、NC 加工、成形、鋳造を含むいかなる方法でも、実物の製作や組み立てを禁止します。実物や商用製品の製造、販売、宣伝にも使用できません。
- 本リポジトリの利用は自己責任でお願いします。詳細は各ライセンスをご覧ください。

</details>
