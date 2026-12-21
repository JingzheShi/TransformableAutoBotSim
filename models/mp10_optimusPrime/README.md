# MP-10 · truck

<img src="renders/robot_front.png" width="24%" alt="Front view"><img src="renders/robot_side.png" width="24%" alt="Side view"><img src="renders/robot_three_quarter.png" width="24%" alt="Robot at three quarters"><img src="renders/vehicle_three_quarter.png" width="24%" alt="Truck at three quarters">

A single free body tree supports walking, driving and transformation. Its local +Y axis points up and +Z points forward. At both nominal poses the robot faces world −Y.

| Quantity | Unified model |
|---|---|
| Standing height | 244.7 mm between the lowest and highest visual vertices |
| Truck dimensions | 178.7 × 86.2 × 100.6 mm, length × width × height |
| Simulated mass | 397.8 g |
| Mobility | 6 floating-base DoF plus 111 scalar axes, including 5 coupled by equality constraints. MuJoCo has 118 position and 117 velocity coordinates |
| Body | 76 hinges and 27 slides |
| Running gear | 6 driven wheels of radius 13.013 mm, 2 steering hinges with ±25° travel |
| Rates | Physics at 1 kHz, control at 50 Hz |

## Open a scene

Run from this directory with MuJoCo 3.17 and a display. The viewer starts in the upright pose with no balancing controller.

```python
import mujoco as mj, mujoco.viewer
model = mj.MjModel.from_xml_path("mjcf/unified_proxy.xml")
data = mj.MjData(model)
mj.mj_forward(model, data)
mujoco.viewer.launch(model, data)
```

In the Isaac Sim 5.1 Script Editor, replace the path with this directory. The scene includes a floor and CPU PhysX. Press Play after it loads.

```python
from pathlib import Path
import omni.usd
root = Path("/absolute/path/to/models/mp10_optimusPrime")
omni.usd.get_context().open_stage(str(root / "isaac/full_scene.usda"))
```

See [Isaac setup](isaac/README.md) for Isaac Lab, joint-name mapping and motor updates. The [original URDF](urdf/mp10.urdf) is a separate 103-axis kinematic export. It predates the powered axles, steering, range changes and clearance work. Use MJCF or USD for policy playback.

## Choose a model and command

- [Proxy](mjcf/unified_proxy.xml) uses 420 collision geoms. [Terrain](mjcf/unified_terrain.xml) adds a height field. Use [FULL](mjcf/unified_full.xml) for contact checks. [FULL ramp](mjcf/unified_full_ramp.xml) removes 20 underside collision cells for ramp clearance.
- [robot.yaml](robot.yaml) uses JSON-compatible YAML. It defines joint groups, actuator limits, ground contacts, active sets and both nominal targets in SI. The truck pose is called `truck`. Use actuator transmissions to look up joint addresses. Axle targets are velocities.
- [Interface v2.3](policy_interface.json) maps 391 float32 observations to 111 absolute targets. The [training guide](../../training/README.md#interface-v23) explains each slice. The eight running-gear targets are interleaved. The training loader raises the XML wheel limits from ±8 rad/s and ±0.075 N·m to ±320 rad/s and ±0.15 N·m and implements the body motor speed envelope. The standalone CPU recovery evaluator uses the original wheel limits.
- [Easy](routes/easy.json), [Medium](routes/medium.json) and [Hard](routes/hard.json) store local row indices into their own `poses` matrices. Each row follows the 103 joint names in `columns` in radians or metres. [Detents](routes/detents.json) maps discrete settings to those targets. Only Hard drives the training references.

| Mode | Active targets | Allowed ground contact |
|---|---|---|
| Robot hold | 31 posture and limb axes | Feet |
| Truck hold | 6 wheel speeds and 2 steering angles | Tyres |
| T1 to truck | All 111 | Feet, hands, tyres |
| T2 via prone | All 111, then get-up | Whole-body contact allowed |

Specialists can hold inactive axes at their nominal targets. A student learns that behavior. Recovery permits additional contacts while getting up.

## What was checked

All four MJCF files were loaded in MuJoCo 3.17. Across 1,356 distinct reference poses per file, zero self-contacts penetrated by more than 1 µm at a root height of 0.4 m with neutral steering and zero axle angles. This discrete check excludes ground contact. Intermediate motions can jam or tip over.

The release replaces a raised left-shoulder insignia with a plain panel matching the opposite side in MJCF, URDF and both USDs. Its 26 detailed collision cells were removed. Coarse hulls, masses and inertias retain the research values. No decal textures are needed. Both USD scenes were opened with OpenUSD after the edit. The [historical results](../../training/README.md#mp-10-results) predate this change.

The [policy manifest](../../training/checkpoints.json) records which research assets each teacher and the four-skill GRU used. The proxy corrects false collisions during deep hip flexion. The hip travel of ±90° is a simulation extension. Neither the clearance changes nor the small PhysX transfer tests establish performance on hardware.

[Transformation replay](renders/transform.gif) uses the nominal FULL T1 teacher trajectory, accelerated and rendered with the proxy display meshes. The second half plays backwards. For the measured return path, [replay the T2 composite](../../training/README.md#checkpoints-and-evaluation). It unfolds for 15.98 s, then runs the get-up teacher for 8 s. In Warp FULL all 30 prone trials finished standing. All had self-contact and 22 stayed within 0.5 mm of penetration throughout. [Standalone get-up](../../training/reports/getup.md) finished stable on 108/250 Warp FULL starts at 8 s and 95/250 CPU FULL starts at 6 s.

[Research-only model license](../../LICENSE-MODELS.md) · [License and disclaimer](../../README.md#license)
