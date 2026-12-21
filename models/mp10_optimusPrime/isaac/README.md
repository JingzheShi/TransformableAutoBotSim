# MP-10 v2.2 · Isaac Sim 5.1

Open `full_scene.usda` or `proxy_scene.usda` in Isaac Sim 5.1. Keep the neighboring USD files together. The scenes include a flat ground plane, gravity, 1 kHz CPU PhysX and a free robot initialized in its upright pose. The scene itself has no policy. Reference `full.usdc` or `proxy.usdc` directly to spawn only the robot in Isaac Lab 2.3.2. Both layers embed all visual and collision geometry. Set the simulation device to CPU and dt to 0.001 s. The articulation root is `case` below the referenced prim. Units are m, kg, s, Z up. Local +Y points up, +Z points forward.

Use `actuators.json` for the **policy output order** and SI limits. Map columns to the PhysX articulation by joint name. The rear axles occupy columns 103–106, right steering 107, right front axle 108, left steering 109 and left front axle 110, counting from zero. The six axles take rad/s, the 27 prismatic joints take m, all other joints take rad. USD angular drive attributes use degrees. The PhysX tensor interface uses radians.

The embedded force drives provide static PD and peak limits. For policy evaluation, use the included `motor.py` with a single articulation in a NumPy tensor view. Construct once at episode reset using the initial 111 targets (zeros for upright). Read the latest observation and issue one command at 50 Hz, then write drive parameters **before each** 1 ms simulation step.

```python
from motor import Motors

motors = Motors(articulation_view, initial_targets)
for command in policy_outputs:
    motors.command(command)
    for _ in range(20):
        motors.write()
        simulate_one_millisecond()
```

The first 103 axes have 75% no-load target slew and asymmetric speed-dependent force limits. The six wheel drives allow ±320 rad/s and ±0.15 N·m. The mimic joints use a two-way PhysX constraint. Two compound joints each split 0.01% of their inertial properties onto an intermediate link. Parent-child collision remains filtered by PhysX. Hull cooking and contact forces differ from MuJoCo. Use FULL for qualification.

## Release geometry

Both USD layers use a plain visual panel in place of the source shoulder badge. The FULL layer also omits the 26 convex cells of that badge. The original joint and actuator names still apply.
