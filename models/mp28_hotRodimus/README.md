# MP-28 · Sports car

<img src="renders/robot_three_quarter.png" width="47%" alt="Robot mode"><img src="renders/vehicle_three_quarter.png" width="47%" alt="Vehicle mode">

Free-base MuJoCo 3.17 model, version **`P0_twist_clearance`**. The robot stands 195 mm tall and has an estimated mass of 168.87 g from the scaled ABS volume model. Local +Y points up in robot mode, −Z in vehicle mode. Both resets face world −Y. The XML starts upright. Set root height and quaternion from robot.yaml when switching reset modes.

There are 69 original hinges, two simulated steering hinges with ±25° travel and four driven continuous axles. Each tyre is a cylinder of radius 9.50 mm. A joint equality couples the rear catches. The v2.3 policy consumes 283 inputs and issues 75 absolute targets at 50 Hz. Position and velocity targets are interleaved. Physics runs at 1 kHz. The four wheel velocity limits are 296.69 rad/s and their peak torque is 0.07407 N·m. Nominal command ranges in the manifest are starting values for training.

Use `unified_proxy` for flat training and `unified_terrain` for a mutable heightfield. Use `unified_full` for acceptance. The `unified_full_ramp` scene uses the same collision geometry as `unified_full`. Each route table gives indices into its local poses in the original 69-axis order. Hold wheel commands at zero when expanding a static pose. Hand, foot, and tyre support is allowed during transformation.

## Front-wheel clearance

The front tyres used to block the upper arms as they rotated into the vehicle. All four scenes now trim the collision hulls on `twistL` and `twistR` by up to 0.122 mm along the swept tyre envelope with straight steering. Visual meshes, mass, inertia, joint limits, motors and policy inputs and outputs are unchanged. Steering away from centre can still cause interference.

We sampled each Hard route at 50 Hz with the base clear of the ground. The table counts frames with self-penetration deeper than 1 µm. The proxy and full models gave identical counts.

| Route | Frames | Original P0 | With clearance |
|---|---:|---:|---:|
| Robot → car | 1,095 | 29 | 0 |
| Car → robot | 1,095 | 25 | 0 |

These checks measure geometry. A free robot under gravity still needs to support its weight and recover balance. The research policy shown in the main README used this clearance. The public release includes the model and training code. Pretrained weights are available only for MP-10.

## Collision checks

The proxy has 3,032 robot collision shapes and the full scene has 7,574, excluding the ground. Both cleared 1,353 distinct reference poses, 200 steering samples and 1,021 axle phases at the same 1 µm threshold. They agreed on 4,051 single-axis samples and 380 hip–knee combinations. In 602 additional Hard route perturbations the proxy flagged five extra shoulder obstructions and missed none. Confirm dynamic trajectories with the full model.

The roof hinge supports the rear axle assembly and uses the same load-bearing motor as the waist. At nominal car height the left forearm can touch the floor as the elbow opens. Check the full motion under load, including ground contact during folding.
