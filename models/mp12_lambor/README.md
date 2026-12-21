# MP-12 Lambor

<img src="renders/robot_three_quarter.png" width="47%" alt="Robot mode"><img src="renders/vehicle_three_quarter.png" width="47%" alt="Vehicle mode">

This directory is a self-contained tasim v2.3 package. Robot height is 146 mm, nominal ABS mass 92.16 g. The virtual motors follow geometric scaling from MP-10 P0. Peak torques are 34.1 mN·m for the load-bearing hinges, 10.2 mN·m for lighter drives and 31.3 mN·m per wheel. Wheel velocity commands reach 337.39 rad/s. The two slides peak at 2.317 N. Both front wheels steer through ±25°.

The floating robot is upright at the XML zero pose. Use the manifest's quaternion, root height and 71 absolute commands for each reset. Robot and car face −Y. Car mode pitches the root +90° about X. The 271 observations keep measured wheel loads, route phase, ramped velocity and gait phase separate. Route files and detents use 65 body axes, omitting four wheel spins and two steering axes. The command scales in robot.yaml are curriculum starting points.

The 3,350-shape proxy and 6,127-shape FULL assembly agree on all 1,314 reference poses, 3,369 single-axis samples, 494 hip/knee combinations and 200 steering samples at the 1 µm threshold. Clear samples informed hull splitting. On 1,012 additional Hard pose perturbations both variants flagged the same 199 obstructed configurations. Use FULL for final acceptance. The terrain scene starts flat. The full_ramp file duplicates FULL because no ramp-specific trim was validated. Hood insignia and tail lettering have been removed.

This package supports feasibility experiments. It does not include a trained controller. Both transformation directions require further support planning. Validate learned behaviors in the complete model before use. The joints, local clearance cuts, motor ratings and inertias are simulation assumptions.
