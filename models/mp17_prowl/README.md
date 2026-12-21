# MP-17 Prowl

<img src="renders/robot_three_quarter.png" width="47%" alt="Robot mode"><img src="renders/vehicle_three_quarter.png" width="47%" alt="Vehicle mode">

This self-contained tasim v2.3 model stands 146 mm tall in the upright reference frame. The nominal mass of 67.81 g comes from a uniform-density ABS estimate. The virtual motors use Froude scaling. Peak torques are 25.40 mN·m for load-bearing hinges, 7.62 mN·m for lighter drives and 21.53 mN·m per wheel. The 12 slides peak at 1.705 N. Hinge and slide speed limits are 8.72 rad/s and 55.06 mm/s. Wheel commands reach 348.74 rad/s. Both front wheels steer through ±25°.

The XML zero pose is the car. Use the quaternion, root height and 101 absolute targets in `robot.yaml` for each reset. Both modes face −Y. The car pitches the root +90° about X. The nominal robot leans forward 6.4° and shares its load with the folded rear tyres. For feet-only standing, start from the robot targets, add −5° to rockR, +5° to rockL, −4.68° to fenderR and −5.08° to fenderL. Use an identity base quaternion and a root height of 107.394 mm. Keep the nominal targets for transformation endpoints.

The 361 observations keep wheel loads, route phase, ramped velocity and gait phase separate. Routes and detents use 95 body coordinates in actuator order, omitting four wheel spins and two steering axes. Detents describe the source assembly stops. The simulation adds clearance and wider hip and ankle travel. The terrain starts flat. The full_ramp scene duplicates FULL because no separate ramp trim was tested.

Before removing surface markings, the proxy and FULL agreed on all 1,187 reference poses, 2,974 single-axis samples, 380 hip/knee combinations and 200 steering samples at a 1 µm penetration threshold. Clear samples informed hull splitting. On 852 additional Hard-route perturbations the proxy caught all 519 blocked poses and flagged 18 extra. This export removes the hood and grille emblems, door shields and lettering, belt triangle and dedicated collision cells. It retains the mixed structural hulls and inertias. The release has 3,428 proxy and 6,189 FULL collision shapes. All four scenes passed importer validation. Use FULL for final contact checks.

The package contains no trained controller. Both open-loop transformation directions made unintended ground contact, and the reverse sequence ended prone. Driving trials showed intermittent wheel unloading. Command scales are starting points for training.
