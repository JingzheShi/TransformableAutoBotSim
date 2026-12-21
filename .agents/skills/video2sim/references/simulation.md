# From a geometric motion to a simulated robot

The worker and reviewer should be able to reproduce the **same first failure**. Save scene revision, start state, mode, exact targets, steering, step size and contact pair. For a moving trial, also save velocity, actuator state, previous target, delay queue, policy memory and solver warm start if available. A reset to an ideal endpoint can hide a failed handoff.

## Separate geometric problems from dynamic problems

Start above the ground with a fixed root for diagnosis. Drive the joint positions through the recorded path and call forward kinematics. Test both directions, every release and the simultaneous moves. Run [probe_route.py](../scripts/probe_route.py) to screen the stored poses. For instance, these commands compare the same forward route on two collision representations.

```bash
python .agents/skills/video2sim/scripts/probe_route.py mp28 --scene proxy
python .agents/skills/video2sim/scripts/probe_route.py mp28 --scene full
```

The probe applies positions directly. It counts sampled rows with any active self-penetration deeper than 1 µm and identifies the worst pair. The reported peak is zero if no row exceeds that threshold. It does not test the floor, dynamics, disabled collision pairs or motion between rows. Check the actual surface geometry separately, including regions excluded by parent-child filtering. For thin panels use cross sections and mesh intersection or distance queries. A render alone can hide clipping.

For an interval, bound a moving corner’s travel by the slide distance plus the radius times the absolute hinge angle in radians, summed over relevant moving ancestors. Account for both bodies’ travel. Subdivide until a sample cannot jump across the feature of interest under the chosen bound. Refine the first clear-to-blocked bracket and record the tested resolution. Also sample near misses outside the reference path. If the gap is comparable to the resolution, call it unresolved. A sampled replay is not a continuous collision proof.

## Repair the cause of the first contact

Start at the first unexpected pair, before later contacts obscure the cause. Fix one variable and replay the same interval from the same side. Use the mesh, the detailed collision scene and the fast proxy as three different sources of evidence.

| Observation | Discriminating check | Worker’s repair | Reviewer’s regression |
|---|---|---|---|
| A fist cuts through a closed lid | Compare the reverse shot and open the lid first | Restore the missing release and reclose stage | Lock the lid again. The obstructed control should still fail. |
| The pivot or pin walks across the parent | Overlay the axis and two parent landmarks | Correct the local frame, sign or parent. Add a carrier if supported by evidence. | Verify the same screw path at both ends and halfway. |
| Only the proxy blocks a tongue entering a slot | Draw a section through the detailed wall and hull | Split the hull into the two cheeks and base, preserving the channel | Sweep the tongue through the center, then offset it into a wall. |
| Both surfaces overlap at a corner near a stop | Plot the cut plane at the earliest and deepest contact | Shorten that edge or bevel its inside face within measurement uncertainty | Compare silhouette, wall thickness, neighboring clearances and final seating. |
| A rotating wheel or pin catches partway through | Sweep the entire arc at fixed steering, then vary steering | Cut a local pocket or a real bore following the sweep. Keep the axle fixed. | Sweep in both directions and inspect the thinnest remaining wall. |
| Nothing touches during geometric replay, but motion stalls under gravity | Compare requested and actual angles, saturated torque, support and friction | Change the unload sequence, approach angle or speed before altering geometry | Repeat without assistance and compare peak force and terminal support. |

### How much should an edge move?

Suppose two uncertain inner edges overlap by 0.12 mm in a section normal to their faces and the intended clearance is 0.03 mm. A **trial** trim of 0.15 mm along that normal is a reasonable starting point if the measurement uncertainty and remaining wall allow it. The same cut on a slanted face produces a different gap. Recompute the swept minimum. Do not subtract this amount from every dimension or both sides by default. If removing material would break an axle mount, move the investigation back to the pivot, staging or reference scale.

If the contact is a false positive caused by a convex enclosure, change only the collider. If a true solid must change, update both surface and collision source, review the outer shape and recompute any affected inertial estimate. Preserve a simulation-only edit as a documented variant when physical evidence is incomplete. Record shape IDs, maximum depth removed and whether mass or motors changed.

The [MP-28 wheel-well example](../../../../models/mp28_hotRodimus/) is an actual simulation-only edit. A front tyre blocked upper-arm rotation with steering centered. The worker clipped the tyre-facing portions of the twist collision hulls along the swept envelope, removing at most 0.122 mm. The visible shell, inertia and motors stayed fixed. On the same 1,095 interpolated poses per direction the affected counts fell from 29 and 25 to zero. This separate 50 Hz audit used denser samples than the stored route rows. A steered tyre can still catch. Never claim all configurations are clear from a single path.

## Load the mechanism in layers

**Actuator tracking.** First send legal target changes to an isolated mechanism or supported assembly and integrate the simulator. Keep this diagnostic clearly labeled. Overlay command, rate-limited target, measured position, velocity and actuator force against time. A large target jump may take several control frames to execute. Check a controller’s units before raising its gains. A loaded hinge with large tracking error and sustained force at its limit may need a different load path. If there is large error but little delivered force, check the actuator mapping and control range.

**Free-base reset.** Use the manifest root pose, full joint targets and initialized servos. Start without unintended penetration or artificial suspension. Use a free root, gravity and no corrective forces. Compare the first 20 ms and the final settling window. The [MP-17 assembly endpoint](../../../../models/mp17_prowl/) loads its folded rear tyres. The `standing` offsets move the load onto the feet for locomotion. Replacing the nominal fold endpoint with those offsets would change the transformation task.

**Mode changes.** Keep physical state, wheel velocities, targets, rate limiter, delay queue and GRU memory through run → stop → fold → drive. Reset policy rows only when their physical episodes reset. Test a stationary start and a start after a real fold. Try headings away from the world axes. For the return report unfolding, prone support, getting upright and staying upright separately. Never replace the post-unfold state with a hand-placed pose and count that as a continuous result.

**Sampling.** In this repository every 20 ms action spans 20 physics steps at 1 kHz. [The CPU loop](../../../../training/tasim/sim/tick.c) clips body servo targets at the motor slew rate and reduces available force with speed. Steering and spin use direct XML servos. Executing raw XML commands alone changes those dynamics. Check **each millisecond** for contact duration, normal force, tilt and self-penetration. A clean last frame can hide a collision that already redirected the motion.

## What counts as a useful result?

Use the [evaluator’s actual gates](../../../../training/tasim/eval/metrics.py) for reported pass counts. For diagnosis, always separate endpoint, permitted ground contact, self-penetration, tracking and sustained support.

- A standing robot should carry load on both feet without resting on panels or wheels. For a running claim, check repeated foot changes with genuine flight, net displacement along the original heading, sideways drift and total heading change. A robot can move fast in a circle.
- A folded vehicle should support itself on its tyres. Check fitted hinges and slides separately, wheel loading, underbody clearance, requested versus actual speed, yaw and stopping. Sweep both signs of slope. A flat speed limit does not establish a safe ramp speed.
- For a forward fold, inspect the sequence of hand, foot and wheel contacts and record every other body touching the floor. Report the time in contact and peak force. For a return via prone, explicitly state where body support is allowed. A momentary upright frame is insufficient. For example, the MP-10 return evaluator requires two-foot support and tilt below 5° throughout the final 200 ms.

Use proxy worlds to iterate and the full collision scene for acceptance. Match seeds, initial perturbations and commands when comparing CPU and Warp. Compare trajectories at the first disagreement even if the actions match. Keep both outcomes. If CPU retests are selected from GPU failures, report the selection and denominator. Check buffer warnings before interpreting GPU runs. [The Isaac transfer example](../../../../training/reports/isaac.md) shows why a tiny collision at a shin shield can block a route on a different simulator.
