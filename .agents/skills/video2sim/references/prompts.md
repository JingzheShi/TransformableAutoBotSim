# Working prompts from the two-stage workflow

These templates adapt the build brief, review instructions, corrective passes and physics export used on this project. They replace internal paths, scheduling and benchmark-specific tasks with the public package contract. Substitute a particular edition, evidence folder, budget and output path. Keep the worker’s previous revision when requesting a fix.

## Stage 1 · Review schedule

Give this instruction to both the worker and reviewer with their briefs.

> After the first build, plan **three review-and-repair rounds** within the approved budget. Each round starts from a frozen revision. The reviewer identifies a discrepancy, the worker returns the change or evidence for retaining the design, and the reviewer checks the result. Keep a record of accepted changes and unresolved issues.
>
> In round one, trace part identities, pivot locations and the order of temporary releases. In round two, compare proportions, seams and storage in both modes at the same camera settings. In round three, challenge earlier fixes using a held-out view and the reverse sequence. Rerun the affected motions after any last repair. Keep a correct part unchanged when the evidence supports it.

## Stage 1 · Worker brief

> Build an articulated simulation model of **[toy and edition]**, covering **[scope]**, in **[workspace]**. Use [these sources] and the [approved time and token limits]. The priorities are mechanism fidelity, recognizable proportions in both modes and a reproducible construction.
>
> Cross-check the manual against independent forward and reverse reviews. Map its small arrows as well as large rotations to visible events. Record video IDs, times, moving parts, parents, competing interpretations and confidence. State what the reviewer’s hand does. Track the same part through an intermediate frame before assigning two similar panels the same identity.
>
> Implement the assembly with a single editable part tree. Show a coarse mechanism first. Preserve hidden carriers, hinges, slides and temporary release actions where the evidence supports them. A shape that fits only after swapping or scaling a mesh needs revision. Use previous models as examples of engineering, never as evidence for this toy.
>
> Render front, side, rear, top and three-quarter views of the robot, vehicle and two informative intermediate poses. Compare them to the footage with fixed cameras. Deliver a versioned candidate, rerender command, source ledger, motion table, unresolved assumptions and the specific views that could refute your choices. Do not include downloaded media in the release.

## Stage 1 · Reviewer brief

> Review revision **[ID]** of **[toy and edition]** without changing it. Start with a held-out shot and your own renders. Before reading the builder’s rationale, name the largest visible discrepancy and the landmarks that reveal it. Compare storage, silhouette, body thickness, ground line, wheel alignment, gaps, transparent areas and surface features. Inspect the vehicle from below.
>
> Scrub each manual operation in both directions. Find any joint that is missing, linked too early or attached to the wrong parent. Look for panels that disappear when occluded and motions that cancel before the endpoint. Challenge the strongest alternative explanation. A passing command sequence alone cannot establish fidelity.
>
> Return the few issues that most affect recognition or motion. For each give the revision, reference URL and time, camera, observed versus predicted position, suspected mechanism, a test and what observation would withdraw your objection. State what already works. Save your findings separately.

## Repair request and decision

> Work from **[reviewed ID]**. Address **[specific evidence]** first. Predict a measurable improvement and a possible regression. Make the smallest change to the generating source that explains the evidence. Rerender the same views, replay both directions and show where the affected part travels halfway. If the objection is wrong, demonstrate why using the cited frame or independent evidence. Preserve the earlier revision until review.

The reviewer compares the same cameras and reports remaining differences. The coordinator keeps a record like this alongside the model.

> **Issue R02, forearm storage.** The earlier revision welded the lid shut. K 04:02–04:08 shows the lip rising while the hand turns. Predict a collision halfway through storage if the lid is pinned. Compare the same 33 poses with the lid free and pinned. The full model gives 0 versus 3 intersecting poses. Retain the lid joint, keep the closed endpoint and preserve the pinned-lid test for future changes. For disputed dimensions use the [two-anchor comparison](mp10.md#check-the-cab-proportions).

## Stage 2 · Worker brief

> Starting from visual revision **[ID]**, produce loaded and collision-tested MuJoCo scenes in **[staging directory]**. Preserve a copy of the accepted visuals. Test both modes, the same intermediate poses and each route in both directions. Start with kinematic replay. Find the earliest interfering pair. Compare actual solids and convex approximations in the same frame and check whether the missing clearance comes from action order, a pivot, a hull bridging a hole or a genuine local overlap.
>
> For each repair report part IDs, before/after penetration, material removed, any visual or inertial change and a negative control. Fit actual slots, pockets, chamfers and pin holes. Keep the outer surface and joint center unless the references justify changing them. Do not weaken collision filtering or silently raise torque limits to obtain a pass.
>
> Export the [four scenes and manifests](model-and-code.md). Test limited actuators and free-base dynamics separately. Report unsupported motion, forbidden ground contacts, actuator saturation, self-penetration and final dwell. Supply reproducible commands, deterministic failing examples and any remaining limitations. Stop at the owner’s agreed scope.

## Stage 2 · Reviewer brief

> Compare **[candidate]** with **[visual baseline]** using the original cameras. Locate the most consequential cut and inspect its section. Repeat the original failing motion, a valid alternate order and a deliberately blocked case. Compare the detailed and proxy shapes on identical states. Challenge the repaired joint with a neighboring pose, partial steering or a different load. Check that progress under gravity comes from the actuators and contacts.
>
> State separately whether the geometry fits, the route replays, the motors track, the endpoint supports itself and a learned controller was tested. Name the first failing condition and its timestamp. Approve only the stages demonstrated by the evidence.
