---
name: video2sim
description: Reconstruct a transformable toy from review videos and instructions with a worker–reviewer modeling loop, then resolve mechanical interference and validate an articulated MuJoCo model under gravity.
---

# Video2Sim for transformable toys

Our process has **two stages**. First, a worker builds one mechanism and a reviewer challenges it against the real toy. Then they make that mechanism transform reliably and work in a physics simulator. Keep the accepted visual model as a baseline throughout the second stage. A collision-free assembly can still be the wrong mechanism. A faithful-looking model can still jam or fall.

Before a new build, agree on the edition, attachments, deliverable and [budget](references/budget.md). If the owner leaves the choice open, select a Masterpiece car with good footage. Look for three or four independent reviews and the matching instruction manual. Bring the owner the sources, missing views, expected tokens, time and compute, and get approval before the expensive work. For existing models or controller training, see [ReadmeAgents.md](../../../docs/ReadmeAgents.md).

Use the [adapted project prompts](references/prompts.md). The **worker** owns the only editable model. The **reviewer** inspects a fixed revision, rerenders it and returns evidence and a falsifiable test. A coordinator keeps the source links, comparison cameras, revision IDs and budget, then decides what to accept. Use separate people or agents where available and authorized. A single agent can freeze a revision, inspect it in a separate pass and record that the review was a self-review.

## Stage 1 · Build, review, revise

**The worker reconstructs the mechanism.** Read [how to infer joints from video](references/video-to-model.md) and [the model conventions](references/model-and-code.md). Verify the mold before combining sources. Follow a scratch, screw, seam or hinge barrel through both directions of motion. Stabilize the parent in the image before attributing a motion to its child. Distinguish a release slide from a rotation and a rotating waist from a camera move. For an occluded mechanism keep two hypotheses until a frame, independent view or physical constraint separates them.

Build a coarse part tree and test the hardest fold first. Give each moving part a stable ID, parent, local pivot, axis, sign, range and evidence. Add intermediate carriers where a pivot moves. Use exactly the same rigid parts in both modes. During this pass, log interpenetration without letting a rough collision hull prevent inspection. Once the motion is credible, fit silhouette and packaging, then seams, thickness, transparent inserts and surface detail. Deliver both directions of travel, matched views of each endpoint and at least two revealing intermediate poses.

**The reviewer starts from what is visible.** Compare the reference and candidate from the same direction and scale before reading the worker’s explanation. Inspect the outline, wheelbase, heights, overhangs and negative spaces. Look underneath and behind the vehicle for exposed robot parts, floating surfaces, unsupported hinges and openings the toy actually closes. Check color boundaries, window depth and panel joins after the proportions. Walk the manual one arrow at a time against the videos. Ask where every moving piece went, what supported it halfway and what had to move first. Check for missing temporary motions, swapped parts, disappearing geometry and animated scale.

A useful review says, for example, “The hand ends inside the forearm, but the cover stays closed. At 04:05 the lip lifts before the fist passes. Keep the elbow fixed, show the halfway pose from below and compare with the reverse shot.” The [MP-10 case](references/mp10.md) follows that issue from footage to a runnable test.

**The worker resolves the highest-impact discrepancy.** Predict how a change should improve one view and where it could make the other mode worse. Change the source geometry or frame tree, regenerate, and return the exact same camera views plus a test of the competing explanation. The reviewer rechecks the changed region, its neighboring parts and the other endpoint. Retain the change, reject it, or identify the one missing view that would decide it.

**Plan three review-and-repair rounds after the initial build.** First verify part identity, parenting and motion order. Then check proportions, panel fit and storage in both modes. In the third round, use a held-out angle and reverse playback to catch regressions from earlier repairs. Record what passed or remains uncertain, and recheck any final change before handoff. Stay within the owner’s approved budget.

**Handoff.** Freeze a named visual revision with the editable generator, evidence ledger, motion table, route, comparison views and open estimates. Move on when the same parts can account for both endpoints and the critical intermediate states. A hidden or uncertain pivot stays labeled as such. A material identity or parenting error returns to the worker before surface polishing.

## Stage 2 · Make the model transform and simulate

Follow [the interference and dynamics protocol](references/simulation.md). The worker now owns the detailed contact model, efficient training proxy and free-base export. The reviewer has two jobs here. Challenge apparent passes with a deliberately blocked motion, then look for damage to the accepted shape or motion after each repair.

**Find the first obstruction.** Replay the route above the floor. Compare visible solids, detailed collision shapes and proxy hulls at the same pose. Record the first pair, depth, joint values and nearest clear pose. Subdivide around the contact and replay in reverse. If the support frame is wrong, fix its parent or pivot. If a cover needs to open first, repair the sequence. If a convex hull spans an empty slot, split the hull around that slot.

**Prefer a local repair.** For a small overlap at an uncertain edge, shorten only that edge, bevel the inside corner or cut a shallow recess following the moving part’s swept path. Keep the hinge center, outside silhouette and load-bearing faces fixed. Measure the original overlap and report the actual cut and remaining gap. Compare both endpoint views and rerun the blocked control. Broad shrinkage or disabling a collision pair can hide the very fault the model should expose. If a required cut would change a distinctive feature, reopen Stage 1. [The wheel-well repair](../../../models/mp28_hotRodimus/#front-wheel-clearance) shows how a fraction of a millimeter can change the available travel.

**Add physics in layers.** Check prescribed poses, then rate- and torque-limited actuation, then a free root with gravity, ground contacts and no supporting hand. Separate motor tracking, balance and self-contact failures. A car that closes in midair may catch a heel under load. A robot that unfolds to a prone pose still has to get up. Validate on the full scene and check representative failures across backends before claiming transfer.

**Deliver the evidence.** Provide reproducible build commands, the [model package](../../../models/), before/after measurements, the retained visual baseline and regressions for both free and obstructed motions. State separately what was observed, inferred, changed for simulation and tested under load. Report the best verified stage if the budget runs out. Leave policy training as a separate owner decision.
