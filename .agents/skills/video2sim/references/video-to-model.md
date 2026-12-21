# From a review video to a joint hypothesis

Keep a reconstruction directory outside the release assets, for example `scratch/<toy>/`. Separate downloaded media, notes, editable source, renders and exported scenes. Start with one difficult mechanism that can invalidate the rest of the layout.

## 1. Identify the specimen

Search the exact product code plus the character name, maker, release year, “transformation”, “alt mode”, “review”, “instructions”, 変形, 取扱説明書, 变形 and 说明书. Try the maker’s product page, review sites and manual archives. A similarly named repaint, oversized copy, third-party revision or different-generation mold may have a different hinge. Check wheel layout, door seam, window split, latch position and color variant. Borrow evidence about a shared feature only after documenting why the part matches.

Aim for a slow robot-to-vehicle close-up, a reverse transformation showing where the fingers pull, a different side or underside view, and a separate endpoint review. Prefer complete takes. Reposts and mirrored cuts of the same footage count as one camera. Save one independent angle for validation. If all sources hide the pivot, keep alternatives open. Ask for an underside shot or a side shot halfway through the operation.

Record a source ID, original URL, creator/title, duration, edition, direction, time ranges, occlusions, and whether the material was actually inspected. A search result is a lead. Use media the owner can lawfully inspect. Keep third-party frames, manuals, audio, account details and signed media URLs out of the release.

## 2. Locate transitions before collecting close-ups

Watch once to find the two stable modes. Scrub both directions, pausing before contact, during unlocking, halfway through travel, immediately before seating and after the hand lets go. A jump cut is an unknown interval. A hand temporarily covering a part is weak evidence for removal. The printed manual is useful for order, while video often reveals a small lift or slide omitted by an arrow.

Example for an authorized local clip. This samples 12 seconds at four frames per second and takes a precise frame at 245.5 seconds. Check the clip duration and timestamp origin first.

```bash
mkdir -p scratch/example/frames
ffprobe -v error -show_entries format=duration -of csv=p=0 review.mp4
ffmpeg -ss 00:04:00 -i review.mp4 -t 12 -vf 'fps=4,scale=960:-2' scratch/example/frames/K-%03d.jpg
ffmpeg -ss 245.5 -i review.mp4 -frames:v 1 scratch/example/frames/K-245.5.png
```

If a clip starts partway through the original, save the offset. Use actual presentation timestamps for variable-rate footage. Index the rough sequence first and inspect the original frames around ambiguous events. This saves context and avoids assigning precision to the sampling grid.

## 3. Build a motion ledger

Use stable names in the robot’s own left/right frame even when the camera swaps sides. Enter every action, including a part opened for access and then closed. Keep manual order and observed alternative orders in separate columns.

| Event | Evidence | Parent → child | Observed motion | Hypothesis and discriminating test |
|---|---|---|---|---|
| R01 | K 240–242 s | cuffR → elbowR | Forearm bends | Hinge. Check whether the forearm and lid move together before the hand turns. |
| R02a | K 242–248 s, P 1066–1070 s | elbowR → lidR | Cover opens | Track the lip against the elbow screw during the hand turn. |
| R02b | A 128–135 s in reverse | elbowR → handR | Fist folds inside | Hold the cover shut and test the path for obstruction. |
| R02c | K 242–248 s | elbowR → lidR | Cover closes again | Compare the same notch before and after. Endpoint difference alone is zero. |

The letters refer to [the MP-10 sources](mp10.md). For a new build, also store the joint name, axis in parent coordinates, zero pose, travel interval, stop or detent, dependencies, confidence and unresolved questions. Write “observed”, “inferred” or “simulation choice” next to each claim. A controller may move several joints together even when the toy allows independent motion.

## 4. Remove camera motion

Choose fixed points on the **parent**, such as two screw heads, a seam corner and a third notch. Align each image to the same parent before tracking the child. If the untracked third point drifts, the camera changed perspective, the parent is deforming in projection or the wrong points were matched. Use a shorter shot or another angle.

For nearly planar views align a candidate image to a reference with two anchors. With complex image coordinates, candidate anchors A, B and reference anchors a, b, map point P to `a + (P - A) * (b - a) / (B - A)`. This removes in-plane translation, rotation and uniform scale. Report residuals on **other** points as a percentage of the reference anchor span. In an image with y increasing downward, a negative vertical residual means the model point is too high. See [the runnable comparison](mp10.md#check-the-cab-proportions).

For strong perspective, fit a camera to distributed fixed landmarks, record the focal length or field of view, then project the 3D candidate into the photograph. Compare landmarks at similar depths. A single silhouette cannot give an absolute scale. Obtain an independently sourced dimension, such as wheelbase or overall height in a documented pose. Keep proportions dimensionless until a reliable scale is available.

## 5. Infer the joint

- **Fixed group.** Distances and relative orientation stay constant in all usable views. Keep separate visual pieces on the same rigid body. A painted line alone does not establish a joint.
- **Slide.** Two distinct child landmarks move by the same vector in a stabilized, nearly orthographic view. Fit a line to the positions. Project the travel onto it and test the direction in an oblique view. Check for an initial unlocking stroke before a larger rotation.
- **Hinge.** A child edge changes orientation. Its endpoints should each sweep an arc about the same projected center when viewed along the axis. For three or more well-separated positions of one marker, intersect perpendicular bisectors or solve `2 (p_i - p_0) · c = |p_i|² - |p_0|²` for center c by least squares. Repeat with a second marker. Their radii may differ, their centers should agree. Recover angle from the signed change in marker direction. A short arc makes this fit ill-conditioned. Check the hinge barrel and a second view for the 3D axis and sign.
- **Compound mechanism.** A pivot that translates relative to the parent suggests a sliding carrier, an extra link, or an unstable camera fit. Look for a frame where only one axis moves. Build separate parent and child frames before considering a coupling.
- **Latch or deliberate play.** Distinguish a tab that has to move from plastic flex under finger pressure. An unknown spring should remain an estimate. A temporary release can be a short slide with an explicit return stage. Add a detent or equality only if it matches the motion.

Store every origin in a stated frame. If the measured pivot is in world coordinates, convert it with `R_parent.T @ (pivot_world - t_parent)`. Rotate directions using `R_parent.T @ direction_world`. Test a small positive motion. Mirroring a mesh does not automatically yield the correct signed joint motion.

## 6. Decide what to build next

Make a coarse articulated mock-up before detailing the shell. Render both endpoints and two discriminating intermediate poses from the same directions as the references. Predict where an attached screw, lip or wheel will appear in a view you did not use to fit the axis. If that point lands on the wrong side of its carrier, fix identity or parenting before changing dimensions. When the disagreement is within the image measurement uncertainty, document it and move on to [construction](model-and-code.md).
