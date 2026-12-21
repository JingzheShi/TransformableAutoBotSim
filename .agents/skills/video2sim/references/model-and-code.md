# Building one editable mechanism

Use this during the worker’s first construction pass. A visual part is something you draw. A rigid body is a set of pieces that always move together. A control may drive several joints. Keep these three concepts separate.

## Work from a local frame

Choose a root that carries most other assemblies, such as the central torso or cab. Record the upright and vehicle root transforms separately. In the released scenes world Z is up and the nominal forward direction is −Y. Local up can change during a fold. Label left and right in the upright robot’s frame.

Write a generator that derives the visual geometry, collision geometry, joint tree, actuator order and reference poses from the same named dimensions. Keep a small part record per body. For example, this is a reconstruction of the relevant frames in the [MP-10 MJCF](../../../../models/mp10_optimusPrime/mjcf/unified_full.xml), rounded to the published precision.

```python
# Child, parent, child origin in parent metres, local axis, range in radians.
from math import radians

hinges = [
    ("lidR",  "elbowR", (0, -0.022803, -0.013134), (1, 0, 0), (0, radians(105))),
    ("handR", "elbowR", (0, -0.041459,  0.000517), (1, 0, 0), (radians(-180), 0)),
]
```

Here both children have identity rest rotation and a hinge at their own local origin. The hand stays attached to the elbow as the lid opens. Parenting the hand to the lid would carry the hand through the opening motion and produce a different midpoint even if the endpoint were corrected. Keep the child mesh vertices relative to that body. Applying the parent or pivot transform again to the mesh doubles the motion.

With column vectors, compose `world_child = world_parent @ parent_joint @ motion(q) @ joint_child_rest`. For a slide, translate by q times the unit axis. For a hinge, rotate by q about the unit axis in the joint frame. A translated pivot belongs in the fixed transforms. In MJCF a body pose is relative to its parent and a joint axis and origin are in that body’s frame. Use the correct rest reference if the XML zero configuration differs from the robot pose.

## Build the mechanism before the surface

Block out the envelope, wheel centers and main load paths in both poses. Build one side of the most crowded assembly first. Drive each candidate joint forward and back while holding its siblings fixed. Follow the outermost swept corner and the location of its pin. Insert a real carrier if the footage shows a pivot sliding. Give the carrier a visible connection. If the pin is hidden, keep the construction labeled as inferred.

Mirror the assembly only after checking the other side. A mirrored hinge may need the opposite sign. Set limits from observed stops or measured clearance and keep estimated limits editable. Model a linkage with independent axes if the footage shows independent movement. For a real mechanical coupling, define its relation once and verify both directions. An agent operating two parts together is not evidence of a physical linkage.

Keep a stage sequence as named target changes. An illustrative right-arm excerpt, in degrees for the worksheet, is `elbowR → −90, lidR → 105, handR → −180, lidR → 0`. Save the full pose after each change. A reverse sequence must restore the previous setting at each event, including the temporary lid opening. Check the actual reverse video for additional releases.

In visual review, freeze camera, scale, material and lighting per comparison. Orthographic views reveal section changes. Perspective views help match source shots. Use an untextured view to expose errors masked by paint. Check that windows have thickness and space behind them, hinges bridge actual parts and gaps reveal the correct interior. Keep both the source and the last accepted render set.

## Write a simulation package

Use a fresh directory under `scratch/` for the candidate, with a short unique name and a package directory such as `mycar_example`. The [MP-12 package](../../../../models/mp12_lambor/) is a compact example of a four-wheel car. Use [MP-10](../../../../models/mp10_optimusPrime/) for extra axles, linked motions and the distinction between a kinematic URDF and a powered MJCF.

```text
mycar_example/
  README.md
  robot.yaml
  policy_interface.json
  meshes/
  mjcf/
    unified_proxy.xml
    unified_terrain.xml
    unified_full.xml
    unified_full_ramp.xml
  routes/
    easy.json
    medium.json
    hard.json
    detents.json
```

Keep editable source, a deterministic build command and tests next to the staged package. Do not patch generated XML by hand and leave the generator stale. Use relative paths for all meshes and remove local paths, media, logos and markings from release files. Keep optional working renders, recordings and build caches outside the package.

### Geometry and actuation

Use metres, kg, seconds, radians and rad/s in the release. Keep CAD units and the conversion factor explicit in the generator. Use wxyz quaternions and normalize them. Put a single floor at geom 0, a free joint on body 1 and one actuator for each subsequent scalar axis. Preserve body names, joint order and actuator order across every scene. Set the step to 0.001 s. Visual meshes in group 2 should have contact disabled. Attach collision shapes to their actual moving bodies and keep their visual appearance hidden. Avoid merging the two sides of a slot into a single convex mesh.

For each body estimate mass, center of mass and inertia in the local frame. Document the density and scale assumptions, hollow shells and any known metal inserts. Avoid counting the same volume twice across overlapping hulls. Check total mass, center of mass and positive physically consistent inertias. With constant density, scaling length by s changes mass by s³ and inertia by s⁵. Real hardware may not follow that scaling. Preserve explicit inertias when only a coarse proxy changes.

A display wheel may be fixed on the original toy. If adding powered spin or steering, describe the added axes. Parent the rolling wheel to its steering carrier and retain the correct axle direction. Put wheel contact on the wheel body. Check a small positive wheel command produces forward motion on both sides. Use position servos for steering, hinges and slides and velocity servos for wheel spin. Document the distinction between toy mechanisms and simulation modifications.

### Manifest and routes

Use the JSON subset of YAML for `robot.yaml`. Generate `policy_interface.json` from the same data. Use [the loader](../../../../training/tasim/robots/__init__.py), [scene bindings](../../../../training/tasim/sim/model.py) and [import checks](../../../../tools/import_robot.py) as the executable contract.

- Include `name`, `directory`, relative `assets`, ordered `actuator_order`, `wheels`, `steering`, ground-contact body prefixes, motor ratings, command ranges, gait period, timebases and v2.3 observation and action layouts.
- Store a complete actuator map, base quaternion and root height for each nominal mode, named `robot` and `truck` even for a car. Declare active axes per mode and `active.transform` as `all`. Supply recovery orientations and a separate standing pose only when the assembly endpoint needs it.
- The policy emits one absolute target per actuator at 50 Hz. Use radians for hinge targets, metres for slides and rad/s for wheel velocities. The current two-foot layout has `58 + 3 × nu` input values. Read the model’s own observation slices. Do not paste MP-10 offsets into a new model.
- A route file contains a `poses` matrix and `routes` mapping. Each route is an ordered list of row indices, with keys such as `hard/T1` and `hard/T2`. The matrix columns follow body actuator order with wheel spin and steering removed. Save nominal endpoints and enough intermediate states to preserve releases and order. Store source stops and linked controls in `detents.json`. Keep the same endpoints across difficulty levels.
- The free joint makes position and velocity addresses differ. Look up `model.qid` and `model.vid` using the actuator transmissions. In MP-12 the wheel actuator indices are 6, 9, 53 and 68. Copying the last four control entries into the wheels would move unrelated parts.

## Validate before installation

Install the project in editable mode. Run from the repository root with a package whose directory matches its manifest. The first command below reads a staged package without registering it. The importer validates the four scenes and installs a new package under `models/`. Pointing it at the installed directory validates in place.

```bash
python -m pip install --timeout 30 -e training
toy=scratch/mycar_example
python .agents/skills/video2sim/scripts/probe_route.py "$toy/robot.yaml" --assets "$toy" --scene proxy
python tools/import_robot.py "$toy"
python tools/import_robot.py models/mycar_example
python -m unittest discover -s training/tests -v
```

Use the actual package and model name in place of the example. The new package needs more than successful compilation. Follow [the simulation protocol](simulation.md) before claiming it can move under load.
