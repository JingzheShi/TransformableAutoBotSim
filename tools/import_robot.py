"""Install a prepared robot directory, or validate a robot already in models/."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from tasim.robots import MODELS, Robot, manifests
from tasim.sim.model import Model
from tasim.tasks.reference import hard_route


def validate(robot):
    spec = robot.spec
    interface = json.loads((robot.root / "policy_interface.json").read_text())
    slices = {
        k: [v.start, v.stop] for k, v in vars(robot.obs).items() if isinstance(v, slice)
    }
    for data in (spec, interface):
        if (
            data["observation_version"] != "2.3"
            or data["actuator_order"] != robot.names
            or data["observation"]["total"] != robot.obs.size
            or data["observation"]["slices"] != slices
            or data["action"]["total"] != robot.nu
            or data["action"]["bounded_joint_position"] != len(robot.pos)
            or data["action"]["wheel_velocity"] != len(robot.wheels)
            or data["action"]["wheel_indices"] != robot.wheels
            or data["action"]["steering_indices"] != robot.steer
        ):
            raise ValueError("Manifest and policy layout must agree with tasim v2.3")
    if any(set(spec["active"][mode]) - set(robot.names) for mode in ("robot", "truck")):
        raise ValueError("Unknown actuator in active set")

    for kind in ("proxy", "terrain", "full", "full_ramp"):
        # Use the trainer's checks for actuator order, root, floor and timestep.
        model = Model(robot, kind, visual=True)
        m = model.m
        joints = m.actuator_trnid[:, 0]
        if (
            m.nv != 6 + robot.nu
            or m.njnt != 1 + robot.nu
            or set(joints) != set(range(1, m.njnt))
        ):
            raise ValueError(f"{kind} requires one actuator per scalar axis")
        if kind == "proxy":
            hard_route(model)
            hard_route(model, reverse=True)
        print(f"{kind}: {m.nu} axes, nq={m.nq}, nv={m.nv}")
    for level in ("easy", "medium", "hard"):
        data = json.loads((robot.root / "routes" / f"{level}.json").read_text())
        poses = np.asarray(data["poses"])
        if poses.ndim != 2 or poses.shape[1] != len(robot.body):
            raise ValueError(f"Wrong pose width in {level}")
        for direction in ("T1", "T2"):
            ids = data["routes"][f"{level}/{direction}"]
            if not ids or min(ids) < 0 or max(ids) >= len(poses):
                raise ValueError(f"Invalid indices in {level}/{direction}")
    json.loads(robot.asset("detents").read_text())
    print(f"v2.3: {robot.obs.size} observations, {robot.nu} actions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder containing robot.yaml")
    source = parser.parse_args().source.resolve()
    manifest = (source / "robot.yaml").read_text()
    try:
        spec = json.loads(manifest)
    except json.JSONDecodeError:
        import yaml  # Only needed for YAML outside the JSON subset.
        spec = yaml.safe_load(manifest)

    dest = MODELS / spec["directory"]
    if source == dest:
        validate(Robot(source / "robot.yaml", source))
        return
    if dest.exists() or spec["name"] in manifests():
        parser.error(f"{dest.name} already installed")
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        stage = Path(tmp) / "assets"
        shutil.copytree(source, stage)
        # Installed manifests use the JSON subset of YAML.
        config = stage / "robot.yaml"
        config.write_text(json.dumps(spec, indent=2) + "\n")
        validate(Robot(config, stage))
        stage.rename(dest)
    print(f"Installed {dest.name}. Train with robot={spec['name']}")


if __name__ == "__main__":
    main()
