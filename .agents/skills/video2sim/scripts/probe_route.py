"""Check stored Hard poses in free space, optionally holding one axis fixed."""

import argparse
import json

import mujoco as mj
import numpy as np
from tasim.robots import Robot
from tasim.sim.model import Model


def check(model, poses, locked=None):
    m = model.m
    data = mj.MjData(m)
    data.qpos[2] = 1.0  # Lift the whole assembly above the floor.
    ids = model.qid[model.robot.body]
    hits = 0
    peak = 0.0
    worst = None
    for i, pose in enumerate(poses):
        data.qpos[ids] = pose
        if locked is not None:
            data.qpos[ids[locked]] = poses[0, locked]
        mj.mj_fwdPosition(m, data)
        # Only self-contact. MuJoCo reports separation in metres.
        contacts = data.contact
        body = m.geom_bodyid[contacts.geom]
        depths = np.where((body != 0).all(axis=1), -contacts.dist, 0)
        if not depths.size or depths.max() <= 1e-6:
            continue
        hits += 1
        j = depths.argmax()
        if depths[j] > peak:
            peak = depths[j]
            worst = {"row": i, "bodies": [m.body(b).name for b in body[j]]}
    return {
        "rows": len(poses),
        "hits_over_1um": hits,
        "peak_mm": round(peak * 1000, 4),
        "worst": worst,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", help="Model name or path to a staged robot.yaml")
    parser.add_argument("--assets", help="Root directory of a staged model")
    parser.add_argument("--route", choices=["T1", "T2"], default="T1")
    parser.add_argument("--scene", choices=["proxy", "full"], default="full")
    parser.add_argument("--stop", type=int, help="Exclusive route row, starting from row 0")
    parser.add_argument("--lock", help="Repeat with this body actuator held at its first target")
    args = parser.parse_args()
    robot = Robot(args.robot, args.assets)
    source = json.loads(robot.asset("routes").read_text())
    indices = source["routes"][f"hard/{args.route}"]
    if args.stop is not None and not 0 < args.stop <= len(indices):
        parser.error(f"--stop must be in 1..{len(indices)}")
    poses = np.array(source["poses"])[indices[: args.stop]]
    model = Model(robot, args.scene)
    result = {"recorded": check(model, poses)}
    if args.lock:
        names = [robot.names[i] for i in robot.body]
        if args.lock not in names:
            parser.error("--lock requires a body position actuator in robot.yaml")
        col = names.index(args.lock)
        result["locked"] = check(model, poses, col)
        result["axis"] = args.lock
        result["range_si"] = [float(poses[:, col].min()), float(poses[:, col].max())]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
