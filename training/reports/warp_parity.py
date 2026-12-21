"""Compare CPU and Warp from the same deterministic reset state.

Run from training/:
  CUDA_VISIBLE_DEVICES=0 python -m reports.warp_parity
"""

import argparse
import json
import math
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from tasim.robots import Robot
from tasim.sim.cpu import CPU
from tasim.sim.model import Model
from tasim.sim.warp import Warp
from tasim.tasks import Environment, rotation


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", nargs="+", default=["mp10", "mp12", "mp17", "mp28"])
    parser.add_argument("--tasks", nargs="+", default=["stand", "drive"])
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("reports/warp_parity.json"))
    return parser.parse_args()


def joint_error(model, cpu_q, warp_q):
    error = (warp_q[model.qid] - cpu_q[model.qid]).abs()
    index = int(error.argmax())
    joint = model.m.actuator_trnid[index, 0]
    slide = model.m.jnt_type[joint] == mj.mjtJoint.mjJNT_SLIDE
    scale, unit, si_unit = (
        (1000.0, "mm", "m") if slide else (180 / math.pi, "deg", "rad")
    )
    return {
        "name": model.robot.names[index],
        "value": float(error[index] * scale),
        "unit": unit,
        "si_value": float(error[index]),
        "si_unit": si_unit,
    }


def compare(robot_name, task, frames):
    robot = Robot(robot_name)
    cpu_model, warp_model = Model(robot), Model(robot)
    cpu, warp = CPU(cpu_model), Warp(warp_model, 1)
    cpu_env = Environment(cpu, task, randomize=False)
    warp_env = Environment(warp, task, randomize=False)

    # Float32 is the shared representable state because Warp stores q, v and ctrl
    # in float32. Copy it into both backends after each has completed its reset.
    for name in ("q", "v", "ctrl"):
        common = getattr(cpu, name).float()
        getattr(cpu, name).copy_(common.to(getattr(cpu, name)))
        getattr(warp, name).copy_(common.cuda())
    cpu.d.qacc_warmstart.fill(0)
    warp.clear(torch.ones(1, dtype=torch.bool, device="cuda"))

    initial = {
        name: float(
            (getattr(warp, name).cpu().double() - getattr(cpu, name)).abs().max()
        )
        for name in ("q", "v", "ctrl")
    }
    action = cpu_env.last.clone()
    wheel_sign = None
    if task == "drive":
        mj.mj_forward(cpu_model.m, cpu.d)
        joints = cpu_model.m.actuator_trnid[robot.wheels, 0]
        wheel_sign = np.sign(cpu.d.xaxis[joints, 0])

    rows = []
    resets = {"cpu": 0, "warp": 0}
    for frame in range(1, frames + 1):
        if wheel_sign is not None:
            action[0, robot.wheels] = torch.as_tensor(
                wheel_sign * min(frame, 10), dtype=action.dtype
            )
        warp_reward, warp_done = warp_env.step(action.cuda())
        cpu_reward, cpu_done = cpu_env.step(action)
        warp_q = warp.q[0].cpu().double()
        cpu_q = cpu.q[0]
        cpu_obs, warp_obs = cpu_env.observe(), warp_env.observe()
        cpu_up = rotation(cpu_q[None])[0, 2]
        warp_up = rotation(warp_q[None])[0, 2]
        tilt = torch.rad2deg(
            torch.atan2(
                torch.linalg.cross(cpu_up, warp_up).norm(),
                torch.dot(cpu_up, warp_up),
            )
        )
        joint = joint_error(cpu_model, cpu_q, warp_q)
        rows.append(
            {
                "frame": frame,
                "root_position_cpu_m": cpu_q[:3].tolist(),
                "root_position_warp_m": warp_q[:3].tolist(),
                "root_quaternion_cpu_wxyz": cpu_q[3:7].tolist(),
                "root_quaternion_warp_wxyz": warp_q[3:7].tolist(),
                "root_position_l2_diff_m": float((warp_q[:3] - cpu_q[:3]).norm()),
                "tilt_diff_deg": float(tilt),
                "joint_position_max_abs": joint,
                "observation_finite_cpu": bool(torch.isfinite(cpu_obs).all()),
                "observation_finite_warp": bool(torch.isfinite(warp_obs).all()),
                "reward_cpu": float(cpu_reward),
                "reward_warp": float(warp_reward),
                "reward_finite_cpu": bool(torch.isfinite(cpu_reward).all()),
                "reward_finite_warp": bool(torch.isfinite(warp_reward).all()),
                "reset_cpu": bool(cpu_done),
                "reset_warp": bool(warp_done),
            }
        )
        resets["cpu"] += int(cpu_done)
        resets["warp"] += int(warp_done)
        cpu_env.reset(cpu_done)
        warp_env.reset(warp_done)

    root_row = max(rows, key=lambda row: row["root_position_l2_diff_m"])
    tilt_row = max(rows, key=lambda row: row["tilt_diff_deg"])
    joint_row = max(rows, key=lambda row: row["joint_position_max_abs"]["si_value"])
    summary = {
        "root_position_max_l2_diff_m": root_row["root_position_l2_diff_m"],
        "root_position_max_l2_diff_frame": root_row["frame"],
        "tilt_max_diff_deg": tilt_row["tilt_diff_deg"],
        "tilt_max_diff_frame": tilt_row["frame"],
        "joint_position_max_abs": joint_row["joint_position_max_abs"],
        "joint_position_max_abs_frame": joint_row["frame"],
        "observation_all_finite": {
            "cpu": all(row["observation_finite_cpu"] for row in rows),
            "warp": all(row["observation_finite_warp"] for row in rows),
        },
        "reward_all_finite": {
            "cpu": all(row["reward_finite_cpu"] for row in rows),
            "warp": all(row["reward_finite_warp"] for row in rows),
        },
        "reset_count": resets,
    }
    return {"initial_state_max_abs_diff": initial, "summary": summary, "frames": rows}


def main():
    args = arguments()
    if args.frames < 1:
        raise ValueError("frames must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "protocol": {
            "frames": args.frames,
            "seed": args.seed,
            "randomize": False,
            "warp_worlds": 1,
            "stand_action": "hold the deterministic reset target",
            "drive_action": "ramp every wheel from 1 to 10 rad/s using its reset-axis sign, then hold",
            "comparison": "CPU and Warp receive the same float32 q, v and ctrl after reset",
        },
        "software": {
            name: version(name)
            for name in ("torch", "mujoco", "mujoco-warp", "warp-lang")
        },
        "gpu": torch.cuda.get_device_name(),
        "results": {},
    }
    for robot in args.robots:
        output["results"][robot] = {}
        for task in args.tasks:
            print(f"{robot}/{task}", flush=True)
            output["results"][robot][task] = compare(robot, task, args.frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
