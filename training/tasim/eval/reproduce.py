"""Replay MP-10's historical teacher benchmark on CPU FULL.

The constants here are deliberately specific to the archived experiment.
New policies and v2.3 observation construction live outside this module.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from tasim.robots import Robot
from tasim.sim.cpu import CPU
from tasim.sim.model import Model

CHECKPOINT = {
    "run": "run.ts",
    "flat": "drive_v2.ts",
    "rough": "drive_v2.ts",
    "slope": "drive_v2.ts",
    "t1": "transform_t1.ts",
}


def setup(sim, skill, seed, i):
    """Preserve the draw order of the paired experiments, including pushes."""
    l = sim.model
    m, d = l.m, sim.d
    wheels = l.robot.wheels
    drive = skill in ("flat", "rough", "slope")
    rng = np.random.default_rng(seed)
    mu, mass, motor, delay = 0.85, 1.0, 1.0, 0
    if drive:
        mu, mass, motor = rng.uniform([0.62, 0.85, 0.8], [1.08, 1.15, 1.2])
        delay = int(rng.integers(3))
    elif skill == "run":
        mu, mass, motor = rng.uniform([0.65, 0.88, 0.85], [1.05, 1.12, 1.0])
        delay = int(rng.integers(2))
    m.geom_friction[:, 0] = mu
    m.body_mass[:] *= mass
    m.body_inertia[:] *= mass
    if drive:
        m.actuator_gainprm[:] *= motor
        m.actuator_biasprm[:] *= motor
        m.actuator_forcerange[:] *= motor
    if skill == "rough":
        m.hfield_data[:] = rng.uniform(0, 0.24, len(m.hfield_data))
    mj.mj_setConst(m, d)
    mj.mj_resetData(m, d)
    l.peak *= motor
    q, v = d.qpos, d.qvel
    pushes = np.zeros((920, 20, 2))
    last = np.zeros(111)
    if drive:
        q[l.qid] = last = l.robot.nominal[1].copy()
        q[:2] = rng.uniform([-0.12, -0.04], [0.12, 0.04])
        q[l.qid[wheels]] = rng.uniform(-np.pi, np.pi, 6)
        a = np.radians(10 if skill == "slope" else 0)
        q[3:5] = [np.cos(np.pi / 4 - a / 2), np.sin(np.pi / 4 - a / 2)]
        q[2] = (
            0.01305 / np.cos(a) - q[1] * np.tan(a)
            if a
            else 0.0129 + 0.0025 * (skill == "rough")
        )
        d.ctrl[:] = last
        speed = 2.0 if skill == "rough" else 4.15
        yaw = min(1.3, 2 / speed) * rng.uniform(0.8, 1) * (-1 if i % 2 else 1)
        cmds = np.tile([speed, 0, yaw], (60, 1))
        cmds[30:, 2] *= -1
        pushes[rng.integers(4, 54)] = rng.uniform(-0.38, 0.38, 2)
        for _ in range(5):
            sim.advance(last)
        v[:3] = speed * d.xmat[1].reshape(3, 3)[:, 2]
        v[l.vid[wheels]] = speed / 0.013013
        last[wheels] = d.ctrl[wheels] = speed / 0.013013 * 1.0025
    elif skill == "t1":
        mj.mju_quatIntegrate(q[3:7], rng.uniform(-0.004, 0.004, 3), 1.0)
        q[2] += 0.0006
        q[l.qid[:103]] = np.clip(
            rng.uniform(-1, 1, 103) * l.rate[:103] * 0.00025,
            *m.actuator_ctrlrange[:103].T,
        )
        v[:2] = rng.uniform(-0.006, 0.006, 2)
        for k in rng.integers([950, 3750, 4550], [2800, 4500, 5080]):
            a = rng.uniform(0, 2 * np.pi)
            pushes.reshape(-1, 2)[k : k + 35] = rng.uniform(0.12, 0.22) * np.array(
                [np.cos(a), np.sin(a)]
            )
        cmds = np.zeros((920, 3))
    else:
        q[:2] = rng.uniform([-0.09, 0.048], [0.09, 0.068])
        v[:2] = rng.normal(0, 0.003, 2)
        cmds = np.tile([0.44, 0.0, 0.0], (120, 1))
        pushes[rng.integers(30, 90)] = rng.uniform(-0.5, 0.5, 2)
        for _ in range(6):
            sim.advance(last)
    return rng, cmds, pushes, last, delay


@torch.inference_mode()
def episode(robot, checkpoint, skill, seed, i):
    mode = 0 if skill == "run" else 2 if skill == "t1" else 1
    scene = skill if mode == 1 else "flat"
    model = Model(robot, "full", scene, 10)
    sim = CPU(model)
    rng, cmds, pushes, last, delay = setup(sim, skill, seed, i)
    net = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    if hasattr(net, "reset"):
        net.reset()
    q, v = sim.d.qpos, sim.d.qvel
    queue = [last] * 3
    rot = np.empty(9)
    samples = []
    speeds = []
    result = {"seed": seed, "i": i}
    target = robot.nominal[1, :103]
    for j, cmd in enumerate(cmds):
        mj.mju_quat2Mat(rot, q[3:7])
        R = rot.reshape(3, 3)
        x = np.zeros(386, "f")
        x[:3] = v[:3] @ R
        x[3:6] = v[3:6]
        x[6:9] = -R[2]
        x[9:114] = q[model.qid[robot.pos]]
        x[114:225] = v[model.vid]
        x[225:336] = last
        x[336:344] = sim.normal[0, :8].numpy()
        x[344 + mode] = 1
        p = np.linalg.norm(x[9:112])
        p /= p + np.linalg.norm(x[9:112] - target)
        x[348:351] = [max(0, 1 - 2 * p), 1 - abs(2 * p - 1), max(0, 2 * p - 1)]
        x[351:354] = cmd
        x[354:358] = [mode != 2, mode == 0, mode != 2, mode == 2]
        x[361:] = -q[2]
        if mode != 2:
            x[:9] += rng.normal(0, np.repeat([0.001, 0.008, 0.002], 3))
            x[9:114] += rng.normal(0, 0.0001, 105)
            x[114:225] += rng.normal(0, 0.002, 111)
            x[361:] += rng.normal(0, 0.0002, 25)
        obs = torch.from_numpy(x[None])
        out = net.checked(obs, sim.normal[:, -1] > 0) if mode == 2 else net(obs)
        last = out.numpy()[0].astype("d")
        queue = [last] + queue[:2]
        pos = q[:3].copy()
        sim.advance(queue[delay], pushes[j])
        samples.append(sim.stats[0].numpy().copy())
        if mode == 0:
            vel = (q[:3] - pos) @ R * 50
        else:
            mj.mju_quat2Mat(rot, q[3:7])
            vel = v[:3] @ R
        speeds.append([vel[2], vel[0], v[4]])
        if mode == 2:
            error = abs(q[model.qid[:103]] - target)
            slide = model.slide[:103]
            tail = np.asarray(samples[-10:])
            closed = (
                tail[:, 4].sum() == 200
                and tail[:, 0].min() > np.cos(np.radians(5))
                and np.all(error < np.where(slide, 0.0005, np.radians(3)))
            )
            if closed:
                result.setdefault("closed_s", (j + 1) * 0.02)
                if j + 1 >= result["closed_s"] * 50 + 35:
                    break
    s = np.array(samples)
    tilt = np.degrees(np.arccos(s[:, 0].min().clip(-1, 1)))
    result[f"{mode}_tilt"] = tilt
    ok = tilt <= 45 and s[:, 1].sum() == 0
    if mode == 2:
        result.update(
            hinge_deg=np.degrees(error[~slide].max()),
            slide_mm=1000 * error[slide].max(),
        )
        ok = ok and closed
    else:
        ok = ok and s[:, 7 if mode == 0 else 2].sum() == 0
        vel = np.array(speeds)
        err = abs((vel - cmds).reshape(-1, 24 if mode == 0 else 5, 3).mean(1)).mean(0)
        result[f"{mode}_mae"] = err.tolist()
        result[f"{mode}_vel"] = vel.mean(0).tolist()
        if mode == 1:
            response = min(
                vel[idx, 2].mean() / cmds[idx, 2].mean()
                for idx in (slice(30), slice(30, None))
            )
            result["controlled"] = bool(
                ok and response >= 0.5 and err[0] <= 0.1 * abs(cmds[:, 0]).mean()
            )
    result["success"] = bool(ok)
    return result


def compare(expected, actual):
    for key, value in expected.items():
        atol = 0.5 if key.endswith("_tilt") else 0.1 if key == "closed_s" else 0.01
        if key.endswith(("_vel", "_mae")):
            atol = np.array([0.01, 0.01, 0.05])
        if key not in actual or not np.allclose(value, actual[key], rtol=0, atol=atol):
            raise AssertionError(
                f"{key} expected {value} ± {atol}, got {actual.get(key)}"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets")
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints/mp10"))
    p.add_argument(
        "--skills", nargs="+", choices=CHECKPOINT, default=["run", "flat", "t1"]
    )
    p.add_argument("--count", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    robot = Robot("mp10", args.assets)
    refs = json.loads(Path(__file__).with_name("mp10.json").read_text())
    for skill in args.skills:
        path = args.checkpoints / CHECKPOINT[skill]
        for row in sorted(refs[skill], key=lambda x: x["i"])[: args.count]:
            out = episode(robot, path, skill, row["seed"], row["i"])
            print(json.dumps(dict(backend="cpu/full", skill=skill, **out)), flush=True)
            compare(row, out)


if __name__ == "__main__":
    main()
