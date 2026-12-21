"""Evaluate one checkpoint or a set of teachers without resetting at skill changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tasim.eval.metrics import summarize
from tasim.policies.teachers import Expert, Teachers, paths_for
from tasim.robots import Robot
from tasim.sim.cpu import CPU
from tasim.sim.model import Model
from tasim.tasks import Environment
from tasim.tasks.commands import TASKS

# The T2 export switches internally after 15.98 s. Its counter must span both modes.
UNFOLD_FRAMES = 799
RISE_FRAMES = 400
PREVIEW = {"transform_t2": "reverse", "getup_v2": "getup"}


@torch.inference_mode()
def episode(sim, task, args, seed):
    torch.manual_seed(seed)
    policy_path = args.policy
    if task == "reverse" and not policy_path:
        task = "transform_t2"
    elif policy_path and PREVIEW.get(Path(policy_path).stem) == task:
        task = Path(policy_path).stem
    base = PREVIEW.get(task, task)
    env = Environment(sim, base, student=True, randomize=False, ramp=args.ramp)
    if task in PREVIEW:
        policy_path = policy_path or str(Path(args.checkpoints) / f"{task}.ts")
    if task in PREVIEW or (task == "getup" and not policy_path):
        duration = RISE_FRAMES + (UNFOLD_FRAMES if task == "transform_t2" else 0)
        env.schedule.limit[env.schedule.family] = duration
    external_handoff = (
        task == "transform_t2" and Path(policy_path).stem == "transform_t2"
    )
    sim.q[:, 2] += torch.rand(1) * 0.0003
    sim.v[:, :2].uniform_(-0.004, 0.004)
    settle = {
        "stand": 6,
        "walk": 6,
        "run": 6,
        "chain": 6,
        "switch": 6,
        "drive": 5,
        "getup": 10,
    }
    for _ in range(settle.get(base, 0)):
        sim.advance(env.last)
    if policy_path:
        # Preserve the state of a single network across in-episode mode changes.
        policy = Expert(policy_path, "cpu", args.legacy_walk)
    else:
        teachers = Teachers(env, paths_for(task, args.checkpoints, {}))
    frames = []
    limit = int(env.schedule.limit[env.schedule.family[0]])
    for i in range(min(limit, args.frames or limit)):
        if task == "transform_t2":
            # Whole-body ground contact is intentional. Keep the truck start,
            # servo state and previous action through the prone handoff. The
            # composite teacher needs a mode-0 observation after frame 798.
            # A unified policy receives mode 3 throughout and performs the
            # transition from its recurrent state.
            env.recovery.fill_(True)
            if external_handoff and i >= UNFOLD_FRAMES:
                env.mode.zero_()
                env.ref_phase.zero_()
        x = env.observe()
        if policy_path:
            action = policy(x, env, torch.tensor([i == 0]))
        else:
            action = teachers(x)
        _, done = env.step(action)
        frames.append(
            {
                "q": sim.d.qpos.copy(),
                "action": env.last[0].numpy().copy(),
                "actual": env.actual()[0].numpy(),
                "normal": sim.normal[0].numpy().copy(),
                "stats": sim.stats[0].numpy().copy(),
                "cmd": env.raw[0].numpy(),
                # Split T2 traces into unfolding and recovery stages for
                # metrics and replay labels. This does not alter the unified
                # policy's observation.
                "mode": int(
                    0 if task == "transform_t2" and i >= UNFOLD_FRAMES else env.mode[0]
                ),
                "base_velocity": sim.d.qvel[:6].copy(),
                "speed": env.speed[0].numpy(),
            }
        )
        if done.item():
            break
        env.refresh(done)
    trace = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    metrics = summarize(sim.model, task, trace, not done.item())
    metrics.update(seed=seed, policy=policy_path or "teachers", ramp=args.ramp)
    if args.trace:
        args.trace.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.trace / f"{task}-{seed}.npz",
            **trace,
            robot=args.robot,
            task=task,
            backend=metrics["backend"],
        )
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", default="mp10")
    p.add_argument("--assets")
    p.add_argument("--backend", choices=["full", "proxy"], default="full")
    p.add_argument(
        "--tasks", nargs="+", choices=(*TASKS, *PREVIEW), default=["run", "drive", "transform"]
    )
    p.add_argument("--policy", help="Single network for all requested tasks")
    p.add_argument("--checkpoints", default="checkpoints/mp10")
    p.add_argument(
        "--legacy-walk", action="store_true", help="--policy is the 1071-input walk.ts"
    )
    p.add_argument(
        "--ramp",
        action="store_true",
        help="Supply the scripted Run v2 command features",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument(
        "--frames", type=int, help="Cap a smoke run. Truncation never passes."
    )
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    if args.count < 1 or (args.frames is not None and args.frames < 1):
        p.error("count and frames must be positive")
    torch.set_num_threads(1)
    sim = CPU(Model(Robot(args.robot, args.assets), args.backend))
    for seed in range(args.seed, args.seed + args.count):
        for task in args.tasks:
            print(json.dumps(episode(sim, task, args, seed)), flush=True)


if __name__ == "__main__":
    main()
