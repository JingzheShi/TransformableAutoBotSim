"""Adapt archived TorchScript experts only at the label boundary."""

import math
from pathlib import Path

import torch

DEFAULTS = {
    "walk": "walk.ts",
    "run": "run_v2.ts",
    "drive": "drive_v2.ts",
    "transform": "transform_t1.ts",
    "getup": "getup_v2.ts",
}


def walk_input(x):
    # The walk teacher uses only the newest frame's body kinematics and the height scan.
    a = x.new_zeros((len(x), 1071))
    a[:, :3] = x[:, 351:354]
    a[:, 231:237] = x[:, 3:9]
    a[:, 348:351] = x[:, :3]
    a[:, 1035:1060] = x[:, 361:386]
    return a


def packed_run_input(x, commands):
    # Feed the effective request to both legacy command slots so at_state
    # will not apply the limiter twice. Phase repeats after 24 ticks, while
    # the old network also distinguishes the first cycle during startup.
    packed = x[:, :386].clone()
    packed[:, 338:341] = x[:, 386:389]
    packed[:, 351:354] = x[:, 386:389]
    phase = torch.atan2(x[:, 389], x[:, 390])
    tick = torch.round(phase * 24 / (2 * math.pi)).remainder(24)
    packed[:, 360] = tick + 24 * (commands.pre_tick >= 24)
    return packed


class Expert:
    def __init__(self, path, device, legacy_walk=False):
        self.net = torch.jit.load(str(path), map_location=device).eval()
        self.legacy_walk = legacy_walk
        self.first = True
        if hasattr(self.net, "reset"):
            self.net.reset()

    def __call__(self, x, env, reset):
        net = self.net
        if not self.first and hasattr(net, "reset_mask"):
            net.reset_mask(reset)
        self.first = False
        if hasattr(net, "input_size"):  # Native v2.3 export
            return net(x)
        if env.robot.name != "mp10":
            raise ValueError("Archived experts require the MP-10 actuator manifest")
        if self.legacy_walk:
            return net(walk_input(x))
        if hasattr(net, "at_state") and env.commands.ramp:
            return net.at_state(packed_run_input(x, env.commands))
        if hasattr(net, "checked"):
            return net.checked(x[:, :386], env.sim.stats[:, 1] > 0)
        return net(x[:, :386])


class Teachers:
    """Labels on the learner's current states, with independent expert memory."""

    def __init__(self, env, paths):
        self.env = env
        self.experts = {
            k: Expert(path, env.device, k == "walk") for k, path in paths.items()
        }

    def __call__(self, x):
        env = self.env
        labels = torch.zeros_like(env.last)
        for k, teacher in self.experts.items():
            y = teacher(x, env, env.commands.changed)
            if k == "getup":
                pick = env.recovery
            elif k == "drive":
                pick = env.mode == 1
            elif k == "transform":
                pick = env.mode == 2
            elif k == "reverse":
                pick = env.mode == 3
            else:
                pick = (env.mode == 0) & ~env.recovery
            labels = torch.where(pick[:, None], y, labels)
        return labels


def paths_for(task, root, overrides):
    keys = {
        "student": ["run", "drive", "transform", "getup"],
        "chain": ["run", "drive", "transform"],
        "stand": ["run"],
        "switch": ["run"],
    }.get(task, [task])
    paths = {}
    for key in keys:
        if key in overrides:
            paths[key] = Path(overrides[key])
        elif key in DEFAULTS:
            paths[key] = Path(root) / DEFAULTS[key]
        else:
            raise ValueError(f"No released teacher for {key}")
    return paths
