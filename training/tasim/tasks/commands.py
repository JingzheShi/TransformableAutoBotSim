"""Batched command schedules. A mode change never resets the floating base."""

import math

import torch


def run_transition(request, previous, tick):
    """Run v2 limiter and phase-gated stopping, from control_v2. Cold starts bypass it."""
    bound = request.new_tensor([0.020, 0.006, 0.080])
    cmd = previous + (request - previous).clamp(-bound, bound)
    cmd = torch.where((tick == 0)[:, None], request, cmd)
    wait = (tick > 0) & (tick.remainder(12) != 3)
    tiny = cmd.abs().sum(1) < 1e-5
    step = ((request.abs().sum(1) > 1e-5) | wait) & tiny
    cmd[:, 0] = torch.where(step, 0.0001, cmd[:, 0])
    nxt = torch.where(cmd.abs().sum(1) > 1e-5, tick + 1, 0)
    return cmd, torch.where(nxt >= 48, nxt - 24, nxt)


class Commands:
    def __init__(self, robot, n, device, ramp):
        self.robot = robot
        self.ramp = ramp
        self.tick = torch.zeros(n, device=device)
        self.previous = torch.zeros(n, 3, device=device)
        self.mode = torch.full((n,), -1, device=device, dtype=torch.long)

    def update(self, mode, raw, reset, locomotion):
        self.changed = reset | (self.mode != mode)
        self.mode = mode.clone()
        self.tick[self.changed] = 0
        self.previous[self.changed] = 0
        self.pre_tick = self.tick.clone()
        if self.ramp:
            cmd, nxt = run_transition(raw, self.previous, self.tick)
        else:
            cmd = raw
            nxt = torch.where(raw.abs().sum(1) > 1e-5, self.tick + 1, 0)
        angle = self.tick * (2 * math.pi / self.robot.spec["gait_period"])
        gait = (
            torch.stack([torch.sin(angle), torch.cos(angle)], 1) * locomotion[:, None]
        )
        self.tick = torch.where(locomotion, nxt, 0.0)
        self.previous = torch.where(locomotion[:, None], cmd, raw)
        return self.previous, gait


# Episode families. The student sees stand, multi-axis running, driving, T1,
# recovery and a run -> stop -> transform -> drive chain.
STAND, WALK, RUN, DRIVE, T1, T2, GETUP, CHAIN, SWITCH = range(9)
TASKS = (
    "stand",
    "walk",
    "run",
    "drive",
    "transform",
    "reverse",
    "getup",
    "chain",
    "switch",
)


class Schedule:
    def __init__(self, task, robot, n, device, length, randomize):
        self.task = task
        self.n, self.device = n, device
        self.randomize = randomize
        self.length = length
        self.family = torch.zeros(n, device=device, dtype=torch.long)
        self.amplitude = torch.ones(n, 3, device=device)
        self.maxima = {
            k: torch.tensor(v, device=device) for k, v in robot.spec["commands"].items()
        }
        self.mix = torch.tensor(
            [RUN, DRIVE, T1, GETUP, CHAIN, SWITCH, STAND, WALK], device=device
        )
        self.limit = torch.tensor(
            [120, 120, 120, 180, length, length, 108, 210 + length + 140, 1140],
            device=device,
        )

    def reset(self, mask):
        if self.task == "student":
            f = self.mix[torch.randint(len(self.mix), (self.n,), device=self.device)]
            self.family[mask] = f[mask]
        else:
            self.family[mask] = TASKS.index(self.task)
        if self.randomize:
            a = torch.rand_like(self.amplitude) * 2 - 1
            a[:, 0] = a[:, 0] * 0.55 + 0.45
            self.amplitude[mask] = a[mask]
        else:
            self.amplitude[mask] = self.amplitude.new_tensor([1.0, 0.0, 0.0])

    def at(self, t):
        f = self.family
        chain = f == CHAIN
        drive = (f == DRIVE) | (chain & (t >= 210 + self.length))
        trans = (f == T1) | (chain & (t >= 210) & ~drive)
        mode = drive.long() + 2 * trans.long() + 3 * (f == T2).long()
        cmd = torch.zeros_like(self.amplitude)
        for key, id_ in (("walk", WALK), ("run", RUN), ("drive", DRIVE)):
            select = f == id_
            cmd[select] = self.maxima[key] * self.amplitude[select]
        # Flat-ground drive starts at rest. Keep acceleration within 3 m/s².
        cmd[:, 0] = torch.where(
            f == DRIVE, cmd[:, 0].clamp(-0.06 * t, 0.06 * t), cmd[:, 0]
        )
        cmd[:, 2] = torch.where((f == DRIVE) & (t >= 90), -cmd[:, 2], cmd[:, 2])
        # A bounded deceleration and a standing pause precede the transform.
        vx = torch.minimum(
            0.82 * self.maxima["run"][0], (0.007 * (145 - t)).clamp_min(0)
        )
        d = t - 210 - self.length
        speed = torch.minimum(
            0.55 * self.maxima["drive"][0],
            0.06 * torch.minimum(d, 120 - d).clamp_min(0),
        )
        cmd[:, 0] = torch.where(chain, torch.where(t < 25, 0.0, vx) + speed, cmd[:, 0])
        switch = f == SWITCH
        if self.randomize:
            draw = torch.rand_like(cmd) * 2 - 1
            draw[:, 0] = draw[:, 0] * 0.53 + 0.47
            draw[draw[:, 0] < 0.12] = 0
            update = switch & (t % 65 == 0)
            self.amplitude[update] = draw[update]
            cmd[switch] = self.amplitude[switch] * self.maxima["run"]
        else:
            cmd[:, 0] = torch.where(
                switch & (t % 150 < 95), self.maxima["run"][0], cmd[:, 0]
            )
        offset = torch.where(chain, t - 210, t).clamp(0, self.length - 1)
        return mode, cmd, offset
