"""Shared flat-ground observation, reward and reset path for CPU and Warp."""

import math

import torch
from torch.nn import functional as F

from .commands import CHAIN, DRIVE, GETUP, T1, T2, Commands, Schedule
from .reference import hard_route


def rotation(q):
    w, x, y, z = q[:, 3:7].unbind(1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        1,
    ).reshape(-1, 3, 3)


class Environment:
    def __init__(self, sim, task, student=False, randomize=True, ramp=False):
        self.sim, self.task = sim, task
        self.student = student
        self.randomize = randomize
        model = sim.model
        self.robot = r = model.robot
        self.n, self.device = n, device = sim.n, sim.device

        def tensor(a):
            return torch.as_tensor(a, device=device)

        self.qid = tensor(model.qid).long()
        self.vid = tensor(model.vid).long()
        self.pos = self.qid[r.pos]
        self.nominal = tensor(r.nominal).float()
        self.active = tensor(r.active)
        self.lo, self.hi = tensor(model.m.actuator_ctrlrange).float().T
        self.unit = torch.maximum(self.hi.abs(), self.lo.abs()).clamp_min(0.001)
        self.tolerance = torch.where(tensor(model.slide), 0.0005, math.radians(3))
        self.q0 = tensor(model.m.qpos0).to(sim.q)
        # MP-17's assembly endpoint rests partly on the rear tyres. Keep it
        # for the Hard routes, but start locomotion on the feet alone.
        stance = r.spec.get("standing")
        self.standing = self.nominal[0].clone()
        quats = [r.spec["base_quat_wxyz"][key] for key in ("robot", "truck")]
        if stance:
            for name, degrees in stance["offset_deg"].items():
                self.standing[r.names.index(name)] += math.radians(degrees)
            quats.append(stance["base_quat_wxyz"])
        self.base_quat = F.normalize(self.q0.new_tensor(quats), dim=1)
        # At either endpoint the canonical heading is world -Y, left is +X.
        # Rows map body velocities to left, up and forward components.
        base = rotation(
            torch.cat([self.q0[:3].expand(len(quats), -1), self.base_quat], 1)
        )
        self.axes = torch.stack([base[:, 0], base[:, 2], -base[:, 1]], 1)
        self.axes[self.axes.abs() < 1e-7] = 0
        self.frames = torch.zeros(n, dtype=torch.long, device=device)
        self.settled = torch.zeros_like(self.frames)
        self.commands = Commands(r, n, device, ramp)
        needs_route = task in ("transform", "reverse", "chain", "student")
        self.route = (
            tensor(hard_route(model, task == "reverse")).float()
            if needs_route
            else self.nominal[:1]
        )
        self.starts = (
            tensor(model.recovery_starts()).to(sim.q)
            if task in ("student", "getup")
            else None
        )
        self.schedule = Schedule(task, r, n, device, len(self.route), randomize)
        self.last = self.nominal[:1].repeat(n, 1)
        self.reset(torch.ones(n, dtype=torch.bool, device=device))

    def reset(self, mask):
        b = self.sim
        self.schedule.reset(mask)
        f = self.schedule.family
        self.frames[mask] = 0
        self.settled[mask] = 0
        b.clear(mask)
        truck = (f == DRIVE) | (f == T2)
        target = self.nominal[truck.long()]
        q = self.q0.expand(self.n, -1).clone()
        q[:, 3:7] = self.base_quat[truck.long()]
        heights = self.robot.spec["root_z_m"]
        q[:, 2] = torch.where(truck, heights["truck"], heights["robot"])
        if stance := self.robot.spec.get("standing"):
            walking = ~truck & (f != T1) & (f != GETUP)
            target[walking] = self.standing
            q[walking, 3:7] = self.base_quat[2]
            q[walking, 2] = stance["root_z_m"]
        q[:, self.qid] = target.to(q)
        if self.starts is not None:
            lying = f == GETUP
            side = torch.randint(len(self.starts), (self.n,), device=self.device)
            q[lying, 2:7] = self.starts[side[lying]]
        v = torch.zeros_like(b.v)
        if self.randomize:
            q[:, 2] += torch.rand_like(q[:, 2]) * 0.0003
            v[:, :2].uniform_(-0.004, 0.004)
        b.q[mask] = q[mask].to(b.q)
        b.v[mask] = v[mask]
        b.ctrl[mask] = target[mask].to(b.ctrl)
        self.last[mask] = target[mask]
        self.refresh(mask)

    def refresh(self, reset):
        self.mode, self.raw, self.offset = self.schedule.at(self.frames)
        self.recovery = self.schedule.family == GETUP
        self.ramped, self.phase = self.commands.update(
            self.mode, self.raw, reset, (self.mode == 0) & ~self.recovery
        )
        self.reference = self.route[self.offset]
        self.ref_phase = torch.where(
            self.mode >= 2, self.offset / max(1, len(self.route) - 1), 0.0
        )

    def observe(self):
        b, r = self.sim, self.robot
        o = r.obs
        q, v = b.q, b.v
        rot = rotation(q)
        x = self.last.new_zeros((self.n, o.size))
        x[:, o.linear] = (v[:, None, :3] @ rot).squeeze(1)
        x[:, o.angular] = v[:, 3:6]
        x[:, o.gravity] = -rot[:, 2, :]
        x[:, o.position] = q[:, self.pos]
        x[:, o.velocity] = v[:, self.vid]
        x[:, o.last] = self.last
        x[:, o.feet] = b.normal[:, :2]
        x[:, o.wheels] = b.normal[:, 2:-2]
        x[:, o.mode] = F.one_hot(self.mode, 4)
        delta = q[:, self.qid[r.body]].float()[:, None] - self.nominal[:, r.body]
        dist = torch.linalg.vector_norm(delta, dim=-1)
        p = dist[:, 0] / dist.sum(1).clamp_min(1e-6)
        x[:, o.shape] = torch.stack(
            [(1 - 2 * p).relu(), 1 - abs(2 * p - 1), (2 * p - 1).relu()], 1
        )
        x[:, o.command] = self.raw
        x[:, o.mask] = torch.stack(
            [
                self.mode < 2,
                self.mode == 0,
                self.mode < 2,
                self.mode == 2,
                self.mode == 3,
                self.mode >= 2,
            ],
            1,
        )
        x[:, o.route] = self.ref_phase[:, None]
        x[:, o.terrain] = -q[:, 2:3]
        x[:, o.ramped] = self.ramped
        x[:, o.gait] = self.phase
        return x

    def actual(self):
        a = self.sim.q[:, self.qid].float()
        a[:, self.robot.wheels] = self.sim.v[:, self.vid[self.robot.wheels]].float()
        return a

    def step(self, action):
        """Return reward and terminal mask. Caller resets rows after reading metrics."""
        b, r = self.sim, self.robot
        action = action.clamp(self.lo, self.hi)
        nominal = self.nominal[self.mode.clamp_max(1)]
        inactive = ~self.active[self.mode]
        if not self.student:
            action = torch.where(inactive, nominal, action)
        start = b.q[:, :3].clone()
        rot = rotation(b.q)
        # Some vehicles pitch the root by a quarter turn during assembly.
        # Interpolate the expected support axis along the Hard route.
        progress = torch.where(self.mode == 3, 1 - self.ref_phase, self.ref_phase)
        fraction = torch.where(self.mode < 2, self.mode.float(), progress)
        axes = self.axes[(self.mode == 1).long()]
        b.up.copy_(
            F.normalize(
                torch.lerp(self.axes[0, 1], self.axes[1, 1], fraction[:, None].to(b.q)),
                dim=1,
            )
        )
        if "standing" in r.spec:
            walking = (self.mode == 0) & ~self.recovery
            axes[walking] = self.axes[2]
            b.up[walking] = self.axes[2][1]
        b.advance(action)
        self.frames += 1
        vel = ((b.q[:, :3] - start)[:, None] @ rot).squeeze(1) * r.hz
        self.speed = torch.stack(
            [
                (vel * axes[:, 2]).sum(1),
                (vel * axes[:, 0]).sum(1),
                (b.v[:, 3:6] * axes[:, 1]).sum(1),
            ],
            1,
        ).float()
        stats = b.stats.float()
        up = stats[:, 0]
        bad = torch.where(
            self.mode == 0,
            stats[:, 7],
            torch.where(self.mode == 1, stats[:, 2], stats[:, 1]),
        )
        self.failed = ((up < math.sqrt(0.5)) | (bad > 0)) & ~self.recovery
        done = (self.frames >= self.schedule.limit[self.schedule.family]) | self.failed
        actual = self.actual()
        # Compare measured poses and requested SI targets separately. The
        # previous target is always the policy output before motor slew.
        hold = (
            ((actual - nominal).abs() + 2 * (action - nominal).abs())
            / self.unit
            * inactive
        ).mean(1)
        rate = ((action - self.last) / self.unit).square()
        smooth = rate.mean(1) + (rate * inactive).mean(1)
        error = (self.speed - self.raw).abs()
        track = torch.exp(-error / error.new_tensor([0.15, 0.1, 0.6])).mean(1)
        locomotion = 2 * track + up
        # Closure rewards the destination, even if the route regularizer vanishes.
        end = self.nominal[(self.mode == 2).long()]
        err = ((actual - end) / self.tolerance).abs()[:, r.body]
        near = (err.amax(1) < 1) & (up > math.cos(math.radians(5)))
        support = torch.where(self.mode == 2, stats[:, 4], stats[:, 8]) / r.substeps
        # When chaining, allow 0.2 s of stable closure plus the expert's
        # 0.4 s handover before changing the command. Never snap student targets.
        closing = (self.schedule.family == CHAIN) & (self.mode == 2)
        self.settled = torch.where(closing & near & (support == 1), self.settled + 1, 0)
        ready = self.settled >= round(0.6 * r.hz)
        drive_start = 210 + len(self.route)
        done |= closing & ~ready & (self.frames >= drive_start)
        self.frames[ready] = drive_start
        transform = up + torch.exp(-err / 10).mean(1) + near.float() * support * 4
        height = (b.q[:, 2].float() / r.spec["root_z_m"]["robot"]).clamp(0, 1)
        recovery = up + 2 * height + 3 * support * (up > 0.95) * (height > 0.93)
        reward = torch.where(
            self.mode >= 2, transform, torch.where(self.recovery, recovery, locomotion)
        )
        self.last = action
        return reward - 4 * hold - 0.5 * smooth - 8 * self.failed.float(), done
