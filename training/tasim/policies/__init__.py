"""A shared absolute action readout for a frame stack or a GRU."""

from pathlib import Path

import torch
from torch import nn


class Policy(nn.Module):
    __constants__ = ("recurrent", "teacher")

    def __init__(self, env, arch="gru", width=128, history=3):
        super().__init__()
        if arch not in ("mlp", "gru") or history < 1:
            raise ValueError("Use arch=mlp or gru and at least one observation")
        r = env.robot
        o = r.obs
        self.input_size = o.size
        self.mode_start = o.mode.start
        self.teacher = not env.student
        self.recurrent = arch == "gru"
        self.state_size = width if self.recurrent else (history - 1) * self.input_size
        self.register_buffer(
            "hidden", torch.empty(0, self.state_size), persistent=False
        )
        self.register_buffer("lo", env.lo.cpu())
        self.register_buffer("hi", env.hi.cpu())
        self.register_buffer("unit", env.unit.cpu())
        self.register_buffer("nominal", env.nominal.cpu())
        self.register_buffer("active", env.active.cpu())
        scale = torch.ones(self.input_size)
        scale[o.position] = self.unit[r.pos]
        scale[o.velocity] = torch.tensor(env.sim.model.rate).float().clamp_min(0.1)
        scale[o.velocity][r.wheels] = self.unit[r.wheels]
        scale[o.velocity][r.steer] = 8.0
        scale[o.last] = self.unit
        scale[o.terrain] = r.spec["root_z_m"]["robot"]
        scale[o.angular] = 5
        scale[o.feet] = 5
        self.register_buffer("scale", scale)
        if self.recurrent:
            self.encoder = nn.Sequential(nn.Linear(o.size, width), nn.ELU())
            self.memory = nn.GRUCell(width, width)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(o.size * history, width),
                nn.ELU(),
                nn.Linear(width, width),
                nn.ELU(),
            )
            self.memory = nn.Identity()
        self.head = nn.Linear(width, r.nu)
        self.value = nn.Linear(width, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            start = env.standing.cpu()
            if env.task in ("drive", "reverse"):
                start = self.nominal[1]
            elif env.task in ("transform", "getup"):
                start = self.nominal[0]
            self.head.bias.copy_(start / self.unit)

    @torch.jit.export
    def initial_state(self, n: int):
        return self.unit.new_zeros((n, self.state_size))

    @torch.jit.export
    def reset(self):
        self.hidden = self.initial_state(0)

    @torch.jit.export
    def reset_mask(self, done: torch.Tensor):
        if self.hidden.size(0) == done.size(0):
            self.hidden = self.hidden.masked_fill(done[:, None], 0.0)

    def predict(self, x, h):
        frame = (x / self.scale).clamp(-10.0, 10.0)
        if self.recurrent:
            z = self.memory(self.encoder(frame), h)
            nxt = z
        else:
            stack = torch.cat((frame, h), 1)
            z = self.encoder(stack)
            nxt = stack[:, : self.state_size]
        return self.head(z), self.value(z).squeeze(1), nxt

    def absolute(self, y, x):
        goal = (y * self.unit).clamp(self.lo, self.hi)
        if self.teacher:
            mode = x[:, self.mode_start : self.mode_start + 4].argmax(1)
            goal = torch.where(self.active[mode], goal, self.nominal[mode.clamp_max(1)])
        return goal

    @torch.jit.export
    def step(self, x: torch.Tensor, h: torch.Tensor):
        y, _, nxt = self.predict(x, h)
        return self.absolute(y, x), nxt

    def forward(self, x):
        if self.hidden.size(0) != x.size(0):
            self.hidden = self.initial_state(x.size(0))
        u, self.hidden = self.step(x, self.hidden)
        return u


def export(policy, path):
    policy.reset()
    torch.jit.script(policy.eval()).save(str(Path(path)))
