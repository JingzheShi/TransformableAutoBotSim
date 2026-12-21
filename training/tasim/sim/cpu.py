"""Single-world MuJoCo. A temporary shared library keeps the 1 kHz loop in C."""

import ctypes as ct
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np
import torch


@cache
def _compile():
    root = Path(mj.__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "tick.so"
        subprocess.run(
            [
                "cc",
                "-std=c99",
                "-O3",
                "-shared",
                "-fPIC",
                Path(__file__).with_name("tick.c"),
                "-I",
                root / "include",
                next(root.glob("libmujoco.so.*")),
                "-lm",
                "-o",
                lib,
            ],
            check=True,
        )
        tick = ct.CDLL(str(lib)).tick
    tick.argtypes = [ct.c_void_p] * 10 + [ct.c_int, ct.c_int, ct.c_double]
    tick.restype = None
    return tick


class CPU:
    n = 1
    device = "cpu"

    def __init__(self, model):
        self.model = model
        self.d = d = mj.MjData(model.m)
        self.q, self.v, self.ctrl = [
            torch.from_numpy(a)[None] for a in (d.qpos, d.qvel, d.ctrl)
        ]
        self.normal = torch.zeros(1, model.hand + 2, dtype=torch.float64)
        self.stats = torch.zeros(1, 11, dtype=torch.float64)
        self.push = np.zeros((model.robot.substeps, 2))
        self.up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
        self.tick = _compile()

    def clear(self, mask):
        if mask.item():
            mj.mj_resetData(self.model.m, self.d)
            self.normal.zero_()
            self.stats.zero_()

    def advance(self, goal, push=None):
        model = self.model
        u = np.ascontiguousarray(goal, dtype=np.float64)
        force = (
            self.push if push is None else np.ascontiguousarray(push, dtype=np.float64)
        )
        if u.size != model.m.nu or force.shape != self.push.shape:
            raise ValueError(
                "Expected one target per actuator and a horizontal push per substep"
            )
        self.stats.zero_()
        self.stats[0, 0] = 1
        self.stats[0, 9] = float("inf")
        self.tick(
            model.m._address,
            self.d._address,
            model.labels.ctypes.data,
            model.peak.ctypes.data,
            model.rate.ctypes.data,
            u.ctypes.data,
            self.normal.data_ptr(),
            self.stats.data_ptr(),
            force.ctypes.data,
            self.up.data_ptr(),
            model.robot.substeps,
            model.hand,
            model.slew,
        )
        if self.d.warning.number.any():
            raise RuntimeError(f"MuJoCo simulation warning {self.d.warning.number}")
