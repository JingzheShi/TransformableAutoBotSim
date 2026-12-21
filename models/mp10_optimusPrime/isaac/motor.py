"""Back-EMF with implicit PhysX drives. Inputs and outputs here are SI."""

import json
from pathlib import Path

import numpy as np

IDS = np.array([0], "i")
ZERO = np.zeros((1, 111), "f")
WHEELS = [103, 104, 105, 106, 108, 110]


class Motors:
    def __init__(self, art, start, strength=1.0):
        self.art = art
        cfg = json.loads(Path(__file__).with_name("actuators.json").read_text())
        order = [j["joint"] for j in cfg]
        self.phys = np.array([order.index(n) for n in art.shared_metatype.dof_names])
        si = np.argsort(self.phys)
        self.ctrl = np.asarray(start, dtype=float).copy()
        self.bounds = np.array([j["range"] for j in cfg]).T
        self.rate = np.array([j["no_load"] for j in cfg[:103]])
        self.slew = 0.00075 * self.rate
        self.peak = np.array([j["peak"] for j in cfg], dtype="f") * strength
        self.kp = art.get_dof_stiffnesses()[0, si[:103]].astype(float)
        self.drag = np.array([cfg[k]["passive_damping"] for k in WHEELS])
        self.wheels = si[WHEELS]
        self.steer = si[[107, 109]]
        self.ids = si[:103]
        self.effort = ZERO.copy()
        self.position = ZERO.copy()
        self.velocity = ZERO.copy()
        self.limit = np.array([self.peak[self.phys]], "f")

    def command(self, u):
        self.goal = np.clip(u, *self.bounds)
        self.velocity[0, self.wheels] = self.goal[WHEELS]
        self.art.set_dof_velocity_targets(self.velocity, IDS)
        self.position[0, self.steer] = self.goal[[107, 109]]

    def write(self):
        a = self.art
        v = a.get_dof_velocities()[0]
        self.ctrl[:103] += np.clip(
            self.goal[:103] - self.ctrl[:103], -self.slew, self.slew
        )
        # Clip interval [lo,hi] = midpoint + [-half,+half]. Shift the
        # equilibrium by -midpoint/kp to preserve the unsaturated PD law.
        mid = -0.5 * self.peak[:103] * np.clip(v[self.ids] / self.rate, -1.0, 1.0)
        self.limit[0, self.ids] = self.peak[:103] - abs(mid)
        self.effort[0, self.ids] = mid
        self.effort[0, self.wheels] = -self.drag * v[self.wheels]
        self.position[0, self.ids] = self.ctrl[:103] - mid / self.kp
        a.set_dof_max_forces(self.limit, IDS)
        a.set_dof_position_targets(self.position, IDS)
        a.set_dof_actuation_forces(self.effort, IDS)
