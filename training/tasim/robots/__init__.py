"""Robot-specific data. Action indices never double as qpos or qvel indices."""

import json
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[3] / "models"


def manifests():
    """Use the same robot.yaml files for training, rendering and validation."""
    return {json.loads(p.read_text())["name"]: p for p in sorted(MODELS.glob("*/robot.yaml"))}


class Robot:
    def __init__(self, name="mp10", assets=None):
        path = Path(name)
        if path.suffix not in (".json", ".yaml"):
            path = manifests()[str(name)]
        self.spec = s = json.loads(path.read_text())
        self.name = s["name"]
        self.root = Path(assets) if assets else MODELS / s["directory"]
        self.names = s["actuator_order"]
        self.nu = len(self.names)
        self.wheels = [self.names.index(a) for a in s["wheels"]]
        self.steer = [self.names.index(a) for a in s["steering"]]
        self.pos = [i for i in range(self.nu) if i not in self.wheels]
        self.body = [i for i in self.pos if i not in self.steer]
        self.nominal = np.array(
            [[s["nominal"][m][k] for k in self.names] for m in ("robot", "truck")],
            dtype=float,
        )
        self.active = np.array(
            [[k in s["active"][m] for k in self.names] for m in ("robot", "truck")]
            + [[True] * self.nu] * 2
        )
        self.hz = s["control_hz"]
        self.substeps, rem = divmod(s["physics_hz"], self.hz)
        if rem or s["observation_version"] != "2.3" or s["active"]["transform"] != "all":
            raise ValueError(
                "Expected integral substeps, v2.3 observations and all-axis transforms"
            )
        self.obs = Layout(self)

    def asset(self, key):
        path = self.root / self.spec["assets"][key]
        if not path.exists() and "research_assets" in self.spec:
            source = self.root / self.spec["research_assets"][key]
            if source.exists():
                return source
        return path


class Layout:
    """Slices in the v2.3 SI vector, derived from the actuator manifest."""

    def __init__(self, robot):
        start = 0
        for name, width in (
            ("linear", 3),
            ("angular", 3),
            ("gravity", 3),
            ("position", len(robot.pos)),
            ("velocity", robot.nu),
            ("last", robot.nu),
            ("feet", 2),
            ("wheels", len(robot.wheels)),
            ("mode", 4),
            ("shape", 3),
            ("command", 3),
            ("mask", 6),
            ("route", 1),
            ("terrain", 25),
            ("ramped", 3),
            ("gait", 2),
        ):
            setattr(self, name, slice(start, start + width))
            start += width
        self.size = start
