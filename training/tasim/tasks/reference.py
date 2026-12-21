"""Sample the Hard assembly route at control rate, respecting P0 slew limits."""

import json

import numpy as np


def hard_route(model, reverse=False):
    robot = model.robot
    source = json.loads(robot.asset("routes").read_text())
    route = "hard/T2" if reverse else "hard/T1"
    q = np.asarray(source["poses"])[source["routes"][route]]
    rate = model.rate[robot.body]
    duration = np.abs(np.diff(q, axis=0)) / rate / model.slew
    steps = np.maximum(10, np.ceil(duration.max(1))).astype(int)
    hz = robot.spec["physics_hz"]
    knots = hz // 2 + np.r_[0, steps.cumsum()]
    time = np.arange(0, knots[-1] + int(1.5 * hz), robot.substeps)
    targets = np.tile(robot.nominal[int(reverse)], (len(time), 1))
    targets[:, robot.body] = np.stack([np.interp(time, knots, col) for col in q.T], 1)
    if not np.allclose(targets[-1], robot.nominal[int(not reverse)], atol=1e-6):
        raise ValueError(f"{route} endpoint disagrees with nominal targets")
    return targets
