"""Batched proxy training with one captured CUDA graph per physics substep."""

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp


@wp.kernel
def motors(
    goal: wp.array2d[float],
    vel: wp.array2d[float],
    idx: wp.array[int],
    rate: wp.array[float],
    peak: wp.array[float],
    slew: float,
    ctrl: wp.array2d[float],
    force: wp.array2d[wp.vec2],
):
    i, k = wp.tid()
    if rate[k] > 0.0:
        v = vel[i, idx[k]] / rate[k]
        force[i, k] = wp.vec2(
            -peak[k] * wp.clamp(1.0 + v, 0.0, 1.0),
            peak[k] * wp.clamp(1.0 - v, 0.0, 1.0),
        )
        delta = slew * rate[k]
        ctrl[i, k] += wp.clamp(goal[i, k] - ctrl[i, k], -delta, delta)
    else:
        ctrl[i, k] = goal[i, k]
        force[i, k] = wp.vec2(-peak[k], peak[k])


@wp.kernel
def contacts(
    count: wp.array[int],
    world: wp.array[int],
    geom: wp.array[wp.vec2i],
    labels: wp.array[int],
    forces: wp.array[wp.spatial_vector],
    normal: wp.array2d[float],
    touch: wp.array2d[int],
):
    i = wp.tid()
    if i < count[0]:
        pair = geom[i]
        if pair[0] == 0 or pair[1] == 0:
            label = labels[pair[0] + pair[1]]
            wp.atomic_add(normal, world[i], label, forces[i][0])
            wp.atomic_max(touch, world[i], label, 1)


@wp.kernel
def measure(
    xmat: wp.array2d[wp.mat33],
    xpos: wp.array2d[wp.vec3],
    touch: wp.array2d[int],
    normal: wp.array2d[float],
    up: wp.array[wp.vec3],
    hand: int,
    stats: wp.array2d[float],
):
    i = wp.tid()
    stats[i, 0] = wp.min(stats[i, 0], wp.dot(xmat[i, 1][2], up[i]))
    # Warp requires mutable scalars inside the dynamic contact loop.
    tyres = wp.int32(0)
    total = wp.float32(0.0)
    for k in range(hand + 2):
        total += normal[i, k]
        if k >= 2 and k < hand:
            tyres += touch[i, k]
    other = touch[i, hand] + touch[i, hand + 1]
    stats[i, 1] += float(touch[i, hand + 1])
    if other + touch[i, 0] + touch[i, 1] > 0:
        stats[i, 2] += 1.0
    if total == 0.0:
        stats[i, 3] += 1.0
    if tyres == hand - 2:
        stats[i, 4] += 1.0
    stats[i, 5] = wp.max(stats[i, 5], total)
    stats[i, 6] += float(touch[i, hand])
    if other + tyres > 0:
        stats[i, 7] += 1.0
    if normal[i, 0] > 0.0001 and normal[i, 1] > 0.0001:
        stats[i, 8] += 1.0
    stats[i, 9] = wp.min(stats[i, 9], xpos[i, 1][2])


class Warp:
    device = "cuda"

    def __init__(self, model, n):
        wp.init()
        wp.set_device(f"cuda:{torch.cuda.current_device()}")
        torch.cuda.set_stream(torch.cuda.Stream())
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
        self.model, self.n = model, n
        m = model.m
        m.opt.iterations = 24
        m.opt.tolerance = 1e-7
        self.m = mw.put_model(m)
        # Warp also uses the shared contact pool for broadphase candidates.
        # The folded MP-17 needs over 8,000 pairs for 3,429 geoms, even
        # with few actual contacts. Keep the original MP-10 allocation.
        nconmax = max(1536, 3 * m.ngeom)
        # Constraint rows are per world. Perturbing a folded assembly
        # (e.g. MP-12 reverse PPO) can activate many self-contacts at once.
        njmax = max(1536, 2 * m.ngeom)
        self.d = d = mw.put_data(
            m, mj.MjData(m), nworld=n, nconmax=nconmax, nccdmax=384, njmax=njmax
        )
        self.q, self.v, self.ctrl = [wp.to_torch(a) for a in (d.qpos, d.qvel, d.ctrl)]
        self.goal = wp.zeros((n, m.nu), dtype=wp.float32)
        self.m.actuator_forcerange = wp.empty((n, m.nu), dtype=wp.vec2)
        self.args = [
            self.goal,
            d.qvel,
            wp.array(model.vid.astype("i")),
            wp.array(model.rate.astype("f")),
            wp.array(model.peak.astype("f")),
            model.slew,
            d.ctrl,
            self.m.actuator_forcerange,
        ]
        self.forces = wp.empty(d.naconmax, dtype=wp.spatial_vector)
        self.ids = wp.array(np.arange(d.naconmax, dtype=np.int32))
        self.labels = wp.array(model.labels)
        self.touch = wp.zeros((n, model.hand + 2), dtype=wp.int32)
        self.loads = wp.zeros(self.touch.shape, dtype=wp.float32)
        self.metrics = wp.zeros((n, 10), dtype=wp.float32)
        self.normal = wp.to_torch(self.loads)
        self.stats = wp.to_torch(self.metrics)
        self.up_axis = wp.zeros(n, dtype=wp.vec3)
        self.up = wp.to_torch(self.up_axis)
        self.tick()
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            self.tick()
        self.graph = cap.graph

    def tick(self):
        d = self.d
        wp.launch(motors, self.goal.shape, inputs=self.args)
        mw.step(self.m, d)
        self.loads.zero_()
        self.touch.zero_()
        mw.contact_force(self.m, d, self.ids, False, self.forces)
        wp.launch(
            contacts,
            d.naconmax,
            inputs=[
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                self.labels,
                self.forces,
                self.loads,
                self.touch,
            ],
        )
        wp.launch(
            measure,
            self.n,
            inputs=[
                d.xmat,
                d.xpos,
                self.touch,
                self.loads,
                self.up_axis,
                self.model.hand,
                self.metrics,
            ],
        )

    def clear(self, mask):
        wp.to_torch(self.d.qacc_warmstart)[mask] = 0
        self.normal[mask] = 0
        self.stats[mask] = 0

    def advance(self, goal):
        wp.to_torch(self.goal).copy_(goal)
        self.stats.zero_()
        self.stats[:, 0] = 1
        self.stats[:, 9] = float("inf")
        for _ in range(self.model.robot.substeps):
            wp.capture_launch(self.graph)
