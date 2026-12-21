"""Historical MP-10 get-up protocol, including its stricter 23-axis hold."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from tasim.policies.teachers import DEFAULTS
from tasim.robots import Robot

FAMILIES = ["prone", "supine", "side", "sprawl", "unfold"]
IDS = np.array(
    [
        2,
        3,
        22,
        23,
        24,
        25,
        26,
        34,
        35,
        39,
        40,
        41,
        42,
        50,
        51,
        70,
        72,
        74,
        76,
        88,
        90,
        92,
        94,
    ]
)


class Starts:
    def __init__(self, robot, checkpoints, families):
        m = mj.MjModel.from_xml_path(str(robot.asset("full")))
        self.m, self.d = m, mj.MjData(m)
        # Reject deeply interpenetrating sprawls before running expensive FULL narrow phase.
        self.proxy = (
            mj.MjModel.from_xml_path(str(robot.asset("proxy")))
            if "sprawl" in families
            else None
        )
        if self.proxy is not None:
            self.pd = mj.MjData(self.proxy)
        if "unfold" in families:
            self.unfold = np.load(checkpoints / "unfold.npz")["pose"]
        self.ids = IDS
        self.qid = m.jnt_qposadr[m.actuator_trnid[self.ids, 0]]
        self.lo, self.hi = m.actuator_ctrlrange[self.ids].T
        idx = np.where(m.geom_group == 3)[0]
        self.cyl = idx[m.geom_type[idx] == mj.mjtGeom.mjGEOM_CYLINDER]
        mesh = idx[m.geom_type[idx] == mj.mjtGeom.mjGEOM_MESH]
        k = m.geom_dataid[mesh]
        self.geom = np.repeat(mesh, m.mesh_vertnum[k])
        self.v = np.vstack(
            [
                m.mesh_vert[a : a + n]
                for a, n in zip(m.mesh_vertadr[k], m.mesh_vertnum[k])
            ]
        )

    def sample(self, family, rng, side=0):
        m, d = self.m, self.d
        while True:
            q = m.qpos0.copy()
            sign = (-1) ** side
            deg = rng.uniform(-5, 5, 3)
            amp = 0.065
            if family == "sprawl":
                # Body vertical along world x/y, spin around its long axis.
                rot = Rotation.from_euler("y", rng.uniform(-180, 180), degrees=True)
                deg = rng.uniform(-12, 12, 3)
                amp = 0.85
            elif family == "unfold":
                a = self.unfold[rng.integers(len(self.unfold))]
                rot = Rotation.from_quat(a[[1, 2, 3, 0]])
                if side:
                    rot = rot * Rotation.from_euler("y", 180, degrees=True)
                q[self.qid] = a[4:]
            else:
                rot = Rotation.from_euler(
                    "x", 180 if family == "prone" else 0, degrees=True
                )
                if family == "side":
                    rot = Rotation.from_euler("y", sign * 90, degrees=True)
            rot = (
                Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
                * Rotation.from_rotvec(np.deg2rad(deg))
                * rot
            )
            q[3:7] = rot.as_quat()[[3, 0, 1, 2]]
            q[self.qid] = np.clip(
                q[self.qid]
                + amp
                * rng.uniform(np.maximum(self.lo, -1.4), np.minimum(self.hi, 1.4)),
                self.lo,
                self.hi,
            )
            d.qpos[:] = q
            d.qpos[2] = 0.4
            if self.proxy is not None and family == "sprawl":
                self.pd.qpos[:] = d.qpos
                mj.mj_fwdPosition(self.proxy, self.pd)
                if self.pd.ncon and self.pd.contact.dist.min() < -1e-6:
                    continue
            mj.mj_fwdPosition(m, d)
            if d.ncon and min(d.contact.dist) < -1e-6:
                continue
            z = d.geom_xpos[self.geom, 2] + np.einsum(
                "ij,ij->i", self.v, d.geom_xmat[self.geom, 6:]
            )
            c = np.abs(d.geom_xmat[self.cyl, 8])
            r, h = m.geom_size[self.cyl, :2].T
            zc = (
                d.geom_xpos[self.cyl, 2] - h * c - r * np.sqrt(np.maximum(0, 1 - c * c))
            )
            q[2] = 0.4 - min(z.min(), zc.min()) + rng.uniform(0.0002, 0.001)
            return q


@torch.inference_mode()
def trial(starts, net, family, seed, frames):
    # Preserve the original low-speed XML wheel servos and exact initial pose.
    net.reset()
    m = starts.m
    d = mj.MjData(m)
    rng = np.random.default_rng(13301 + seed + 1000 * FAMILIES.index(family))
    q, v = d.qpos, d.qvel
    q[:] = starts.sample(family, rng, seed % 2)
    joint = m.actuator_trnid[:, 0]
    qid = m.jnt_qposadr[joint]
    vid = m.jnt_dofadr[joint]
    d.ctrl[IDS] = q[qid[IDS]]
    goal = d.ctrl.copy()
    slide = m.jnt_type[joint] == 2
    speed = np.where(slide[:103], 0.06, 8.0)
    step = speed * 0.00075
    obs = np.zeros((1, 386), "f")
    obs[0, 344] = 1.0
    rot = np.empty(9)
    force = np.empty(6)
    feet = np.zeros(m.ngeom, dtype=int)
    for g, b in enumerate(m.geom_bodyid):
        name = m.body(b).name
        if name.startswith(("ankle", "toe", "pinch", "heel")):
            feet[g] = 1 if name.endswith("R") else 2
    stable = 0
    for i in range(-200, frames * 20):
        if i >= 0 and i % 20 == 0:
            mj.mju_quat2Mat(rot, q[3:7])
            obs[0, :3] = v[:3] @ rot.reshape(3, 3)
            obs[0, 3:6] = v[3:6]
            obs[0, 6:9] = -rot[6:]
            obs[0, 9:114] = q[qid[np.r_[0:103, 107, 109]]]
            obs[0, 114:225] = v[vid]
            obs[0, 225:336] = goal
            obs[0, 361:] = -q[2]
            goal = net(torch.from_numpy(obs))[0].numpy().copy()
        d.ctrl[:103] += np.clip(goal[:103] - d.ctrl[:103], -step, step)
        ratio = v[vid[:103]] / speed
        m.actuator_forcerange[:103, 0] = -starts.peak * np.clip(1 + ratio, 0, 1)
        m.actuator_forcerange[:103, 1] = starts.peak * np.clip(1 - ratio, 0, 1)
        mj.mj_step(m, d)
        if i < 0:
            continue
        support = 0
        for k, (a, b) in enumerate(d.contact.geom):
            if a and b:
                continue
            mj.mj_contactForce(m, d, k, force)
            if force[0] > 0.0001:
                support |= feet[a + b]
        ok = (
            d.xmat[1, 7] > np.cos(np.radians(10))
            and d.xpos[1, 2] > 0.13
            and support == 3
        )
        stable = stable + 1 if ok else 0
    idle = np.setdiff1d(np.r_[0:103, 107, 109], IDS)
    error = np.abs(q[qid])
    rms = np.rad2deg(np.sqrt(np.mean(error[IDS] ** 2)))
    deg = np.degrees(error[idle[~slide[idle]]].max())
    mm = 1000 * error[idle[slide[idle]]].max()
    if d.warning.number.any() or not np.isfinite(q).all():
        raise RuntimeError("Invalid FULL trajectory")
    return {
        "backend": "cpu/full",
        "family": family,
        "seed": seed,
        "end_stable_ms": stable,
        "rms_deg": rms,
        "inactive_deg": deg,
        "inactive_mm": mm,
        "success": bool(stable >= 200 and rms < 10 and deg < 3 and mm < 0.5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/mp10"))
    parser.add_argument(
        "--policy", type=Path, help="Override the getup_v2.ts recovery teacher"
    )
    parser.add_argument("--families", choices=FAMILIES, nargs="+", default=FAMILIES)
    parser.add_argument(
        "--pilot", action="store_true", help="Replay selection seeds 200–203 for 1.6 s"
    )
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = args.policy or args.checkpoints / DEFAULTS["getup"]
    frames = 80 if args.pilot else 300
    net = torch.jit.load(str(path), map_location="cpu").eval()
    starts = Starts(Robot("mp10", args.assets), args.checkpoints, args.families)
    starts.peak = starts.m.actuator_forcerange[:103, 1].copy()
    seeds = range(200, 204) if args.pilot else range(args.count)
    wins = 0
    for seed in seeds:
        for family in args.families:
            row = trial(starts, net, family, seed, frames)
            wins += int(row["success"])
            print(json.dumps(row), flush=True)
    print(
        json.dumps(
            {
                "backend": "cpu/full",
                "passed": wins,
                "total": len(seeds) * len(args.families),
            }
        )
    )


if __name__ == "__main__":
    main()
