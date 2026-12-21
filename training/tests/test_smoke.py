"""Single-thread smoke checks. No optimization or GPU initialization."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import torch
from tasim import robots
from tasim.algos import Trainer, advantages
from tasim.policies import Policy, export
from tasim.policies.teachers import Expert, packed_run_input, paths_for
from tasim.robots import Robot
from tasim.sim.cpu import CPU
from tasim.sim.model import Model
from tasim.tasks import Environment
from tasim.tasks.commands import Commands
from tasim.tasks.reference import hard_route
from tasim.train import config

torch.set_num_threads(1)


def miniature(root):
    """A four-axis model exercises non-MP-10 counts and interleaved wheel IDs."""
    names = ["axle", "hip", "steer", "other"]
    (root / "mini.xml").write_text("""
    <mujoco>
      <option timestep=".001"/>
      <worldbody>
        <geom type="plane" size="0 0 .1"/>
        <body pos="0 0 .14" quat="1 1 0 0">
          <freejoint/><geom size=".02" mass=".1"/>
          <body name="footL" pos="0 -.105 0">
            <joint name="hip"/><geom size=".035" mass=".05"/>
            <body name="steering"><joint name="steer"/><geom size=".01" mass=".02"/></body>
          </body>
          <body name="one" pos=".08 0 0"><joint name="axle"/><geom size=".02"/></body>
          <body name="two" pos="-.08 0 0"><joint name="other"/><geom size=".02"/></body>
        </body>
      </worldbody>
      <actuator>
        <velocity name="axle" joint="axle" ctrlrange="-10 10" forcerange="-1 1"/>
        <position name="hip" joint="hip" ctrlrange="-1 1" forcerange="-1 1"/>
        <position name="steer" joint="steer" ctrlrange="-1 1" forcerange="-1 1"/>
        <velocity name="other" joint="other" ctrlrange="-10 10" forcerange="-1 1"/>
      </actuator>
    </mujoco>""")
    s = Robot().spec
    s.update(
        name="mini",
        actuator_order=names,
        assets={"proxy": "mini.xml"},
        wheels=["axle", "other"],
        steering=["steer"],
        nominal={
            "robot": dict.fromkeys(names, 0.0),
            "truck": dict(dict.fromkeys(names, 0.0), hip=0.5),
        },
        active={
            "robot": ["hip"],
            "truck": ["axle", "steer", "other"],
            "transform": "all",
        },
    )
    s["contacts"]["feet"] = ["foot"]
    s["base_quat_wxyz"]["truck"] = [1.0, 0.0, 0.0, 0.0]
    path = root / "mini.json"
    path.write_text(json.dumps(s))
    return Robot(path, root)


class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.sim = CPU(Model(miniature(cls.root)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_manifest(self):
        r = Robot()
        self.assertEqual((r.obs.size, r.nu), (391, 111))
        self.assertEqual(r.obs.wheels, slice(338, 344))
        self.assertEqual(r.obs.route, slice(360, 361))
        self.assertEqual(r.obs.ramped, slice(386, 389))
        self.assertEqual(r.obs.gait, slice(389, 391))
        self.assertEqual(r.active.sum(1).tolist(), [31, 8, 111, 111])
        self.assertEqual(r.wheels, [103, 104, 105, 106, 108, 110])

    def test_motor_and_mode_hold(self):
        env = Environment(self.sim, "run", randomize=False)
        x = env.observe()
        self.assertEqual(x.size(1), 70)
        env.step(torch.ones_like(env.last))
        self.assertEqual(env.last.tolist(), [[0.0, 1.0, 0.0, 0.0]])
        self.assertAlmostEqual(self.sim.d.ctrl[1], 0.75 * 8 * 0.02)
        self.assertLessEqual(self.sim.model.m.actuator_forcerange[1, 1], 1.0)
        env = Environment(self.sim, "drive", student=True, randomize=False)
        env.step(torch.zeros_like(env.last))
        self.assertEqual(env.last[0, 1].item(), 0.0)
        self.assertAlmostEqual(self.sim.d.ctrl[1], 0.5 - 0.75 * 8 * 0.02)
        self.assertEqual(self.sim.up.tolist(), [[0.0, 0.0, 1.0]])

    def test_exports(self):
        env = Environment(self.sim, "drive", student=True, randomize=False)
        for arch in ("gru", "mlp"):
            with self.subTest(arch=arch), torch.no_grad():
                policy = Policy(env, arch, width=16)
                path = self.root / f"{arch}.ts"
                export(policy, path)
                net = torch.jit.load(str(path))
                x = env.observe().repeat(2, 1)
                state = net.initial_state(2)
                for i in range(4):
                    if i == 2:
                        net.reset_mask(torch.tensor([True, False]))
                        state[0] = 0
                    a, h = net.step(x, state)
                    b, state = policy.step(x, state)
                    torch.testing.assert_close(a, b)
                    torch.testing.assert_close(h, state)
                    torch.testing.assert_close(a, net(x))
                net.reset()
                torch.testing.assert_close(
                    net(x), policy.step(x, net.initial_state(2))[0]
                )

    def test_rollout_without_updates(self):
        env = Environment(self.sim, "run", student=False)
        policy = Policy(env, "gru", width=16)
        cfg = config(["backend=cpu", "worlds=1", "horizon=2"])
        trainer = Trainer(env, policy, lambda x: torch.zeros_like(env.last), cfg)
        for stage in ("bc", "dagger", "ppo"):
            batch = trainer.collect(stage, 0.5)
            self.assertEqual(batch["x"].shape, (2, 1, 70))
            self.assertTrue(torch.isfinite(batch["reward"]).all())
            self.assertEqual(batch["done"].shape, (2, 1))
            self.assertEqual("logp" in batch, stage == "ppo")
            if stage == "ppo":
                self.assertTrue(torch.isfinite(batch["adv"]).all())

    def test_packed_boundary(self):
        c = Commands(Robot(), 2, "cpu", True)
        x = torch.randn(2, 391)
        for i in range(2):
            request = torch.full((2, 3), float(i + 1))
            effective, phase = c.update(
                torch.zeros(2, dtype=torch.long),
                request,
                torch.tensor([False, i == 1]),
                torch.ones(2, dtype=torch.bool),
            )
        x[:, 386:389] = effective
        x[:, 389:391] = phase
        original = x.clone()
        packed = packed_run_input(x, c)
        torch.testing.assert_close(packed[:, 338:341], effective)
        torch.testing.assert_close(x, original)
        self.assertEqual(packed[:, 360].tolist(), [1.0, 0.0])
        torch.testing.assert_close(effective[:, 0], torch.tensor([1.02, 2.0]))

    def test_gae_boundary(self):
        reward = torch.tensor([[1.0], [2.0], [3.0]])
        done = torch.tensor([[False], [True], [False]])
        gae = advantages(
            reward, torch.zeros_like(reward), done, torch.tensor([4.0]), 1.0, 1.0
        )
        self.assertEqual(gae[:, 0].tolist(), [3.0, 2.0, 7.0])
        self.assertEqual(config(["task=run", "arch=mlp"]).arch, "mlp")


class RegisteredRobots(unittest.TestCase):
    def test_cpu_endpoints(self):
        names = robots.manifests()
        self.assertTrue({"mp10", "mp12", "mp17", "mp28"} <= names.keys())
        for name in names:
            with self.subTest(robot=name):
                robot = Robot(name, os.getenv(f"{name.upper()}_ASSETS"))
                sim = CPU(Model(robot))
                for task in ("stand", "drive"):
                    with self.subTest(task=task):
                        env = Environment(sim, task, randomize=False)
                        reward, done = env.step(env.last)
                        obs = env.observe()
                        self.assertEqual(obs.shape, (1, robot.obs.size))
                        self.assertTrue(torch.isfinite(obs).all())
                        self.assertTrue(torch.isfinite(reward).all())
                        self.assertFalse(done.item())


class MP10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = Robot("mp10", os.getenv("MP10_ASSETS"))
        if not r.asset("proxy").exists():
            raise unittest.SkipTest("Install MP-10 assets or set MP10_ASSETS")
        cls.sim = CPU(Model(r))

    def test_recovery_has_no_initial_ground_penetration(self):
        model = self.sim.model
        d = mj.MjData(model.m)
        for start in model.recovery_starts():
            d.qpos[2:7] = start
            mj.mj_fwdPosition(model.m, d)
            ground = (d.contact.geom == 0).any(axis=1)
            self.assertFalse((d.contact.dist[ground] < 0.0).any())
            d.qpos[2] -= 0.001
            mj.mj_fwdPosition(model.m, d)
            self.assertTrue((d.contact.geom == 0).any())

    def test_routes_and_observations(self):
        for reverse in (False, True):
            route = hard_route(self.sim.model, reverse)
            self.assertEqual(route.shape[1], 111)
        for task in (
            "stand",
            "walk",
            "run",
            "drive",
            "transform",
            "reverse",
            "getup",
            "chain",
            "student",
        ):
            env = Environment(self.sim, task, student=task == "student")
            x = env.observe()
            self.assertEqual(tuple(x.shape), (1, 391))
            self.assertEqual(tuple(env.last.shape), (1, 111))
            reward, done = env.step(env.last)
            self.assertTrue(torch.isfinite(reward).all())
            env.refresh(done)
            torch.testing.assert_close(
                env.observe()[:, 338:344], self.sim.normal[:, 2:8].float()
            )
            self.assertEqual(env.observe()[0, 360].item(), env.ref_phase[0].item())

    def test_run_ramp_and_restart(self):
        root = Path(os.getenv("MP10_CHECKPOINTS", "checkpoints/mp10"))
        path = root / "run_v2.ts"
        if not path.exists():
            self.skipTest("Install run_v2.ts")
        net = torch.jit.load(str(path), map_location="cpu").eval()
        net.reset()
        c = Commands(Robot(), 2, "cpu", True)
        x = torch.zeros(2, 391)
        with torch.no_grad():
            for i in range(90):
                reset = torch.tensor([False, i == 31])
                if i:
                    net.reset_mask(reset)
                x[:, 351] = 0.44 if i < 50 else 0.0
                x[:, 352] = 0.02 if i < 28 else 0.0
                ramp, phase = c.update(
                    torch.zeros(2, dtype=torch.long),
                    x[:, 351:354],
                    reset,
                    torch.ones(2, dtype=torch.bool),
                )
                x[:, 386:389] = ramp
                x[:, 389:391] = phase
                packed = packed_run_input(x, c)
                torch.testing.assert_close(net.at_state(packed), net(x[:, :386]))

    def test_archived_teachers(self):
        root = Path(os.getenv("MP10_CHECKPOINTS", "checkpoints/mp10"))
        if not (root / "run_v2.ts").is_file():
            self.skipTest("Install MP-10 teacher checkpoints")
        with torch.no_grad():
            for task in ("walk", "run", "drive", "transform", "getup"):
                path = paths_for(task, root, {})[task]
                if task == "walk" and not path.exists():
                    continue  # The optional walk teacher is separate.
                if task == "getup":
                    self.assertEqual(path.name, "getup_v2.ts")
                env = Environment(self.sim, task, ramp=True)
                net = Expert(path, "cpu", task == "walk")
                for i in range(2):
                    x = env.observe()
                    action = net(x, env, env.commands.changed)
                    if task == "run":
                        torch.testing.assert_close(action, net.net(x[:, :386]))
                    self.assertEqual(tuple(action.shape), (1, 111))
                    _, done = env.step(action)
                    env.refresh(done)

    def test_preview_students(self):
        root = Path(os.getenv("MP10_CHECKPOINTS", "checkpoints/mp10"))
        path = root / "student_gru_t2.ts"
        if not path.is_file():
            self.skipTest("Install student_gru_t2.ts")
        with torch.no_grad():
            env = Environment(self.sim, "run", student=True)
            gru = Expert(path, "cpu")
            action = gru(env.observe(), env, env.commands.changed)
            self.assertEqual(tuple(action.shape), (1, 111))

            net = gru.net
            net.reset()
            t2 = torch.zeros(2, 391)
            t2[:, 347] = 1
            action = net(t2)
            self.assertEqual(tuple(action.shape), (2, 111))
            self.assertEqual(tuple(net.initial_state(2).shape), (2, 1408))
            hidden = net.hidden.clone()
            net.reset_mask(torch.tensor([True, False]))
            self.assertFalse(net.hidden[0].any())
            torch.testing.assert_close(net.hidden[1], hidden[1])

    @torch.inference_mode()
    def test_prone_handoff(self):
        root = Path(os.getenv("MP10_CHECKPOINTS", "checkpoints/mp10"))
        if not (root / "transform_t2.ts").exists():
            self.skipTest("Install transform_t2.ts and getup_v2.ts")
        env = Environment(self.sim, "reverse", student=True, randomize=False)
        composite = Expert(root / "transform_t2.ts", "cpu")
        rise = Expert(root / "getup_v2.ts", "cpu")
        x = env.observe()
        self.assertEqual(x[0, 347], 1)
        torch.testing.assert_close(x[0, 225:336], env.nominal[1])
        reset = torch.tensor([False])
        for _ in range(799):
            x[:, 225:336] = composite(x, env, reset)
        self.assertEqual(composite.net.elapsed().item(), 799)
        x[:, 347], x[:, 344] = 0, 1
        x[:, 6:9] = torch.tensor([0., 0., 1.])
        # The first rise action depends on the incoming pose, with fresh
        # get-up memory and no reset of the enclosing composite controller.
        action = composite(x, env, reset)
        torch.testing.assert_close(action, rise(x, env, reset))
        self.assertEqual(composite.net.elapsed().item(), 800)
        composite(x, env, torch.tensor([True]))
        self.assertEqual(composite.net.elapsed().item(), 1)
        rise.net.reset()
        torch.testing.assert_close(action, rise.net(x))
