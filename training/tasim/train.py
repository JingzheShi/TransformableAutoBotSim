"""Train a teacher or a unified policy. Example: python -m tasim.train task=run robot=mp10"""

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from tasim.algos import Trainer
from tasim.policies import Policy, export
from tasim.policies.teachers import Teachers, paths_for
from tasim.robots import Robot
from tasim.sim.cpu import CPU
from tasim.sim.model import Model
from tasim.tasks import Environment
from tasim.tasks.commands import TASKS


@dataclass
class Config:
    task: str = "run"
    robot: str = "mp10"
    assets: str = ""
    backend: str = "warp"
    worlds: int = 32
    seed: int = 42
    arch: str = "gru"
    width: int = 128
    history: int = 3
    horizon: int = 32
    batch: int = 16
    epochs: int = 3
    lr: float = 3e-4
    std: float = 0.04
    replay: int = 8
    imitation: float = 1.5
    bc: int = 0
    dagger: int = 0
    ppo: int = 500
    ramp: bool = False
    checkpoints: str = "checkpoints/mp10"
    teachers: dict = field(default_factory=dict)
    init: str = ""
    out: str = ""
    wandb: str = ""
    save_every: int = 50


def config(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="JSON object of Config fields")
    p.add_argument(
        "options",
        nargs="*",
        metavar="key=value",
        help="Override a field, e.g. arch=mlp",
    )
    args = p.parse_args(argv)
    opts = asdict(Config())
    if args.config:
        opts.update(json.loads(args.config.read_text()))
    for item in args.options:
        key, sep, value = item.partition("=")
        if not sep or key not in opts:
            p.error(f"Unknown option {item}")
        opts[key] = value if isinstance(opts[key], str) else json.loads(value)
    c = Config(**opts)
    if c.task not in (*TASKS, "student") or c.backend not in ("cpu", "warp"):
        p.error("Choose a supported task and backend")
    if c.backend == "cpu" and c.worlds != 1:
        p.error("CPU simulation requires worlds=1")
    if min(c.bc, c.dagger, c.ppo) < 0 or not c.bc + c.dagger + c.ppo:
        p.error("Set at least one positive stage length")
    if min(c.worlds, c.horizon, c.batch, c.epochs, c.std, c.replay, c.save_every) <= 0:
        p.error("Iteration sizes, noise and save interval must be positive")
    return c


def main():
    c = config()
    torch.manual_seed(c.seed)
    random.seed(c.seed)
    np.random.seed(c.seed)
    robot = Robot(c.robot, c.assets)
    model = Model(robot)
    if c.backend == "warp":
        from tasim.sim.warp import Warp

        sim = Warp(model, c.worlds)
    else:
        sim = CPU(model)
    student = c.task in ("student", "chain")
    env = Environment(sim, c.task, student=student, ramp=c.ramp)
    net = Policy(env, c.arch, c.width, c.history).to(sim.device)
    if c.init:
        net.load_state_dict(
            torch.load(c.init, map_location=sim.device, weights_only=True)
        )
    teachers = None
    use_route = c.task in ("transform", "reverse") and not c.teachers
    if (c.bc or c.dagger or c.teachers) and not use_route:
        teachers = Teachers(env, paths_for(c.task, c.checkpoints, c.teachers))
    trainer = Trainer(env, net, teachers, c)
    out = Path(
        c.out or f"runs/{robot.name}-{c.task}-{c.arch}-{c.seed}-{time.time_ns()}"
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(asdict(c), indent=2))
    run = None
    if c.wandb:
        import wandb

        run = wandb.init(project=c.wandb, config=asdict(c), dir=str(out.resolve()))
    print(f"Logging to {out}", flush=True)
    step = 0
    with (out / "train.jsonl").open("w") as log:
        for stage, length in (("bc", c.bc), ("dagger", c.dagger), ("ppo", c.ppo)):
            for i in range(length):
                start = time.perf_counter()
                metrics = trainer.iteration(stage, i / max(1, length - 1))
                metrics["steps_per_second"] = (
                    c.worlds * c.horizon / (time.perf_counter() - start)
                )
                step += 1
                metrics.update(iteration=step, frames=step * c.worlds * c.horizon)
                print(json.dumps(metrics), file=log, flush=True)
                if run:
                    run.log(metrics, step=step)
                if step % c.save_every == 0 or i == length - 1:
                    print(metrics, flush=True)
                    torch.save(net.state_dict(), out / f"{stage}.pt")
                    export(net, out / f"{stage}.ts")
                    net.train()
    if run:
        run.finish()


if __name__ == "__main__":
    main()
