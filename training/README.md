# Training transformable robots

`tasim` trains specialist policies and distils them into one network. At 50 Hz,
a policy reads a command and the simulated state, then emits an absolute
target for every actuator. The MP-10 configuration has 391 inputs and 111
outputs. A new robot supplies its geometry, motion limits, contact groups and
poses in a manifest.

**Start with the CPU smoke tests.** They need neither a GPU nor pretrained
weights. The [historical results](#mp-10-results) use the original research
checkpoints. The new training recipes share an implementation across tasks.
They have not been trained to those scores.

## Quick start

Run commands here from `training/` on Linux with a C99 compiler available as
`cc`. The reference environment used Python 3.12, PyTorch 2.8, MuJoCo and
MuJoCo Warp 3.17, and Warp 1.20.1. Install the PyTorch build suited to your
machine before installing the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
```

The tests step every registered robot in stand and drive on CPU. They also
create a miniature robot with four actuators, exercise both policy exports,
and check all MP-10 task families, including both Hard routes.
Checkpoint tests run when the policy bundle is installed. Missing optional
fixtures are reported as skips. To use an existing asset tree, pass
`assets=/path/to/mp10` to training, `--assets /path/to/mp10` to evaluation,
and `MP10_ASSETS=/path/to/mp10` to the tests. The MP-10 manifest also
recognizes the original v2.2 research filenames.

A short end-to-end example with no pretrained policy uses one CPU world.

```bash
python -m tasim.train task=stand backend=cpu worlds=1 ppo=2 horizon=8 out=runs/example
python -m tasim.eval --backend proxy --policy runs/example/ppo.ts --tasks stand --frames 8
```

This checks the data path. A truncated episode always reports
`success=false`. Choose a fresh output directory for each run.

### Train any robot

Set `robot=mp10`, `robot=mp12`, `robot=mp17` or `robot=mp28`. The first
command in the experiment below trains a fresh standing policy. On an
RTX 3070 (8 GB), the original 64-world runs averaged 751, 148, 135 and
160 control steps/s respectively, before the MP-28 wheel-well update.
Each `train.jsonl` row reports `steps_per_second` for rollout and
optimization together. See [Train](#train) for the CUDA setup.

### Standing reward after the throughput run

Reward fell during the 48-iteration speed runs. We tried two follow-ups
from each final checkpoint. The first reduced the learning rate and used
32 worlds. The second added imitation of a short CPU stand policy, using
the `run` teacher slot for biped commands. Both continued to sample actions
from the learner. Set `r` to any of the four robot names to reproduce the
setup with fresh output directories.

```bash
r=mp17
python -m tasim.train robot=$r task=stand backend=warp worlds=64 ppo=48 horizon=8 out=runs/$r-base
python -m tasim.train robot=$r task=stand backend=warp worlds=32 ppo=32 horizon=8 lr=0.0001 init=runs/$r-base/ppo.pt
python -m tasim.train robot=$r task=stand backend=cpu worlds=1 ppo=2 horizon=8 out=runs/$r-cpu
python -m tasim.train robot=$r task=stand backend=warp worlds=16 ppo=24 horizon=8 batch=8 \
  init=runs/$r-base/ppo.pt 'teachers={"run":"runs/'"$r"'-cpu/ppo.ts"}' imitation=5000
```

Each cell compares mean reward per control step over the first and last
eight iterations of that run (seed 42). The follow-ups were chosen after
seeing the early results. The MP-28 measurements in this table predate the
[front-wheel clearance update](../models/mp28_hotRodimus/#front-wheel-clearance).

| Robot | Speed run | Lower learning rate | PPO with imitation |
|---|---:|---:|---:|
| MP-10 | 1.75 → 1.03 | 1.10 → 1.00 | 1.55 → 1.78 |
| MP-12 | 1.70 → 0.86 | 0.94 → 1.14 | 1.23 → 1.64 |
| MP-17 | 1.35 → 0.78 | 0.90 → 0.82 | 1.20 → 1.46 |
| MP-28 | 1.19 → 1.00 | 1.23 → 1.32 | 1.25 → 1.16 |

## How the components fit together

```mermaid
flowchart LR
    R[Robot manifest + MJCF] --> S[Warp proxy or CPU physics]
    C[Command schedule + Hard route] --> E[Task environment]
    S -->|state and normal forces| E
    E -->|v2.3 observation| P[MLP with history or GRU]
    E -->|states to label| T[Teachers]
    P -->|absolute targets| M[Servo limits]
    M --> S
    T -->|labels| A[BC and DAgger]
    E -->|rewards and resets| B[Clipped PPO]
    A --> P
    B --> P
    P --> X[TorchScript]
    X --> F[CPU FULL acceptance and replay]
```

| Module | Responsibility |
|---|---|
| [robots](tasim/robots/) | Named actuator order, nominal targets, mode masks and observation offsets |
| [sim](tasim/sim/) | Joint lookup through actuator transmissions, CPU and Warp motor laws, ground contacts at each physics step |
| [tasks](tasim/tasks/) | Starts, commands, Hard route interpolation, tracking, posture, closure and recovery rewards |
| [policies](tasim/policies/) | Absolute actor, value head, explicit memory, TorchScript and adapters for archived experts |
| [algos](tasim/algos/) | Sequence collection, imitation, generalized advantage estimation and clipped PPO |
| [eval](tasim/eval/) and [viz](tasim/viz/) | Seeded trials, inactive-joint metrics, historical regression checks and video |

### Interface v2.3

Use float32 SI quantities. The free base uses body-frame linear and angular
velocity and projected gravity. MP-10 faces local +Z and has local +Y up.
Observation offsets below are zero-based, end-exclusive.

| Slice | Meaning |
|---|---|
| `0:9` | Body linear velocity, angular velocity, gravity direction |
| `9:114` | 105 bounded joint positions in actuator order, skipping wheel axles |
| `114:225` | All 111 joint velocities |
| `225:336` | Previous absolute policy targets before servo rate limiting |
| `336:338`, `338:344` | Right and left foot loads, then six wheel normal forces in N |
| `344:348` | Robot hold, vehicle hold, robot → vehicle (T1), vehicle → robot (T2) |
| `348:351` | Robot, intermediate, vehicle shape weights from joint-space distances |
| `351:354` | Raw forward, lateral and yaw requests in m/s, m/s and rad/s |
| `354:360` | Forward, lateral, yaw, T1, T2 and route masks |
| `360:361` | Route phase, zero when unused |
| `361:386` | 5 × 5 relative ground heights. The shared flat-ground tasks use minus root height |
| `386:389`, `389:391` | Effective command after any ramp, then sine and cosine of pre-action gait phase. Phase is zeroed outside locomotion |

The 103 body axes and two steering axes take position targets in rad or m.
The six wheel slots at 103, 104, 105, 106, 108 and 110 take rad/s. MP-10
uses ±320 rad/s and ±0.15 N·m. Every millisecond the body servos limit target
slew to 75% of no-load speed (8 rad/s or 60 mm/s) and reduce available
force with speed according to [tick.c](tasim/sim/tick.c). Steering uses
the XML servo. These settings describe a simulation variant.

Robot teachers hold 80 inactive axes at their robot targets. Vehicle
teachers move only the wheels and steering. Transforms have all 111 axes
available. The unified policy learns the hold from labels and a penalty on
inactive posture and action changes. Its export only bounds actuator ranges.
The chain waits for 0.2 s of closure and 0.4 s more stable support before
driving. The original T1 expert blends its own closing targets during that
interval. The unified network keeps its memory and never snaps to a pose.

## Train

For CUDA training, install the Warp extra and select a free device. The
following are starting configurations. One iteration collects `worlds × horizon`
control frames. JSON config keys are the fields of [Config](tasim/train.py),
and command-line overrides take precedence.

```bash
python -m pip install -e '.[warp]'
export CUDA_VISIBLE_DEVICES=0
python -m tasim.train task=walk robot=mp10 arch=mlp history=3
python -m tasim.train task=run robot=mp10
python -m tasim.train task=drive robot=mp10
python -m tasim.train --config configs/transform.json
python -m tasim.train --config configs/transform.json task=reverse
python -m tasim.train task=getup robot=mp10
```

The shared trainer uses a flat proxy with perturbed starts. Run and walk
sample forward, lateral and yaw targets. Drive limits acceleration to
3 m/s². Get-up starts prone, supine or on either side and rewards root
height, upright alignment and two-foot support. The reset places the lowest
collision surface of each orientation 0.5 mm above the ground before jitter. The transform configuration
seeds imitation from a speed-limited Hard assembly sequence and rewards
physical closure. A kinematic sequence can collide or tip over. For MP-10,
prefer the trained T1 expert when available.

```bash
python -m tasim.train --config configs/transform.json \
  'teachers={"transform":"checkpoints/mp10/transform_t1.ts"}'
python -m tasim.train --config configs/student.json arch=gru
python -m tasim.train --config configs/student.json arch=mlp history=3
```

The [student configuration](configs/student.json) requires teacher weights.
It mixes standing, walking, running, abrupt changes, driving, T1, recovery
and continuous chains. The run teacher covers low-speed commands as in the
original unified experiments. With a separate copy of the early `walk.ts` teacher, use
`task=walk bc=100` to imitate it. Replace any teacher with its new export, for example
`'teachers={"run":"runs/run-new/ppo.ts"}'`. A native replacement implements
the [same API](#deployment) and uses that robot's actuator order.

1. **Behavior cloning (BC)** executes the teacher and fits its full targets.
2. **DAgger** labels states visited by the learner. The probability of
   executing a teacher label falls from 0.5 to zero. Training reuses a
   bounded window of labeled sequences.
3. **PPO** samples normalized absolute targets with fixed Gaussian noise.
   It uses clipped likelihood ratios and a value loss. The label weight
   fades to zero over the first 80% of this stage. Both architectures train
   in time order with gradients cut at resets and rollout boundaries.

Use `seed=42` for the default Python, NumPy and Torch seeds. GPU contact
ordering can change trajectories. Each run writes `config.json`,
`train.jsonl` and one latest pair of weights and TorchScript per stage,
for example `ppo.pt` and `ppo.ts`. Use `init=path/to/ppo.pt` for the same
architecture and robot to warm-start weights with a new optimizer.
Install `.[logging]` and set `wandb=project-name` to also log to W&B.

**Compute.** For an 8 GB GPU start at `worlds=8 batch=4 horizon=24`.
On 16 GB try `worlds=32 batch=16 horizon=48` first. These are sizing
suggestions. They have not been profiled on this refactor. Reduce worlds
first if contact buffers dominate, or reduce batch and horizon for sequence
memory. Keep the 1 ms step and check Warp warnings for contact, constraint
or solver overflow before trusting a run. FULL evaluation is serial and
can take minutes per episode on a busy CPU.

## Deployment

```python
import torch

policy = torch.jit.load("runs/example/ppo.ts", map_location="cpu").eval()
with torch.inference_mode():
    h = policy.initial_state(4)
    obs = torch.zeros(4, 391)  # replace with measured observations
    obs[:, 344] = 1
    targets, h = policy.step(obs, h)
    done = torch.tensor([True, False, False, False])
    h[done] = 0
```

For internally managed memory, call `policy.reset()` once, then
`targets = policy(obs)` and `policy.reset_mask(done)` after each tick.
Use one memory API at a time. Only reset the student at episode boundaries.
Reset specialist teachers before the first label after a mode change.
[The teacher adapter](tasim/policies/teachers.py) packs the running command
and gait tick into a copy of the observation. The student always sees real
wheel forces and a dedicated route phase. Use `--ramp` with exports trained with
`ramp=true`. Other tasks pass through the raw request.

## Checkpoints and evaluation

Download the [MP-10 policies](https://github.com/JingzheShi/TransformableAutoBotSim/releases/tag/latest)
with Python 3.11 or newer. No GitHub login is required. The downloader checks each file against the
[pinned hashes and report metadata](checkpoints.json). From `training/` run

```bash
python ../tools/download_checkpoints.py
python -m tasim.eval --tasks run --backend proxy --frames 8
```

| Under `checkpoints/mp10/` | Purpose |
|---|---|
| `run_v2.ts`, `drive_v2.ts` | Ramped running and driving teachers |
| `transform_t1.ts` | Hard robot → truck teacher |
| `transform_t2.ts` | Composite truck → prone → stand. Input width 386, output width 111 |
| `getup_v2.ts` | catch160 recovery teacher. Accepts 391, 386 or 1071 values and emits 111 targets |
| `student_gru_t2.ts` | Four-skill recurrent policy. Native 391 → 111 interface with no external script |

The adapters supply the teachers with 386 values per frame. The GRU accepts
the full 391-value observation and uses the raw command.

To evaluate the MP-10 exports and save replay traces, run these commands
from `training/`. Use `--backend full` for the slower CPU collision model.

```bash
python -m tasim.eval --backend proxy --tasks transform_t2 getup_v2 --trace runs/traces
python -m tasim.eval --backend proxy --policy checkpoints/mp10/student_gru_t2.ts --tasks transform_t2 --trace runs/gru-t2
python -m pip install -e '.[viz]'
MUJOCO_GL=egl python -m tasim.viz runs/traces/transform_t2-0.npz runs/t2.mp4
MUJOCO_GL=egl python -m tasim.viz runs/traces/getup_v2-0.npz runs/getup.mp4
```

Without `--policy`, both `getup` and `getup_v2` run `getup_v2.ts` for 8 s.
Both `reverse` and `transform_t2` select the composite teacher.

The composite starts from truck targets. It receives mode 3 for 799 frames
and mode 0 with zero velocity for the next 400. Keep policy memory, measured
state, servo targets and the last action across this switch. Body contact
and lying down are intentional. The CPU replay checks the last 200 ms of
prone posture, speed and closure at 50 Hz, then checks both feet and tilt
under 5° over the final 200 ms at 1 kHz. It reports peak self-penetration
for each stage separately from standing success. It uses the shared CPU
starts, without the research run's three pushes. The GIF on the project
page rewinds T1.

The four-skill GRU uses the same `transform_t2` timing but receives mode 3
for the entire 1,199-frame request. Its recurrent state performs the prone
handoff internally. It also consumes raw commands and needs no external
speed ramp, gait clock or stop script. Call `reset_mask(done)` only at episode
boundaries. Skill changes preserve the 1,408-value state and previous action.

Set `--checkpoints` for an alternate teacher directory, or `MP10_CHECKPOINTS`
for tests. The following commands run one CPU process.

```bash
python -m tasim.eval --tasks stand run drive transform getup chain
python -m tasim.eval --tasks run switch chain --policy checkpoints/mp10/student_gru_t2.ts
python -m tasim.eval.reproduce --skills flat slope rough t1 --count 2
python -m pip install -e '.[recovery]'
# Six-second CPU protocol, one prone start
python -m tasim.eval.recovery --families prone
```

The older `walk.ts` teacher for walk imitation, original `run.ts` for
the run regression and `unfold.npz` for five-family recovery are separate
research fixtures outside the policy bundle. Walk PPO still works from scratch.

[reproduce.py](tasim/eval/reproduce.py) replays the [teacher benchmark](reports/student.md)
using `run.ts`, `drive_v2.ts` and `transform_t1.ts` on v2.2 FULL. The
[reference rows](tasim/eval/mp10.json) are trials 0 and 1 from
`train/student/results/teachers_*.jsonl`. They preserve the original
random draws, observation noise, drive rolling start, delays, pushes and
386-input convention. Success and tracking flags must match. Absolute
tolerances are 0.01 m/s in linear velocity and MAE, 0.05 rad/s in yaw,
0.5° in peak tilt, 0.1 s in first closure, 0.01° in terminal hinge
error and 0.01 mm in terminal slide error.

`tasim.eval` is the common protocol for new checkpoints. It reports JSON
per episode including the backend, 50 Hz mean and maximum inactive
deviations for both requested and measured motion, and physics-rate contact
violations. Use `--backend proxy` for fast diagnostics. CPU FULL is the
default. The general suite uses seeded initial perturbations and fixed
commands. Walking and running permit only feet, driving only tyres, and
T1 hands, feet and tyres. The T2 composite permits whole-body contact.
Get-up scores the final supported stance. [metrics.py](tasim/eval/metrics.py) defines all gates. T1 needs
less than 3° and 0.5 mm endpoint error and continuous six-tyre support with
tilt under 5° over the final 200 ms. The general get-up task uses the
robot mask. The historical recovery evaluator preserves the original 23-axis
mask, wheel settings, five pose families and collision-based placement.

For a light-background replay with two-second contact strips, install FFmpeg
with libx264 and a working MuJoCo OpenGL backend.

```bash
python -m pip install -e '.[viz]'
python -m tasim.eval --tasks run --trace runs/traces
MUJOCO_GL=egl python -m tasim.viz runs/traces/run-0.npz runs/run.mp4
```

The video uses proxy display meshes at the recorded poses and labels the
physics backend that produced the trace.

## Release checks

All 13 single-thread CPU smoke tests passed with the six MP-10 policies,
including the composite T2 handoff and four-skill GRU state reset.
The suite covers both architectures, partial resets, the archived teacher
adapters and a second, four-axis test model. A 90-frame running test
covered startup, command changes and stopping.
The running teacher produced matching targets with and without the adapter
within the Torch test tolerance. A separate stand smoke run collected 16
frames in two CPU PPO iterations and replayed the export for eight frames.
Earlier checks compiled the Warp kernels for CPU and rendered one frame
with support strips. The [four-robot GPU checks](#train-any-robot)
use newly initialized policies.

In the original [CPU FULL regression](tasim/eval/reproduce.py), the three first
trials matched every stored metric. Original run seed 940000 averaged
0.411495 m/s, flat drive seed 941000 averaged 4.149731 m/s, and T1
seed 944000 first closed at 14.52 s with 26.687° peak tilt. These trials
used the pre-existing checkpoints and the original MP-10 motor protocol.

## MP-10 results

These are archived simulation experiments. The linked reports preserve
their original protocols. The small regression suite checks a subset of
the unified teacher comparison. The general suite uses a different command
schedule and starts. In particular, the early walk model, driving terrain
sweeps and GPU FULL trials require the original experiment setups for an
exact full-table replication.

| Policy | Backend and test | Reported result |
|---|---|---|
| [Walk](reports/walk.md) | Earlier FULL, 50 trials on each of four terrains | 0 falls in 200, two non-foot contacts in reverse |
| [Run](reports/run.md) | FULL, 0.44 m/s command | 50/50 passed, 0.4214 m/s including startup |
| [Drive](reports/drive_rl.md) | FULL, 50 rolling starts on each of five terrains | 250/250 safe, 249/250 met tracking gates. Flat cap 4.15 m/s, rough cap 2.00 m/s |
| [Hard T1](reports/transform.md) | FULL, perturbed starts and pushes | 63/63 strict passes |
| [T2 composite](reports/transform.md) | Warp FULL, 8 s get-up | 30/30 prone and 3/30 supine stood. With ≤0.5 mm self-penetration across both stages, 22/30 prone passed. With zero self-contact, 0/30 |
| [Get-up](reports/getup.md) | Five families, 50 starts each | Warp FULL 108/250 at 8 s. CPU FULL 95/250 at 6 s. Follow-up RSI used 101 of the starts |
| [Four-skill GRU](reports/student_gru_t2.md) | Warp FULL, 30 per task | 30/30 run, 27/30 switch, 30/30 flat, slope and rough drive, T1, chain and T2 |

Standalone recovery starts with the robot already unfolded. T2 runs from
truck mode through recovery without resetting the simulation. Both tests
allow body contact with the ground during recovery.

The running teacher limits changes per tick to 0.020 m/s forward,
0.006 m/s lateral and 0.080 rad/s yaw. Its script also times stops to the gait cycle.
On held-out Warp proxy switches the script with the prior policy passed
32/32 and the PPO refinement passed 31/32. Credit the script for most
of the improvement. The vehicle policy needs an externally chosen speed
limit for terrain. Proxy geometry and GPU contact reductions can change
outcomes, especially near deep hip flexion and assembly jams. Keep
`cpu/proxy`, `cpu/full` and `warp_full` results separate.

## Add a robot

For a prepared package, follow the [one-command importer](../models/).
To prepare the training manifest by hand, use the steps below.

1. Start from [MP-10’s robot.yaml](../models/mp10_optimusPrime/robot.yaml).
   Set a unique `name` and matching package `directory`, and remove the
   MP-10-only `research_assets` entry. Training reads the installed manifest
   directly. For a standalone test use `robot=/path/to/spec.json assets=/path/to/model`.
2. Supply the actuator order, wheel and steering names, both full SI
   target maps and the active sets. The MJCF supplies joint axes, ranges,
   gains and force limits. The manifest supplies the motor speed envelope,
   contact body prefixes, endpoint base heights and quaternions in wxyz
   order, recovery quaternions, gait period and command scales. Set the
   vehicle quaternion to its actual pose, including any pitch relative to
   the robot. Both nominal headings should face world −Y.
3. Use a free root as body 1 and a single ground geom at index 0. Use the
   same scalar joint transmissions and order in proxy and FULL. Every
   wheel has its own contact body. The two feet use the side suffix in the
   manifest. Hard routes have a `poses` matrix in body actuator order and
   integer row lists in `routes["hard/T1"]` and `routes["hard/T2"]`.
4. Run the miniature and asset smoke tests, check both endpoints, then
   evaluate a short proxy rollout before FULL. The layout computes
   `58 + 3 × actuator_count` inputs for two feet, a 5 × 5 scan and
   v2.3 commands. The archived adapters and regression cases are MP-10
   specific. Supply new native teachers for each additional robot.

The repository also includes manifests for MP-12, MP-17 and MP-28. The code assumes
a wheeled vehicle and a two-foot robot. Other contact topologies, terrain
sensors or assembly conventions require extending the corresponding task
and observation code.

See [third-party software](THIRD_PARTY.md), the [code license](../LICENSE)
and the [research-only model license](../LICENSE-MODELS.md). Simulation
assets may not be fabricated or used commercially.
