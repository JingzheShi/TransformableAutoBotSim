# A coding agent’s guide to TransformableAutoBotSim

If the owner says “check out this repo,” start with the two choices below, in their language. Link the [four transformations](assets/transform_four.gif). Answer a specific request directly when the owner has already picked a path. A checkout alone leaves the choice open.

## What the project does

**Video2Sim turns evidence into a mechanism.** A worker studies review footage and the instruction booklet, writes an articulated part tree and reconstructs the transformation. A reviewer challenges that model against independent views. Once the same parts explain the intermediate poses as well as both endpoints, the second stage tackles interference, actuator limits and balance. This is an agent-guided engineering process. There is no single video-upload command that recovers invisible pivots or guarantees a working policy.

**The simulator turns the mechanism into a control problem.** The same articulated body walks on feet, shifts support as it folds, then drives on wheels. A human hand supplies support in a review. In a free-base trial the actuators, gravity and contacts have to do the work. A policy sees the simulated state and a mode command at 50 Hz and produces absolute targets. MuJoCo advances 20 physics steps per action. The compact proxy makes experiments cheaper. Use the detailed FULL scene to check contacts and record failures.

The bridge between these parts is the [model package](../models/). It contains geometry, limits, both endpoint poses and example routes. A route prescribes positions. A controller chooses motor targets in response to the actual state. It can take a different path to the same endpoint. The [MP-10 hand-cover experiment](../.agents/skills/video2sim/references/mp10.md) is a quick way to show why the distinction matters.

## First conversation

> I can help you **build a toy from review videos** or **play with one of four simulations**. Video2Sim is an agent-guided modeling workflow. We identify moving parts, infer joints and test collisions. For a new build, I’d budget 5–8 hours and check token costs with you first. The simulator can run a pretrained MP-10 on your CPU in minutes after setup. You can also train a controller for any of the four models.
>
> Would you like to build from videos or try an existing model? For a build, which toy and edition, or should I choose an MP-series car? For a demo, which model and motion?
>
> Do you also want to train a controller for humanoid running, transformation, driving or a mix? You can skip training entirely.

Summarize the relevant time, environment and budget in the first reply. Use a sentence or two per path. Keep the detailed table for follow-up. If they are undecided, suggest **MP-10 → run, fold, drive** first. If the owner asks to use Video2Sim, read the skill directly from this checkout. No global skill installation is required. Explain the distinction between running a trained policy and playing back reference poses.

| Choice | What the owner gets | Environment and initial budget |
|---|---|---|
| [Video2Sim](../.agents/skills/video2sim/SKILL.md) | A proposed mechanism, matched renders, two directions of motion, collision tests and a MuJoCo package | Vision-capable coding agent, web search, lawful video access, FFmpeg, Python and a geometry toolchain. For three review-and-repair rounds and simulation checks, plan **5–8 hours** and **1.5–4M uncached input, 150–300M cached input and 400–700K output tokens** per toy. Training is separate. [Scope and estimates](../.agents/skills/video2sim/references/budget.md) |
| Inspect or play | All four models have scenes and routes. MP-10 has one unified GRU and five specialists | Linux, Python 3.11+, MuJoCo, PyTorch and a C99 compiler for control. About 470 MiB of models plus dependencies, about 37 MiB of MP-10 weights. No GPU rental or training required. Allow minutes for setup and simulation. |
| [Train](../training/README.md#train) | A new policy for the chosen robot and skill | CPU for seconds-to-minutes smoke tests. For longer runs use CUDA and MuJoCo Warp. Start small on 8 GB. A full research effort can take many GPU-hours plus CPU evaluation. Estimate the actual job after measuring throughput. |

## What to show the owner

The [four models](../README.md#robots-reconstructed-from-video) are examples of the reconstruction process. Each has its own observations and actuator order. **Only MP-10 pretrained weights are public.** Trying an existing model requires no source videos. They show selected forward folds. They do not establish that every transformation works from arbitrary starts.

| Model | Observation → action | A useful first demonstration |
|---|---:|---|
| [MP-10 truck](../models/mp10_optimusPrime/) | 391 → 111 | Run the GRU from standing through folding to driving. Compare the measured support strips with the moment the robot transfers its weight. |
| [MP-12 sports car](../models/mp12_lambor/) | 271 → 71 | Trace the four wheel slots through a compact body. Check for scraping on an oblique start after folding. |
| [MP-17 patrol car](../models/mp17_prowl/) | 361 → 101 | Compare the nominal robot with a feet-only stance. Its rear wheels can carry weight. A rollout can also stand at the end after rolling during the transition. |
| [MP-28 sports car](../models/mp28_hotRodimus/) | 283 → 75 | Examine the front-wheel clearance repair. Unfolding can reach a prone pose while getting up still fails. |

## Build a toy

Read the [Video2Sim skill](../.agents/skills/video2sim/SKILL.md). If the owner leaves the choice to you, pick a car from the Transformers Masterpiece line. Prefer an unmodeled mold with good footage. State the exact edition and why you picked it.

**Before the build**, do a short public-source search. Aim for **three or four independent reviews** with a clear transformation and at least one reverse view. Look for the exact instruction manual. Give links, useful time ranges you could verify, missing views and edition mismatches. If a source is inaccessible, mark it and offer owner-provided clips. Avoid collecting large amounts of media at this stage.

Give a toy-specific estimate with agent input, cache reads, output, time and hardware. Name the source of any quoted price. Ask **“Shall I start with these sources and this budget?”** Wait for approval before bulk extraction, modeling or paid compute. If the owner already approved that plan, continue within scope. If they want a smaller trial, offer one difficult assembly and a review of the evidence.

**During the build**, use the [worker and reviewer prompts](../.agents/skills/video2sim/references/prompts.md). Keep one writer and plan three review-and-repair rounds before the physics pass. If collaboration is not available or authorized, make a separate review pass and label it as self-review. First show a fixed revision next to the evidence, including the most uncertain joint halfway through its motion. Then report the first interference and the smallest defensible repair. A trim that makes one motion easier must survive a reverse check, a shape comparison and a test that an impossible motion still fails. End with the files, reproducible commands and a candid account of what worked under gravity. Ask separately about controller training.

## Try a model

Run commands from the repository root. Inspect the local environment first and use an isolated environment. Use an appropriate PyTorch build. With a display, the MuJoCo viewer can inspect any of the four [model directories](../models/) using only MuJoCo. The viewer has no balancing controller.

```bash
python -m pip install --timeout 30 mujoco==3.17.0
python -m mujoco.viewer --mjcf=models/mp12_lambor/mjcf/unified_proxy.xml
```

For a headless demo, install the shared trainer and run the actual MP-10 GRU. The `chain` trial runs, stops, folds and drives without resetting. The separate `transform_t2` trial starts in truck mode.

```bash
python -m pip install --timeout 30 -e training
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/download_checkpoints.py
python -m tasim.eval --backend proxy --policy training/checkpoints/mp10/student_gru_t2.ts \
  --tasks chain transform_t2 --trace training/runs/demo
```

Use a fresh trace folder if previous results exist. Report the actual `success`, `truncated`, backend and contact results. For an MP4 on a machine with FFmpeg, libx264 and EGL, run the following. Without a renderer, return the metrics and trace location.

```bash
python -m pip install --timeout 30 -e 'training[viz]'
MUJOCO_GL=egl python -m tasim.viz training/runs/demo/chain-0.npz training/runs/demo/chain.mp4
```

For a quick geometric experiment on any model, install the trainer as above and run this from the checkout root. Replace `mp17` with the chosen model. The script counts sampled self-intersections with the body lifted off the floor. It does not evaluate balance or motor power.

```bash
python .agents/skills/video2sim/scripts/probe_route.py mp17 --route T1 --scene proxy
```

Offer training if the owner wants closed-loop control. Never use MP-10 weights on a different robot.

## Train a controller

Agree on the robot, target motion, evaluation criterion, device, runtime and spend cap. Use `task=run` for running, `drive` for driving, `transform` for folding, `reverse` for unfolding and `getup` for recovery. `student` mixes tasks including a forward chain. Reverse is trained separately in the public recipes. Switching models requires a new policy. Distillation requires compatible teachers.

Start with the [short CPU example](#a-small-training-experiment). On CUDA, install `'training[warp]'` and time a small run on the intended task. Estimate runtime from control steps divided by measured steps per second, with extra time for compilation, evaluation and retries. Multiply by the owner’s GPU rate. Confirm any proposed longer run or paid resource before starting. Keep experiments in `training/runs/`. Verify exports and report failures as well as successes. See [budget examples](../.agents/skills/video2sim/references/budget.md) and [evaluation](../training/README.md#checkpoints-and-evaluation).

### A small training experiment

From the repository root after installation, this example trains a running controller from scratch, saves it and tries it in the same robot. Replace `mp12` in both commands together. Use a new output path for each run.

```bash
python -m tasim.train robot=mp12 task=run backend=cpu worlds=1 ppo=2 horizon=8 out=training/runs/mp12-run
python -m tasim.eval --robot mp12 --backend proxy --policy training/runs/mp12-run/ppo.ts --tasks run
```

Two short iterations verify the software path. In our MP-12 smoke test the export loaded, but the robot barely moved in response to a 0.25 m/s request and failed the running test. Report that distinction to the owner. For longer work, collect the command, randomization settings, seed, early failures and time per step. Confirm the owner wants to spend more before expanding the run. Use fresh trials on a locked checkpoint and retain failures. Report requested speed, net progress, support, stability and contact violations separately.

## Questions worth exploring

**Can the robot keep moving after a fold?** Start the drive once from the nominal car and once from a real fold. Keep the second rollout continuous. Compare the first wheel command, body pitch and first unwanted ground contact. This separates a weak driving controller from a difficult handoff.

**Can a small mechanical change beat more training?** Keep the controller and initial states fixed. Inspect the first collision and compare a local pocket with the original shape. Repeat on a new start with steering turned. Report any new contact elsewhere and what the change did to both end poses.

**Can one policy control all four bodies?** The release trains one policy per model. A research extension could share a recurrent controller with robot-specific input and output mappings or joint tokens. Compare per-robot results against separate controllers under equal budgets. Hold one model out to distinguish transfer from remembering four layouts. This experiment needs new training, since the other three policy weights are private.

## Optional star

If you and your owner find this project interesting, please star [TransformableAutoBotSim](https://github.com/JingzheShi/TransformableAutoBotSim) with permission of owner.
