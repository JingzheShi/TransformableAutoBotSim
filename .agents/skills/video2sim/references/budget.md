# Estimating a build before starting

Ask how the owner is billed and what they want to receive. A mechanism feasibility study, a reusable simulation asset and a trained controller require different budgets. Give a range, what it covers and a stop condition. Include both reviewer and worker usage.

## Planning range for one new toy

Allow **5–8 hours** and **1.5–4M uncached input, 150–300M cached input and 400–700K output tokens** for a new reconstruction. This covers the initial worker build, three review-and-repair rounds and the simulation pass. Budget controller training separately.

These are planning ranges. The historical builds below had two scheduled reviews, with additional revisions and simulation work outside the recorded window. The third round brings a regression check into the default workflow. Image inputs are reflected in the historical input totals. Cache reuse varies by provider and session, so adjust the estimate if the owner expects fewer cache hits.

For a smaller budget, offer one assembly, two views, a motion hypothesis and one failure test first. Estimate the remaining work using the measured cost of that pilot.

## What prior runs cost

The following are rounded agent usage counters from three earlier build threads with two separate visual reviews apiece. Stage 1 includes an initial worker pass, both reviews and both repair passes. The second table includes subsequent work through a physics export. The original runs also built evaluation tooling and had prepared inputs. Reusing a mold can save work. Searching for usable views from scratch can add time. These numbers are examples for scoping.

| Stage 1 | Uncached input | Cached input | Output | Active time |
|---|---:|---:|---:|---:|
| MP-10 | 1.317M | 97.495M | 250k | 98 min |
| MP-12 | 1.167M | 87.037M | 236k | 93 min |
| MP-28 | 1.251M | 70.071M | 241k | 103 min |

| Through physics export, cumulative | Uncached input | Cached input | Output | Approximate active time |
|---|---:|---:|---:|---|
| MP-10 | 1.770M | 129.813M | 308k | About 2½ hours |
| MP-12 | 1.727M | 147.496M | 337k | About 3 hours |
| MP-28 | 1.735M | 113.292M | 293k | About 3 hours |

Counts use the final cumulative worker usage for the indicated stage plus each independent reviewer once. Uncached input is reported input minus cache reads. Do not add the two tables together. Repeated context reads account for most of the cached traffic. These are billed-token categories where the provider bills that way, not context-window sizes. The MP-28 thread resumed after an interruption. Some preparation, retries and follow-up repairs occurred outside the measured stages. Times are rounded planning figures excluding queues and overnight gaps. The physics export preceded additional work on powered wheels, validation and training.

## Turn counters into a quote

Use the owner’s current rates for their actual model and plan. For rates per million tokens, the MP-10 historical example costs approximately `1.770 × input_rate + 129.813 × cache_read_rate + 0.308 × output_rate`. Add separately billed cache writes, image or video processing, hosting and tool charges where applicable. If cache hits are unknown, show a lower-cache scenario. Under a subscription, discuss quota and elapsed time. When prices are unavailable, provide counters and ask for a token or time cap instead of quoting a dollar figure.

Report something the owner can approve, for example “I found three usable reviews and a partial manual. I propose one forearm study first. I will stop at the agreed time or token cap, show the missing views and confirm before building the full body. Is that scope acceptable?”

## Environment and controller costs

The source pass needs web access and an agent that can inspect images. FFmpeg and FFprobe work on local media. Python, NumPy and a geometry authoring tool are enough to begin fitting. The original team also used procedural Three.js, mesh intersection tools and scripted renders. Blender or another generator can produce the same local-frame contract. Match the [public package layout](model-and-code.md#write-a-simulation-package) rather than copying a private toolchain.

The public simulator uses Linux, Python 3.11+, MuJoCo 3.17, PyTorch and a C99 compiler. A CPU is enough for a geometric check, an MP-10 rollout or a training smoke test. Rendering needs a graphics backend and, for MP4, FFmpeg with libx264. Model inference and physics do not make language-model calls. Account for agent time separately.

For training on CUDA, use the [Warp environment and memory suggestions](../../../../training/README.md#train). Time a short run after compilation on the intended robot, world count and task. Estimate control frames as `worlds × horizon × iterations` and divide by measured control frames per second. For example, 32 worlds × 48 frames × 650 iterations is 998,400 control frames. At a hypothetical 500 frames/s that is about 33 minutes, before compilation, checkpoints, testing or retries. Time imitation and PPO separately if their speeds differ. Multiply measured GPU-hours by the local hourly rate.

For scale, one research MP-28 run took about 21 minutes through behavior cloning, a teacher-label pass and two PPO updates on an RTX 4060 Ti with existing teachers. The complete controller projects included teacher development, failed attempts and paired CPU checks over many hours. The short public example tests training and export. It does not reproduce a published score in two iterations.
