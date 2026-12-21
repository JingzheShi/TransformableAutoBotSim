# Third-party software

The [repository code license](../LICENSE) covers the training code. The
[model license](../LICENSE-MODELS.md) covers the simulation assets. The
dependencies below are installed separately and retain their own terms.
We found no conflict with using these dependencies for noncommercial research
in this source-only distribution.

## Direct dependencies and tools

| Software | Purpose | Upstream license |
|---|---|---|
| [CPython](https://docs.python.org/3/license.html) | Interpreter and standard library | PSF-2.0 |
| [setuptools](https://github.com/pypa/setuptools/blob/main/LICENSE) | Build package | MIT |
| [pip](https://github.com/pypa/pip/blob/main/LICENSE.txt) | Installation | MIT |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | Arrays, metrics and routes | BSD-3-Clause. The tested NumPy wheel also declares 0BSD, MIT, Zlib and CC0-1.0 |
| [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) | Optional historical get-up initial rotations | BSD-3-Clause |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Learning and TorchScript | BSD-3-Clause, with component notices |
| [MuJoCo](https://github.com/google-deepmind/mujoco/blob/main/LICENSE) | CPU physics and rendering | Apache-2.0 |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp/blob/main/LICENSE) | Optional batched physics | Apache-2.0 |
| [Warp](https://github.com/NVIDIA/warp/blob/main/LICENSE.md) | Optional GPU kernels | Apache-2.0 |
| [Pillow](https://pillow.readthedocs.io/en/stable/about/license.html) | Optional video overlays | MIT-CMU (HPND in earlier releases) |
| [Weights & Biases SDK](https://github.com/wandb/wandb/blob/main/LICENSE) | Optional experiment logging | MIT. Hosted service terms are separate |
| [GCC](https://gcc.gnu.org/onlinedocs/gcc/Copying.html) | Example system C99 compiler for the CPU loop | GPL-3.0-or-later, with the [GCC runtime exception](https://www.gnu.org/licenses/gcc-exception-3.1.html) where applicable |
| [FFmpeg](https://ffmpeg.org/legal.html) with [x264](https://www.videolan.org/developers/x264.html) | Optional command-line MP4 encoder | FFmpeg defaults to LGPL-2.1-or-later. Enabling the GPL x264 encoder makes that build GPL |
| [NVIDIA CUDA](https://docs.nvidia.com/cuda/eula/index.html) | Optional GPU runtime and driver | NVIDIA terms, version and component dependent |

The Python dependencies are declared in [pyproject.toml](pyproject.toml).
The table describes the programs this package calls directly. Platform
libraries, OpenGL/EGL drivers and transitive packages depend on the chosen
installation. Consult the notices in the installed wheels and system packages
before redistributing a runtime or container. No dependency libraries, compiler,
drivers or encoder binaries are bundled here. The renderer pipes raw RGB to an
external FFmpeg process. The simulation loop compiles locally against the
installed MuJoCo headers and shared library.

The clipped PPO, sequence optimization and imitation routines are implemented
in this repository. Neither rsl_rl nor mjlab is imported or vendored.
