"""Render four measured robot-to-vehicle traces side by side.

Run python tools/render_hero.py TRACES with mp10.npz, mp12.npz, mp17.npz
and mp28.npz. Each file contains q, a T × nq array of MuJoCo poses for
the folding segment, recorded at 50 Hz in model order. Requires the viz extra, SciPy,
Mesa EGL, DejaVu Sans Bold, FFmpeg and Gifsicle.
"""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# render_cards selects Mesa EGL before MuJoCo loads.
from render_cards import select_software_device

# isort: split

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from tasim.robots import Robot
from tasim.viz import scene

WIDTH, HEIGHT = 520, 390
TRACE_HZ = 50
STRIDE = 4  # One GIF frame per 80 ms of simulation time.
VIEWS = {"mp10": (56, 40), "mp12": (119, 140), "mp17": (123, 135), "mp28": (125, 132)}
OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "transform_four.gif"


def cameras(m, d, q, start, end):
    # Keep the front three-quarter view through the waist turns.
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y))
    yaw = np.degrees(np.unwrap(yaw))
    azimuth = end + gaussian_filter1d(yaw, 16, mode="nearest")
    # Start facing the chest, then follow the turning chassis.
    t = np.clip(np.arange(len(q)) / 40, 0, 1)
    azimuth += (start + yaw[0] - azimuth[0]) * (1 - t) ** 2 * (1 + 2 * t)
    elevation = -17
    ids = np.flatnonzero((m.geom_group == 2) & (m.geom_rgba[:, 3] > 0))
    boxes = m.geom_aabb[ids]
    signs = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    corners = boxes[:, None, :3] + signs * boxes[:, None, 3:]
    # Fit all eight corners of each moving mesh box inside the camera frustum.
    slopes = np.tan(np.radians(m.vis.global_.fovy / 2)) * np.array([WIDTH / HEIGHT, 1]) * 0.83
    targets, planes = [], []
    for pose, angle in zip(q, azimuth):
        d.qpos[:] = pose
        mj.mj_fwdPosition(m, d)
        rot = d.geom_xmat[ids].reshape(-1, 3, 3)
        xyz = corners @ rot.transpose(0, 2, 1) + d.geom_xpos[ids, None, :]
        az, el = np.radians([angle, elevation])
        forward = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        right = np.array([np.sin(az), -np.cos(az), 0])
        axes = np.array([right, np.cross(right, forward), forward])
        points = xyz.reshape(-1, 3) @ axes.T
        # Each side constrains distance by +/- lateral / slope - depth.
        normals = np.vstack((axes[:2] / slopes[:, None], -axes[:2] / slopes[:, None])) - forward
        limits = (xyz.reshape(-1, 3) @ normals.T).max(0)
        center = (points.min(0) + points.max(0)) / 2
        center[:2] = (limits[:2] - limits[2:]) * slopes / 2
        targets.append(center @ axes)
        planes.append((normals, limits))

    # Smooth the centre without clipping the fast-moving limbs.
    padded = np.pad(targets, ((12, 12), (0, 0)), mode="reflect", reflect_type="odd")
    targets = gaussian_filter1d(padded, 3, axis=0)[12:-12]
    required = np.array([(b - a @ target).max() for (a, b), target in zip(planes, targets)])
    # Ease out ahead of quick falls so that smoothing cannot crop an extremity.
    distance = np.maximum(required, gaussian_filter1d(maximum_filter1d(required, 9), 5))
    return zip(targets, distance, azimuth)


def render(q, name, angles):
    m = scene(Robot(name), WIDTH, HEIGHT)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    with mj.Renderer(m, HEIGHT, WIDTH, max_geom=m.ngeom) as renderer:
        for pose, (target, distance, azimuth) in zip(q, cameras(m, d, q, *angles)):
            d.qpos[:] = pose
            mj.mj_fwdPosition(m, d)
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = target, distance, azimuth, -17
            d.light_xpos[0] = cam.lookat + [0.25, -0.25, 0.5]
            renderer.update_scene(d, cam)
            yield Image.fromarray(renderer.render())


def compose(traces):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    grid = []
    for slot, (name, angles) in enumerate(VIEWS.items()):
        print(f"Rendering {name}", flush=True)
        offset = (slot % 2 * 401, slot // 2 * 301)
        with np.load(traces / f"{name}.npz") as trace:
            poses = trace["q"]
        # Keep a common clock. Hold the last pose of each shorter recording.
        q = np.concatenate((poses[::STRIDE], poses[-1:]))
        for i, image in enumerate(render(q, name, angles)):
            if i == len(grid):
                grid.append(grid[-1].copy() if grid else Image.new("RGB", (800, 600), "white"))
            tile = image.resize((399, 299), Image.Resampling.LANCZOS)
            label = ImageDraw.Draw(tile)
            label.rounded_rectangle((12, 12, 92, 40), radius=6, fill="#f7fafc")
            label.text((52, 26), f"MP-{name[2:]}", fill="#182f45", font=font, anchor="mm")
            grid[i].paste(tile, offset)
        for frame in grid[len(q) :]:
            frame.paste(tile, offset)
    return grid


def encode(grid, path):
    # Hold both endpoints and share one palette so colors stay stable.
    filters = "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-filter_complex_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "800x600",
        "-r",
        str(TRACE_HZ / STRIDE),
        "-i",
        "-",
        "-filter_complex",
        filters,
        "-loop",
        "0",
        "-final_delay",
        "135",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg:
        first = grid[0].tobytes()
        ffmpeg.stdin.write(first * 8)
        for frame in grid[1:]:
            ffmpeg.stdin.write(frame.tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise subprocess.CalledProcessError(ffmpeg.returncode, cmd)


if __name__ == "__main__":
    select_software_device()
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / "studio.gif"
        encode(compose(Path(sys.argv[1])), raw)
        subprocess.run(["gifsicle", "-O2", "--lossy=30", raw, "-o", OUTPUT], check=True)
