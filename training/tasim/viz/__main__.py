"""Render a flat-ground evaluation trace with measured support strips."""

import argparse
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tasim.robots import Robot
from tasim.viz import scene

WIDTH, HEIGHT = 960, 540


def overlay(image, trace, i, hz):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    mode = ["Robot", "Drive", "To truck", "To robot"][trace["mode"][i]]
    if str(trace.get("task")) in ("getup_v2", "transform_t2"):
        mode = "Unfold" if trace["mode"][i] == 3 else "Get up"
    label = f"{trace['backend']}   /   {mode}     {(i + 1) / hz:.2f} s"
    draw.rounded_rectangle((16, 16, 352, 55), radius=10, fill="white")
    draw.text((28, 25), label, fill="#17293F", font=font)
    draw.rounded_rectangle(
        (16, HEIGHT - 112, WIDTH - 16, HEIGHT - 12), radius=12, fill="white"
    )
    forces = trace["normal"][max(0, i - 2 * hz + 1) : i + 1]
    for j, (name, values, color) in enumerate(
        [
            ("Right foot", forces[:, 0], "#097C8B"),
            ("Left foot", forces[:, 1], "#15859D"),
            ("Tyres", forces[:, 2:-2].sum(1), "#2859AF"),
            ("Hands", forces[:, -2], "#B8621F"),
        ]
    ):
        y = HEIGHT - 104 + j * 22
        draw.text((28, y - 2), name, fill="#17293F", font=font)
        draw.rectangle((140, y, 920, y + 14), fill="#E8EFF7")
        for k, v in enumerate(values[::-1]):
            if v > 0:
                x = 920 - 780 * k / (2 * hz)
                draw.rectangle((x - 780 / (2 * hz), y, x, y + 14), fill=color)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--assets")
    args = p.parse_args()
    with np.load(args.trace) as data:
        trace = dict(data)
    r = Robot(str(trace["robot"]), args.assets)
    m = scene(r, WIDTH, HEIGHT)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth = 140
    cam.elevation = -14
    cam.distance = 4.8 * r.spec["root_z_m"]["robot"]
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(r.hz),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with (
        mj.Renderer(m, height=HEIGHT, width=WIDTH, max_geom=m.ngeom) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as video,
    ):
        for i, q in enumerate(trace["q"]):
            d.qpos[:] = q
            mj.mj_fwdPosition(m, d)
            center = (d.xpos[1:].min(0) + d.xpos[1:].max(0)) / 2
            center[2] -= 0.035
            cam.lookat[:] = center
            d.light_xpos[0] = cam.lookat + [0.25, -0.25, 0.5]
            renderer.update_scene(d, camera=cam)
            image = Image.fromarray(renderer.render())
            overlay(image, trace, i, r.hz)
            video.stdin.write(image.tobytes())
    if video.returncode:
        raise subprocess.CalledProcessError(video.returncode, command)


if __name__ == "__main__":
    main()
