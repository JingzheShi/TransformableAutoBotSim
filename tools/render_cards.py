"""Render both 520 px card views with Mesa software EGL on Linux.

Install the training viz extra and run `python tools/render_cards.py mp28`.
Omit the model names to regenerate all four pairs in sequence.
"""

import argparse
import ctypes
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ.setdefault("LP_NUM_THREADS", "1")
os.environ.setdefault(
    "__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
)

import mujoco as mj
import numpy as np
from mujoco.egl import egl_ext as egl
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from tasim.robots import Robot

SIZE = 520


def select_software_device():
    # Mesa also enumerates hardware devices. Their indices vary across hosts.
    query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
        egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    )
    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        if b"EGL_MESA_device_software" in query(device, egl.EGL_EXTENSIONS).split():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
            return
    raise RuntimeError("Install Mesa EGL with the software rasterizer (llvmpipe).")


def studio(robot):
    path = robot.asset("proxy")
    scene = ET.parse(path)
    scene.find("compiler").set("meshdir", str(path.parent))
    original = robot.name == "mp10"
    sky = ".947 .959 .979"
    ET.SubElement(
        scene.find("asset"), "texture", type="skybox", builtin="flat",
        width="64", height="64", rgb1=sky, rgb2=sky,
    )
    world = scene.find("worldbody")
    world.find("geom").set("rgba", ".93 .947 .966 1" if original else ".78 .796 .812 1")
    ET.SubElement(
        world, "light", type="directional", pos="-.45 -.48 .86",
        dir=".48 .47 -1" if original else ".14 .13 -1",
        diffuse=".56 .54 .52" if original else ".35 .34 .32",
        specular=".34 .34 .34", castshadow="true",
    )
    ET.SubElement(
        world, "light", type="directional", pos=".53 .8 .67", dir="-.53 -.8 -.67",
        diffuse=".32 .36 .42" if original else ".27 .3 .36",
        specular=".35 .37 .4", castshadow="false",
    )
    model = mj.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
    vis = model.vis
    vis.headlight.ambient[:] = 0.53 if original else 0.61
    vis.headlight.diffuse[:] = 0.30
    vis.headlight.specular[:] = 0.22
    vis.quality.shadowsize = 1024
    vis.map.shadowscale = 0.68
    vis.map.shadowclip = 1.4 if original else 2.1
    vis.global_.fovy = 28
    vis.global_.offwidth = vis.global_.offheight = SIZE
    vis.rgba.fog[:] = [0.947, 0.959, 0.979, 1]
    vis.map.fogstart = 2.8 if original else 0.78 / model.stat.extent
    vis.map.fogend = 5.2 if original else 1.05 / model.stat.extent
    return model


def frame_camera(model, data, name, vehicle):
    # Frame visible meshes in world coordinates, excluding floor and collision hulls.
    vertices = []
    for i in np.flatnonzero(model.geom_group == 2):
        mesh = model.geom_dataid[i]
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        vertices.append(points @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
    points = np.concatenate(vertices)
    low, high = points.min(axis=0), points.max(axis=0)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = (low + high) / 2
    extent = max(high - low)
    if name == "mp10":
        view = (135, -21, 0.53) if vehicle else (127, -11, 0.60)
    elif vehicle:
        view = (131, -20, 2.53 * extent)
    elif name == "mp12":
        view = (119, -24, 2.54 * extent)  # See over the raised hood.
    else:
        view = (123, -10, 2.53 * extent)
    camera.azimuth, camera.elevation, camera.distance = view
    return camera


def render_cards(robot, output):
    output.mkdir(exist_ok=True, parents=True)
    model = studio(robot)
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    with mj.Renderer(model, SIZE, SIZE, max_geom=model.ngeom) as renderer:
        for index, mode in enumerate(("robot", "truck")):
            data.qpos[:] = model.qpos0
            data.qpos[2] = robot.spec["root_z_m"][mode]
            data.qpos[3:7] = robot.spec["base_quat_wxyz"][mode]
            data.qpos[addresses[robot.pos]] = robot.nominal[index, robot.pos]
            mj.mj_fwdPosition(model, data)
            camera = frame_camera(model, data, robot.name, mode == "truck")
            renderer.update_scene(data, camera, scene_option=options)
            label = "vehicle" if mode == "truck" else "robot"
            path = output / f"{label}_three_quarter.png"
            Image.fromarray(renderer.render()).save(path)
            print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robots", nargs="*", default=["mp10", "mp12", "mp17", "mp28"])
    select_software_device()
    for name in parser.parse_args().robots:
        robot = Robot(name)
        render_cards(robot, robot.root / "renders")
