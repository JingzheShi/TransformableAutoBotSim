"""Studio lighting for pose replays. Physics is already recorded."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


def scene(robot, width, height):
    path = robot.asset("proxy")
    scene = ET.parse(path)
    compiler = scene.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(scene.getroot(), "compiler")
    compiler.set("meshdir", str((path.parent / compiler.get("meshdir", ".")).resolve()))
    asset = scene.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="studio",
        type="skybox",
        builtin="flat",
        rgb1=".89 .93 .97",
        width="128",
        height="128",
    )
    ET.SubElement(
        asset,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        rgb1=".94 .955 .97",
        rgb2=".81 .855 .895",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="grid",
        texture="tiles",
        texrepeat="6 6",
        texuniform="true",
        reflectance="0",
        specular=".01",
    )
    world = scene.find("worldbody")
    floor = world.find("geom")
    floor.attrib.pop("rgba", None)
    floor.set("material", "grid")
    ET.SubElement(
        world,
        "light",
        type="spot",
        cutoff="53",
        attenuation="1 0 0",
        pos=".25 -.25 .5",
        dir="-.35 .3 -1",
        diffuse=".28 .28 .28",
        specular=".06 .06 .06",
        castshadow="true",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    m.vis.global_.fovy = 39
    m.vis.map.shadowclip = 2.5
    m.vis.headlight.ambient[:] = 0.65
    m.vis.headlight.diffuse[:] = 0.34
    m.vis.headlight.specular[:] = 0.11
    m.vis.rgba.haze[:] = [0.91, 0.94, 0.98, 1]
    if robot.name == "mp17":
        # Only MP-17 stores its paint in linear RGB. Convert it to the display
        # RGB used by the other MJCF files before applying the same lighting.
        ids = m.geom_group == 2
        rgb = m.geom_rgba[ids, :3]
        m.geom_rgba[ids, :3] = np.where(
            rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055
        )
    return m
