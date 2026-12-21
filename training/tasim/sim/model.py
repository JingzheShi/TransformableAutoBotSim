"""Compile a collision model and bind its joint and ground contact indices."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


class Model:
    def __init__(self, robot, kind="proxy", scene="flat", angle=0, visual=False):
        self.robot, self.kind = robot, kind
        path = robot.asset(kind)
        tree = ET.parse(path)
        compiler = tree.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(tree.getroot(), "compiler")
        compiler.set(
            "meshdir", str((path.parent / compiler.get("meshdir", ".")).resolve())
        )
        if not visual:
            compiler.set("discardvisual", "true")
        if kind == "full" and tree.find("size") is None:
            ET.SubElement(tree.getroot(), "size", memory="128M")
        floor = tree.find("worldbody/geom")
        if scene == "rough":
            terrain = ET.parse(robot.asset("terrain"))
            field = terrain.find("asset/hfield")
            field.attrib.pop("elevation", None)
            field.attrib.update(nrow="321", ncol="89", size="1.1 4 .01 .02")
            tree.find("asset").append(field)
            floor.attrib.clear()
            floor.attrib.update(terrain.find("worldbody/geom").attrib, pos="0 -3.6 0")
        if scene == "slope":
            floor.set("euler", f"{-np.radians(angle)} 0 0")
        self.m = m = mj.MjModel.from_xml_string(
            ET.tostring(tree.getroot(), encoding="unicode")
        )
        if (
            [m.actuator(i).name for i in range(m.nu)] != robot.names
            or m.opt.timestep != 1 / robot.spec["physics_hz"]
            or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            or m.geom_bodyid[0] != 0
            or m.geom_bodyid[1] == 0
        ):
            raise ValueError(
                f"{path} needs the specified actuator order, timestep, free base and one ground geom"
            )
        cfg = robot.spec["motors"]
        m.actuator_ctrlrange[robot.wheels] = [-cfg["wheel_rad_s"], cfg["wheel_rad_s"]]
        m.actuator_forcerange[robot.wheels] = [-cfg["wheel_nm"], cfg["wheel_nm"]]
        j = m.actuator_trnid[:, 0]
        self.qid = m.jnt_qposadr[j]
        self.vid = m.jnt_dofadr[j]
        self.slide = m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE
        self.rate = np.where(self.slide, cfg["slide_m_s"], cfg["hinge_rad_s"]).astype(
            float
        )
        self.rate[robot.steer + robot.wheels] = 0  # Direct XML servos
        self.slew = cfg["slew_fraction"] * m.opt.timestep
        self.peak = m.actuator_forcerange[:, 1].copy()
        contacts = robot.spec["contacts"]
        self.hand = 2 + len(robot.wheels)
        self.labels = np.full(m.ngeom, self.hand + 1, "i")
        for i in range(1, m.nbody):
            name = m.body(i).name
            if name.startswith(tuple(contacts["feet"])):
                self.labels[m.geom_bodyid == i] = int(
                    name.endswith(contacts["left_suffix"])
                )
            elif name.startswith(tuple(contacts["hands"])):
                self.labels[m.geom_bodyid == i] = self.hand
        for i, k in enumerate(robot.wheels):
            self.labels[m.geom_bodyid == m.jnt_bodyid[j[k]]] = i + 2

    def recovery_starts(self):
        """Place each lying orientation just clear of the actual collision hull."""
        d = mj.MjData(self.m)
        d.qpos[self.qid] = self.robot.nominal[0]
        starts = []
        for quat in self.robot.spec["recovery_quat_wxyz"]:
            d.qpos[3:7] = quat
            mj.mju_normalize4(d.qpos[3:7])
            d.qpos[2] = 0
            mj.mj_fwdPosition(self.m, d)
            ground = (d.contact.geom == 0).any(axis=1)
            depth = -d.contact.dist[ground].min()
            starts.append(np.r_[depth + 0.0005, d.qpos[3:7]])
        return np.asarray(starts)
