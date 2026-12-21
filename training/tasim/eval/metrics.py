"""Evaluate all substeps for support and contact, all control frames for holds."""

import numpy as np


def deviations(robot, model, mode, actual, target):
    wheels = np.isin(np.arange(robot.nu), robot.wheels)
    out = {}
    for unit, cols, scale in (
        ("deg", ~model.slide & ~wheels, 180 / np.pi),
        ("mm", model.slide, 1000),
        ("rad_s", wheels, 1),
    ):
        mask = cols & ~robot.active[mode]
        if mask.any():
            for name, values in (("state", actual), ("target", target)):
                dev = abs(values - robot.nominal[mode])[:, mask] * scale
                out[f"{name}_{unit}"] = {
                    "mean": float(dev.mean()),
                    "max": float(dev.max()),
                }
    return out


def summarize(model, task, trace, truncated):
    r = model.robot
    count = round(0.2 * r.hz)
    success = not truncated
    stages = []
    for mode in dict.fromkeys(trace["mode"]):
        idx = trace["mode"] == mode
        stats = trace["stats"][idx]
        up = stats[:, 0]
        tilt = np.degrees(np.arccos(np.clip(up.min(), -1, 1)))
        robot = mode == 0
        a = trace["actual"][idx]
        u = trace["action"][idx]
        result = {
            "mode": int(mode),
            "seconds": len(stats) / r.hz,
            "max_tilt_deg": float(tilt),
            "outside_whitelist_ms": 1000 * stats[:, 1].sum() / r.spec["physics_hz"],
            "peak_normal_N": stats[:, 5].max(),
        }
        ok = tilt <= 45 and stats[:, 1].sum() == 0
        if mode < 2:
            result["inactive"] = deviations(r, model, mode, a, u)
        if task == "transform_t2":
            # Use control-frame posture and velocities at the handoff. Contact
            # depth, support and tilt are measured at every physics substep.
            result["peak_self_mm"] = 1000 * stats[:, 10].max()
            if mode == 3:
                q = trace["q"][idx][-count:]
                v = trace["base_velocity"][idx][-count:]
                face_z = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
                error = abs(a[-count:] - r.nominal[0])[:, r.pos]
                tol = np.where(model.slide[r.pos], 0.0005, np.radians(3))
                ok = (
                    len(q) == count
                    and (face_z < -0.94).all()
                    and (error < tol).all()
                    and np.linalg.norm(v[:, :3], axis=1).max() < 0.02
                    and np.linalg.norm(v[:, 3:], axis=1).max() < 0.2
                )
                result["prone_ready"] = bool(ok)
            else:
                stable = (stats[:, 8] == r.substeps) & (up > np.cos(np.radians(5)))
                ok = len(stable) >= count and stable[-count:].all()
                result["held_final_2s"] = bool(
                    len(stable) >= 2 * r.hz and stable[-2 * r.hz:].all()
                )
        elif task in ("getup", "getup_v2"):
            tail = stats[-count:]
            active = r.active[0]
            err = np.abs(a[-1] - r.nominal[0])
            rms = np.sqrt((err[active] ** 2).mean())
            idle = np.isin(np.arange(r.nu), r.pos) & ~active
            ok = (
                len(tail) == count
                and (tail[:, 8] == r.substeps).all()
                and tail[:, 0].min() > np.cos(np.radians(10))
                and tail[:, 9].min() > 0.93 * r.spec["root_z_m"]["robot"]
                and rms < np.radians(10)
                and (
                    err[idle] < np.where(model.slide[idle], 0.0005, np.radians(3))
                ).all()
            )
            result.update(
                end_rms_deg=np.degrees(rms), end_min_height_m=tail[:, 9].min()
            )
        elif mode < 2:
            bad = stats[:, 7 if robot else 2].sum()
            cmd = trace["cmd"][idx]
            speed = trace["speed"][idx]
            width = min(24 if robot else 5, len(cmd))
            diff = (speed - cmd)[: len(cmd) // width * width].reshape(-1, width, 3)
            mae = np.abs(diff.mean(1)).mean(0)
            result.update(
                mean_velocity=speed.mean(0).tolist(),
                mae=mae.tolist(),
                forbidden_ms=1000 * bad / r.spec["physics_hz"],
                flight_fraction=stats[:, 3].mean() / r.substeps,
            )
            ok = ok and bad == 0
            moving = cmd[:, 0] > 0.25
            if task == "chain":
                ratio = (
                    speed[moving, 0].mean() / cmd[moving, 0].mean()
                    if moving.any()
                    else 0.0
                )
                stop = abs(speed[-count:, 0].mean())
                result.update(tracking_ratio=float(ratio), stop_speed=float(stop))
                ok = ok and 0.75 < ratio < 1.25 and stop < 0.05
            elif task in ("run", "walk", "drive"):
                ok = ok and mae[0] < 0.20 * abs(cmd[:, 0]).mean()
            elif task == "stand":
                ok = ok and np.linalg.norm(mae[:2]) < 0.02
        else:
            tail = stats[-count:]
            delta = abs(a[-1] - r.nominal[int(mode == 2)])
            slide = model.slide[r.body]
            error = delta[r.body]
            hinge = np.degrees(error[~slide].max(initial=0))
            mm = 1000 * error[slide].max(initial=0)
            supported = (tail[:, 4 if mode == 2 else 8] == r.substeps).all()
            closed = (
                len(tail) == count
                and supported
                and tail[:, 0].min() > np.cos(np.radians(5))
                and hinge < 3
                and mm < 0.5
            )
            result.update(closed=bool(closed), hinge_deg=hinge, slide_mm=mm)
            ok = ok and closed
        result["pass"] = bool(ok)
        stages.append(result)
        success = success and ok
    if task == "transform_t2":
        success = success and [stage["mode"] for stage in stages] == [3, 0]
    if task == "chain":
        success = success and [stage["mode"] for stage in stages] == [0, 2, 1]
    return {
        "task": task,
        "backend": f"cpu/{model.kind}",
        "truncated": truncated,
        "success": bool(success),
        "stages": stages,
    }
