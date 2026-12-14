"""Screen the fixed blue descent against a standing PET envelope on the Mac."""
import numpy as np

from rule_sort import HOME, GRIP, auto, camera_point, placement_poses
from sim.camera_layout import links


def blue_interference(plan):
    rim = plan["objects"].get("plastic",plan.get("pet_obstacle"))
    if rim is None or "paper" not in plan["routes"][0]["order"]:
        return None
    # Field estimates in mm. The full-radius cylinder overestimates the neck.
    axes = [camera_point(rim, 14.35 + height, plan["camera_override"])
            for height in (64, 68, 80)]
    arm = auto.JawClampedArm()
    end = placement_poses("paper", GRIP["paper"], blue_right=plan.get("blue_right") is True)[0]
    start = [end[0], *HOME[1:5], end[5]]
    radius=40 if "pet_obstacle" in plan else 26
    for pose in np.linspace(start, end, 130):
        for name, mesh in links(arm, pose):
            for axis in axes:
                band = mesh[(mesh[:, 2] >= 14.35) & (mesh[:, 2] <= axis[2])]
                if len(band) and np.any(np.sum((band[:, :2] - axis[:2])**2, axis=1) <= radius**2):
                    return name
    return None


def choose_blue(plan):
    """Choose only a previously reviewed pose. Do not modify the input plan."""
    first = blue_interference(plan)
    if not first:
        return plan, {}
    blocked = {86: first}
    if plan.get("blue_right"):
        return None, {83: first}
    alternate = dict(plan, blue_right=True)
    second = blue_interference(alternate)
    if second:
        blocked[83] = second
        return None, blocked
    return alternate, blocked
