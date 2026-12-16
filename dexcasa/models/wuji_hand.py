"""Wuji right hand (20-DoF) as a robosuite ``GripperModel``.

The upstream MJCF (``third_party/wuji-description/hand/body-with-soft/mjcf/right_simplified.xml``,
the simplified-collision variant) is not modified. Instead, :func:`build_wuji_gripper_xml`
generates a robosuite-conformant wrapper XML at import/construction time:

* inlines Wuji's global joint defaults (robosuite discards the ``<default>`` block on merge),
* rewrites mesh paths to absolute paths,
* strips the ``right_`` name prefix (robosuite adds its own ``gripper0_right_`` prefix),
* names every collision geom and remaps contype/conaffinity to robosuite's default group
  (Wuji's ``2/2`` finger geoms would never touch world geoms), reproducing Wuji's suppressed
  collision pairs with explicit ``<contact><exclude>`` entries,
* wraps the hand in a ``mount`` root body (the wrist adapter) with the ``ft_frame`` site, the
  ``eef`` body + sites, and force/torque sensors that robosuite expects.

"""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from robosuite.models.grippers import register_gripper
from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import MUJOCO_NAMED_ATTRIBUTES

REPO_ROOT = Path(__file__).resolve().parents[2]
WUJI_ROOT = Path(os.environ.get("WUJI_DESCRIPTION_DIR", REPO_ROOT / "third_party" / "wuji-description")).expanduser().resolve()
WUJI_RIGHT_XML = WUJI_ROOT / "hand" / "body-with-soft" / "mjcf" / "right_simplified.xml"

# ----------------------------------------------------------------------------------------
# Wrist mount geometry (simulation dimensions in metres)
# ----------------------------------------------------------------------------------------
# Wuji "Direct Adapter" (hand/attachment/step/wuji-hand&Direct-Adapter-assembled-v1.pdf):
# ISO 9409-1-50-4-M6 arm side (Ø50 PCD, Ø31.5 pilot — the UR5e tool flange), Ø60 body,
# overall height 26 ±0.1 mm from arm flange face to hand mounting face.
ADAPTER_HEIGHT = 0.026
ADAPTER_RADIUS = 0.030
# The palm mesh (right_palm_link.STL) extends 9.0 mm below the palm root frame along -z;
# that face is taken as the hand's mounting face. Derived from the mesh bounding box,
# not from a Wuji document.
PALM_BASE_OFFSET = 0.009
# Palm root frame in the UR5e `right_hand` (flange) frame. Flange +z points out of the
# flange; Wuji palm +z points from the wrist toward the fingers, so no rotation is needed
# for the axial alignment.
HAND_MOUNT_POS = (0.0, 0.0, ADAPTER_HEIGHT + PALM_BASE_OFFSET)
# The yaw about the flange axis (which way the palm faces relative to the UR5e
# wrist / eye-in-hand camera) is not specified by the drawings; identity is a placeholder.
HAND_MOUNT_QUAT = (1.0, 0.0, 0.0, 0.0)
# Grasp reference point (robosuite `grip_site`) in the palm frame: the centroid of the five
# distal-link (link4) origins in the closed pose, measured
# in simulation. The palm faces +x in the palm frame.
GRIP_SITE_POS_PALM = (0.05, 0.0, 0.09)

# Wuji global joint defaults (robosuite drops the <default> block, so inline them).
WUJI_JOINT_DEFAULTS = {"armature": "0.0002", "damping": "0.0"}

FINGER_NAMES = ["finger1", "finger2", "finger3", "finger4", "finger5"]  # finger1 = thumb
LINKS_PER_FINGER = ["link1", "link2", "link3", "link4"]


def _strip_right(value: str) -> str:
    return value[len("right_"):] if value.startswith("right_") else value


def build_wuji_gripper_xml(src: Path = WUJI_RIGHT_XML, out_path: Path | None = None) -> Path:
    """Generate the robosuite wrapper XML for the Wuji right hand and return its path."""
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found. Set WUJI_DESCRIPTION_DIR to the wuji-description checkout (see README.md)."
        )
    if out_path is None:
        out_path = Path(tempfile.gettempdir()) / "dexcasa" / f"wuji_right_hand_{os.getpid()}.xml"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    src_root = ET.parse(src).getroot()
    mesh_dir = src.parent

    # --- assets: absolute mesh paths, stripped names -------------------------------------
    asset = src_root.find("asset")
    for mesh in asset.findall("mesh"):
        mesh.set("file", str((mesh_dir / mesh.get("file")).resolve()))

    # --- worldbody: joints, geoms, names -------------------------------------------------
    palm = src_root.find("worldbody").find("body")
    collision_geoms: dict[str, list[str]] = {}  # body short name -> collision geom names
    for body in palm.iter("body"):
        short = _strip_right(body.get("name"))
        col_names = []
        for i, geom in enumerate(body.findall("geom")):
            is_collision = geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0"
            if geom.get("group") == "1" or not is_collision:
                # visual-only geom (Wuji also marks a few contype=0 capsules with no group;
                # give them group 1 so robosuite does not count them as contact geoms)
                geom.set("group", "1")
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
                continue
            name = f"{short}_col{i}"
            geom.set("name", name)
            geom.set("group", "0")
            geom.set("contype", "1")
            geom.set("conaffinity", "1")
            col_names.append(name)
        collision_geoms[short] = col_names
        for joint in body.findall("joint"):
            for k, v in WUJI_JOINT_DEFAULTS.items():
                if joint.get(k) is None:
                    joint.set(k, v)

    # Strip the "right_" prefix from every name-like attribute in bodies/geoms/joints/meshes/actuators.
    for elem in [*palm.iter(), *asset.iter(), *src_root.find("actuator").iter()]:
        for attr in MUJOCO_NAMED_ATTRIBUTES:
            val = elem.get(attr)
            if val is not None:
                elem.set(attr, _strip_right(val))

    # --- fingertip sites ------------------------------------------------------------------
    # Wuji's MJCF has no sites. The URDF defines a fixed `finger{i}_tip_link` frame on link4
    # whose origin coincides with the tip mesh's origin in the MJCF (the mesh extends ~31 mm
    # back from it), i.e. the fingertip apex. Add a site `finger{i}_tip` there.
    for body in palm.iter("body"):
        short = _strip_right(body.get("name"))
        if not short.endswith("_link4"):
            continue
        finger = short[: -len("_link4")]
        tip_geom = next(g for g in body.findall("geom") if (g.get("mesh") or "").endswith("_tip_link"))
        ET.SubElement(body, "site", name=f"{finger}_tip", pos=tip_geom.get("pos", "0 0 0"),
                      size="0.004", rgba="1 0.2 0.2 0", type="sphere", group="1")

    # --- contact exclusions reproducing Wuji's bitmask semantics --------------------------
    # In Wuji's file the proximal-phalanx (link2) collision geoms are contype/conaffinity 2
    # while palm and link3/link4 are 1: link2 never collides with the palm nor with link3/4
    # of any finger, but does collide with other link2s. We set everything to 1/1 (so the
    # hand collides with the world) and exclude exactly those pairs by body.
    contact = ET.Element("contact")
    for f in FINGER_NAMES:
        ET.SubElement(contact, "exclude", body1="palm_link", body2=f"{f}_link2")
        for g in FINGER_NAMES:
            for link in ("link3", "link4"):
                ET.SubElement(contact, "exclude", body1=f"{f}_link2", body2=f"{g}_{link}")

    # --- wrap in robosuite gripper skeleton ----------------------------------------------
    root = ET.Element("mujoco", model="wuji_right_hand")
    ET.SubElement(root, "compiler", angle="radian")
    root.append(asset)
    worldbody = ET.SubElement(root, "worldbody")
    mount = ET.SubElement(worldbody, "body", name="mount", pos="0 0 0", quat="1 0 0 0")
    ET.SubElement(mount, "site", name="ft_frame", pos="0 0 0", size="0.005", rgba="1 0 0 0", type="sphere", group="1")
    # Direct-adapter stand-in: a Ø60 x 26 mm cylinder, visual (group 1) + collision (group 0).
    cyl = dict(type="cylinder", size=f"{ADAPTER_RADIUS} {ADAPTER_HEIGHT / 2}", pos=f"0 0 {ADAPTER_HEIGHT / 2}")
    ET.SubElement(mount, "geom", name="adapter_vis", group="1", contype="0", conaffinity="0", rgba="0.35 0.35 0.38 1", mass="0", **cyl)
    ET.SubElement(mount, "geom", name="adapter_col", group="0", contype="1", conaffinity="1", mass="0.12", **cyl)
    # robosuite end-effector reference frame + visualization sites
    gp = np.array(HAND_MOUNT_POS) + np.array(GRIP_SITE_POS_PALM)
    eef = ET.SubElement(mount, "body", name="eef", pos=" ".join(f"{v:.4f}" for v in gp), quat="1 0 0 0")
    ET.SubElement(eef, "site", name="grip_site", pos="0 0 0", size="0.01", rgba="1 1 0 0", type="sphere", group="1")
    ET.SubElement(eef, "site", name="ee_x", pos="0.1 0 0", size="0.005 .1", quat="0.707105 0 0.707108 0", rgba="1 0 0 0", type="cylinder", group="1")
    ET.SubElement(eef, "site", name="ee_y", pos="0 0.1 0", size="0.005 .1", quat="0.707105 0.707108 0 0", rgba="0 1 0 0", type="cylinder", group="1")
    ET.SubElement(eef, "site", name="ee_z", pos="0 0 0.1", size="0.005 .1", quat="1 0 0 0", rgba="0 0 1 0", type="cylinder", group="1")
    ET.SubElement(eef, "site", name="grip_site_cylinder", pos="0 0 0", size="0.005 10", rgba="0 1 0 0", type="cylinder", group="1")
    # The hand itself
    palm.set("pos", " ".join(str(v) for v in HAND_MOUNT_POS))
    palm.set("quat", " ".join(str(v) for v in HAND_MOUNT_QUAT))
    mount.append(palm)

    root.append(src_root.find("actuator"))
    root.append(contact)
    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "force", name="force_ee", site="ft_frame")
    ET.SubElement(sensor, "torque", name="torque_ee", site="ft_frame")

    ET.indent(root)
    ET.ElementTree(root).write(out_path, encoding="unicode")
    return out_path


def _parse_ranges(xml_path: Path):
    """Return (joint names, joint ranges (20,2), actuator names, ctrl ranges (20,2)) from the generated XML."""
    root = ET.parse(xml_path).getroot()
    joints = [(j.get("name"), j.get("range")) for j in root.find("worldbody").iter("joint")]
    acts = [(a.get("name"), a.get("ctrlrange"), a.get("joint")) for a in root.find("actuator")]
    joint_names = [n for n, _ in joints]
    joint_range = np.array([[float(x) for x in r.split()] for _, r in joints])
    act_names = [n for n, _, _ in acts]
    ctrl_range = np.array([[float(x) for x in r.split()] for _, r, _ in acts])
    act_joints = [j for _, _, j in acts]
    assert act_joints == joint_names, "actuator order must match joint order"
    return joint_names, joint_range, act_names, ctrl_range


@register_gripper
class WujiHand(GripperModel):
    """Wuji right hand: 20 hinge joints, 20 position actuators, one action dim per joint.

    Action convention (robosuite ``GRIP`` gripper controller): each action element in [-1, 1]
    is mapped linearly onto the corresponding actuator's ``ctrlrange``, i.e. it is an absolute
    joint-position target. Use :meth:`qpos_to_action` / :meth:`action_to_qpos` to convert.
    """

    def __init__(self, idn=0):
        xml_path = build_wuji_gripper_xml()
        self.joint_names, self.joint_range, self.actuator_names, self.ctrl_range = _parse_ranges(xml_path)
        super().__init__(str(xml_path), idn=idn)
        assert len(self._joints) == 20 and len(self._actuators) == 20, (len(self._joints), len(self._actuators))

    # --- action mapping -----------------------------------------------------------------
    def format_action(self, action):
        assert len(action) == self.dof, f"expected {self.dof}-dim hand action, got {len(action)}"
        return np.asarray(action, dtype=np.float64)

    def qpos_to_action(self, qpos):
        """Joint targets (rad) -> normalized [-1, 1] action."""
        lo, hi = self.ctrl_range[:, 0], self.ctrl_range[:, 1]
        return np.clip(2.0 * (np.asarray(qpos) - lo) / (hi - lo) - 1.0, -1.0, 1.0)

    def action_to_qpos(self, action):
        """Normalized [-1, 1] action -> joint targets (rad)."""
        lo, hi = self.ctrl_range[:, 0], self.ctrl_range[:, 1]
        return lo + 0.5 * (np.clip(np.asarray(action), -1.0, 1.0) + 1.0) * (hi - lo)

    # --- canonical poses (rad, in joint order) -------------------------------------------
    @property
    def open_qpos(self):
        """Fingers extended, abduction neutral: 0 rad clipped into each joint range."""
        return np.clip(0.0, self.joint_range[:, 0], self.joint_range[:, 1])

    @property
    def closed_qpos(self):
        """Fist: flexion joints at 85% of their upper limit, finger abduction (joint2 of
        fingers 2-5) neutral, thumb opposition (finger1 joint1) fully rotated."""
        q = self.joint_range[:, 0] + 0.85 * (self.joint_range[:, 1] - self.joint_range[:, 0])
        for i, name in enumerate(self.joint_names):
            if name.endswith("joint2") and not name.startswith("finger1"):
                q[i] = 0.0
        return q

    def qpos_from_fractions(self, fingers=(0.0, 0.5, 0.0, 0.0), thumb=(0.0, 0.0, 0.0, 0.0)):
        """Joint targets (rad) from fractions of each joint's range (0 = lower limit, 1 = upper).

        ``fingers`` = (joint1 MCP flexion, joint2 abduction [0.5 = neutral], joint3 PIP,
        joint4 DIP) applied to fingers 2-5; ``thumb`` = (joint1 rotation/opposition, joint2 MCP
        flexion, joint3 PIP, joint4 DIP) for finger 1."""
        q = np.zeros(len(self.joint_names))
        for i, name in enumerate(self.joint_names):
            j = int(name[-1]) - 1
            frac = thumb[j] if name.startswith("finger1_") else fingers[j]
            q[i] = self.joint_range[i, 0] + float(frac) * (self.joint_range[i, 1] - self.joint_range[i, 0])
        return q

    @property
    def init_qpos(self):
        return self.open_qpos

    @property
    def speed(self):
        return 0.0

    @property
    def dof(self):
        return 20

    # --- keypoints -----------------------------------------------------------------------
    @property
    def fingertip_sites(self):
        """Prefixed site names of the five fingertips, thumb first (finger1..finger5)."""
        return self.correct_naming([f"{f}_tip" for f in FINGER_NAMES])

    @property
    def keypoint_bodies(self):
        """Prefixed body names for the 21 EgoDex-ordered keypoints, with ``None`` where a
        fingertip site is used instead: [wrist(palm_link), then per finger link2, link3, link4, tip]."""
        names = ["palm_link"]
        for f in FINGER_NAMES:
            names += [f"{f}_link2", f"{f}_link3", f"{f}_link4", None]
        return [self.correct_naming(n) if n else None for n in names]

    # --- geoms robosuite uses for grasp checks -----------------------------------------
    @property
    def _important_geoms(self):
        thumb = [f"finger1_{l}_col{i}" for l in LINKS_PER_FINGER for i in range(8)]
        others = [f"{f}_{l}_col{i}" for f in FINGER_NAMES[1:] for l in LINKS_PER_FINGER for i in range(8)]
        # keep only names that exist in the parsed model
        present = set(self._contact_geoms)
        thumb = [g for g in thumb if g in present]
        others = [g for g in others if g in present]
        return {
            "left_finger": thumb,
            "right_finger": others,
            "left_fingerpad": thumb,
            "right_fingerpad": others,
        }
