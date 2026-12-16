"""Coin appearance, collision geometry and tabletop goal marker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from robosuite.models.objects import BoxObject
from robosuite.models.objects.generated_objects import MujocoGeneratedObject
from robosuite.utils.mjcf_utils import (
    CustomMaterial, array_to_string, new_body, new_geom, new_joint, new_site,
)

from dexcasa.envs.specs import BlockSpec, CoinSpec

CUBE_RGBA = (0.9, 0.1, 0.1, 1.0)
GOAL_RGBA = (0.1, 0.9, 0.2, 0.35)
GOAL_ALPHA = 0.35

#: thickness of the visual face discs (m); they stand this much proud of the physical face so
#: the face colour is what a camera sees
COIN_FACE_PROUD = 0.0002


class CoinObject(MujocoGeneratedObject):
    """A coin: one collision geom (explicit ``mass``) plus visual-only geoms for the rim and
    the two faces. "Heads" is the +z face of the body frame. ``joints=None`` and
    ``obj_type="visual"`` give a joint-less, contact-free twin for the goal marker.

    The visual faces are thin cylinders standing :data:`COIN_FACE_PROUD` above the physical
    faces; the collision geom is not rendered by robosuite (group 0). The optional box
    collision proxy is for ablation only and extends beyond the cylindrical visual rim."""

    def __init__(self, name: str, spec: CoinSpec, joints="default", obj_type="all", alpha: float | None = None):
        super().__init__(obj_type=obj_type, duplicate_collision_geoms=False)
        self._name = name
        self.spec = spec
        self.alpha = alpha
        self.joint_specs = [self.get_joint_attrib_template()] if joints == "default" else (joints or [])
        for i, js in enumerate(self.joint_specs):
            js.setdefault("name", f"joint{i}")
        self._obj = self._get_object_subtree()
        self._get_object_properties()

    def _rgba(self, rgba) -> str:
        rgba = list(rgba)
        if self.alpha is not None:
            rgba[3] = self.alpha
        return array_to_string(rgba)

    def _get_object_subtree(self):
        sp = self.spec
        h = sp.half_thickness
        col_type, col_size, vis_type, vis_size, face_size = self._geom_parameters()
        body = new_body(name="main")
        if self.obj_type in ("collision", "all"):
            col = self.get_collision_attrib_template()
            col.update(dict(name="g0", type=col_type, size=array_to_string(col_size), mass=str(sp.mass),
                            friction=array_to_string(sp.friction), solref=array_to_string(sp.solref),
                            solimp=array_to_string(sp.solimp), condim=str(sp.condim), priority=str(sp.priority),
                            rgba=self._rgba(sp.rgba_rim)))
            body.append(new_geom(**col))
        if self.obj_type in ("visual", "all"):
            vis = self.get_visual_attrib_template()
            body.append(new_geom(name="rim_vis", type=vis_type, size=array_to_string(vis_size), rgba=self._rgba(sp.rgba_rim), **vis))
            d = 0.5 * COIN_FACE_PROUD
            for face, rgba, sign in (("heads", sp.rgba_heads, 1.0), ("tails", sp.rgba_tails, -1.0)):
                body.append(new_geom(name=f"{face}_vis", type=vis_type, size=array_to_string(face_size),
                                     pos=array_to_string([0.0, 0.0, sign * (h + d)]), rgba=self._rgba(rgba), **vis))
        for js in self.joint_specs:
            body.append(new_joint(**js))
        site = self.get_site_attrib_template()
        site["name"] = "default_site"
        body.append(new_site(**site))
        return body

    def _geom_parameters(self):
        sp = self.spec
        cylinder_size = [sp.radius, sp.half_thickness]
        col_size = sp.half_extents if sp.collision_shape == "box" else cylinder_size
        return sp.collision_shape, col_size, "cylinder", cylinder_size, [0.97 * sp.radius, 0.5 * COIN_FACE_PROUD]

    @property
    def bottom_offset(self):
        return np.array([0.0, 0.0, -self.spec.half_thickness])

    @property
    def top_offset(self):
        return np.array([0.0, 0.0, self.spec.half_thickness])

    @property
    def horizontal_radius(self):
        return self.spec.horizontal_radius

    def get_bounding_box_half_size(self):
        return np.array(self.spec.half_extents)


class BlockObject(CoinObject):
    """In-hand block with a physical box and matching rim/face visuals."""

    def __init__(self, name: str, spec: BlockSpec, joints="default", obj_type="all", alpha: float | None = None):
        super().__init__(name, spec, joints=joints, obj_type=obj_type, alpha=alpha)

    def _geom_parameters(self):
        x, y, z = self.spec.half_extents
        return "box", [x, y, z], "box", [x, y, z], [0.97 * x, 0.97 * y, 0.5 * COIN_FACE_PROUD]


@dataclass(frozen=True)
class ObjectInfo:
    """Geometry the task logic needs, independent of the object type."""

    name: str
    kind: str  # "cube" | "coin" | "in_hand_block"
    #: bounding-box half extents in the object body frame (m)
    half_extents: tuple[float, float, float]
    #: height of the body origin above the support surface when resting upright (m)
    resting_height: float
    #: symmetry group name for orientation errors (see dexcasa.utils.rotations.symmetry_group)
    symmetry: str
    #: horizontal radius of the bounding box (m), for placement margins
    horizontal_radius: float
    spec: str
    #: scale of the primitive relative to its specification
    scale: float = 1.0
    #: the coin's spec (``kind == "coin"`` only)
    coin: CoinSpec | None = None
    block: BlockSpec | None = None


def _redwood_material() -> CustomMaterial:
    return CustomMaterial(
        texture="WoodRed",
        tex_name="redwood",
        mat_name="redwood_mat",
        tex_attrib={"type": "cube"},
        mat_attrib={"texrepeat": "1 1", "specular": "0.4", "shininess": "0.1"},
    )


def make_task_object(spec: str, name: str, half_size: float = 0.021, scale: float = 1.0,
                     coin: CoinSpec | None = None, block: BlockSpec | None = None):
    """Return the robosuite object and its geometry. Primitive sizes use metres."""
    kind = spec
    if kind == "cube":
        obj = BoxObject(name=name, size=[half_size] * 3, rgba=list(CUBE_RGBA), material=_redwood_material())
        info = ObjectInfo(name=name, kind=kind, half_extents=(half_size,) * 3, resting_height=half_size,
                          symmetry="cube", horizontal_radius=float(np.hypot(half_size, half_size)), spec=spec)
        return obj, info
    if kind == "coin":
        coin = coin or CoinSpec()
        obj = CoinObject(name=name, spec=coin)
        # symmetry "none": the coin task's own metric ignores the rotation about the coin axis
        info = ObjectInfo(name=name, kind=kind, half_extents=(coin.radius, coin.radius, coin.half_thickness),
                          resting_height=coin.half_thickness, symmetry="none", horizontal_radius=coin.horizontal_radius,
                          spec=spec, coin=coin)
        return obj, info
    if kind == "in_hand_block":
        block = block or BlockSpec()
        obj = BlockObject(name=name, spec=block)
        info = ObjectInfo(name=name, kind=kind, half_extents=block.half_extents,
                          resting_height=block.half_thickness, symmetry="none", horizontal_radius=block.horizontal_radius,
                          spec=spec, block=block)
        return obj, info
    raise ValueError(f"Unknown tabletop object: {spec!r}")


def make_goal_marker(name: str, info: ObjectInfo, rgba=GOAL_RGBA, visible: bool = True):
    """Visual-only, joint-less, contact-free goal twin: a box the size of the object's bounding
    box, or for a coin a translucent coin (same face colours, alpha :data:`GOAL_ALPHA`) so the
    goal face is visible. Its pose is set through ``sim.model.body_pos`` / ``body_quat``."""
    if info.kind == "coin":
        return CoinObject(name=name, spec=info.coin, obj_type="visual", joints=None, alpha=GOAL_ALPHA if visible else 0.0)
    if info.kind == "in_hand_block":
        return BlockObject(name=name, spec=info.block, obj_type="visual", joints=None, alpha=GOAL_ALPHA if visible else 0.0)
    rgba = list(rgba)
    if not visible:
        rgba[3] = 0.0
    return BoxObject(name=name, size=list(info.half_extents), rgba=rgba, obj_type="visual", joints=None)
