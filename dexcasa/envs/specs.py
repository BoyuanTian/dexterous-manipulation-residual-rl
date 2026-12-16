"""Physical specifications and reset settings, independent of the simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from dexcasa.models.home_poses import HOME_QPOS_PALM_UP


@dataclass(frozen=True)
class CoinSpec:
    """Coin geometry, mass and MuJoCo contact parameters in SI units.

    The frozen tabletop preset overrides the default contact parameters.
    """

    diameter: float = 0.030
    thickness: float = 0.003
    mass: float = 0.008
    #: box is an ablation of the collision proxy only; the visible object stays cylindrical
    collision_shape: str = "cylinder"
    friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
    solref: tuple[float, float] = (0.02, 1.0)
    solimp: tuple[float, float, float] = (0.9, 0.95, 0.001)
    #: contact dimensionality of the coin geom (3 = sliding friction only; 4 adds torsional)
    condim: int = 3
    #: 0 preserves MuJoCo's contact mixing; higher priority makes these settings dominate
    priority: int = 0
    rgba_heads: tuple[float, float, float, float] = (0.85, 0.65, 0.15, 1.0)  # gold
    rgba_tails: tuple[float, float, float, float] = (0.72, 0.72, 0.76, 1.0)  # silver
    rgba_rim: tuple[float, float, float, float] = (0.55, 0.45, 0.2, 1.0)

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def half_thickness(self) -> float:
        return 0.5 * self.thickness

    @property
    def half_extents(self) -> tuple[float, float, float]:
        return self.radius, self.radius, self.half_thickness

    @property
    def horizontal_radius(self) -> float:
        return self.radius * (np.sqrt(2.0) if self.collision_shape == "box" else 1.0)

    def __post_init__(self):
        if not np.all(np.isfinite([self.diameter, self.thickness, self.mass])) or min(self.diameter, self.thickness, self.mass) <= 0:
            raise ValueError("coin diameter, thickness and mass must be finite and positive")
        if self.collision_shape not in ("cylinder", "box"):
            raise ValueError("coin collision_shape must be 'cylinder' or 'box'")
        _validate_contact_spec(self)


@dataclass(frozen=True)
class BlockSpec:
    """Rectangular in-hand fallback, with full dimensions (m), mass (kg), and coin-like faces.

    Unlike the coin's box collision ablation, both rendered and physical geometry are boxes.
    Contact defaults match :class:`CoinSpec` so shape/thickness can be compared independently.
    """

    dimensions: tuple[float, float, float] = (0.030, 0.030, 0.012)
    mass: float = 0.008
    friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
    solref: tuple[float, float] = (0.02, 1.0)
    solimp: tuple[float, float, float] = (0.9, 0.95, 0.001)
    condim: int = 3
    priority: int = 0
    rgba_heads: tuple[float, float, float, float] = (0.85, 0.65, 0.15, 1.0)
    rgba_tails: tuple[float, float, float, float] = (0.72, 0.72, 0.76, 1.0)
    rgba_rim: tuple[float, float, float, float] = (0.55, 0.45, 0.2, 1.0)

    @property
    def half_extents(self) -> tuple[float, float, float]:
        return tuple(0.5 * d for d in self.dimensions)

    @property
    def half_thickness(self) -> float:
        return 0.5 * self.dimensions[2]

    @property
    def horizontal_radius(self) -> float:
        return float(np.hypot(*self.half_extents[:2]))

    def __post_init__(self):
        if len(self.dimensions) != 3 or not np.all(np.isfinite((*self.dimensions, self.mass))) or min(*self.dimensions, self.mass) <= 0:
            raise ValueError("block dimensions and mass must be finite and positive")
        _validate_contact_spec(self)


def _validate_contact_spec(spec):
    if spec.condim not in (1, 3, 4, 6):
        raise ValueError("condim must be 1, 3, 4 or 6")
    if isinstance(spec.priority, bool) or not isinstance(spec.priority, int) or spec.priority < 0:
        raise ValueError("contact priority must be a nonnegative integer")
    for name, length in (("friction", 3), ("solref", 2), ("solimp", 3)):
        value = getattr(spec, name)
        if len(value) != length or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must contain {length} finite numbers")
    if min(spec.friction) < 0:
        raise ValueError("friction must be nonnegative")


@dataclass(frozen=True)
class InHandSetupConfig:
    """Shared reset options. The directed task fixes the coin and pinch in CoinFlipConfig."""

    object: str = "coin"
    coin: CoinSpec = field(default_factory=CoinSpec)
    block: BlockSpec = field(default_factory=BlockSpec)
    multiccd: bool = True
    home_qpos: tuple[float, ...] = HOME_QPOS_PALM_UP
    hand_rest_fingers: tuple[float, ...] = (0.0, 0.5, 0.0, 0.0)
    hand_rest_thumb: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    palm_surface_point: tuple[float, ...] = (0.0236, 0.0, 0.020)
    placement_clearance: float = 0.002
    surface_placement: bool = False  # locate collision surface along world vertical
    jitter: float = 0.004
    yaw_range: tuple[float, float] = (-np.pi, np.pi)
    random_face: bool = True
    settle_steps: int = 30
    sustained_steps: int = 5
    max_reset_attempts: int = 1  # failures must stay visible in comparisons
    reset_hand_tol: float = 0.1
    reset_eef_tol: float = 0.003
    reset_eef_angle_tol: float = np.radians(2)
    reset_speed_tol: float = 0.01
    reset_ang_speed_tol: float = 0.5
    reset_slide_tol: float = 0.02
    reset_tilt_tol: float = np.radians(15)
    max_reset_penetration: float = 0.001  # peak, including impact; 1 mm engineering gate
    max_final_penetration: float = 0.0005
    drop_depth: float = 0.05
    horizon: int = 300

    def __post_init__(self):
        if self.object not in ("coin", "in_hand_block"):
            raise ValueError("object must be coin or in_hand_block")
        for name, length in (("home_qpos", 6), ("hand_rest_fingers", 4),
                             ("hand_rest_thumb", 4), ("palm_surface_point", 3), ("yaw_range", 2)):
            values = np.asarray(getattr(self, name), float)
            if values.shape != (length,) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must have {length} finite values")
        if self.yaw_range[0] > self.yaw_range[1]:
            raise ValueError("yaw_range must be ordered")
        for name in ("settle_steps", "sustained_steps", "max_reset_attempts", "horizon"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.sustained_steps > self.settle_steps:
            raise ValueError("sustained_steps cannot exceed settle_steps")
        for name in ("placement_clearance", "jitter", "reset_hand_tol", "reset_eef_tol",
                     "reset_eef_angle_tol", "reset_speed_tol", "reset_ang_speed_tol",
                     "reset_slide_tol", "reset_tilt_tol", "max_reset_penetration",
                     "max_final_penetration", "drop_depth"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if any(not 0 <= x <= 1 for x in (*self.hand_rest_fingers, *self.hand_rest_thumb)):
            raise ValueError("hand rest fractions must lie in [0, 1]")

    @classmethod
    def supported_puck(cls):
        """Thicker calibration puck used during development.

        A 20-degree reset tilt allowance admits the inclined palm facet. The future
        rotation goal is relative to this settled orientation, not world horizontal.
        """
        return cls(coin=CoinSpec(thickness=.012, solref=(.004, 1.0), priority=1),
                   palm_surface_point=(.025105, 0., .035), surface_placement=True,
                   placement_clearance=.0005, reset_tilt_tol=np.radians(20))

    def to_dict(self):
        return asdict(self)
