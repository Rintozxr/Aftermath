"""High-level placement actions and deterministic geometric helpers."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from enum import Enum
import math
from typing import Iterator

from .scene import Rect, RobotSpec, Scene


Point = tuple[float, float]
_DEFAULT_TOLERANCE = 1e-9


class ManipulationSide(str, Enum):
    """Side of a box from which the robot manipulates it."""

    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"


@dataclass(frozen=True, slots=True)
class PlacementAction:
    """Planner-level instruction to move one box to a target centre."""

    box_id: str
    target_center: Point

    def __post_init__(self) -> None:
        if not isinstance(self.box_id, str) or not self.box_id.strip():
            raise ValueError("box_id must be a non-empty string.")
        _validate_point(self.target_center, field_name="target_center")


@dataclass(frozen=True, slots=True)
class ManipulationPose:
    """Candidate robot-base centre adjacent to a box."""

    center: Point
    side: ManipulationSide

    def __post_init__(self) -> None:
        _validate_point(self.center, field_name="center")
        if not isinstance(self.side, ManipulationSide):
            raise TypeError("side must be a ManipulationSide value.")


def _validate_point(point: Point, *, field_name: str) -> None:
    if not isinstance(point, tuple) or len(point) != 2:
        raise TypeError(f"{field_name} must be a two-value tuple.")
    if not all(
        isinstance(value, (int, float)) and math.isfinite(float(value))
        for value in point
    ):
        raise ValueError(f"{field_name} coordinates must be finite numbers.")


def _as_decimal(value: float) -> Decimal:
    return Decimal(str(float(value)))


def placement_lattice_origin(scene: Scene) -> Point:
    """Return the first box centre that keeps the box inside the room."""

    box_width, box_height = scene.box_size
    return (
        scene.room.x + box_width / 2.0,
        scene.room.y + box_height / 2.0,
    )


def snap_coordinate_to_lattice(
    value: float,
    *,
    origin: float,
    step: float,
) -> float:
    """Snap one coordinate to its nearest lattice value.

    Exact halfway cases are rounded toward the lattice index farther from
    negative infinity (ROUND_HALF_UP for the non-negative room coordinates).
    """

    if not math.isfinite(value) or not math.isfinite(origin):
        raise ValueError("value and origin must be finite.")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive.")

    decimal_value = _as_decimal(value)
    decimal_origin = _as_decimal(origin)
    decimal_step = _as_decimal(step)
    index = ((decimal_value - decimal_origin) / decimal_step).quantize(
        Decimal("1"),
        rounding=ROUND_HALF_UP,
    )
    return float(decimal_origin + index * decimal_step)


def snap_target_to_lattice(target_center: Point, scene: Scene) -> Point:
    """Snap a proposed box centre to the scene's placement lattice."""

    _validate_point(target_center, field_name="target_center")
    origin_x, origin_y = placement_lattice_origin(scene)
    return (
        snap_coordinate_to_lattice(
            target_center[0],
            origin=origin_x,
            step=scene.placement_step,
        ),
        snap_coordinate_to_lattice(
            target_center[1],
            origin=origin_y,
            step=scene.placement_step,
        ),
    )


def is_target_on_lattice(
    target_center: Point,
    scene: Scene,
    *,
    tolerance: float = _DEFAULT_TOLERANCE,
) -> bool:
    """Return whether a box centre lies on the scene's placement lattice."""

    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative.")
    snapped = snap_target_to_lattice(target_center, scene)
    return math.isclose(
        target_center[0],
        snapped[0],
        abs_tol=tolerance,
        rel_tol=0.0,
    ) and math.isclose(
        target_center[1],
        snapped[1],
        abs_tol=tolerance,
        rel_tol=0.0,
    )


def placement_rect(action: PlacementAction, scene: Scene) -> Rect:
    """Convert an action target centre into the fixed-orientation box rectangle."""

    box_width, box_height = scene.box_size
    center_x, center_y = action.target_center
    return Rect(
        x=center_x - box_width / 2.0,
        y=center_y - box_height / 2.0,
        width=box_width,
        height=box_height,
    )


def iter_placement_centres(scene: Scene) -> Iterator[Point]:
    """Yield every lattice centre whose box rectangle stays inside the room.

    This function deliberately performs no obstacle, pickup-zone, dynamic-box,
    budget, path, or accessibility filtering.
    """

    origin_x, origin_y = placement_lattice_origin(scene)
    max_x = scene.room.right - scene.box_size[0] / 2.0
    max_y = scene.room.bottom - scene.box_size[1] / 2.0
    step = _as_decimal(scene.placement_step)

    x_count = int(
        ((_as_decimal(max_x) - _as_decimal(origin_x)) / step).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )
    y_count = int(
        ((_as_decimal(max_y) - _as_decimal(origin_y)) / step).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )

    decimal_origin_x = _as_decimal(origin_x)
    decimal_origin_y = _as_decimal(origin_y)
    for y_index in range(y_count + 1):
        center_y = float(decimal_origin_y + y_index * step)
        for x_index in range(x_count + 1):
            center_x = float(decimal_origin_x + x_index * step)
            yield center_x, center_y


def candidate_manipulation_poses(
    box_rect: Rect,
    robot_spec: RobotSpec,
) -> tuple[ManipulationPose, ...]:
    """Generate four adjacent robot-base centres around a box.

    These are geometric candidates only. Later simulator code must reject poses
    that collide with other geometry or cannot be reached.
    """

    offset = robot_spec.physical_radius + robot_spec.manipulation_gap
    center_x, center_y = box_rect.centre
    return (
        ManipulationPose(
            center=(box_rect.x - offset, center_y),
            side=ManipulationSide.LEFT,
        ),
        ManipulationPose(
            center=(box_rect.right + offset, center_y),
            side=ManipulationSide.RIGHT,
        ),
        ManipulationPose(
            center=(center_x, box_rect.y - offset),
            side=ManipulationSide.TOP,
        ),
        ManipulationPose(
            center=(center_x, box_rect.bottom + offset),
            side=ManipulationSide.BOTTOM,
        ),
    )
