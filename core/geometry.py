"""Shared analytic collision and placement checks for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .actions import PlacementAction, is_target_on_lattice, placement_rect
from .scene import Rect, Scene
from .state import EpisodeState


Point = tuple[float, float]
_EPSILON = 1e-9


class PlacementReason(str, Enum):
    """Outcome of a static box-placement legality check."""

    LEGAL = "legal"
    OFF_LATTICE = "off_lattice"
    OUTSIDE_ROOM = "outside_room"
    OVERLAPS_FIXED_OBSTACLE = "overlaps_fixed_obstacle"
    INSIDE_PICKUP_CLEARANCE = "inside_pickup_clearance"
    INSIDE_ENTRANCE_CLEARANCE = "inside_entrance_clearance"
    OVERLAPS_UNMOVED_BOX = "overlaps_unmoved_box"
    OVERLAPS_PLACED_BOX = "overlaps_placed_box"


@dataclass(frozen=True, slots=True)
class PlacementCheck:
    """Structured result from checking one proposed placement."""

    is_legal: bool
    reason: PlacementReason
    conflicting_id: str | None = None

    def __post_init__(self) -> None:
        if self.is_legal != (self.reason is PlacementReason.LEGAL):
            raise ValueError(
                "is_legal must be true exactly when reason is LEGAL."
            )
        if self.is_legal and self.conflicting_id is not None:
            raise ValueError("A legal placement cannot have a conflicting_id.")


def positive_rect_overlap(
    first: Rect,
    second: Rect,
    *,
    epsilon: float = _EPSILON,
) -> bool:
    """Return whether two rectangles overlap with positive area.

    Boundary contact alone is allowed and is not treated as overlap.
    """

    _validate_epsilon(epsilon)
    return (
        min(first.right, second.right) - max(first.x, second.x) > epsilon
        and min(first.bottom, second.bottom) - max(first.y, second.y) > epsilon
    )


def rect_within_room(
    rectangle: Rect,
    room: Rect,
    *,
    epsilon: float = _EPSILON,
) -> bool:
    """Return whether a rectangle lies inside or on the room boundary."""

    _validate_epsilon(epsilon)
    return (
        rectangle.x >= room.x - epsilon
        and rectangle.y >= room.y - epsilon
        and rectangle.right <= room.right + epsilon
        and rectangle.bottom <= room.bottom + epsilon
    )


def circle_within_room(
    center: Point,
    radius: float,
    room: Rect,
    *,
    epsilon: float = _EPSILON,
) -> bool:
    """Return whether a circular footprint lies within the room."""

    _validate_circle(center, radius)
    _validate_epsilon(epsilon)
    x, y = center
    return (
        x - radius >= room.x - epsilon
        and y - radius >= room.y - epsilon
        and x + radius <= room.right + epsilon
        and y + radius <= room.bottom + epsilon
    )


def circle_overlaps_rect(
    center: Point,
    radius: float,
    rectangle: Rect,
    *,
    epsilon: float = _EPSILON,
) -> bool:
    """Return whether a circle penetrates a rectangle.

    Exact tangency is allowed and is not treated as overlap.
    """

    _validate_circle(center, radius)
    _validate_epsilon(epsilon)
    x, y = center
    dx = max(rectangle.x - x, 0.0, x - rectangle.right)
    dy = max(rectangle.y - y, 0.0, y - rectangle.bottom)
    return dx * dx + dy * dy < radius * radius - epsilon


def state_obstacle_rects(
    scene: Scene,
    state: EpisodeState,
    *,
    exclude_box_id: str | None = None,
) -> tuple[Rect, ...]:
    """Collect fixed and dynamic rectangular obstacles for robot motion.

    `exclude_box_id` is used after a box has been picked up: the carried box is
    removed from the environmental obstacle set while every other box remains.
    """

    _validate_scene_state_match(scene, state)
    known_box_ids = {
        *(box.box_id for box in state.unmoved_boxes),
        *(box.box_id for box in state.placed_boxes),
    }
    if exclude_box_id is not None and exclude_box_id not in known_box_ids:
        raise KeyError(
            f"Cannot exclude unknown box ID from obstacles: {exclude_box_id!r}."
        )

    rectangles: list[Rect] = [
        obstacle.rect for obstacle in scene.fixed_obstacles
    ]
    rectangles.extend(
        box.rect
        for box in state.unmoved_boxes
        if box.box_id != exclude_box_id
    )
    rectangles.extend(
        box.rect
        for box in state.placed_boxes
        if box.box_id != exclude_box_id
    )
    return tuple(rectangles)


def robot_pose_is_legal(
    scene: Scene,
    state: EpisodeState,
    center: Point,
    *,
    collision_radius: float,
    exclude_box_id: str | None = None,
) -> bool:
    """Check one robot-base center against room and current obstacles."""

    _validate_scene_state_match(scene, state)
    if not circle_within_room(center, collision_radius, scene.room):
        return False
    return not any(
        circle_overlaps_rect(center, collision_radius, rectangle)
        for rectangle in state_obstacle_rects(
            scene,
            state,
            exclude_box_id=exclude_box_id,
        )
    )


def check_box_placement(
    scene: Scene,
    state: EpisodeState,
    action: PlacementAction,
) -> PlacementCheck:
    """Check static legality of one box target in the current state.

    This does not establish robot reachability, manipulation-pose feasibility,
    path feasibility, or budget feasibility.
    """

    _validate_scene_state_match(scene, state)
    state.get_unmoved_box(action.box_id)
    target = placement_rect(action, scene)

    if not is_target_on_lattice(action.target_center, scene):
        return PlacementCheck(False, PlacementReason.OFF_LATTICE)
    if not rect_within_room(target, scene.room):
        return PlacementCheck(False, PlacementReason.OUTSIDE_ROOM)

    for obstacle in scene.fixed_obstacles:
        if positive_rect_overlap(target, obstacle.rect):
            return PlacementCheck(
                False,
                PlacementReason.OVERLAPS_FIXED_OBSTACLE,
                conflicting_id=obstacle.feature_id,
            )

    if positive_rect_overlap(target, scene.pickup_bbox):
        return PlacementCheck(
            False,
            PlacementReason.INSIDE_PICKUP_CLEARANCE,
        )
    if positive_rect_overlap(target, scene.entrance.rect):
        return PlacementCheck(
            False,
            PlacementReason.INSIDE_ENTRANCE_CLEARANCE,
            conflicting_id=scene.entrance.feature_id,
        )

    for box in state.unmoved_boxes:
        if box.box_id == action.box_id:
            continue
        if positive_rect_overlap(target, box.rect):
            return PlacementCheck(
                False,
                PlacementReason.OVERLAPS_UNMOVED_BOX,
                conflicting_id=box.box_id,
            )

    for box in state.placed_boxes:
        if positive_rect_overlap(target, box.rect):
            return PlacementCheck(
                False,
                PlacementReason.OVERLAPS_PLACED_BOX,
                conflicting_id=box.box_id,
            )

    return PlacementCheck(True, PlacementReason.LEGAL)


def _validate_circle(center: Point, radius: float) -> None:
    if not isinstance(center, tuple) or len(center) != 2:
        raise TypeError("center must be a two-value tuple.")
    if not all(
        isinstance(value, (int, float)) and math.isfinite(float(value))
        for value in center
    ):
        raise ValueError("center coordinates must be finite numbers.")
    if (
        not isinstance(radius, (int, float))
        or not math.isfinite(float(radius))
        or radius < 0.0
    ):
        raise ValueError("radius must be finite and non-negative.")


def _validate_epsilon(epsilon: float) -> None:
    if (
        not isinstance(epsilon, (int, float))
        or not math.isfinite(float(epsilon))
        or epsilon < 0.0
    ):
        raise ValueError("epsilon must be finite and non-negative.")


def _validate_scene_state_match(scene: Scene, state: EpisodeState) -> None:
    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )