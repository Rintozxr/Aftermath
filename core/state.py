"""Immutable dynamic episode state for AFTERMATH rearrangement tasks."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .scene import BoxSpec, Rect, Scene


Point = tuple[float, float]


def _validate_point(point: Point, *, field_name: str) -> None:
    if not isinstance(point, tuple) or len(point) != 2:
        raise TypeError(f"{field_name} must be a two-value tuple.")
    if not all(
        isinstance(value, (int, float)) and math.isfinite(float(value))
        for value in point
    ):
        raise ValueError(f"{field_name} coordinates must be finite numbers.")


def _validate_non_negative_finite(value: float, *, field_name: str) -> None:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number.")
    if not math.isfinite(float(value)) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class PlacedBox:
    """One box after it has been placed into the environment."""

    box_id: str
    rect: Rect
    placed_at_step: int

    def __post_init__(self) -> None:
        if not isinstance(self.box_id, str) or not self.box_id.strip():
            raise ValueError("box_id must be a non-empty string.")
        if not isinstance(self.rect, Rect):
            raise TypeError("rect must be a Rect.")
        if (
            not isinstance(self.placed_at_step, int)
            or isinstance(self.placed_at_step, bool)
            or self.placed_at_step < 1
        ):
            raise ValueError("placed_at_step must be a positive integer.")

    @property
    def center(self) -> Point:
        return self.rect.centre


@dataclass(frozen=True, slots=True)
class EpisodeState:
    """Complete dynamic state at one decision step.

    The object is immutable so multiple planner branches can safely share a
    parent state without mutating one another.
    """

    scene_id: str
    robot_position: Point
    unmoved_boxes: tuple[BoxSpec, ...]
    placed_boxes: tuple[PlacedBox, ...]
    remaining_budget_m: float
    empty_travel_cost_m: float = 0.0
    loaded_travel_cost_m: float = 0.0
    step_index: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise ValueError("scene_id must be a non-empty string.")
        _validate_point(self.robot_position, field_name="robot_position")

        if not isinstance(self.unmoved_boxes, tuple):
            raise TypeError("unmoved_boxes must be a tuple.")
        if not all(isinstance(box, BoxSpec) for box in self.unmoved_boxes):
            raise TypeError("Every unmoved box must be a BoxSpec.")
        if not isinstance(self.placed_boxes, tuple):
            raise TypeError("placed_boxes must be a tuple.")
        if not all(isinstance(box, PlacedBox) for box in self.placed_boxes):
            raise TypeError("Every placed box must be a PlacedBox.")

        unmoved_ids = [box.box_id for box in self.unmoved_boxes]
        placed_ids = [box.box_id for box in self.placed_boxes]
        if len(set(unmoved_ids)) != len(unmoved_ids):
            raise ValueError("unmoved_boxes contains duplicate box IDs.")
        if len(set(placed_ids)) != len(placed_ids):
            raise ValueError("placed_boxes contains duplicate box IDs.")
        overlap = sorted(set(unmoved_ids).intersection(placed_ids))
        if overlap:
            raise ValueError(
                "Box IDs cannot be both unmoved and placed: "
                + ", ".join(overlap)
            )

        _validate_non_negative_finite(
            self.remaining_budget_m,
            field_name="remaining_budget_m",
        )
        _validate_non_negative_finite(
            self.empty_travel_cost_m,
            field_name="empty_travel_cost_m",
        )
        _validate_non_negative_finite(
            self.loaded_travel_cost_m,
            field_name="loaded_travel_cost_m",
        )

        if (
            not isinstance(self.step_index, int)
            or isinstance(self.step_index, bool)
            or self.step_index < 0
        ):
            raise ValueError("step_index must be a non-negative integer.")
        if self.step_index != len(self.placed_boxes):
            raise ValueError(
                "step_index must equal the number of placed boxes; "
                f"received step_index={self.step_index}, "
                f"placed_boxes={len(self.placed_boxes)}."
            )
        expected_steps = list(range(1, self.step_index + 1))
        actual_steps = sorted(box.placed_at_step for box in self.placed_boxes)
        if actual_steps != expected_steps:
            raise ValueError(
                "placed_at_step values must contain each completed step exactly "
                f"once; expected {expected_steps}, received {actual_steps}."
            )

    @property
    def total_travel_cost_m(self) -> float:
        return self.empty_travel_cost_m + self.loaded_travel_cost_m

    @property
    def total_box_count(self) -> int:
        return len(self.unmoved_boxes) + len(self.placed_boxes)

    @property
    def is_terminal(self) -> bool:
        return not self.unmoved_boxes

    def get_unmoved_box(self, box_id: str) -> BoxSpec:
        """Return one unmoved box or raise a clear lookup error."""

        for box in self.unmoved_boxes:
            if box.box_id == box_id:
                return box
        raise KeyError(f"Box is not available to move: {box_id!r}.")


def initial_state(scene: Scene, *, budget_m: float) -> EpisodeState:
    """Create the unmodified step-zero state for a scene."""

    _validate_non_negative_finite(budget_m, field_name="budget_m")
    return EpisodeState(
        scene_id=scene.scene_id,
        robot_position=scene.robot_start,
        unmoved_boxes=scene.initial_boxes,
        placed_boxes=(),
        remaining_budget_m=float(budget_m),
    )


def canonical_terminal_state_id(
    state: EpisodeState,
    *,
    decimal_places: int = 6,
    require_terminal: bool = True,
) -> str:
    """Return an exchangeable-box canonical ID for placed coordinates.

    Robot position is deliberately excluded: this ID represents the placement
    configuration of the boxes. The simulator can separately enforce a terminal
    parking policy or include robot occupancy in human evaluation.
    """

    if (
        not isinstance(decimal_places, int)
        or isinstance(decimal_places, bool)
        or decimal_places < 0
        or decimal_places > 12
    ):
        raise ValueError("decimal_places must be an integer from 0 to 12.")
    if require_terminal and not state.is_terminal:
        raise ValueError(
            "A canonical terminal-state ID requires a terminal state."
        )

    def normalise_zero(value: float) -> float:
        rounded = round(value, decimal_places)
        return 0.0 if rounded == 0.0 else rounded

    centers = sorted(
        (
            normalise_zero(box.center[0]),
            normalise_zero(box.center[1]),
        )
        for box in state.placed_boxes
    )
    coordinates = ";".join(
        f"{x:.{decimal_places}f},{y:.{decimal_places}f}"
        for x, y in centers
    )
    return f"{state.scene_id}|{coordinates}"