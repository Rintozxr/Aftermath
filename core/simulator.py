"""Deterministic single-step simulator for AFTERMATH rearrangement."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .actions import (
    ManipulationPose,
    PlacementAction,
    candidate_manipulation_poses,
    placement_rect,
    snap_target_to_lattice,
)
from .geometry import (
    PlacementCheck,
    check_box_placement,
    circle_overlaps_rect,
)
from .pathfinding import (
    PathGrid,
    PathResult,
    build_path_grid,
    shortest_path,
)
from .scene import Scene
from .state import EpisodeState, PlacedBox


_EPSILON = 1e-9


class StepFailure(str, Enum):
    """Reason a proposed placement action could not be executed."""

    TERMINAL_STATE = "terminal_state"
    BOX_NOT_AVAILABLE = "box_not_available"
    ILLEGAL_PLACEMENT = "illegal_placement"
    NO_REACHABLE_PICKUP_POSE = "no_reachable_pickup_pose"
    NO_FEASIBLE_TRANSPORT_PATH = "no_feasible_transport_path"
    BUDGET_EXCEEDED = "budget_exceeded"


@dataclass(frozen=True, slots=True)
class SimulatorConfig:
    """Cost settings for deterministic action execution."""

    loaded_cost_weight: float = 1.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.loaded_cost_weight, (int, float))
            or not math.isfinite(float(self.loaded_cost_weight))
            or self.loaded_cost_weight <= 0.0
        ):
            raise ValueError(
                "loaded_cost_weight must be finite and positive."
            )


@dataclass(frozen=True, slots=True)
class StepOutcome:
    """Structured success or failure from one proposed action."""

    success: bool
    requested_action: PlacementAction
    executed_action: PlacementAction | None
    next_state: EpisodeState | None
    failure: StepFailure | None
    placement_check: PlacementCheck | None
    pickup_pose: ManipulationPose | None
    drop_pose: ManipulationPose | None
    empty_path: PathResult | None
    loaded_path: PathResult | None
    charged_cost_m: float | None

    def __post_init__(self) -> None:
        if self.success:
            required = (
                self.executed_action,
                self.next_state,
                self.placement_check,
                self.pickup_pose,
                self.drop_pose,
                self.empty_path,
                self.loaded_path,
                self.charged_cost_m,
            )
            if any(value is None for value in required):
                raise ValueError(
                    "A successful outcome requires complete execution data."
                )
            if self.failure is not None:
                raise ValueError(
                    "A successful outcome cannot have a failure reason."
                )
            if not self.placement_check.is_legal:
                raise ValueError(
                    "A successful outcome requires a legal placement."
                )
            if not self.empty_path.reachable or not self.loaded_path.reachable:
                raise ValueError(
                    "A successful outcome requires reachable paths."
                )
        else:
            if self.next_state is not None:
                raise ValueError(
                    "A failed outcome cannot contain a next_state."
                )
            if self.failure is None:
                raise ValueError(
                    "A failed outcome requires a failure reason."
                )
            if self.charged_cost_m is not None:
                raise ValueError(
                    "A failed outcome cannot charge robot cost."
                )

    @property
    def empty_distance_m(self) -> float | None:
        if self.empty_path is None:
            return None
        return self.empty_path.length_m

    @property
    def loaded_distance_m(self) -> float | None:
        if self.loaded_path is None:
            return None
        return self.loaded_path.length_m


@dataclass(frozen=True, slots=True)
class _MotionCandidate:
    pickup_pose: ManipulationPose
    drop_pose: ManipulationPose
    empty_path: PathResult
    loaded_path: PathResult
    charged_cost_m: float


def simulate_step(
    scene: Scene,
    state: EpisodeState,
    action: PlacementAction,
    *,
    config: SimulatorConfig | None = None,
) -> StepOutcome:
    """Snap, validate, route, and execute one high-level placement action."""

    active_config = config or SimulatorConfig()
    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )
    if state.is_terminal:
        return _failed(
            action,
            StepFailure.TERMINAL_STATE,
        )

    try:
        box = state.get_unmoved_box(action.box_id)
    except KeyError:
        return _failed(
            action,
            StepFailure.BOX_NOT_AVAILABLE,
        )

    snapped_center = snap_target_to_lattice(
        action.target_center,
        scene,
    )
    executed_action = PlacementAction(
        box_id=action.box_id,
        target_center=snapped_center,
    )
    placement_check = check_box_placement(
        scene,
        state,
        executed_action,
    )
    if not placement_check.is_legal:
        return _failed(
            action,
            StepFailure.ILLEGAL_PLACEMENT,
            executed_action=executed_action,
            placement_check=placement_check,
        )

    pickup_poses = candidate_manipulation_poses(
        box.rect,
        scene.robot_spec,
    )
    target_rect = placement_rect(executed_action, scene)
    drop_poses = candidate_manipulation_poses(
        target_rect,
        scene.robot_spec,
    )

    unloaded_grid = build_path_grid(
        scene,
        state,
        collision_radius=scene.robot_spec.unloaded_collision_radius,
    )
    reachable_pickups = _reachable_pickup_paths(
        unloaded_grid,
        state,
        pickup_poses,
    )
    if not reachable_pickups:
        return _failed(
            action,
            StepFailure.NO_REACHABLE_PICKUP_POSE,
            executed_action=executed_action,
            placement_check=placement_check,
        )

    loaded_grid = build_path_grid(
        scene,
        state,
        collision_radius=scene.robot_spec.loaded_collision_radius,
        exclude_box_id=box.box_id,
    )
    best = _best_motion_candidate(
        loaded_grid,
        target_rect,
        reachable_pickups,
        drop_poses,
        active_config,
        scene,
    )
    if best is None:
        return _failed(
            action,
            StepFailure.NO_FEASIBLE_TRANSPORT_PATH,
            executed_action=executed_action,
            placement_check=placement_check,
        )

    if best.charged_cost_m > state.remaining_budget_m + _EPSILON:
        return _failed(
            action,
            StepFailure.BUDGET_EXCEEDED,
            executed_action=executed_action,
            placement_check=placement_check,
            pickup_pose=best.pickup_pose,
            drop_pose=best.drop_pose,
            empty_path=best.empty_path,
            loaded_path=best.loaded_path,
        )

    next_step = state.step_index + 1
    placed = PlacedBox(
        box_id=box.box_id,
        rect=target_rect,
        placed_at_step=next_step,
    )
    next_state = EpisodeState(
        scene_id=state.scene_id,
        robot_position=best.drop_pose.center,
        unmoved_boxes=tuple(
            candidate
            for candidate in state.unmoved_boxes
            if candidate.box_id != box.box_id
        ),
        placed_boxes=(*state.placed_boxes, placed),
        remaining_budget_m=max(
            0.0,
            state.remaining_budget_m - best.charged_cost_m,
        ),
        empty_travel_cost_m=(
            state.empty_travel_cost_m
            + _required_length(best.empty_path)
        ),
        loaded_travel_cost_m=(
            state.loaded_travel_cost_m
            + _required_length(best.loaded_path)
        ),
        step_index=next_step,
    )
    return StepOutcome(
        success=True,
        requested_action=action,
        executed_action=executed_action,
        next_state=next_state,
        failure=None,
        placement_check=placement_check,
        pickup_pose=best.pickup_pose,
        drop_pose=best.drop_pose,
        empty_path=best.empty_path,
        loaded_path=best.loaded_path,
        charged_cost_m=best.charged_cost_m,
    )


def _reachable_pickup_paths(
    grid: PathGrid,
    state: EpisodeState,
    pickup_poses: tuple[ManipulationPose, ...],
) -> tuple[tuple[ManipulationPose, PathResult], ...]:
    reachable: list[tuple[ManipulationPose, PathResult]] = []
    for pose in pickup_poses:
        path = shortest_path(
            grid,
            state.robot_position,
            pose.center,
        )
        if path.reachable:
            reachable.append((pose, path))
    return tuple(reachable)


def _best_motion_candidate(
    loaded_grid: PathGrid,
    target_rect,
    reachable_pickups: tuple[tuple[ManipulationPose, PathResult], ...],
    drop_poses: tuple[ManipulationPose, ...],
    config: SimulatorConfig,
    scene: Scene,
) -> _MotionCandidate | None:
    best: _MotionCandidate | None = None
    for pickup_pose, empty_path in reachable_pickups:
        for drop_pose in drop_poses:
            # After release, the unloaded robot must not penetrate the box it
            # has just placed. Other obstacles are already checked more
            # conservatively by the loaded grid.
            if circle_overlaps_rect(
                drop_pose.center,
                scene.robot_spec.unloaded_collision_radius,
                target_rect,
            ):
                continue
            loaded_path = shortest_path(
                loaded_grid,
                pickup_pose.center,
                drop_pose.center,
            )
            if not loaded_path.reachable:
                continue
            charged_cost = (
                _required_length(empty_path)
                + config.loaded_cost_weight
                * _required_length(loaded_path)
            )
            candidate = _MotionCandidate(
                pickup_pose=pickup_pose,
                drop_pose=drop_pose,
                empty_path=empty_path,
                loaded_path=loaded_path,
                charged_cost_m=charged_cost,
            )
            # Iteration order provides deterministic side-based tie-breaking.
            if (
                best is None
                or candidate.charged_cost_m
                < best.charged_cost_m - _EPSILON
            ):
                best = candidate
    return best


def _required_length(path: PathResult) -> float:
    if not path.reachable or path.length_m is None:
        raise ValueError("Expected a reachable path with finite length.")
    return path.length_m


def _failed(
    requested_action: PlacementAction,
    failure: StepFailure,
    *,
    executed_action: PlacementAction | None = None,
    placement_check: PlacementCheck | None = None,
    pickup_pose: ManipulationPose | None = None,
    drop_pose: ManipulationPose | None = None,
    empty_path: PathResult | None = None,
    loaded_path: PathResult | None = None,
) -> StepOutcome:
    return StepOutcome(
        success=False,
        requested_action=requested_action,
        executed_action=executed_action,
        next_state=None,
        failure=failure,
        placement_check=placement_check,
        pickup_pose=pickup_pose,
        drop_pose=drop_pose,
        empty_path=empty_path,
        loaded_path=loaded_path,
        charged_cost_m=None,
    )