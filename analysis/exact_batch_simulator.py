"""Exact batched transitions for the frozen AFTERMATH simulator semantics.

This analysis-only adapter changes no action, state, collision, cost, or
tie-breaking rule.  It only reuses grids and replaces repeated point-to-point
A* calls on one loaded grid with one Dijkstra distance map per reachable
pickup pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Sequence

from core.actions import (
    ManipulationPose,
    PlacementAction,
    candidate_manipulation_poses,
    placement_rect,
    snap_target_to_lattice,
)
from core.geometry import check_box_placement, circle_overlaps_rect, circle_within_room
from core.pathfinding import (
    GridIndex,
    PathFailure,
    PathGrid,
    PathResult,
    _deduplicate_points,
    _nearest_free_index,
    _neighbours,
    build_path_grid,
)
from core.scene import Scene
from core.simulator import (
    SimulatorConfig,
    StepFailure,
    StepOutcome,
    _failed,
    _reachable_pickup_paths,
)
from core.state import EpisodeState, PlacedBox


_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class BatchDiagnostics:
    action_count: int
    unloaded_grid_build_count: int
    loaded_grid_build_count: int
    loaded_distance_map_count: int
    loaded_path_query_count: int


@dataclass(frozen=True, slots=True)
class BatchSimulationResult:
    outcomes: tuple[StepOutcome, ...]
    diagnostics: BatchDiagnostics


@dataclass(frozen=True, slots=True)
class _GridDistanceMap:
    grid: PathGrid
    start: tuple[float, float]
    start_index: GridIndex
    costs: dict[GridIndex, float]
    parents: dict[GridIndex, GridIndex]

    @classmethod
    def build(
        cls,
        grid: PathGrid,
        start: tuple[float, float],
    ) -> _GridDistanceMap | None:
        if not circle_within_room(start, grid.collision_radius, grid.room):
            return None
        if not grid.exact_point_is_legal(start):
            return None
        start_index = _nearest_free_index(grid, start)
        if start_index is None:
            return None

        frontier: list[tuple[float, int, int]] = [
            (0.0, start_index[0], start_index[1])
        ]
        costs: dict[GridIndex, float] = {start_index: 0.0}
        parents: dict[GridIndex, GridIndex] = {}
        while frontier:
            current_cost, row, column = heapq.heappop(frontier)
            current = (row, column)
            if current_cost > costs.get(current, math.inf) + _EPSILON:
                continue
            for neighbour, move_cost in _neighbours(grid, current):
                new_cost = current_cost + move_cost
                if new_cost + _EPSILON >= costs.get(neighbour, math.inf):
                    continue
                costs[neighbour] = new_cost
                parents[neighbour] = current
                heapq.heappush(
                    frontier,
                    (new_cost, neighbour[0], neighbour[1]),
                )
        return cls(grid, start, start_index, costs, parents)

    def path_to(self, goal: tuple[float, float]) -> PathResult:
        if not circle_within_room(goal, self.grid.collision_radius, self.grid.room):
            return _failure_path(PathFailure.GOAL_OUTSIDE_ROOM)
        if not self.grid.exact_point_is_legal(goal):
            return _failure_path(PathFailure.GOAL_COLLISION)
        goal_index = _nearest_free_index(self.grid, goal)
        if goal_index is None:
            return _failure_path(PathFailure.GOAL_NOT_ON_FREE_GRID)
        if goal_index == self.start_index:
            return PathResult(
                True,
                math.dist(self.start, goal),
                _deduplicate_points((self.start, goal)),
            )
        grid_cost = self.costs.get(goal_index)
        if grid_cost is None:
            return _failure_path(PathFailure.NO_PATH)

        reverse_indices = [goal_index]
        current = goal_index
        while current != self.start_index:
            current = self.parents[current]
            reverse_indices.append(current)
        indices = tuple(reversed(reverse_indices))
        snapped_start = self.grid.point_at(self.start_index)
        snapped_goal = self.grid.point_at(goal_index)
        length = (
            math.dist(self.start, snapped_start)
            + grid_cost
            + math.dist(snapped_goal, goal)
        )
        points = _deduplicate_points(
            (
                self.start,
                *(self.grid.point_at(index) for index in indices),
                goal,
            )
        )
        return PathResult(True, length, points)


@dataclass(frozen=True, slots=True)
class _PreparedAction:
    index: int
    requested: PlacementAction
    executed: PlacementAction
    target_rect: object
    placement_check: object


def simulate_steps_batch(
    scene: Scene,
    state: EpisodeState,
    actions: Sequence[PlacementAction],
    *,
    config: SimulatorConfig | None = None,
) -> BatchSimulationResult:
    """Evaluate independent one-step actions from one state exactly in batch."""

    requested_actions = tuple(actions)
    if not all(isinstance(action, PlacementAction) for action in requested_actions):
        raise TypeError("Every action must be a PlacementAction.")
    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )
    active_config = config or SimulatorConfig()
    outcomes: list[StepOutcome | None] = [None] * len(requested_actions)
    if state.is_terminal:
        terminal_outcomes = tuple(
            _failed(action, StepFailure.TERMINAL_STATE)
            for action in requested_actions
        )
        return BatchSimulationResult(
            terminal_outcomes,
            BatchDiagnostics(len(requested_actions), 0, 0, 0, 0),
        )

    prepared_by_box: dict[str, list[_PreparedAction]] = {}
    for index, action in enumerate(requested_actions):
        try:
            state.get_unmoved_box(action.box_id)
        except KeyError:
            outcomes[index] = _failed(action, StepFailure.BOX_NOT_AVAILABLE)
            continue
        executed = PlacementAction(
            action.box_id,
            snap_target_to_lattice(action.target_center, scene),
        )
        placement_check = check_box_placement(scene, state, executed)
        if not placement_check.is_legal:
            outcomes[index] = _failed(
                action,
                StepFailure.ILLEGAL_PLACEMENT,
                executed_action=executed,
                placement_check=placement_check,
            )
            continue
        prepared_by_box.setdefault(action.box_id, []).append(
            _PreparedAction(
                index,
                action,
                executed,
                placement_rect(executed, scene),
                placement_check,
            )
        )

    unloaded_grid_builds = 0
    loaded_grid_builds = 0
    distance_maps = 0
    path_queries = 0
    unloaded_grid: PathGrid | None = None
    if prepared_by_box:
        unloaded_grid = build_path_grid(
            scene,
            state,
            collision_radius=scene.robot_spec.unloaded_collision_radius,
        )
        unloaded_grid_builds = 1

    for box_id, prepared_actions in prepared_by_box.items():
        box = state.get_unmoved_box(box_id)
        pickup_poses = candidate_manipulation_poses(box.rect, scene.robot_spec)
        if unloaded_grid is None:
            raise RuntimeError("Prepared actions require an unloaded grid.")
        reachable_pickups = _reachable_pickup_paths(
            unloaded_grid,
            state,
            pickup_poses,
        )
        if not reachable_pickups:
            for prepared in prepared_actions:
                outcomes[prepared.index] = _failed(
                    prepared.requested,
                    StepFailure.NO_REACHABLE_PICKUP_POSE,
                    executed_action=prepared.executed,
                    placement_check=prepared.placement_check,
                )
            continue

        loaded_grid = build_path_grid(
            scene,
            state,
            collision_radius=scene.robot_spec.loaded_collision_radius,
            exclude_box_id=box_id,
        )
        loaded_grid_builds += 1
        loaded_maps: dict[ManipulationPose, _GridDistanceMap] = {}
        for pickup_pose, _ in reachable_pickups:
            distance_map = _GridDistanceMap.build(loaded_grid, pickup_pose.center)
            if distance_map is not None:
                loaded_maps[pickup_pose] = distance_map
                distance_maps += 1

        for prepared in prepared_actions:
            drop_poses = candidate_manipulation_poses(
                prepared.target_rect,
                scene.robot_spec,
            )
            best: tuple[
                ManipulationPose,
                ManipulationPose,
                PathResult,
                PathResult,
                float,
            ] | None = None
            for pickup_pose, empty_path in reachable_pickups:
                distance_map = loaded_maps.get(pickup_pose)
                if distance_map is None:
                    continue
                for drop_pose in drop_poses:
                    if circle_overlaps_rect(
                        drop_pose.center,
                        scene.robot_spec.unloaded_collision_radius,
                        prepared.target_rect,
                    ):
                        continue
                    path_queries += 1
                    loaded_path = distance_map.path_to(drop_pose.center)
                    if not loaded_path.reachable:
                        continue
                    if empty_path.length_m is None or loaded_path.length_m is None:
                        raise RuntimeError("Reachable paths require lengths.")
                    charged_cost = (
                        empty_path.length_m
                        + active_config.loaded_cost_weight * loaded_path.length_m
                    )
                    if best is None or charged_cost < best[4] - _EPSILON:
                        best = (
                            pickup_pose,
                            drop_pose,
                            empty_path,
                            loaded_path,
                            charged_cost,
                        )

            if best is None:
                outcomes[prepared.index] = _failed(
                    prepared.requested,
                    StepFailure.NO_FEASIBLE_TRANSPORT_PATH,
                    executed_action=prepared.executed,
                    placement_check=prepared.placement_check,
                )
                continue
            pickup_pose, drop_pose, empty_path, loaded_path, charged_cost = best
            if charged_cost > state.remaining_budget_m + _EPSILON:
                outcomes[prepared.index] = _failed(
                    prepared.requested,
                    StepFailure.BUDGET_EXCEEDED,
                    executed_action=prepared.executed,
                    placement_check=prepared.placement_check,
                    pickup_pose=pickup_pose,
                    drop_pose=drop_pose,
                    empty_path=empty_path,
                    loaded_path=loaded_path,
                )
                continue

            next_step = state.step_index + 1
            placed = PlacedBox(
                box_id=box_id,
                rect=prepared.target_rect,
                placed_at_step=next_step,
            )
            next_state = EpisodeState(
                scene_id=state.scene_id,
                robot_position=drop_pose.center,
                unmoved_boxes=tuple(
                    candidate
                    for candidate in state.unmoved_boxes
                    if candidate.box_id != box_id
                ),
                placed_boxes=(*state.placed_boxes, placed),
                remaining_budget_m=max(0.0, state.remaining_budget_m - charged_cost),
                empty_travel_cost_m=(
                    state.empty_travel_cost_m + _required_length(empty_path)
                ),
                loaded_travel_cost_m=(
                    state.loaded_travel_cost_m + _required_length(loaded_path)
                ),
                step_index=next_step,
            )
            outcomes[prepared.index] = StepOutcome(
                success=True,
                requested_action=prepared.requested,
                executed_action=prepared.executed,
                next_state=next_state,
                failure=None,
                placement_check=prepared.placement_check,
                pickup_pose=pickup_pose,
                drop_pose=drop_pose,
                empty_path=empty_path,
                loaded_path=loaded_path,
                charged_cost_m=charged_cost,
            )

    if any(outcome is None for outcome in outcomes):
        raise RuntimeError("Batch evaluator left an action without an outcome.")
    return BatchSimulationResult(
        tuple(outcome for outcome in outcomes if outcome is not None),
        BatchDiagnostics(
            len(requested_actions),
            unloaded_grid_builds,
            loaded_grid_builds,
            distance_maps,
            path_queries,
        ),
    )


def _failure_path(failure: PathFailure) -> PathResult:
    return PathResult(False, None, (), failure)


def _required_length(path: PathResult) -> float:
    if not path.reachable or path.length_m is None:
        raise ValueError("Expected a reachable path with finite length.")
    return path.length_m