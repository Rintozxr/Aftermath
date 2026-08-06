"""Deterministic grid pathfinding for unloaded and loaded robot motion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import heapq
import math
from typing import Iterator

import numpy as np

from .geometry import (
    circle_overlaps_rect,
    circle_within_room,
    state_obstacle_rects,
)
from .scene import Rect, Scene
from .state import EpisodeState


Point = tuple[float, float]
GridIndex = tuple[int, int]
_EPSILON = 1e-9


class PathFailure(str, Enum):
    """Reason that a requested path could not be produced."""

    START_OUTSIDE_ROOM = "start_outside_room"
    GOAL_OUTSIDE_ROOM = "goal_outside_room"
    START_COLLISION = "start_collision"
    GOAL_COLLISION = "goal_collision"
    START_NOT_ON_FREE_GRID = "start_not_on_free_grid"
    GOAL_NOT_ON_FREE_GRID = "goal_not_on_free_grid"
    NO_PATH = "no_path"


@dataclass(frozen=True, slots=True)
class PathResult:
    """Shortest-path result with explicit reachability and failure state."""

    reachable: bool
    length_m: float | None
    points: tuple[Point, ...]
    failure: PathFailure | None = None

    def __post_init__(self) -> None:
        if self.reachable:
            if self.length_m is None or not math.isfinite(self.length_m):
                raise ValueError("A reachable path requires a finite length.")
            if self.length_m < 0.0:
                raise ValueError("Path length cannot be negative.")
            if not self.points:
                raise ValueError("A reachable path requires at least one point.")
            if self.failure is not None:
                raise ValueError("A reachable path cannot have a failure reason.")
        else:
            if self.length_m is not None:
                raise ValueError("An unreachable path cannot have a length.")
            if self.points:
                raise ValueError("An unreachable path cannot contain points.")
            if self.failure is None:
                raise ValueError("An unreachable path requires a failure reason.")


@dataclass(frozen=True, slots=True)
class PathGrid:
    """Reusable collision grid for one state and robot footprint."""

    room: Rect
    step: float
    collision_radius: float
    obstacles: tuple[Rect, ...]
    xs: np.ndarray
    ys: np.ndarray
    free: np.ndarray

    def __post_init__(self) -> None:
        if not math.isfinite(self.step) or self.step <= 0.0:
            raise ValueError("Path-grid step must be finite and positive.")
        if (
            not math.isfinite(self.collision_radius)
            or self.collision_radius < 0.0
        ):
            raise ValueError(
                "collision_radius must be finite and non-negative."
            )
        if self.free.dtype != np.bool_:
            raise TypeError("free must be a boolean NumPy array.")
        if self.free.shape != (len(self.ys), len(self.xs)):
            raise ValueError(
                "free shape must equal (len(ys), len(xs))."
            )

    @property
    def shape(self) -> tuple[int, int]:
        return self.free.shape

    def point_at(self, index: GridIndex) -> Point:
        row, column = index
        return float(self.xs[column]), float(self.ys[row])

    def exact_point_is_legal(self, point: Point) -> bool:
        if not circle_within_room(
            point,
            self.collision_radius,
            self.room,
        ):
            return False
        return not any(
            circle_overlaps_rect(
                point,
                self.collision_radius,
                obstacle,
            )
            for obstacle in self.obstacles
        )


def build_path_grid(
    scene: Scene,
    state: EpisodeState,
    *,
    collision_radius: float,
    exclude_box_id: str | None = None,
) -> PathGrid:
    """Build a reusable free-space grid for one robot-motion condition."""

    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )
    if (
        not isinstance(collision_radius, (int, float))
        or not math.isfinite(float(collision_radius))
        or collision_radius < 0.0
    ):
        raise ValueError(
            "collision_radius must be finite and non-negative."
        )

    step = scene.path_grid_step
    xs = np.arange(
        scene.room.x,
        scene.room.right + _EPSILON,
        step,
        dtype=float,
    )
    ys = np.arange(
        scene.room.y,
        scene.room.bottom + _EPSILON,
        step,
        dtype=float,
    )
    x_grid, y_grid = np.meshgrid(xs, ys)

    free = (
        (x_grid >= scene.room.x + collision_radius - _EPSILON)
        & (x_grid <= scene.room.right - collision_radius + _EPSILON)
        & (y_grid >= scene.room.y + collision_radius - _EPSILON)
        & (y_grid <= scene.room.bottom - collision_radius + _EPSILON)
    )
    obstacles = state_obstacle_rects(
        scene,
        state,
        exclude_box_id=exclude_box_id,
    )
    for obstacle in obstacles:
        dx = np.maximum(
            np.maximum(obstacle.x - x_grid, 0.0),
            x_grid - obstacle.right,
        )
        dy = np.maximum(
            np.maximum(obstacle.y - y_grid, 0.0),
            y_grid - obstacle.bottom,
        )
        free &= dx * dx + dy * dy >= collision_radius**2 - _EPSILON

    return PathGrid(
        room=scene.room,
        step=step,
        collision_radius=float(collision_radius),
        obstacles=obstacles,
        xs=xs,
        ys=ys,
        free=free.astype(bool, copy=False),
    )


def shortest_path(
    grid: PathGrid,
    start: Point,
    goal: Point,
) -> PathResult:
    """Find a shortest collision-free 8-connected path using A*."""

    _validate_point(start, field_name="start")
    _validate_point(goal, field_name="goal")

    if not circle_within_room(start, grid.collision_radius, grid.room):
        return _failure(PathFailure.START_OUTSIDE_ROOM)
    if not circle_within_room(goal, grid.collision_radius, grid.room):
        return _failure(PathFailure.GOAL_OUTSIDE_ROOM)
    if not grid.exact_point_is_legal(start):
        return _failure(PathFailure.START_COLLISION)
    if not grid.exact_point_is_legal(goal):
        return _failure(PathFailure.GOAL_COLLISION)

    start_index = _nearest_free_index(grid, start)
    if start_index is None:
        return _failure(PathFailure.START_NOT_ON_FREE_GRID)
    goal_index = _nearest_free_index(grid, goal)
    if goal_index is None:
        return _failure(PathFailure.GOAL_NOT_ON_FREE_GRID)

    if start_index == goal_index:
        direct_length = math.dist(start, goal)
        points = _deduplicate_points((start, goal))
        return PathResult(True, direct_length, points)

    search = _astar(grid, start_index, goal_index)
    if search is None:
        return _failure(PathFailure.NO_PATH)
    grid_cost, indices = search

    snapped_start = grid.point_at(start_index)
    snapped_goal = grid.point_at(goal_index)
    length = (
        math.dist(start, snapped_start)
        + grid_cost
        + math.dist(snapped_goal, goal)
    )
    points = _deduplicate_points(
        (
            start,
            *(grid.point_at(index) for index in indices),
            goal,
        )
    )
    return PathResult(True, length, points)


def find_path(
    scene: Scene,
    state: EpisodeState,
    start: Point,
    goal: Point,
    *,
    collision_radius: float,
    exclude_box_id: str | None = None,
) -> PathResult:
    """Convenience wrapper that builds a grid and finds one path."""

    grid = build_path_grid(
        scene,
        state,
        collision_radius=collision_radius,
        exclude_box_id=exclude_box_id,
    )
    return shortest_path(grid, start, goal)


def _astar(
    grid: PathGrid,
    start: GridIndex,
    goal: GridIndex,
) -> tuple[float, tuple[GridIndex, ...]] | None:
    frontier: list[tuple[float, float, int, int]] = []
    start_h = _grid_heuristic(start, goal, grid.step)
    heapq.heappush(frontier, (start_h, 0.0, start[0], start[1]))

    costs: dict[GridIndex, float] = {start: 0.0}
    parents: dict[GridIndex, GridIndex] = {}

    while frontier:
        _, current_cost, row, column = heapq.heappop(frontier)
        current = (row, column)
        if current_cost > costs.get(current, math.inf) + _EPSILON:
            continue
        if current == goal:
            return current_cost, _reconstruct_path(parents, start, goal)

        for neighbour, move_cost in _neighbours(grid, current):
            new_cost = current_cost + move_cost
            if new_cost + _EPSILON >= costs.get(neighbour, math.inf):
                continue
            costs[neighbour] = new_cost
            parents[neighbour] = current
            heuristic = _grid_heuristic(neighbour, goal, grid.step)
            heapq.heappush(
                frontier,
                (
                    new_cost + heuristic,
                    new_cost,
                    neighbour[0],
                    neighbour[1],
                ),
            )
    return None


def _neighbours(
    grid: PathGrid,
    current: GridIndex,
) -> Iterator[tuple[GridIndex, float]]:
    row, column = current
    height, width = grid.shape
    for row_delta in (-1, 0, 1):
        for column_delta in (-1, 0, 1):
            if row_delta == 0 and column_delta == 0:
                continue
            next_row = row + row_delta
            next_column = column + column_delta
            if not (0 <= next_row < height and 0 <= next_column < width):
                continue
            if not grid.free[next_row, next_column]:
                continue

            diagonal = row_delta != 0 and column_delta != 0
            if diagonal:
                # Prevent a circular robot from cutting through a blocked corner.
                if not grid.free[row, next_column]:
                    continue
                if not grid.free[next_row, column]:
                    continue
                move_cost = grid.step * math.sqrt(2.0)
            else:
                move_cost = grid.step
            yield (next_row, next_column), move_cost


def _nearest_free_index(
    grid: PathGrid,
    point: Point,
) -> GridIndex | None:
    x, y = point
    nearest_column = int(round((x - grid.room.x) / grid.step))
    nearest_row = int(round((y - grid.room.y) / grid.step))
    max_snap_distance = grid.step * math.sqrt(2.0) / 2.0 + _EPSILON

    candidates: list[tuple[float, int, int]] = []
    for row in range(nearest_row - 1, nearest_row + 2):
        for column in range(nearest_column - 1, nearest_column + 2):
            if not (
                0 <= row < grid.shape[0]
                and 0 <= column < grid.shape[1]
                and grid.free[row, column]
            ):
                continue
            candidate = grid.point_at((row, column))
            distance = math.dist(point, candidate)
            if distance <= max_snap_distance:
                candidates.append((distance, row, column))
    if not candidates:
        return None
    _, row, column = min(candidates)
    return row, column


def _grid_heuristic(
    first: GridIndex,
    second: GridIndex,
    step: float,
) -> float:
    row_distance = abs(first[0] - second[0])
    column_distance = abs(first[1] - second[1])
    diagonal = min(row_distance, column_distance)
    straight = max(row_distance, column_distance) - diagonal
    return step * (diagonal * math.sqrt(2.0) + straight)


def _reconstruct_path(
    parents: dict[GridIndex, GridIndex],
    start: GridIndex,
    goal: GridIndex,
) -> tuple[GridIndex, ...]:
    path = [goal]
    current = goal
    while current != start:
        current = parents[current]
        path.append(current)
    path.reverse()
    return tuple(path)


def _deduplicate_points(points: tuple[Point, ...]) -> tuple[Point, ...]:
    result: list[Point] = []
    for point in points:
        normalised = (float(point[0]), float(point[1]))
        if not result or not (
            math.isclose(
                result[-1][0],
                normalised[0],
                abs_tol=_EPSILON,
                rel_tol=0.0,
            )
            and math.isclose(
                result[-1][1],
                normalised[1],
                abs_tol=_EPSILON,
                rel_tol=0.0,
            )
        ):
            result.append(normalised)
    return tuple(result)


def _failure(reason: PathFailure) -> PathResult:
    return PathResult(False, None, (), reason)


def _validate_point(point: Point, *, field_name: str) -> None:
    if not isinstance(point, tuple) or len(point) != 2:
        raise TypeError(f"{field_name} must be a two-value tuple.")
    if not all(
        isinstance(value, (int, float)) and math.isfinite(float(value))
        for value in point
    ):
        raise ValueError(f"{field_name} coordinates must be finite numbers.")