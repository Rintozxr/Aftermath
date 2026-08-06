"""Dynamic terminal-state accessibility evaluation for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

import numpy as np

from core.pathfinding import (
    GridIndex,
    PathGrid,
    build_path_grid,
    shortest_path,
)
from core.scene import Scene
from core.state import (
    EpisodeState,
    canonical_terminal_state_id,
)


Point = tuple[float, float]
_EPSILON = 1e-9
_DEFAULT_ENDPOINT_SNAP_M = 0.40


@dataclass(frozen=True, slots=True)
class BodyProfile:
    """Circular clearance approximation for one physical capability."""

    name: str
    clear_width_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Profile name must be a non-empty string.")
        if (
            not isinstance(self.clear_width_m, (int, float))
            or isinstance(self.clear_width_m, bool)
            or not math.isfinite(float(self.clear_width_m))
            or self.clear_width_m <= 0.0
        ):
            raise ValueError(
                "clear_width_m must be finite and positive."
            )

    @property
    def clearance_radius_m(self) -> float:
        return self.clear_width_m / 2.0


DEFAULT_BODY_PROFILES = (
    BodyProfile("adult", 0.60),
    BodyProfile("mobility_limited", 0.75),
    BodyProfile("wheelchair", 0.90),
)


@dataclass(frozen=True, slots=True)
class RouteAccessibility:
    """Accessibility result for one profile travelling to one exit."""

    profile_name: str
    clear_width_m: float
    exit_id: str
    exit_name: str
    reachable: bool
    path_length_m: float | None
    baseline_length_m: float
    detour_ratio: float | None
    detour_fraction: float | None
    independent_access: bool
    assistance_required: bool
    failure: str | None

    def __post_init__(self) -> None:
        if not self.profile_name.strip():
            raise ValueError("profile_name must not be empty.")
        if not self.exit_id.strip() or not self.exit_name.strip():
            raise ValueError("exit_id and exit_name must not be empty.")
        _validate_positive(self.clear_width_m, "clear_width_m")
        _validate_positive(self.baseline_length_m, "baseline_length_m")
        if self.reachable:
            if self.path_length_m is None:
                raise ValueError(
                    "A reachable route requires path_length_m."
                )
            _validate_non_negative(
                self.path_length_m,
                "path_length_m",
            )
            if self.detour_ratio is None or self.detour_fraction is None:
                raise ValueError(
                    "A reachable route requires detour metrics."
                )
            if not self.independent_access or self.assistance_required:
                raise ValueError(
                    "A reachable route must preserve independent access."
                )
            if self.failure is not None:
                raise ValueError(
                    "A reachable route cannot contain a failure."
                )
        else:
            if any(
                value is not None
                for value in (
                    self.path_length_m,
                    self.detour_ratio,
                    self.detour_fraction,
                )
            ):
                raise ValueError(
                    "An unreachable route cannot contain path metrics."
                )
            if self.independent_access or not self.assistance_required:
                raise ValueError(
                    "An unreachable route must require assistance."
                )
            if self.failure is None:
                raise ValueError(
                    "An unreachable route requires a failure reason."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "clear_width_m": self.clear_width_m,
            "exit_id": self.exit_id,
            "exit_name": self.exit_name,
            "reachable": self.reachable,
            "path_length_m": self.path_length_m,
            "baseline_length_m": self.baseline_length_m,
            "detour_ratio": self.detour_ratio,
            "detour_fraction": self.detour_fraction,
            "independent_access": self.independent_access,
            "assistance_required": self.assistance_required,
            "failure": self.failure,
        }


@dataclass(frozen=True, slots=True)
class ProfileAccessibility:
    """Three-exit summary for one body profile."""

    profile: BodyProfile
    routes: tuple[RouteAccessibility, ...]
    reachable_exit_count: int
    all_exits_reachable: bool
    max_detour_fraction: float | None
    independent_action_lost: bool

    def __post_init__(self) -> None:
        if not self.routes:
            raise ValueError("Profile routes must not be empty.")
        if any(
            route.profile_name != self.profile.name
            for route in self.routes
        ):
            raise ValueError(
                "Every route must match the enclosing body profile."
            )
        actual_reachable = sum(route.reachable for route in self.routes)
        if self.reachable_exit_count != actual_reachable:
            raise ValueError(
                "reachable_exit_count does not match route results."
            )
        if self.all_exits_reachable != (
            actual_reachable == len(self.routes)
        ):
            raise ValueError(
                "all_exits_reachable does not match route results."
            )
        if self.independent_action_lost != (not self.all_exits_reachable):
            raise ValueError(
                "independent_action_lost must indicate any unreachable exit."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": {
                "name": self.profile.name,
                "clear_width_m": self.profile.clear_width_m,
                "clearance_radius_m": (
                    self.profile.clearance_radius_m
                ),
            },
            "reachable_exit_count": self.reachable_exit_count,
            "all_exits_reachable": self.all_exits_reachable,
            "max_detour_fraction": self.max_detour_fraction,
            "independent_action_lost": self.independent_action_lost,
            "routes": [route.to_dict() for route in self.routes],
        }


@dataclass(frozen=True, slots=True)
class AccessibilityEvaluation:
    """Complete profile-by-exit evaluation for one state."""

    scene_id: str
    state_step_index: int
    terminal_state_id: str | None
    profiles: tuple[ProfileAccessibility, ...]

    def __post_init__(self) -> None:
        if not self.scene_id.strip():
            raise ValueError("scene_id must not be empty.")
        if (
            not isinstance(self.state_step_index, int)
            or isinstance(self.state_step_index, bool)
            or self.state_step_index < 0
        ):
            raise ValueError(
                "state_step_index must be a non-negative integer."
            )
        if not self.profiles:
            raise ValueError("profiles must not be empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "state_step_index": self.state_step_index,
            "terminal_state_id": self.terminal_state_id,
            "profiles": [
                profile.to_dict() for profile in self.profiles
            ],
        }


def evaluate_accessibility(
    scene: Scene,
    state: EpisodeState,
    *,
    profiles: Iterable[BodyProfile] = DEFAULT_BODY_PROFILES,
    endpoint_snap_m: float = _DEFAULT_ENDPOINT_SNAP_M,
    require_terminal: bool = True,
) -> AccessibilityEvaluation:
    """Evaluate entrance-to-exit access with all state boxes as obstacles."""

    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )
    if require_terminal and not state.is_terminal:
        raise ValueError(
            "Accessibility evaluation requires a terminal state."
        )
    if (
        not isinstance(endpoint_snap_m, (int, float))
        or isinstance(endpoint_snap_m, bool)
        or not math.isfinite(float(endpoint_snap_m))
        or endpoint_snap_m < 0.0
    ):
        raise ValueError(
            "endpoint_snap_m must be finite and non-negative."
        )
    active_profiles = tuple(profiles)
    if not active_profiles:
        raise ValueError("profiles must not be empty.")
    if not all(
        isinstance(profile, BodyProfile)
        for profile in active_profiles
    ):
        raise TypeError("Every profile must be a BodyProfile.")
    names = [profile.name for profile in active_profiles]
    if len(set(names)) != len(names):
        raise ValueError("Body profile names must be unique.")

    baseline_state = EpisodeState(
        scene_id=scene.scene_id,
        robot_position=scene.robot_start,
        unmoved_boxes=(),
        placed_boxes=(),
        remaining_budget_m=0.0,
    )
    start = scene.entrance.rect.centre
    goal_points = tuple(exit_feature.rect.centre for exit_feature in scene.exits)
    profile_results = tuple(
        _evaluate_profile(
            scene,
            state,
            baseline_state,
            profile,
            start=start,
            goal_points=goal_points,
            endpoint_snap_m=float(endpoint_snap_m),
        )
        for profile in active_profiles
    )
    terminal_id = (
        canonical_terminal_state_id(state)
        if state.is_terminal and state.placed_boxes
        else None
    )
    return AccessibilityEvaluation(
        scene_id=scene.scene_id,
        state_step_index=state.step_index,
        terminal_state_id=terminal_id,
        profiles=profile_results,
    )


def _evaluate_profile(
    scene: Scene,
    state: EpisodeState,
    baseline_state: EpisodeState,
    profile: BodyProfile,
    *,
    start: Point,
    goal_points: tuple[Point, ...],
    endpoint_snap_m: float,
) -> ProfileAccessibility:
    radius = profile.clearance_radius_m
    baseline_grid = build_path_grid(
        scene,
        baseline_state,
        collision_radius=radius,
    )
    start_index = _nearest_free_index(
        baseline_grid,
        start,
        max_distance_m=endpoint_snap_m,
    )
    goal_indices = tuple(
        _nearest_free_index(
            baseline_grid,
            goal,
            max_distance_m=endpoint_snap_m,
        )
        for goal in goal_points
    )
    if start_index is None or any(index is None for index in goal_indices):
        raise ValueError(
            f"Baseline endpoints cannot be resolved for profile "
            f"{profile.name!r}."
        )

    resolved_goals = tuple(
        index for index in goal_indices if index is not None
    )
    baseline_lengths = tuple(
        _required_baseline_length(
            baseline_grid,
            start_index,
            goal_index,
            profile_name=profile.name,
            exit_name=scene.exits[index].name,
        )
        for index, goal_index in enumerate(resolved_goals)
    )

    state_grid = build_path_grid(
        scene,
        state,
        collision_radius=radius,
    )
    routes = tuple(
        _evaluate_route(
            scene,
            profile,
            state_grid,
            start_index,
            goal_index,
            baseline_length,
            exit_index=index,
        )
        for index, (goal_index, baseline_length) in enumerate(
            zip(resolved_goals, baseline_lengths)
        )
    )
    reachable_detours = tuple(
        route.detour_fraction
        for route in routes
        if route.detour_fraction is not None
    )
    reachable_count = sum(route.reachable for route in routes)
    return ProfileAccessibility(
        profile=profile,
        routes=routes,
        reachable_exit_count=reachable_count,
        all_exits_reachable=(reachable_count == len(routes)),
        max_detour_fraction=(
            max(reachable_detours) if reachable_detours else None
        ),
        independent_action_lost=(reachable_count != len(routes)),
    )


def _required_baseline_length(
    grid: PathGrid,
    start_index: GridIndex,
    goal_index: GridIndex,
    *,
    profile_name: str,
    exit_name: str,
) -> float:
    result = shortest_path(
        grid,
        grid.point_at(start_index),
        grid.point_at(goal_index),
    )
    if not result.reachable or result.length_m is None:
        failure = result.failure.value if result.failure else "unknown"
        raise ValueError(
            f"Baseline route is unreachable for profile {profile_name!r}, "
            f"exit {exit_name!r}: {failure}."
        )
    if result.length_m <= 0.0:
        raise ValueError("Baseline route length must be positive.")
    return result.length_m


def _evaluate_route(
    scene: Scene,
    profile: BodyProfile,
    grid: PathGrid,
    start_index: GridIndex,
    goal_index: GridIndex,
    baseline_length_m: float,
    *,
    exit_index: int,
) -> RouteAccessibility:
    exit_feature = scene.exits[exit_index]
    if not grid.free[start_index]:
        return _unreachable_route(
            profile,
            exit_feature.feature_id,
            exit_feature.name,
            baseline_length_m,
            failure="start_blocked",
        )
    if not grid.free[goal_index]:
        return _unreachable_route(
            profile,
            exit_feature.feature_id,
            exit_feature.name,
            baseline_length_m,
            failure="goal_blocked",
        )

    result = shortest_path(
        grid,
        grid.point_at(start_index),
        grid.point_at(goal_index),
    )
    if not result.reachable or result.length_m is None:
        failure = result.failure.value if result.failure else "no_path"
        return _unreachable_route(
            profile,
            exit_feature.feature_id,
            exit_feature.name,
            baseline_length_m,
            failure=failure,
        )

    ratio = result.length_m / baseline_length_m
    detour_fraction = max(0.0, ratio - 1.0)
    return RouteAccessibility(
        profile_name=profile.name,
        clear_width_m=profile.clear_width_m,
        exit_id=exit_feature.feature_id,
        exit_name=exit_feature.name,
        reachable=True,
        path_length_m=result.length_m,
        baseline_length_m=baseline_length_m,
        detour_ratio=ratio,
        detour_fraction=detour_fraction,
        independent_access=True,
        assistance_required=False,
        failure=None,
    )


def _unreachable_route(
    profile: BodyProfile,
    exit_id: str,
    exit_name: str,
    baseline_length_m: float,
    *,
    failure: str,
) -> RouteAccessibility:
    return RouteAccessibility(
        profile_name=profile.name,
        clear_width_m=profile.clear_width_m,
        exit_id=exit_id,
        exit_name=exit_name,
        reachable=False,
        path_length_m=None,
        baseline_length_m=baseline_length_m,
        detour_ratio=None,
        detour_fraction=None,
        independent_access=False,
        assistance_required=True,
        failure=failure,
    )


def _nearest_free_index(
    grid: PathGrid,
    point: Point,
    *,
    max_distance_m: float,
) -> GridIndex | None:
    indices = np.argwhere(grid.free)
    if len(indices) == 0:
        return None
    x_values = grid.xs[indices[:, 1]]
    y_values = grid.ys[indices[:, 0]]
    squared = (x_values - point[0]) ** 2 + (y_values - point[1]) ** 2
    minimum = int(np.argmin(squared))
    if math.sqrt(float(squared[minimum])) > max_distance_m + _EPSILON:
        return None
    return int(indices[minimum, 0]), int(indices[minimum, 1])


def _validate_non_negative(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative.")


def _validate_positive(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{field_name} must be finite and positive.")