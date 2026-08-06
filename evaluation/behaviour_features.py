"""Descriptive terminal-placement features for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from core.scene import NamedRect, Rect, Scene
from core.state import (
    EpisodeState,
    canonical_terminal_state_id,
)


Point = tuple[float, float]
_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class BehaviourFeatureConfig:
    """Explicit geometric thresholds used by the descriptive features."""

    cluster_gap_m: float = 0.10
    wall_gap_m: float = 0.10
    fixed_obstacle_gap_m: float = 0.10

    def __post_init__(self) -> None:
        for field_name, value in (
            ("cluster_gap_m", self.cluster_gap_m),
            ("wall_gap_m", self.wall_gap_m),
            ("fixed_obstacle_gap_m", self.fixed_obstacle_gap_m),
        ):
            _validate_non_negative_finite(value, field_name)

    def to_dict(self) -> dict[str, float]:
        return {
            "cluster_gap_m": self.cluster_gap_m,
            "wall_gap_m": self.wall_gap_m,
            "fixed_obstacle_gap_m": self.fixed_obstacle_gap_m,
        }


@dataclass(frozen=True, slots=True)
class ExitDistanceFeatures:
    """Box-centre distances to one exit centre."""

    exit_id: str
    exit_name: str
    minimum_box_center_distance_m: float
    mean_box_center_distance_m: float

    def __post_init__(self) -> None:
        if not self.exit_id.strip() or not self.exit_name.strip():
            raise ValueError("exit_id and exit_name must be non-empty.")
        _validate_non_negative_finite(
            self.minimum_box_center_distance_m,
            "minimum_box_center_distance_m",
        )
        _validate_non_negative_finite(
            self.mean_box_center_distance_m,
            "mean_box_center_distance_m",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_id": self.exit_id,
            "exit_name": self.exit_name,
            "minimum_box_center_distance_m": (
                self.minimum_box_center_distance_m
            ),
            "mean_box_center_distance_m": (
                self.mean_box_center_distance_m
            ),
        }


@dataclass(frozen=True, slots=True)
class BehaviourFeatures:
    """Planner-neutral spatial description of one terminal placement."""

    scene_id: str
    terminal_state_id: str
    placed_box_count: int
    config: BehaviourFeatureConfig
    placement_centroid: Point
    radius_of_gyration_m: float
    x_span_m: float
    y_span_m: float
    mean_pairwise_center_distance_m: float
    minimum_pairwise_center_distance_m: float
    maximum_pairwise_center_distance_m: float
    cluster_count: int
    largest_cluster_size: int
    singleton_cluster_count: int
    along_wall_count: int
    along_wall_fraction: float
    along_fixed_obstacle_edge_count: int
    along_fixed_obstacle_edge_fraction: float
    minimum_entrance_center_distance_m: float
    mean_entrance_center_distance_m: float
    exit_distances: tuple[ExitDistanceFeatures, ...]

    def __post_init__(self) -> None:
        if not self.scene_id.strip() or not self.terminal_state_id.strip():
            raise ValueError(
                "scene_id and terminal_state_id must be non-empty."
            )
        _validate_positive_integer(
            self.placed_box_count,
            "placed_box_count",
        )
        _validate_point(self.placement_centroid, "placement_centroid")
        for field_name, value in (
            ("radius_of_gyration_m", self.radius_of_gyration_m),
            ("x_span_m", self.x_span_m),
            ("y_span_m", self.y_span_m),
            (
                "mean_pairwise_center_distance_m",
                self.mean_pairwise_center_distance_m,
            ),
            (
                "minimum_pairwise_center_distance_m",
                self.minimum_pairwise_center_distance_m,
            ),
            (
                "maximum_pairwise_center_distance_m",
                self.maximum_pairwise_center_distance_m,
            ),
            (
                "minimum_entrance_center_distance_m",
                self.minimum_entrance_center_distance_m,
            ),
            (
                "mean_entrance_center_distance_m",
                self.mean_entrance_center_distance_m,
            ),
        ):
            _validate_non_negative_finite(value, field_name)
        for field_name, value in (
            ("cluster_count", self.cluster_count),
            ("largest_cluster_size", self.largest_cluster_size),
            ("singleton_cluster_count", self.singleton_cluster_count),
            ("along_wall_count", self.along_wall_count),
            (
                "along_fixed_obstacle_edge_count",
                self.along_fixed_obstacle_edge_count,
            ),
        ):
            _validate_non_negative_integer(value, field_name)
        if not 1 <= self.cluster_count <= self.placed_box_count:
            raise ValueError(
                "cluster_count must be between one and placed_box_count."
            )
        if not 1 <= self.largest_cluster_size <= self.placed_box_count:
            raise ValueError(
                "largest_cluster_size must be between one and "
                "placed_box_count."
            )
        if self.singleton_cluster_count > self.cluster_count:
            raise ValueError(
                "singleton_cluster_count cannot exceed cluster_count."
            )
        for count_name, count in (
            ("along_wall_count", self.along_wall_count),
            (
                "along_fixed_obstacle_edge_count",
                self.along_fixed_obstacle_edge_count,
            ),
        ):
            if count > self.placed_box_count:
                raise ValueError(
                    f"{count_name} cannot exceed placed_box_count."
                )
        for field_name, value in (
            ("along_wall_fraction", self.along_wall_fraction),
            (
                "along_fixed_obstacle_edge_fraction",
                self.along_fixed_obstacle_edge_fraction,
            ),
        ):
            _validate_fraction(value, field_name)
        if not self.exit_distances:
            raise ValueError("exit_distances must not be empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "terminal_state_id": self.terminal_state_id,
            "placed_box_count": self.placed_box_count,
            "config": self.config.to_dict(),
            "placement_centroid": list(self.placement_centroid),
            "radius_of_gyration_m": self.radius_of_gyration_m,
            "x_span_m": self.x_span_m,
            "y_span_m": self.y_span_m,
            "mean_pairwise_center_distance_m": (
                self.mean_pairwise_center_distance_m
            ),
            "minimum_pairwise_center_distance_m": (
                self.minimum_pairwise_center_distance_m
            ),
            "maximum_pairwise_center_distance_m": (
                self.maximum_pairwise_center_distance_m
            ),
            "cluster_count": self.cluster_count,
            "largest_cluster_size": self.largest_cluster_size,
            "singleton_cluster_count": self.singleton_cluster_count,
            "along_wall_count": self.along_wall_count,
            "along_wall_fraction": self.along_wall_fraction,
            "along_fixed_obstacle_edge_count": (
                self.along_fixed_obstacle_edge_count
            ),
            "along_fixed_obstacle_edge_fraction": (
                self.along_fixed_obstacle_edge_fraction
            ),
            "minimum_entrance_center_distance_m": (
                self.minimum_entrance_center_distance_m
            ),
            "mean_entrance_center_distance_m": (
                self.mean_entrance_center_distance_m
            ),
            "exit_distances": [
                item.to_dict() for item in self.exit_distances
            ],
        }


def extract_behaviour_features(
    scene: Scene,
    state: EpisodeState,
    *,
    config: BehaviourFeatureConfig | None = None,
) -> BehaviourFeatures:
    """Extract descriptive geometry without assigning behaviour labels."""

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    if not isinstance(state, EpisodeState):
        raise TypeError("state must be an EpisodeState.")
    active_config = (
        BehaviourFeatureConfig() if config is None else config
    )
    if not isinstance(active_config, BehaviourFeatureConfig):
        raise TypeError("config must be a BehaviourFeatureConfig.")
    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, "
            f"state.scene_id={state.scene_id!r}."
        )
    if not state.is_terminal:
        raise ValueError(
            "Behaviour features require a terminal state."
        )
    expected_ids = {box.box_id for box in scene.initial_boxes}
    placed_ids = {box.box_id for box in state.placed_boxes}
    if placed_ids != expected_ids:
        raise ValueError(
            "Terminal placed-box IDs must match the scene's initial boxes."
        )
    if len(state.placed_boxes) < 2:
        raise ValueError(
            "Pairwise behaviour features require at least two boxes."
        )

    # Canonical spatial ordering prevents exchangeable box identities or
    # placement-history order from changing floating-point aggregation.
    rectangles = tuple(
        sorted(
            (box.rect for box in state.placed_boxes),
            key=lambda rect: (rect.centre[0], rect.centre[1]),
        )
    )
    centers = tuple(rect.centre for rect in rectangles)
    count = len(rectangles)
    centroid = (
        math.fsum(point[0] for point in centers) / count,
        math.fsum(point[1] for point in centers) / count,
    )
    pairwise = tuple(
        _point_distance(centers[first], centers[second])
        for first in range(count)
        for second in range(first + 1, count)
    )
    cluster_sizes = _cluster_sizes(
        rectangles,
        maximum_gap_m=active_config.cluster_gap_m,
    )
    along_wall_count = sum(
        _wall_clearance(rect, scene.room)
        <= active_config.wall_gap_m + _EPSILON
        for rect in rectangles
    )
    fixed_rectangles = tuple(
        obstacle.rect for obstacle in scene.fixed_obstacles
    )
    along_fixed_count = sum(
        min(
            _rect_distance(rect, obstacle)
            for obstacle in fixed_rectangles
        )
        <= active_config.fixed_obstacle_gap_m + _EPSILON
        for rect in rectangles
    )
    entrance_distances = tuple(
        _point_distance(center, scene.entrance.rect.centre)
        for center in centers
    )
    exit_distances = tuple(
        _exit_distance_features(exit_feature, centers)
        for exit_feature in scene.exits
    )

    return BehaviourFeatures(
        scene_id=scene.scene_id,
        terminal_state_id=canonical_terminal_state_id(state),
        placed_box_count=count,
        config=active_config,
        placement_centroid=centroid,
        radius_of_gyration_m=math.sqrt(
            math.fsum(
                _point_distance(center, centroid) ** 2
                for center in centers
            )
            / count
        ),
        x_span_m=max(point[0] for point in centers)
        - min(point[0] for point in centers),
        y_span_m=max(point[1] for point in centers)
        - min(point[1] for point in centers),
        mean_pairwise_center_distance_m=(
            math.fsum(pairwise) / len(pairwise)
        ),
        minimum_pairwise_center_distance_m=min(pairwise),
        maximum_pairwise_center_distance_m=max(pairwise),
        cluster_count=len(cluster_sizes),
        largest_cluster_size=max(cluster_sizes),
        singleton_cluster_count=sum(
            size == 1 for size in cluster_sizes
        ),
        along_wall_count=along_wall_count,
        along_wall_fraction=along_wall_count / count,
        along_fixed_obstacle_edge_count=along_fixed_count,
        along_fixed_obstacle_edge_fraction=along_fixed_count / count,
        minimum_entrance_center_distance_m=min(entrance_distances),
        mean_entrance_center_distance_m=(
            math.fsum(entrance_distances) / count
        ),
        exit_distances=exit_distances,
    )


def _exit_distance_features(
    exit_feature: NamedRect,
    centers: tuple[Point, ...],
) -> ExitDistanceFeatures:
    distances = tuple(
        _point_distance(center, exit_feature.rect.centre)
        for center in centers
    )
    return ExitDistanceFeatures(
        exit_id=exit_feature.feature_id,
        exit_name=exit_feature.name,
        minimum_box_center_distance_m=min(distances),
        mean_box_center_distance_m=(
            math.fsum(distances) / len(distances)
        ),
    )


def _cluster_sizes(
    rectangles: tuple[Rect, ...],
    *,
    maximum_gap_m: float,
) -> tuple[int, ...]:
    parents = list(range(len(rectangles)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[max(first_root, second_root)] = min(
                first_root,
                second_root,
            )

    for first in range(len(rectangles)):
        for second in range(first + 1, len(rectangles)):
            if (
                _rect_distance(rectangles[first], rectangles[second])
                <= maximum_gap_m + _EPSILON
            ):
                union(first, second)

    sizes: dict[int, int] = {}
    for index in range(len(rectangles)):
        root = find(index)
        sizes[root] = sizes.get(root, 0) + 1
    return tuple(sorted(sizes.values(), reverse=True))


def _wall_clearance(rectangle: Rect, room: Rect) -> float:
    return min(
        rectangle.x - room.x,
        rectangle.y - room.y,
        room.right - rectangle.right,
        room.bottom - rectangle.bottom,
    )


def _rect_distance(first: Rect, second: Rect) -> float:
    dx = max(first.x - second.right, second.x - first.right, 0.0)
    dy = max(first.y - second.bottom, second.y - first.bottom, 0.0)
    return math.hypot(dx, dy)


def _point_distance(first: Point, second: Point) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _validate_point(value: Point, field_name: str) -> None:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or not all(
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(float(item))
            for item in value
        )
    ):
        raise ValueError(
            f"{field_name} must contain two finite numbers."
        )


def _validate_non_negative_integer(value: int, field_name: str) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(
            f"{field_name} must be a non-negative integer."
        )


def _validate_positive_integer(value: int, field_name: str) -> None:
    _validate_non_negative_integer(value, field_name)
    if value == 0:
        raise ValueError(f"{field_name} must be positive.")


def _validate_non_negative_finite(
    value: float,
    field_name: str,
) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value < 0.0
    ):
        raise ValueError(
            f"{field_name} must be finite and non-negative."
        )


def _validate_fraction(value: float, field_name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(
            f"{field_name} must be between zero and one."
        )