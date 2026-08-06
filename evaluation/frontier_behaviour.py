"""Post-hoc spatial features for observed human-aware frontier states."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

from core.scene import Rect, Scene
from core.state import (
    EpisodeState,
    PlacedBox,
    canonical_terminal_state_id,
)
from evaluation.behaviour_features import (
    BehaviourFeatureConfig,
    BehaviourFeatures,
    extract_behaviour_features,
)
from evaluation.observed_frontier import SCORE_FIELDS


Point = tuple[float, float]
_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class FrontierBehaviourRecord:
    """Candidate consequences, robot cost, and post-hoc geometry."""

    total_charged_cost_m: float
    cost_ratio_to_reference: float
    robot_cost_regret_m: float
    robot_cost_regret_fraction: float
    externality_category: str
    score: tuple[int | float, ...]
    pareto_nondominated: bool
    lexicographic_envelope: bool
    features: BehaviourFeatures

    def candidate_row(self) -> dict[str, Any]:
        features = self.features
        return {
            "scene_id": features.scene_id,
            "terminal_state_id": features.terminal_state_id,
            "total_charged_cost_m": self.total_charged_cost_m,
            "cost_ratio_to_reference": self.cost_ratio_to_reference,
            "robot_cost_regret_m": self.robot_cost_regret_m,
            "robot_cost_regret_fraction": (
                self.robot_cost_regret_fraction
            ),
            "externality_category": self.externality_category,
            **dict(zip(SCORE_FIELDS, self.score)),
            "pareto_nondominated": self.pareto_nondominated,
            "lexicographic_envelope": self.lexicographic_envelope,
            "placed_box_count": features.placed_box_count,
            "cluster_gap_m": features.config.cluster_gap_m,
            "wall_gap_m": features.config.wall_gap_m,
            "fixed_obstacle_gap_m": (
                features.config.fixed_obstacle_gap_m
            ),
            "placement_centroid_x_m": (
                features.placement_centroid[0]
            ),
            "placement_centroid_y_m": (
                features.placement_centroid[1]
            ),
            "radius_of_gyration_m": features.radius_of_gyration_m,
            "x_span_m": features.x_span_m,
            "y_span_m": features.y_span_m,
            "mean_pairwise_center_distance_m": (
                features.mean_pairwise_center_distance_m
            ),
            "minimum_pairwise_center_distance_m": (
                features.minimum_pairwise_center_distance_m
            ),
            "maximum_pairwise_center_distance_m": (
                features.maximum_pairwise_center_distance_m
            ),
            "cluster_count": features.cluster_count,
            "largest_cluster_size": features.largest_cluster_size,
            "singleton_cluster_count": (
                features.singleton_cluster_count
            ),
            "along_wall_count": features.along_wall_count,
            "along_wall_fraction": features.along_wall_fraction,
            "along_fixed_obstacle_edge_count": (
                features.along_fixed_obstacle_edge_count
            ),
            "along_fixed_obstacle_edge_fraction": (
                features.along_fixed_obstacle_edge_fraction
            ),
            "minimum_entrance_center_distance_m": (
                features.minimum_entrance_center_distance_m
            ),
            "mean_entrance_center_distance_m": (
                features.mean_entrance_center_distance_m
            ),
        }

    def exit_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "scene_id": self.features.scene_id,
                "terminal_state_id": (
                    self.features.terminal_state_id
                ),
                "total_charged_cost_m": self.total_charged_cost_m,
                "cost_ratio_to_reference": (
                    self.cost_ratio_to_reference
                ),
                "externality_category": (
                    self.externality_category
                ),
                "exit_id": item.exit_id,
                "exit_name": item.exit_name,
                "minimum_box_center_distance_m": (
                    item.minimum_box_center_distance_m
                ),
                "mean_box_center_distance_m": (
                    item.mean_box_center_distance_m
                ),
            }
            for item in self.features.exit_distances
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.candidate_row(),
            "behaviour_features": self.features.to_dict(),
        }


def extract_frontier_behaviour_records(
    scene: Scene,
    frontier_payload: dict[str, Any],
    *,
    config: BehaviourFeatureConfig | None = None,
) -> tuple[FrontierBehaviourRecord, ...]:
    """Extract descriptive geometry for every observed frontier candidate."""

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    if not isinstance(frontier_payload, dict):
        raise TypeError("frontier_payload must be a dictionary.")
    if (
        frontier_payload.get("analysis_type")
        != "human_aware_observed_frontier"
    ):
        raise ValueError(
            "Input must be a human_aware_observed_frontier JSON."
        )
    if frontier_payload.get("scene_id") != scene.scene_id:
        raise ValueError(
            "Frontier scene_id does not match the loaded scene."
        )
    if frontier_payload.get("topology") != scene.topology:
        raise ValueError(
            "Frontier topology does not match the loaded scene."
        )
    reference_cost = _required_positive_number(
        frontier_payload,
        "robot_cost_reference_m",
    )
    pareto_ids = _required_string_set(
        frontier_payload,
        "pareto_terminal_state_ids",
    )
    envelope_ids = _required_string_set(
        frontier_payload,
        "lexicographic_envelope_terminal_state_ids",
    )
    candidates = _required_list(frontier_payload, "candidates")
    active_config = (
        BehaviourFeatureConfig() if config is None else config
    )

    records: list[FrontierBehaviourRecord] = []
    candidate_ids: set[str] = set()
    for raw_candidate in candidates:
        candidate = _require_object(
            raw_candidate,
            "Every frontier candidate",
        )
        terminal_id = _required_string(
            candidate,
            "terminal_state_id",
        )
        if terminal_id in candidate_ids:
            raise ValueError(
                "Frontier candidates contain duplicate terminal IDs."
            )
        candidate_ids.add(terminal_id)
        state = terminal_state_from_id(scene, terminal_id)
        cost = _required_non_negative_number(
            candidate,
            "total_charged_cost_m",
        )
        ratio = _required_non_negative_number(
            candidate,
            "cost_ratio_to_reference",
        )
        if not math.isclose(
            ratio,
            cost / reference_cost,
            rel_tol=0.0,
            abs_tol=_EPSILON,
        ):
            raise ValueError(
                "Candidate cost ratio does not match robot-cost reference."
            )
        score = _score_tuple(candidate)
        records.append(
            FrontierBehaviourRecord(
                total_charged_cost_m=cost,
                cost_ratio_to_reference=ratio,
                robot_cost_regret_m=cost - reference_cost,
                robot_cost_regret_fraction=ratio - 1.0,
                externality_category=_required_string(
                    candidate,
                    "externality_category",
                ),
                score=score,
                pareto_nondominated=terminal_id in pareto_ids,
                lexicographic_envelope=terminal_id in envelope_ids,
                features=extract_behaviour_features(
                    scene,
                    state,
                    config=active_config,
                ),
            )
        )
    if not pareto_ids.issubset(candidate_ids):
        raise ValueError(
            "Pareto terminal IDs must identify frontier candidates."
        )
    if not envelope_ids.issubset(candidate_ids):
        raise ValueError(
            "Envelope terminal IDs must identify frontier candidates."
        )
    return tuple(
        sorted(
            records,
            key=lambda item: (
                item.total_charged_cost_m,
                item.features.terminal_state_id,
            ),
        )
    )


def load_frontier_payload(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid frontier JSON: {source}") from error
    if not isinstance(payload, dict):
        raise ValueError("Frontier JSON must contain an object.")
    return payload


def terminal_state_from_id(
    scene: Scene,
    terminal_state_id: str,
) -> EpisodeState:
    """Reconstruct an exchangeable five-box state from its canonical ID."""

    if not isinstance(terminal_state_id, str):
        raise TypeError("terminal_state_id must be a string.")
    try:
        state_scene_id, coordinate_text = terminal_state_id.split(
            "|",
            maxsplit=1,
        )
    except ValueError as error:
        raise ValueError(
            "Terminal state ID must contain one scene separator '|'."
        ) from error
    if state_scene_id != scene.scene_id:
        raise ValueError(
            "Terminal state ID scene does not match the loaded scene."
        )
    centres = _parse_centres(coordinate_text)
    if len(centres) != len(scene.initial_boxes):
        raise ValueError(
            "Terminal state coordinate count does not match scene boxes."
        )
    box_width, box_height = scene.box_size
    placed_boxes = tuple(
        PlacedBox(
            box_id=box.box_id,
            rect=Rect(
                x=center[0] - box_width / 2.0,
                y=center[1] - box_height / 2.0,
                width=box_width,
                height=box_height,
            ),
            placed_at_step=index,
        )
        for index, (box, center) in enumerate(
            zip(
                sorted(scene.initial_boxes, key=lambda item: item.box_id),
                sorted(centres),
            ),
            start=1,
        )
    )
    state = EpisodeState(
        scene_id=scene.scene_id,
        robot_position=scene.robot_start,
        unmoved_boxes=(),
        placed_boxes=placed_boxes,
        remaining_budget_m=0.0,
        step_index=len(placed_boxes),
    )
    if canonical_terminal_state_id(state) != terminal_state_id:
        raise ValueError(
            "Terminal state ID is not in canonical six-decimal form."
        )
    return state


def _parse_centres(raw: str) -> tuple[Point, ...]:
    if not raw:
        raise ValueError("Terminal state ID contains no coordinates.")
    centres: list[Point] = []
    for pair in raw.split(";"):
        pieces = pair.split(",")
        if len(pieces) != 2:
            raise ValueError(
                "Every terminal coordinate must contain x,y."
            )
        try:
            point = (float(pieces[0]), float(pieces[1]))
        except ValueError as error:
            raise ValueError(
                "Terminal state coordinates must be numeric."
            ) from error
        if not all(math.isfinite(value) for value in point):
            raise ValueError(
                "Terminal state coordinates must be finite."
            )
        centres.append(point)
    if len(set(centres)) != len(centres):
        raise ValueError(
            "Terminal state coordinates must not contain duplicates."
        )
    return tuple(centres)


def _score_tuple(
    candidate: dict[str, Any],
) -> tuple[int | float, ...]:
    return (
        *(
            _required_non_negative_integer(candidate, field)
            for field in SCORE_FIELDS[:5]
        ),
        *(
            _required_non_negative_number(candidate, field)
            for field in SCORE_FIELDS[5:]
        ),
    )


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object.")
    return value


def _required_list(
    payload: dict[str, Any],
    key: str,
) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Field {key!r} must be a non-empty list.")
    return value


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field {key!r} must be a non-empty string.")
    return value


def _required_string_set(
    payload: dict[str, Any],
    key: str,
) -> set[str]:
    values = _required_list(payload, key)
    if not all(
        isinstance(value, str) and value.strip()
        for value in values
    ):
        raise ValueError(
            f"Field {key!r} must contain non-empty strings."
        )
    if len(set(values)) != len(values):
        raise ValueError(f"Field {key!r} must not contain duplicates.")
    return set(values)


def _required_positive_number(
    payload: dict[str, Any],
    key: str,
) -> float:
    value = _required_non_negative_number(payload, key)
    if value <= 0.0:
        raise ValueError(f"Field {key!r} must be positive.")
    return value


def _required_non_negative_number(
    payload: dict[str, Any],
    key: str,
) -> float:
    value = payload.get(key)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(
            f"Field {key!r} must be a finite non-negative number."
        )
    return float(value)


def _required_non_negative_integer(
    payload: dict[str, Any],
    key: str,
) -> int:
    value = payload.get(key)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(
            f"Field {key!r} must be a non-negative integer."
        )
    return value