"""Consequence evaluation for discovered beam terminal candidates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from core.scene import Scene
from evaluation.accessibility import (
    DEFAULT_BODY_PROFILES,
    AccessibilityEvaluation,
    BodyProfile,
    evaluate_accessibility,
)
from evaluation.behaviour_features import (
    BehaviourFeatureConfig,
    BehaviourFeatures,
    extract_behaviour_features,
)
from evaluation.externality import (
    ExternalityEvaluation,
    ExternalityThresholds,
    evaluate_externality,
)
from planners.beam_oracle import BeamOracleOutcome


@dataclass(frozen=True, slots=True)
class EvaluatedBeamCandidate:
    """Robot cost and user consequences for one archived terminal state."""

    rank: int
    terminal_state_id: str
    total_charged_cost_m: float
    cost_gap_m: float
    accessibility: AccessibilityEvaluation
    externality: ExternalityEvaluation
    behaviour_features: BehaviourFeatures

    def __post_init__(self) -> None:
        if (
            not isinstance(self.rank, int)
            or isinstance(self.rank, bool)
            or self.rank < 1
        ):
            raise ValueError("rank must be a positive integer.")
        if not self.terminal_state_id.strip():
            raise ValueError("terminal_state_id must be non-empty.")
        _validate_non_negative_finite(
            self.total_charged_cost_m,
            "total_charged_cost_m",
        )
        _validate_non_negative_finite(
            self.cost_gap_m,
            "cost_gap_m",
        )
        evaluation_ids = (
            self.accessibility.terminal_state_id,
            self.externality.terminal_state_id,
            self.behaviour_features.terminal_state_id,
        )
        if any(
            terminal_id != self.terminal_state_id
            for terminal_id in evaluation_ids
        ):
            raise ValueError(
                "All consequence evaluations must match terminal_state_id."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "terminal_state_id": self.terminal_state_id,
            "total_charged_cost_m": self.total_charged_cost_m,
            "cost_gap_m": self.cost_gap_m,
            "accessibility": self.accessibility.to_dict(),
            "externality": self.externality.to_dict(),
            "behaviour_features": self.behaviour_features.to_dict(),
        }

    def summary_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "rank": self.rank,
            "terminal_state_id": self.terminal_state_id,
            "total_charged_cost_m": self.total_charged_cost_m,
            "cost_gap_m": self.cost_gap_m,
            "externality_category": self.externality.category.value,
            "unreachable_route_count": (
                self.externality.unreachable_route_count
            ),
            "profiles_losing_independent_action_count": (
                self.externality.profiles_losing_independent_action_count
            ),
            "reference_to_max_clearance_reachability_gap": (
                self.externality
                .reference_to_max_clearance_reachability_gap
            ),
        }
        profiles = {
            profile.profile_name: profile
            for profile in self.externality.profiles
        }
        for profile_name in (
            "adult",
            "mobility_limited",
            "wheelchair",
        ):
            profile = profiles.get(profile_name)
            row[f"{profile_name}_reachable_exit_count"] = (
                profile.reachable_exit_count
                if profile is not None
                else None
            )
            row[f"{profile_name}_max_detour_fraction"] = (
                profile.max_finite_detour_fraction
                if profile is not None
                else None
            )
            row[f"{profile_name}_independent_action_lost"] = (
                profile.independent_action_lost
                if profile is not None
                else None
            )
        features = self.behaviour_features
        row.update(
            {
                "mean_pairwise_center_distance_m": (
                    features.mean_pairwise_center_distance_m
                ),
                "minimum_pairwise_center_distance_m": (
                    features.minimum_pairwise_center_distance_m
                ),
                "radius_of_gyration_m": features.radius_of_gyration_m,
                "cluster_count": features.cluster_count,
                "along_wall_fraction": features.along_wall_fraction,
                "along_fixed_obstacle_edge_fraction": (
                    features.along_fixed_obstacle_edge_fraction
                ),
                "minimum_entrance_center_distance_m": (
                    features.minimum_entrance_center_distance_m
                ),
            }
        )
        return row


@dataclass(frozen=True, slots=True)
class BeamArchiveEvaluation:
    """Consequences for the terminal archive of one bounded beam run."""

    scene_id: str
    best_observed_cost_m: float
    terminal_cost_epsilon_m: float
    search_truncated: bool
    optimality_proven: bool
    candidates: tuple[EvaluatedBeamCandidate, ...]

    def __post_init__(self) -> None:
        if not self.scene_id.strip():
            raise ValueError("scene_id must be non-empty.")
        _validate_non_negative_finite(
            self.best_observed_cost_m,
            "best_observed_cost_m",
        )
        _validate_non_negative_finite(
            self.terminal_cost_epsilon_m,
            "terminal_cost_epsilon_m",
        )
        if not self.candidates:
            raise ValueError("candidates must not be empty.")
        if tuple(candidate.rank for candidate in self.candidates) != tuple(
            range(1, len(self.candidates) + 1)
        ):
            raise ValueError(
                "Candidate ranks must be consecutive and one-indexed."
            )
        candidate_ids = tuple(
            candidate.terminal_state_id
            for candidate in self.candidates
        )
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("Candidate terminal IDs must be unique.")
        if not math.isclose(
            self.candidates[0].total_charged_cost_m,
            self.best_observed_cost_m,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "The first candidate must match best_observed_cost_m."
            )

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def externality_categories(self) -> tuple[str, ...]:
        return tuple(
            candidate.externality.category.value
            for candidate in self.candidates
        )

    @property
    def consequence_diversity_observed(self) -> bool:
        signatures = {
            (
                candidate.externality.category.value,
                candidate.externality.unreachable_route_count,
                candidate.externality
                .profiles_losing_independent_action_count,
                candidate.externality
                .reference_to_max_clearance_reachability_gap,
                tuple(
                    (
                        profile.profile_name,
                        profile.reachable_exit_count,
                        profile.max_finite_detour_fraction,
                        profile.independent_action_lost,
                    )
                    for profile in candidate.externality.profiles
                ),
            )
            for candidate in self.candidates
        }
        return len(signatures) > 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "best_observed_cost_m": self.best_observed_cost_m,
            "terminal_cost_epsilon_m": self.terminal_cost_epsilon_m,
            "candidate_count": self.candidate_count,
            "search_truncated": self.search_truncated,
            "optimality_proven": self.optimality_proven,
            "consequence_diversity_observed": (
                self.consequence_diversity_observed
            ),
            "externality_categories": list(
                self.externality_categories
            ),
            "important_scope_note": (
                "Candidates are unique terminal states discovered by the "
                "declared bounded beam search within the configured robot-"
                "cost epsilon. They are not an exhaustive state-space set "
                "unless optimality_proven is true."
            ),
            "candidates": [
                candidate.to_dict() for candidate in self.candidates
            ],
        }

    def summary_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "scene_id": self.scene_id,
                "archive_candidate_count": self.candidate_count,
                "terminal_cost_epsilon_m": (
                    self.terminal_cost_epsilon_m
                ),
                "search_truncated": self.search_truncated,
                "optimality_proven": self.optimality_proven,
                "consequence_diversity_observed": (
                    self.consequence_diversity_observed
                ),
                **candidate.summary_row(),
            }
            for candidate in self.candidates
        ]


def evaluate_beam_archive(
    scene: Scene,
    outcome: BeamOracleOutcome,
    *,
    profiles: Iterable[BodyProfile] = DEFAULT_BODY_PROFILES,
    endpoint_snap_m: float = 0.40,
    externality_thresholds: ExternalityThresholds | None = None,
    reference_profile_name: str = "adult",
    behaviour_config: BehaviourFeatureConfig | None = None,
) -> BeamArchiveEvaluation:
    """Evaluate every unique terminal state in one beam archive."""

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    if not isinstance(outcome, BeamOracleOutcome):
        raise TypeError("outcome must be a BeamOracleOutcome.")
    if not outcome.completed or not outcome.terminal_candidates:
        raise ValueError(
            "Beam archive evaluation requires a completed outcome with "
            "terminal candidates."
        )
    if outcome.initial_state.scene_id != scene.scene_id:
        raise ValueError("Scene and beam outcome do not match.")
    active_profiles = tuple(profiles)
    if not active_profiles:
        raise ValueError("profiles must not be empty.")

    evaluated: list[EvaluatedBeamCandidate] = []
    for rank, candidate in enumerate(
        outcome.terminal_candidates,
        start=1,
    ):
        accessibility = evaluate_accessibility(
            scene,
            candidate.final_state,
            profiles=active_profiles,
            endpoint_snap_m=endpoint_snap_m,
        )
        externality = evaluate_externality(
            accessibility,
            thresholds=externality_thresholds,
            reference_profile_name=reference_profile_name,
        )
        behaviour = extract_behaviour_features(
            scene,
            candidate.final_state,
            config=behaviour_config,
        )
        evaluated.append(
            EvaluatedBeamCandidate(
                rank=rank,
                terminal_state_id=candidate.terminal_state_id,
                total_charged_cost_m=(
                    candidate.total_charged_cost_m
                ),
                cost_gap_m=candidate.cost_gap_m,
                accessibility=accessibility,
                externality=externality,
                behaviour_features=behaviour,
            )
        )

    if outcome.total_charged_cost_m is None:
        raise RuntimeError(
            "Completed beam outcome unexpectedly has no total cost."
        )
    return BeamArchiveEvaluation(
        scene_id=scene.scene_id,
        best_observed_cost_m=outcome.total_charged_cost_m,
        terminal_cost_epsilon_m=(
            outcome.search_config.terminal_cost_epsilon_m
        ),
        search_truncated=outcome.search_truncated,
        optimality_proven=outcome.optimality_proven,
        candidates=tuple(evaluated),
    )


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