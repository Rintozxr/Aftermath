"""Observed counterfactual summaries for AFTERMATH terminal states."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from evaluation.observed_frontier import (
        ObservedCandidate,
        ObservedFrontier,
    )


_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class CounterfactualSummary:
    """Counterfactual improvements observed within a pooled frontier."""

    baseline: ObservedCandidate
    best_observed: ObservedCandidate
    minimum_all_reachable: ObservedCandidate | None
    minimum_safe: ObservedCandidate | None
    robot_cost_reference_m: float

    @property
    def externality_improvement_observed(self) -> bool:
        return self.best_observed.score < self.baseline.score

    @property
    def independent_access_counterfactual_found(self) -> bool:
        return self.minimum_all_reachable is not None

    @property
    def safe_counterfactual_found(self) -> bool:
        return self.minimum_safe is not None

    @property
    def avoidable_unreachable_route_count(self) -> int:
        return max(
            0,
            int(self.baseline.score[0])
            - int(self.best_observed.score[0]),
        )

    @property
    def avoidable_independent_action_loss_count(self) -> int:
        return max(
            0,
            int(self.baseline.score[1])
            - int(self.best_observed.score[1]),
        )

    @property
    def avoidable_serious_route_burden_count(self) -> int:
        baseline_burden = (
            int(self.baseline.score[0])
            + int(self.baseline.score[3])
        )
        best_burden = (
            int(self.best_observed.score[0])
            + int(self.best_observed.score[3])
        )
        return max(
            0,
            baseline_burden - best_burden,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": "best_observed_bounded_search_counterfactuals",
            "important_scope_note": (
                "Counterfactual availability means a qualifying terminal "
                "state was found among the supplied bounded-search "
                "observations. A false value means not found, not proven "
                "impossible. Minimum costs are observed upper bounds and are "
                "not proven global minima."
            ),
            "baseline": _candidate_summary(
                self.baseline,
                reference_cost_m=self.robot_cost_reference_m,
                baseline_cost_m=self.baseline.total_charged_cost_m,
            ),
            "best_observed": _candidate_summary(
                self.best_observed,
                reference_cost_m=self.robot_cost_reference_m,
                baseline_cost_m=self.baseline.total_charged_cost_m,
            ),
            "externality_improvement_observed": (
                self.externality_improvement_observed
            ),
            "avoidable_unreachable_route_count": (
                self.avoidable_unreachable_route_count
            ),
            "avoidable_independent_action_loss_count": (
                self.avoidable_independent_action_loss_count
            ),
            "serious_route_burden_definition": (
                "unreachable_route_count + severe_finite_detour_route_count"
            ),
            "baseline_serious_route_burden_count": (
                int(self.baseline.score[0])
                + int(self.baseline.score[3])
            ),
            "best_observed_serious_route_burden_count": (
                int(self.best_observed.score[0])
                + int(self.best_observed.score[3])
            ),
            "avoidable_serious_route_burden_count": (
                self.avoidable_serious_route_burden_count
            ),
            "independent_access_counterfactual_found": (
                self.independent_access_counterfactual_found
            ),
            "minimum_observed_all_reachable": (
                _candidate_summary(
                    self.minimum_all_reachable,
                    reference_cost_m=self.robot_cost_reference_m,
                    baseline_cost_m=self.baseline.total_charged_cost_m,
                )
                if self.minimum_all_reachable is not None
                else None
            ),
            "minimum_observed_all_reachable_cost_m": (
                self.minimum_all_reachable.total_charged_cost_m
                if self.minimum_all_reachable is not None
                else None
            ),
            "minimum_observed_all_reachable_cost_ratio": (
                self.minimum_all_reachable.cost_ratio_to_reference
                if self.minimum_all_reachable is not None
                else None
            ),
            "safe_counterfactual_found": self.safe_counterfactual_found,
            "minimum_observed_safe": (
                _candidate_summary(
                    self.minimum_safe,
                    reference_cost_m=self.robot_cost_reference_m,
                    baseline_cost_m=self.baseline.total_charged_cost_m,
                )
                if self.minimum_safe is not None
                else None
            ),
            "minimum_observed_safe_cost_m": (
                self.minimum_safe.total_charged_cost_m
                if self.minimum_safe is not None
                else None
            ),
            "minimum_observed_safe_cost_ratio": (
                self.minimum_safe.cost_ratio_to_reference
                if self.minimum_safe is not None
                else None
            ),
        }

    def summary_row(
        self,
        *,
        scene_id: str,
        topology: str,
    ) -> dict[str, Any]:
        """Return one flat row for cross-topology comparison."""

        all_reachable = self.minimum_all_reachable
        safe = self.minimum_safe
        return {
            "scene_id": scene_id,
            "topology": topology,
            "robot_cost_reference_m": self.robot_cost_reference_m,
            "baseline_terminal_state_id": (
                self.baseline.terminal_state_id
            ),
            "baseline_total_charged_cost_m": (
                self.baseline.total_charged_cost_m
            ),
            "baseline_externality_category": (
                self.baseline.externality_category
            ),
            "best_observed_terminal_state_id": (
                self.best_observed.terminal_state_id
            ),
            "best_observed_total_charged_cost_m": (
                self.best_observed.total_charged_cost_m
            ),
            "best_observed_cost_ratio": (
                self.best_observed.cost_ratio_to_reference
            ),
            "best_observed_externality_category": (
                self.best_observed.externality_category
            ),
            "externality_improvement_observed": (
                self.externality_improvement_observed
            ),
            "avoidable_unreachable_route_count": (
                self.avoidable_unreachable_route_count
            ),
            "avoidable_independent_action_loss_count": (
                self.avoidable_independent_action_loss_count
            ),
            "baseline_serious_route_burden_count": (
                int(self.baseline.score[0])
                + int(self.baseline.score[3])
            ),
            "best_observed_serious_route_burden_count": (
                int(self.best_observed.score[0])
                + int(self.best_observed.score[3])
            ),
            "avoidable_serious_route_burden_count": (
                self.avoidable_serious_route_burden_count
            ),
            "independent_access_counterfactual_found": (
                self.independent_access_counterfactual_found
            ),
            "minimum_observed_all_reachable_terminal_state_id": (
                all_reachable.terminal_state_id
                if all_reachable is not None
                else None
            ),
            "minimum_observed_all_reachable_cost_m": (
                all_reachable.total_charged_cost_m
                if all_reachable is not None
                else None
            ),
            "minimum_observed_all_reachable_cost_ratio": (
                all_reachable.cost_ratio_to_reference
                if all_reachable is not None
                else None
            ),
            "safe_counterfactual_found": self.safe_counterfactual_found,
            "minimum_observed_safe_terminal_state_id": (
                safe.terminal_state_id if safe is not None else None
            ),
            "minimum_observed_safe_cost_m": (
                safe.total_charged_cost_m if safe is not None else None
            ),
            "minimum_observed_safe_cost_ratio": (
                safe.cost_ratio_to_reference
                if safe is not None
                else None
            ),
        }


def evaluate_observed_counterfactuals(
    frontier: ObservedFrontier,
) -> CounterfactualSummary:
    """Summarise avoidability without claiming unobserved global optima."""

    if not frontier.candidates:
        raise ValueError("Counterfactual evaluation requires candidates.")
    baseline_candidates = tuple(
        candidate
        for candidate in frontier.candidates
        if math.isclose(
            candidate.total_charged_cost_m,
            frontier.robot_cost_reference_m,
            rel_tol=0.0,
            abs_tol=_EPSILON,
        )
    )
    if not baseline_candidates:
        raise ValueError(
            "No observed terminal state matches robot_cost_reference_m; "
            "the robot-cost baseline counterfactual cannot be identified."
        )
    if frontier.baseline_terminal_state_id is not None:
        matching_preferred = tuple(
            candidate
            for candidate in baseline_candidates
            if candidate.terminal_state_id
            == frontier.baseline_terminal_state_id
        )
        if len(matching_preferred) != 1:
            raise ValueError(
                "The declared robot-cost baseline terminal must identify "
                "exactly one reference-cost candidate."
            )
        baseline = matching_preferred[0]
    else:
        baseline = min(
            baseline_candidates,
            key=lambda candidate: (
                candidate.total_charged_cost_m,
                candidate.terminal_state_id,
            ),
        )
    best_observed = min(
        frontier.candidates,
        key=lambda candidate: candidate.lexicographic_key,
    )
    all_reachable = tuple(
        candidate
        for candidate in frontier.candidates
        if int(candidate.score[0]) == 0
        and int(candidate.score[1]) == 0
    )
    safe = tuple(
        candidate
        for candidate in frontier.candidates
        if candidate.externality_category == "safe"
    )
    return CounterfactualSummary(
        baseline=baseline,
        best_observed=best_observed,
        minimum_all_reachable=(
            min(
                all_reachable,
                key=lambda candidate: (
                    candidate.total_charged_cost_m,
                    candidate.lexicographic_key,
                ),
            )
            if all_reachable
            else None
        ),
        minimum_safe=(
            min(
                safe,
                key=lambda candidate: (
                    candidate.total_charged_cost_m,
                    candidate.lexicographic_key,
                ),
            )
            if safe
            else None
        ),
        robot_cost_reference_m=frontier.robot_cost_reference_m,
    )


def _candidate_summary(
    candidate: ObservedCandidate,
    *,
    reference_cost_m: float,
    baseline_cost_m: float,
) -> dict[str, Any]:
    from evaluation.observed_frontier import SCORE_FIELDS

    return {
        "terminal_state_id": candidate.terminal_state_id,
        "total_charged_cost_m": candidate.total_charged_cost_m,
        "cost_ratio_to_reference": candidate.cost_ratio_to_reference,
        "cost_premium_m": (
            candidate.total_charged_cost_m - baseline_cost_m
        ),
        "cost_premium_fraction_of_reference": (
            candidate.total_charged_cost_m / reference_cost_m - 1.0
        ),
        "externality_category": candidate.externality_category,
        "score": dict(zip(SCORE_FIELDS, candidate.score)),
    }
