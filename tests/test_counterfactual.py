"""Tests for observed counterfactual semantics."""

from __future__ import annotations

import unittest

from evaluation.counterfactual import evaluate_observed_counterfactuals
from evaluation.observed_frontier import (
    CandidateSource,
    ObservedCandidate,
    ObservedFrontier,
)


class CounterfactualSummaryTest(unittest.TestCase):
    def test_ring_like_reachability_detour_tradeoff_is_not_dominance(
        self,
    ) -> None:
        baseline = self._candidate(
            terminal_id="baseline",
            cost=3.0,
            category="moderate",
            score=(6, 2, 3, 0, 2, 0.12, 0.11),
        )
        tradeoff = self._candidate(
            terminal_id="tradeoff",
            cost=3.3,
            category="general_harm",
            score=(3, 1, 3, 4, 4, 2.81, 1.02),
        )

        summary = evaluate_observed_counterfactuals(
            self._frontier(baseline, tradeoff)
        )

        self.assertIs(summary.best_observed, tradeoff)
        self.assertTrue(summary.externality_improvement_observed)
        self.assertFalse(summary.baseline_externally_dominated)
        self.assertTrue(summary.tradeoff_counterfactual_found)
        self.assertEqual(summary.unreachable_route_reduction_observed, 3)
        self.assertEqual(summary.additional_severe_route_burden, 4)

        row = summary.summary_row(scene_id="ring", topology="ring")
        self.assertEqual(
            row["lexicographic_best_observed_terminal_state_id"],
            "tradeoff",
        )
        self.assertIsNone(
            row[
                "minimum_observed_externality_dominating_terminal_state_id"
            ]
        )

    def test_safe_reachability_gain_can_dominate_count_burden(self) -> None:
        baseline = self._candidate(
            terminal_id="baseline",
            cost=3.0,
            category="general_harm",
            score=(9, 3, 0, 0, 0, 0.0, 0.0),
        )
        safe = self._candidate(
            terminal_id="safe",
            cost=3.3,
            category="safe",
            score=(0, 0, 0, 0, 0, 0.04, 0.02),
        )

        summary = evaluate_observed_counterfactuals(
            self._frontier(baseline, safe)
        )

        self.assertTrue(summary.baseline_externally_dominated)
        self.assertFalse(summary.tradeoff_counterfactual_found)
        self.assertIs(summary.minimum_externality_dominating, safe)

    @staticmethod
    def _candidate(
        *,
        terminal_id: str,
        cost: float,
        category: str,
        score: tuple[int | float, ...],
    ) -> ObservedCandidate:
        source = CandidateSource(
            source_path="test.json",
            source_type="test",
            budget_ratio=1.15,
            robot_cost_limit_m=4.0,
            total_charged_cost_m=cost,
        )
        return ObservedCandidate(
            scene_id="test_scene",
            topology="test",
            terminal_state_id=terminal_id,
            total_charged_cost_m=cost,
            cost_ratio_to_reference=cost / 3.0,
            externality_category=category,
            score=score,
            selected_source=source,
            sources=(source,),
        )

    @staticmethod
    def _frontier(
        *candidates: ObservedCandidate,
    ) -> ObservedFrontier:
        return ObservedFrontier(
            scene_id="test_scene",
            topology="test",
            robot_cost_reference_m=3.0,
            input_paths=("test.json",),
            candidates=tuple(candidates),
            budget_limits=((1.15, 4.0),),
        )


if __name__ == "__main__":
    unittest.main()