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

        frontier = self._frontier(baseline, tradeoff)
        summary = evaluate_observed_counterfactuals(frontier)

        # The trade-off is lexicographically better because it restores some
        # reachability, even though it creates larger finite-detour burdens.
        self.assertIs(summary.best_observed, tradeoff)
        self.assertTrue(summary.externality_improvement_observed)

        # Robot cost is part of the Pareto vector. The more expensive trade-off
        # therefore does not dominate the cheaper baseline; neither candidate
        # dominates the other.
        self.assertEqual(
            {
                candidate.terminal_state_id
                for candidate in frontier.pareto_candidates
            },
            {"baseline", "tradeoff"},
        )

        row = summary.summary_row(scene_id="ring", topology="ring")
        self.assertEqual(
            row["best_observed_terminal_state_id"],
            "tradeoff",
        )
        self.assertEqual(
            row["avoidable_unreachable_route_count"],
            3,
        )
        self.assertEqual(
            row["avoidable_independent_action_loss_count"],
            1,
        )
        self.assertEqual(
            row["avoidable_serious_route_burden_count"],
            0,
        )

    def test_safe_reachability_gain_is_a_cost_tradeoff(self) -> None:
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

        frontier = self._frontier(baseline, safe)
        summary = evaluate_observed_counterfactuals(frontier)

        self.assertIs(summary.best_observed, safe)
        self.assertIs(summary.minimum_all_reachable, safe)
        self.assertIs(summary.minimum_safe, safe)
        self.assertTrue(summary.externality_improvement_observed)

        # The safe candidate is externally better but more expensive. Because
        # robot cost is included in Pareto dominance, both candidates remain
        # nondominated.
        self.assertEqual(
            {
                candidate.terminal_state_id
                for candidate in frontier.pareto_candidates
            },
            {"baseline", "safe"},
        )

        row = summary.summary_row(
            scene_id="test_scene",
            topology="test",
        )
        self.assertTrue(row["independent_access_counterfactual_found"])
        self.assertTrue(row["safe_counterfactual_found"])
        self.assertEqual(
            row["avoidable_unreachable_route_count"],
            9,
        )
        self.assertEqual(
            row["avoidable_independent_action_loss_count"],
            3,
        )
        self.assertEqual(
            row["avoidable_serious_route_burden_count"],
            9,
        )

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
            source_role="test",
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