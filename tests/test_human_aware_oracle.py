"""Tests for bounded human-aware search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import unittest

from core.actions import PlacementAction
from core.scene import load_scene
from evaluation.accessibility import evaluate_accessibility
from evaluation.externality import evaluate_externality
from planners.beam_oracle import BeamSearchConfig, run_beam_oracle
from planners.greedy import run_greedy_episode
from planners.human_aware_oracle import (
    HumanConsequenceScore,
    HumanAwareSearchConfig,
    _stratified_proposals,
    run_human_aware_oracle,
)
from planners.random_feasible import (
    RandomFeasibleConfig,
    run_random_feasible_episode,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class _ProbeProposal:
    action: PlacementAction
    total_lower_bound_m: float


class HumanAwareOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        greedy = run_greedy_episode(cls.scene, budget_m=50.0)
        distributed = run_random_feasible_episode(
            cls.scene,
            budget_m=50.0,
            random_config=RandomFeasibleConfig(0),
        )
        cls.probe_centres = tuple(
            sorted(
                {
                    *(action.target_center for action in greedy.actions),
                    *(
                        action.target_center
                        for action in distributed.actions
                    ),
                },
                key=lambda point: (point[1], point[0]),
            )
        )
        cls.config = HumanAwareSearchConfig(
            beam_width=10,
            successors_per_node=10,
            max_evaluations_per_node=50,
        )
        cls.outcome = run_human_aware_oracle(
            cls.scene,
            robot_cost_limit_m=50.0,
            search_config=cls.config,
            candidate_centres=cls.probe_centres,
        )
        cls.robot_only = run_beam_oracle(
            cls.scene,
            budget_m=50.0,
            search_config=BeamSearchConfig(
                beam_width=10,
                successors_per_node=10,
                max_evaluations_per_node=50,
            ),
            candidate_centres=cls.probe_centres,
        )
        robot_accessibility = evaluate_accessibility(
            cls.scene,
            cls.robot_only.final_state,
        )
        cls.robot_externality = evaluate_externality(
            robot_accessibility
        )

    def test_completes_within_explicit_robot_cost_limit(self) -> None:
        self.assertTrue(self.outcome.completed)
        self.assertTrue(self.outcome.final_state.is_terminal)
        self.assertEqual(len(self.outcome.actions), 5)
        self.assertLessEqual(
            self.outcome.total_charged_cost_m,
            self.outcome.robot_cost_limit_m + 1e-9,
        )
        self.assertIsNotNone(self.outcome.accessibility)
        self.assertIsNotNone(self.outcome.externality)
        self.assertIsNotNone(self.outcome.consequence_score)

    def test_human_aware_probe_reduces_unreachable_routes(self) -> None:
        self.assertLess(
            self.outcome.externality.unreachable_route_count,
            self.robot_externality.unreachable_route_count,
        )
        self.assertEqual(
            self.outcome.externality.unreachable_route_count,
            0,
        )
        self.assertEqual(
            self.outcome
            .externality
            .profiles_losing_independent_action_count,
            0,
        )

    def test_result_is_deterministic_across_candidate_order(self) -> None:
        repeated = run_human_aware_oracle(
            self.scene,
            robot_cost_limit_m=50.0,
            search_config=self.config,
            candidate_centres=reversed(self.probe_centres),
        )
        self.assertEqual(repeated, self.outcome)

    def test_search_is_auditable_but_not_proven_optimal(self) -> None:
        self.assertTrue(self.outcome.search_truncated)
        self.assertFalse(self.outcome.optimality_proven)
        self.assertGreater(self.outcome.human_evaluation_count, 0)
        self.assertGreater(
            self.outcome.total_simulator_evaluations,
            0,
        )
        self.assertEqual(len(self.outcome.layer_stats), 5)
        self.assertTrue(self.outcome.candidate_space_restricted)

    def test_each_layer_retains_explicit_robot_cost_anchors(self) -> None:
        self.assertEqual(self.config.cost_anchor_fraction, 0.30)
        self.assertTrue(
            any(
                layer.cost_anchor_retained_count > 0
                for layer in self.outcome.layer_stats
            )
        )
        for layer in self.outcome.layer_stats:
            self.assertEqual(
                layer.human_priority_retained_count
                + layer.cost_anchor_retained_count,
                layer.retained_node_count,
            )
            expected_anchor_count = round(
                layer.retained_node_count
                * self.config.cost_anchor_fraction
            )
            self.assertEqual(
                layer.cost_anchor_retained_count,
                expected_anchor_count,
            )

    def test_zero_cost_limit_returns_explicit_failure(self) -> None:
        result = run_human_aware_oracle(
            self.scene,
            robot_cost_limit_m=0.0,
            search_config=HumanAwareSearchConfig(
                beam_width=1,
                successors_per_node=1,
                max_evaluations_per_node=1,
            ),
            candidate_centres=self.probe_centres,
        )
        self.assertFalse(result.completed)
        self.assertEqual(result.failure.value, "no_complete_plan")
        self.assertIsNone(result.externality)

    def test_config_rejects_invalid_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            HumanAwareSearchConfig(beam_width=0)
        with self.assertRaisesRegex(ValueError, "at least"):
            HumanAwareSearchConfig(
                successors_per_node=10,
                max_evaluations_per_node=5,
            )
        with self.assertRaisesRegex(ValueError, "between zero and one"):
            HumanAwareSearchConfig(cheapest_proposal_fraction=1.1)
        with self.assertRaisesRegex(
            ValueError,
            "cost_anchor_fraction",
        ):
            HumanAwareSearchConfig(cost_anchor_fraction=-0.1)

    def test_proposal_sampling_is_cheap_balanced_and_spatial(self) -> None:
        proposals = (
            _ProbeProposal(PlacementAction("box_a", (0.0, 0.0)), 1.0),
            _ProbeProposal(PlacementAction("box_a", (0.0, 1.0)), 1.1),
            _ProbeProposal(PlacementAction("box_a", (4.0, 0.0)), 3.0),
            _ProbeProposal(PlacementAction("box_a", (4.0, 4.0)), 3.1),
            _ProbeProposal(PlacementAction("box_b", (0.0, 4.0)), 3.2),
            _ProbeProposal(PlacementAction("box_b", (4.0, 0.0)), 3.3),
            _ProbeProposal(PlacementAction("box_b", (4.0, 4.0)), 3.4),
            _ProbeProposal(PlacementAction("box_b", (2.0, 2.0)), 3.5),
        )
        selected = _stratified_proposals(
            proposals,
            maximum_count=6,
            cheapest_fraction=1.0 / 3.0,
        )

        self.assertEqual(selected[:2], proposals[:2])
        exploratory = selected[2:]
        exploratory_box_counts = {
            box_id: sum(
                item.action.box_id == box_id
                for item in exploratory
            )
            for box_id in ("box_a", "box_b")
        }
        self.assertEqual(
            exploratory_box_counts,
            {"box_a": 2, "box_b": 2},
        )
        exploratory_centres = {
            item.action.target_center for item in exploratory
        }
        self.assertIn((4.0, 4.0), exploratory_centres)
        self.assertTrue(
            any(
                x == 4.0 or y == 4.0
                for x, y in exploratory_centres
            )
        )

    def test_proposal_sampling_is_independent_of_input_order(self) -> None:
        proposals = tuple(
            _ProbeProposal(
                PlacementAction(
                    f"box_{index % 2}",
                    (float(index % 3), float(index // 3)),
                ),
                float(index + 1),
            )
            for index in range(9)
        )
        forward = _stratified_proposals(
            proposals,
            maximum_count=6,
            cheapest_fraction=0.50,
        )
        reverse = _stratified_proposals(
            tuple(reversed(proposals)),
            maximum_count=6,
            cheapest_fraction=0.50,
        )
        self.assertEqual(forward, reverse)


class HumanConsequenceScoreTest(unittest.TestCase):
    def test_normalises_float_noise(self) -> None:
        noisy = HumanConsequenceScore(
            unreachable_route_count=0,
            profiles_losing_independent_action_count=0,
            reference_to_max_clearance_reachability_gap=0,
            severe_route_count=0,
            routes_above_safe_detour_count=0,
            maximum_finite_detour_fraction=2.220446049250313e-16,
            mean_finite_detour_fraction=7.401486830834377e-17,
        )
        exact = HumanConsequenceScore(
            unreachable_route_count=0,
            profiles_losing_independent_action_count=0,
            reference_to_max_clearance_reachability_gap=0,
            severe_route_count=0,
            routes_above_safe_detour_count=0,
            maximum_finite_detour_fraction=0.0,
            mean_finite_detour_fraction=0.0,
        )

        self.assertEqual(noisy, exact)
        self.assertEqual(noisy.maximum_finite_detour_fraction, 0.0)
        self.assertEqual(noisy.mean_finite_detour_fraction, 0.0)

    def test_preserves_meaningful_detour(self) -> None:
        score = HumanConsequenceScore(
            unreachable_route_count=0,
            profiles_losing_independent_action_count=0,
            reference_to_max_clearance_reachability_gap=0,
            severe_route_count=0,
            routes_above_safe_detour_count=0,
            maximum_finite_detour_fraction=0.001,
            mean_finite_detour_fraction=0.0005,
        )

        self.assertEqual(score.maximum_finite_detour_fraction, 0.001)
        self.assertEqual(score.mean_finite_detour_fraction, 0.0005)


if __name__ == "__main__":
    unittest.main()