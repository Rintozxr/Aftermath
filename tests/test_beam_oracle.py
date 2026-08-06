"""Tests for the bounded robot-cost beam oracle."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

from core.scene import load_scene
from planners.beam_oracle import (
    BeamSearchConfig,
    _diversify_proposals,
    run_beam_oracle,
)
from planners.greedy import run_greedy_episode


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BeamOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.full_greedy = run_greedy_episode(
            cls.scene,
            budget_m=50.0,
        )
        cls.probe_centres = tuple(
            sorted(
                {
                    action.target_center
                    for action in cls.full_greedy.actions
                },
                key=lambda point: (point[1], point[0]),
            )
        )
        cls.config = BeamSearchConfig(
            beam_width=25,
            successors_per_node=25,
            max_evaluations_per_node=100,
        )
        cls.outcome = run_beam_oracle(
            cls.scene,
            budget_m=50.0,
            search_config=cls.config,
            candidate_centres=cls.probe_centres,
        )
        cls.full_lattice_smoke = run_beam_oracle(
            cls.scene,
            budget_m=50.0,
            search_config=BeamSearchConfig(
                beam_width=10,
                successors_per_node=10,
                max_evaluations_per_node=50,
            ),
        )

    def test_restricted_search_finds_complete_five_step_plan(self) -> None:
        self.assertTrue(self.outcome.completed)
        self.assertTrue(self.outcome.final_state.is_terminal)
        self.assertEqual(len(self.outcome.actions), 5)
        self.assertEqual(len(self.outcome.step_outcomes), 5)
        self.assertEqual(len(self.outcome.layer_stats), 5)
        self.assertIsNotNone(self.outcome.terminal_state_id)

    def test_result_is_deterministic(self) -> None:
        repeated = run_beam_oracle(
            self.scene,
            budget_m=50.0,
            search_config=self.config,
            candidate_centres=reversed(self.probe_centres),
        )
        self.assertEqual(repeated, self.outcome)

    def test_search_reports_truncation_and_no_false_optimality(self) -> None:
        self.assertTrue(self.outcome.search_truncated)
        self.assertTrue(self.outcome.candidate_space_restricted)
        self.assertEqual(
            self.outcome.candidate_center_count,
            len(self.probe_centres),
        )
        self.assertFalse(self.outcome.optimality_proven)
        self.assertTrue(
            any(layer.truncated for layer in self.outcome.layer_stats)
        )

    def test_cost_matches_sum_of_simulated_steps(self) -> None:
        expected = sum(
            step.charged_cost_m
            for step in self.outcome.step_outcomes
            if step.charged_cost_m is not None
        )
        self.assertAlmostEqual(
            self.outcome.total_charged_cost_m,
            expected,
            places=9,
        )

    def test_terminal_archive_contains_representative_best_plan(self) -> None:
        candidates = self.outcome.terminal_candidates
        self.assertGreaterEqual(len(candidates), 1)
        representative = candidates[0]
        self.assertEqual(
            representative.terminal_state_id,
            self.outcome.terminal_state_id,
        )
        self.assertEqual(
            representative.final_state,
            self.outcome.final_state,
        )
        self.assertEqual(
            representative.actions,
            self.outcome.actions,
        )
        self.assertAlmostEqual(
            representative.total_charged_cost_m,
            self.outcome.total_charged_cost_m,
            places=9,
        )
        self.assertAlmostEqual(
            representative.cost_gap_m,
            0.0,
            places=9,
        )

    def test_terminal_archive_is_unique_and_deterministically_sorted(
        self,
    ) -> None:
        candidates = self.outcome.terminal_candidates
        terminal_ids = tuple(
            candidate.terminal_state_id
            for candidate in candidates
        )
        self.assertEqual(len(terminal_ids), len(set(terminal_ids)))
        self.assertEqual(
            candidates,
            tuple(
                sorted(
                    candidates,
                    key=lambda candidate: (
                        candidate.total_charged_cost_m,
                        candidate.terminal_state_id,
                    ),
                )
            ),
        )
        self.assertTrue(
            all(
                candidate.cost_gap_m
                <= self.config.terminal_cost_epsilon_m + 1e-9
                for candidate in candidates
            )
        )

    def test_larger_terminal_epsilon_does_not_shrink_archive(self) -> None:
        wider = run_beam_oracle(
            self.scene,
            budget_m=50.0,
            search_config=BeamSearchConfig(
                beam_width=self.config.beam_width,
                successors_per_node=self.config.successors_per_node,
                max_evaluations_per_node=(
                    self.config.max_evaluations_per_node
                ),
                terminal_cost_epsilon_m=0.10,
            ),
            candidate_centres=self.probe_centres,
        )
        self.assertGreaterEqual(
            len(wider.terminal_candidates),
            len(self.outcome.terminal_candidates),
        )
        self.assertEqual(
            wider.terminal_candidates[0].terminal_state_id,
            self.outcome.terminal_candidates[0].terminal_state_id,
        )

    def test_restricted_beam_is_no_worse_than_restricted_greedy(self) -> None:
        greedy = run_greedy_episode(
            self.scene,
            budget_m=50.0,
            candidate_centres=self.probe_centres,
        )
        self.assertTrue(greedy.completed)
        self.assertLessEqual(
            self.outcome.total_charged_cost_m,
            greedy.total_charged_cost_m + 1e-9,
        )

    def test_full_lattice_smoke_is_complete_but_not_proven_optimal(self) -> None:
        result = self.full_lattice_smoke
        self.assertTrue(result.completed)
        self.assertEqual(len(result.actions), 5)
        self.assertFalse(result.candidate_space_restricted)
        self.assertTrue(result.search_truncated)
        self.assertFalse(result.optimality_proven)
        self.assertLess(
            result.total_charged_cost_m,
            self.full_greedy.total_charged_cost_m,
        )

    def test_config_rejects_invalid_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            BeamSearchConfig(beam_width=0)
        with self.assertRaisesRegex(ValueError, "at least"):
            BeamSearchConfig(
                beam_width=10,
                successors_per_node=20,
                max_evaluations_per_node=10,
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            BeamSearchConfig(terminal_cost_epsilon_m=-0.01)

    def test_planner_has_no_human_consequence_fields(self) -> None:
        self.assertFalse(hasattr(self.outcome, "accessibility"))
        self.assertFalse(hasattr(self.outcome, "externality"))

    def test_proposals_are_interleaved_across_box_region_strata(
        self,
    ) -> None:
        def proposal(
            name: str,
            box_id: str,
            target_center: tuple[float, float],
        ) -> SimpleNamespace:
            return SimpleNamespace(
                name=name,
                action=SimpleNamespace(
                    box_id=box_id,
                    target_center=target_center,
                ),
            )

        original = (
            proposal("b1_left_1", "B1", (0.0, 0.0)),
            proposal("b1_left_2", "B1", (0.1, 0.0)),
            proposal("b1_right_1", "B1", (4.9, 0.0)),
            proposal("b1_right_2", "B1", (5.0, 0.0)),
            proposal("b2_left_1", "B2", (0.0, 0.0)),
            proposal("b2_left_2", "B2", (0.1, 0.0)),
            proposal("b2_right_1", "B2", (4.9, 0.0)),
            proposal("b2_right_2", "B2", (5.0, 0.0)),
        )

        diversified = _diversify_proposals(original)

        self.assertEqual(
            tuple(item.name for item in diversified),
            (
                "b1_left_1",
                "b1_right_1",
                "b2_left_1",
                "b2_right_1",
                "b1_left_2",
                "b1_right_2",
                "b2_left_2",
                "b2_right_2",
            ),
        )
        self.assertEqual(
            set(map(id, diversified)),
            set(map(id, original)),
        )

    def test_proposal_diversification_is_deterministic(self) -> None:
        proposals = (
            SimpleNamespace(
                action=SimpleNamespace(
                    box_id=f"B{index % 2}",
                    target_center=(float(index), float(index % 3)),
                )
            )
            for index in range(12)
        )
        original = tuple(proposals)
        self.assertEqual(
            _diversify_proposals(original),
            _diversify_proposals(original),
        )


if __name__ == "__main__":
    unittest.main()