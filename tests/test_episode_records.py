"""Tests for common planner-neutral episode records."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from core.scene import load_scene
from evaluation.episode_records import (
    SCHEMA_VERSION,
    record_beam_oracle_episode,
    record_boltzmann_episode,
    record_greedy_episode,
    record_human_aware_episode,
    record_random_feasible_episode,
)
from planners.beam_oracle import BeamSearchConfig, run_beam_oracle
from planners.boltzmann import (
    BoltzmannConfig,
    run_boltzmann_episode,
)
from planners.greedy import run_greedy_episode
from planners.human_aware_oracle import (
    HumanAwareSearchConfig,
    run_human_aware_oracle,
)
from planners.random_feasible import (
    RandomFeasibleConfig,
    run_random_feasible_episode,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EpisodeRecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )

    def test_greedy_record_contains_complete_trajectory(self) -> None:
        outcome = run_greedy_episode(self.scene, budget_m=50.0)
        record = record_greedy_episode(self.scene, outcome)

        self.assertEqual(record.schema_version, SCHEMA_VERSION)
        self.assertEqual(record.planner, "greedy")
        self.assertIsNone(record.seed)
        self.assertTrue(record.completed)
        self.assertEqual(record.completed_step_count, 5)
        self.assertEqual(record.decision_count, 5)
        self.assertIsNone(record.failure_step_number)
        self.assertEqual(len(record.steps), 5)
        self.assertEqual(len(record.placed_centres), 5)
        self.assertEqual(
            record.terminal_state_id,
            outcome.terminal_state_id,
        )
        self.assertAlmostEqual(
            record.total_charged_cost_m,
            outcome.total_charged_cost_m,
            places=9,
        )

    def test_boltzmann_record_preserves_sampling_diagnostics(self) -> None:
        outcome = run_boltzmann_episode(
            self.scene,
            budget_m=50.0,
            boltzmann_config=BoltzmannConfig(0.05, 0.15, 0),
        )
        record = record_boltzmann_episode(self.scene, outcome)

        self.assertEqual(record.planner, "boltzmann")
        self.assertEqual(record.seed, 0)
        self.assertEqual(record.planner_parameters["temperature"], 0.05)
        self.assertEqual(
            record.planner_parameters["near_optimal_epsilon_m"],
            0.15,
        )
        self.assertTrue(
            all(step.near_optimal_pool_size for step in record.steps)
        )
        self.assertTrue(
            all(
                step.selected_probability is not None
                for step in record.steps
            )
        )

    def test_failed_random_episode_has_no_terminal_id(self) -> None:
        outcome = run_random_feasible_episode(
            self.scene,
            budget_m=50.0,
            random_config=RandomFeasibleConfig(4),
        )
        record = record_random_feasible_episode(self.scene, outcome)

        self.assertFalse(record.completed)
        self.assertEqual(record.failure, "no_budget_viable_action")
        self.assertIsNone(record.terminal_state_id)
        self.assertEqual(record.completed_step_count, 4)
        self.assertEqual(record.decision_count, 5)
        self.assertEqual(record.failure_step_number, 5)
        self.assertEqual(len(record.steps), 4)
        self.assertTrue(
            all(
                step.selected_probability is None
                for step in record.steps
            )
        )

    def test_nested_record_and_summary_are_json_serialisable(self) -> None:
        outcome = run_greedy_episode(self.scene, budget_m=50.0)
        record = record_greedy_episode(self.scene, outcome)

        nested = record.to_dict()
        row = record.summary_row()
        json.dumps(nested)
        json.dumps(row)

        self.assertIsInstance(nested["steps"], list)
        self.assertIsInstance(nested["placed_centres"], list)
        self.assertIn("placed_centres_json", row)
        self.assertIn("planner_diagnostics_json", row)
        self.assertNotIn("steps", row)

    def test_beam_record_preserves_search_diagnostics(self) -> None:
        greedy = run_greedy_episode(self.scene, budget_m=50.0)
        centres = tuple(
            action.target_center for action in greedy.actions
        )
        outcome = run_beam_oracle(
            self.scene,
            budget_m=50.0,
            search_config=BeamSearchConfig(
                beam_width=10,
                successors_per_node=10,
                max_evaluations_per_node=50,
            ),
            candidate_centres=centres,
        )
        record = record_beam_oracle_episode(self.scene, outcome)

        self.assertTrue(record.completed)
        self.assertEqual(record.planner, "robot_cost_beam")
        self.assertEqual(record.completed_step_count, 5)
        self.assertEqual(record.decision_count, 5)
        self.assertEqual(
            record.planner_parameters["beam_width"],
            10,
        )
        self.assertEqual(
            record.planner_parameters["terminal_cost_epsilon_m"],
            outcome.search_config.terminal_cost_epsilon_m,
        )
        self.assertTrue(
            record.planner_diagnostics["search_truncated"]
        )
        self.assertFalse(
            record.planner_diagnostics["optimality_proven"]
        )
        self.assertEqual(
            len(record.planner_diagnostics["layer_stats"]),
            5,
        )
        self.assertTrue(
            all(
                "human_priority_retained_count" not in layer
                and "cost_anchor_retained_count" not in layer
                for layer in record.planner_diagnostics["layer_stats"]
            )
        )
        candidates = record.planner_diagnostics[
            "terminal_candidates"
        ]
        self.assertEqual(
            record.planner_diagnostics["terminal_candidate_count"],
            len(outcome.terminal_candidates),
        )
        self.assertEqual(len(candidates), len(outcome.terminal_candidates))
        self.assertEqual(
            candidates[0]["terminal_state_id"],
            outcome.terminal_state_id,
        )
        self.assertAlmostEqual(
            candidates[0]["cost_gap_m"],
            0.0,
            places=9,
        )
        self.assertEqual(len(candidates[0]["placed_centres"]), 5)
        self.assertEqual(len(candidates[0]["final_robot_position"]), 2)
        self.assertAlmostEqual(
            record.total_charged_cost_m,
            outcome.total_charged_cost_m,
            places=9,
        )

    def test_human_aware_record_preserves_consequence_results(self) -> None:
        greedy = run_greedy_episode(self.scene, budget_m=50.0)
        centres = tuple(
            action.target_center for action in greedy.actions
        )
        outcome = run_human_aware_oracle(
            self.scene,
            robot_cost_limit_m=50.0,
            search_config=HumanAwareSearchConfig(
                beam_width=2,
                successors_per_node=5,
                max_evaluations_per_node=10,
            ),
            candidate_centres=centres,
        )
        record = record_human_aware_episode(self.scene, outcome)

        self.assertTrue(record.completed)
        self.assertEqual(record.planner, "human_aware_beam")
        self.assertEqual(
            record.planner_parameters["robot_cost_limit_m"],
            50.0,
        )
        self.assertEqual(
            record.planner_parameters["cost_anchor_fraction"],
            outcome.search_config.cost_anchor_fraction,
        )
        self.assertEqual(
            record.planner_diagnostics["human_evaluation_count"],
            outcome.human_evaluation_count,
        )
        self.assertEqual(
            record.planner_diagnostics["consequence_score"],
            outcome.consequence_score.to_dict(),
        )
        self.assertEqual(
            record.planner_diagnostics["accessibility"],
            outcome.accessibility.to_dict(),
        )
        self.assertEqual(
            record.planner_diagnostics["externality"],
            outcome.externality.to_dict(),
        )
        self.assertEqual(
            len(record.planner_diagnostics["layer_stats"]),
            5,
        )
        for recorded_layer, outcome_layer in zip(
            record.planner_diagnostics["layer_stats"],
            outcome.layer_stats,
        ):
            self.assertEqual(
                recorded_layer["human_priority_retained_count"],
                outcome_layer.human_priority_retained_count,
            )
            self.assertEqual(
                recorded_layer["cost_anchor_retained_count"],
                outcome_layer.cost_anchor_retained_count,
            )
            self.assertEqual(
                recorded_layer["human_priority_retained_count"]
                + recorded_layer["cost_anchor_retained_count"],
                recorded_layer["retained_node_count"],
            )
        json.dumps(record.to_dict())
        json.dumps(record.summary_row())


if __name__ == "__main__":
    unittest.main()