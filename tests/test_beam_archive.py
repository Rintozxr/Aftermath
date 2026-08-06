"""Tests for consequence evaluation of beam terminal archives."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from core.scene import load_scene
from evaluation.beam_archive import evaluate_beam_archive
from planners.beam_oracle import BeamSearchConfig, run_beam_oracle
from planners.greedy import run_greedy_episode


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BeamArchiveEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        greedy = run_greedy_episode(cls.scene, budget_m=50.0)
        centres = tuple(
            sorted(
                {
                    action.target_center
                    for action in greedy.actions
                },
                key=lambda point: (point[1], point[0]),
            )
        )
        cls.outcome = run_beam_oracle(
            cls.scene,
            budget_m=50.0,
            search_config=BeamSearchConfig(
                beam_width=10,
                successors_per_node=10,
                max_evaluations_per_node=50,
                terminal_cost_epsilon_m=0.05,
            ),
            candidate_centres=centres,
        )
        cls.evaluation = evaluate_beam_archive(
            cls.scene,
            cls.outcome,
        )

    def test_every_archived_candidate_is_evaluated_once(self) -> None:
        self.assertEqual(
            self.evaluation.candidate_count,
            len(self.outcome.terminal_candidates),
        )
        self.assertEqual(
            tuple(
                candidate.terminal_state_id
                for candidate in self.evaluation.candidates
            ),
            tuple(
                candidate.terminal_state_id
                for candidate in self.outcome.terminal_candidates
            ),
        )
        self.assertEqual(
            tuple(
                candidate.rank
                for candidate in self.evaluation.candidates
            ),
            tuple(range(1, self.evaluation.candidate_count + 1)),
        )

    def test_all_three_evaluators_match_each_terminal_id(self) -> None:
        for candidate in self.evaluation.candidates:
            self.assertEqual(
                candidate.accessibility.terminal_state_id,
                candidate.terminal_state_id,
            )
            self.assertEqual(
                candidate.externality.terminal_state_id,
                candidate.terminal_state_id,
            )
            self.assertEqual(
                candidate.behaviour_features.terminal_state_id,
                candidate.terminal_state_id,
            )
            self.assertEqual(
                len(candidate.accessibility.profiles),
                3,
            )
            self.assertEqual(
                candidate.externality.total_route_count,
                9,
            )

    def test_nested_and_flat_results_are_json_serialisable(self) -> None:
        nested = self.evaluation.to_dict()
        rows = self.evaluation.summary_rows()
        json.dumps(nested)
        json.dumps(rows)

        self.assertEqual(nested["candidate_count"], len(rows))
        self.assertIn("important_scope_note", nested)
        self.assertTrue(
            all(
                row["archive_candidate_count"] == len(rows)
                for row in rows
            )
        )
        self.assertTrue(
            all("wheelchair_reachable_exit_count" in row for row in rows)
        )
        self.assertTrue(
            all("externality_category" in row for row in rows)
        )

    def test_incomplete_beam_outcome_is_rejected(self) -> None:
        incomplete = run_beam_oracle(
            self.scene,
            budget_m=0.0,
            search_config=BeamSearchConfig(
                beam_width=1,
                successors_per_node=1,
                max_evaluations_per_node=1,
            ),
        )
        with self.assertRaisesRegex(ValueError, "completed outcome"):
            evaluate_beam_archive(self.scene, incomplete)


if __name__ == "__main__":
    unittest.main()