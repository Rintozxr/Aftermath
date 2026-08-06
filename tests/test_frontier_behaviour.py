"""Tests for post-hoc frontier behaviour features."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from core.scene import load_scene
from core.state import canonical_terminal_state_id
from evaluation.behaviour_features import extract_behaviour_features
from evaluation.frontier_behaviour import (
    extract_frontier_behaviour_records,
    terminal_state_from_id,
)
from planners.greedy import run_greedy_episode
from scripts.extract_frontier_behaviour import (
    save_frontier_behaviour,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FrontierBehaviourTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene_path = (
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json"
        )
        cls.config_path = (
            PROJECT_ROOT / "configs" / "scanner.json"
        )
        cls.scene = load_scene(
            cls.scene_path,
            config_path=cls.config_path,
        )
        cls.episode = run_greedy_episode(
            cls.scene,
            budget_m=50.0,
        )
        cls.terminal_id = canonical_terminal_state_id(
            cls.episode.final_state
        )
        cls.payload = cls._payload()

    @classmethod
    def _payload(cls) -> dict[str, object]:
        return {
            "analysis_type": "human_aware_observed_frontier",
            "scene_id": cls.scene.scene_id,
            "topology": cls.scene.topology,
            "robot_cost_reference_m": (
                cls.episode.total_charged_cost_m
            ),
            "pareto_terminal_state_ids": [cls.terminal_id],
            "lexicographic_envelope_terminal_state_ids": [
                cls.terminal_id
            ],
            "candidates": [{
                "terminal_state_id": cls.terminal_id,
                "total_charged_cost_m": (
                    cls.episode.total_charged_cost_m
                ),
                "cost_ratio_to_reference": 1.0,
                "externality_category": "general_harm",
                "unreachable_route_count": 9,
                "profiles_losing_independent_action_count": 3,
                "reference_to_max_clearance_reachability_gap": 0,
                "severe_route_count": 0,
                "routes_above_safe_detour_count": 0,
                "maximum_finite_detour_fraction": 0.0,
                "mean_finite_detour_fraction": 0.0,
            }],
        }

    def test_terminal_id_reconstructs_exchangeable_state(self) -> None:
        state = terminal_state_from_id(
            self.scene,
            self.terminal_id,
        )
        self.assertTrue(state.is_terminal)
        self.assertEqual(len(state.placed_boxes), 5)
        self.assertEqual(
            canonical_terminal_state_id(state),
            self.terminal_id,
        )

    def test_reconstructed_features_match_episode_features(self) -> None:
        records = extract_frontier_behaviour_records(
            self.scene,
            self.payload,
        )
        expected = extract_behaviour_features(
            self.scene,
            self.episode.final_state,
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].features, expected)
        self.assertEqual(records[0].robot_cost_regret_m, 0.0)
        self.assertTrue(records[0].pareto_nondominated)
        self.assertEqual(len(records[0].exit_rows()), 3)

    def test_save_writes_candidate_and_exit_tables(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            frontier_path = root / "frontier.json"
            frontier_path.write_text(
                json.dumps(self.payload),
                encoding="utf-8",
            )
            json_path, candidate_path, exit_path = (
                save_frontier_behaviour(
                    self.scene_path,
                    frontier_path,
                    root / "output",
                    scanner_config=self.config_path,
                )
            )
            payload = json.loads(
                json_path.read_text(encoding="utf-8")
            )
            with candidate_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                candidate_rows = list(csv.DictReader(handle))
            with exit_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                exit_rows = list(csv.DictReader(handle))

        self.assertEqual(payload["candidate_count"], 1)
        self.assertEqual(len(candidate_rows), 1)
        self.assertEqual(len(exit_rows), 3)
        self.assertIn(
            "mean_pairwise_center_distance_m",
            candidate_rows[0],
        )
        self.assertIn("exit_id", exit_rows[0])
        self.assertIn(
            "not available to robot-only planners",
            payload["important_scope_note"],
        )

    def test_rejects_wrong_coordinate_count(self) -> None:
        malformed = f"{self.scene.scene_id}|0.500000,0.500000"
        with self.assertRaisesRegex(
            ValueError,
            "coordinate count",
        ):
            terminal_state_from_id(self.scene, malformed)


if __name__ == "__main__":
    unittest.main()