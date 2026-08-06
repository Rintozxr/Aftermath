"""Tests for descriptive terminal-placement features."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

from core.scene import load_scene
from core.state import initial_state
from evaluation.behaviour_features import (
    BehaviourFeatureConfig,
    extract_behaviour_features,
)
from planners.greedy import run_greedy_episode


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BehaviourFeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.episode = run_greedy_episode(
            cls.scene,
            budget_m=50.0,
        )
        cls.features = extract_behaviour_features(
            cls.scene,
            cls.episode.final_state,
        )

    def test_greedy_terminal_state_has_complete_feature_vector(self) -> None:
        features = self.features
        self.assertEqual(features.placed_box_count, 5)
        self.assertEqual(
            features.terminal_state_id,
            self.episode.terminal_state_id,
        )
        self.assertEqual(len(features.exit_distances), 3)
        self.assertGreater(
            features.mean_pairwise_center_distance_m,
            0.0,
        )
        self.assertGreaterEqual(features.cluster_count, 1)
        self.assertLessEqual(features.cluster_count, 5)

    def test_features_are_exchangeable_across_box_order(self) -> None:
        reordered = replace(
            self.episode.final_state,
            placed_boxes=tuple(
                reversed(self.episode.final_state.placed_boxes)
            ),
        )
        result = extract_behaviour_features(self.scene, reordered)

        self.assertEqual(result, self.features)

    def test_thresholds_are_explicit_and_change_edge_counts(self) -> None:
        strict = extract_behaviour_features(
            self.scene,
            self.episode.final_state,
            config=BehaviourFeatureConfig(
                cluster_gap_m=0.0,
                wall_gap_m=0.0,
                fixed_obstacle_gap_m=0.0,
            ),
        )
        broad = extract_behaviour_features(
            self.scene,
            self.episode.final_state,
            config=BehaviourFeatureConfig(
                cluster_gap_m=0.50,
                wall_gap_m=0.50,
                fixed_obstacle_gap_m=0.50,
            ),
        )

        self.assertGreaterEqual(
            strict.cluster_count,
            broad.cluster_count,
        )
        self.assertLessEqual(
            strict.along_wall_count,
            broad.along_wall_count,
        )
        self.assertLessEqual(
            strict.along_fixed_obstacle_edge_count,
            broad.along_fixed_obstacle_edge_count,
        )

    def test_incomplete_state_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "terminal state"):
            extract_behaviour_features(
                self.scene,
                initial_state(self.scene, budget_m=50.0),
            )

    def test_result_is_json_serialisable_without_behaviour_labels(self) -> None:
        payload = self.features.to_dict()
        json.dumps(payload)

        self.assertNotIn("category", payload)
        self.assertNotIn("behaviour_label", payload)
        self.assertEqual(
            payload["config"]["cluster_gap_m"],
            0.10,
        )


if __name__ == "__main__":
    unittest.main()