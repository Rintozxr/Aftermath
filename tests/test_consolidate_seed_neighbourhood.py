"""Tests for adapting seed-neighbourhood archives into references."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.consolidate_robot_cost_reference import (
    _seed_neighbourhood_plans,
)


class ConsolidateSeedNeighbourhoodTest(unittest.TestCase):
    def test_completed_plan_is_adapted_to_replayable_episode(self) -> None:
        actions = [
            {"box_id": f"B{index}", "target_center": [index, 1.0]}
            for index in range(1, 6)
        ]
        payload = {
            "pilot_type": "single_replacement_seed_neighbourhood",
            "execution_mode": "bounded_local_counterfactual_search",
            "scene_id": "scene",
            "topology": "star",
            "optimality_proven": False,
            "neighbourhood": {"candidate_center_count": 100},
            "completed_plans": [
                {
                    "terminal_state_id": "scene|terminal",
                    "total_charged_cost_m": 4.25,
                    "actions_json": json.dumps(actions),
                }
            ],
        }
        expected = {
            "scene_id": "scene",
            "topology": "star",
            "candidate_center_count": 100,
            "candidate_space_restricted": False,
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            plans = _seed_neighbourhood_plans(path, expected)

        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].source_type, (
            "single_replacement_seed_neighbourhood"
        ))
        self.assertEqual(plans[0].total_charged_cost_m, 4.25)
        episode = plans[0].episode_record
        self.assertTrue(episode["completed"])
        self.assertEqual(episode["completed_step_count"], 5)
        self.assertEqual(len(episode["steps"]), 5)
        self.assertEqual(episode["steps"][0]["box_id"], "B1")
        self.assertEqual(
            episode["steps"][0]["target_center"],
            [1.0, 1.0],
        )

    def test_scene_mismatch_is_rejected(self) -> None:
        payload = {
            "pilot_type": "single_replacement_seed_neighbourhood",
            "execution_mode": "bounded_local_counterfactual_search",
            "scene_id": "wrong",
            "topology": "star",
            "optimality_proven": False,
            "neighbourhood": {"candidate_center_count": 100},
            "completed_plans": [],
        }
        expected = {
            "scene_id": "scene",
            "topology": "star",
            "candidate_center_count": 100,
            "candidate_space_restricted": False,
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scene_id mismatch"):
                _seed_neighbourhood_plans(path, expected)


if __name__ == "__main__":
    unittest.main()