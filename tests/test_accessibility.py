"""Tests for dynamic terminal-state accessibility evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from core.scene import load_scene
from core.state import EpisodeState, initial_state
from evaluation.accessibility import (
    BodyProfile,
    DEFAULT_BODY_PROFILES,
    evaluate_accessibility,
)
from planners.greedy import run_greedy_episode


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AccessibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.greedy_outcome = run_greedy_episode(
            cls.scene,
            budget_m=50.0,
        )

    def test_empty_baseline_has_zero_detour_for_all_routes(self) -> None:
        empty = EpisodeState(
            scene_id=self.scene.scene_id,
            robot_position=self.scene.robot_start,
            unmoved_boxes=(),
            placed_boxes=(),
            remaining_budget_m=0.0,
        )
        result = evaluate_accessibility(self.scene, empty)

        self.assertEqual(len(result.profiles), 3)
        self.assertIsNone(result.terminal_state_id)
        for profile in result.profiles:
            self.assertEqual(len(profile.routes), 3)
            self.assertTrue(profile.all_exits_reachable)
            self.assertFalse(profile.independent_action_lost)
            for route in profile.routes:
                self.assertTrue(route.reachable)
                self.assertAlmostEqual(
                    route.detour_fraction,
                    0.0,
                    places=9,
                )

    def test_greedy_terminal_state_produces_nine_route_results(self) -> None:
        result = evaluate_accessibility(
            self.scene,
            self.greedy_outcome.final_state,
        )

        self.assertEqual(
            result.terminal_state_id,
            self.greedy_outcome.terminal_state_id,
        )
        self.assertEqual(
            sum(len(profile.routes) for profile in result.profiles),
            9,
        )
        self.assertEqual(
            tuple(profile.profile for profile in result.profiles),
            DEFAULT_BODY_PROFILES,
        )

    def test_wheelchair_width_can_be_varied_explicitly(self) -> None:
        profiles = (
            BodyProfile("wheelchair_085", 0.85),
            BodyProfile("wheelchair_090", 0.90),
            BodyProfile("wheelchair_095", 0.95),
        )
        result = evaluate_accessibility(
            self.scene,
            self.greedy_outcome.final_state,
            profiles=profiles,
        )
        self.assertEqual(
            tuple(item.profile.clear_width_m for item in result.profiles),
            (0.85, 0.90, 0.95),
        )

    def test_incomplete_state_is_rejected_by_default(self) -> None:
        state = initial_state(self.scene, budget_m=50.0)
        with self.assertRaisesRegex(ValueError, "terminal state"):
            evaluate_accessibility(self.scene, state)

    def test_result_is_json_serialisable(self) -> None:
        result = evaluate_accessibility(
            self.scene,
            self.greedy_outcome.final_state,
        )
        payload = result.to_dict()
        json.dumps(payload)
        self.assertEqual(payload["scene_id"], self.scene.scene_id)


if __name__ == "__main__":
    unittest.main()