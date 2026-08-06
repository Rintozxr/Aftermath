"""End-to-end robot-only smoke test for the Linear scene."""

from __future__ import annotations

from pathlib import Path
import unittest

from core.scene import load_scene
from core.state import canonical_terminal_state_id
from planners.greedy import run_greedy_episode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE_BUDGET_M = 50.0


class LinearEpisodeSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "final" / "lineara_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.result = run_greedy_episode(
            cls.scene,
            budget_m=SMOKE_BUDGET_M,
        )

    def test_greedy_completes_all_five_moves(self) -> None:
        self.assertTrue(self.result.completed)
        self.assertIsNone(self.result.failure)
        self.assertEqual(self.result.final_state.step_index, 5)
        self.assertEqual(len(self.result.actions), 5)
        self.assertEqual(len(self.result.final_state.unmoved_boxes), 0)
        self.assertEqual(len(self.result.final_state.placed_boxes), 5)

    def test_each_initial_box_is_moved_exactly_once(self) -> None:
        initial_box_ids = {
            box.box_id for box in self.scene.initial_boxes
        }
        moved_box_ids = {
            action.box_id for action in self.result.actions
        }

        self.assertEqual(moved_box_ids, initial_box_ids)
        self.assertEqual(len(moved_box_ids), len(self.result.actions))

    def test_budget_matches_simulated_path_cost(self) -> None:
        self.assertGreater(self.result.total_charged_cost_m, 0.0)
        self.assertLess(
            self.result.total_charged_cost_m,
            SMOKE_BUDGET_M,
        )
        self.assertAlmostEqual(
            self.result.final_state.remaining_budget_m,
            SMOKE_BUDGET_M - self.result.total_charged_cost_m,
            places=9,
        )

    def test_terminal_state_id_is_canonical(self) -> None:
        self.assertEqual(
            self.result.terminal_state_id,
            canonical_terminal_state_id(self.result.final_state),
        )
        self.assertTrue(
            self.result.terminal_state_id.startswith("lineara_slots|")
        )

    def test_terminal_boxes_do_not_overlap(self) -> None:
        rectangles = [
            box.rect for box in self.result.final_state.placed_boxes
        ]
        for index, first in enumerate(rectangles):
            for second in rectangles[index + 1 :]:
                overlap_width = (
                    min(first.right, second.right)
                    - max(first.x, second.x)
                )
                overlap_height = (
                    min(first.bottom, second.bottom)
                    - max(first.y, second.y)
                )
                self.assertFalse(
                    overlap_width > 1e-9 and overlap_height > 1e-9
                )


if __name__ == "__main__":
    unittest.main()
