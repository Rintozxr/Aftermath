"""Unit tests for immutable dynamic episode state."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import math
from pathlib import Path
import unittest

from core.scene import Rect, load_scene
from core.state import (
    EpisodeState,
    PlacedBox,
    canonical_terminal_state_id,
    initial_state,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EpisodeStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )

    def test_initial_state_matches_scene(self) -> None:
        state = initial_state(self.scene, budget_m=20.0)
        self.assertEqual(state.scene_id, "ring_slots")
        self.assertEqual(state.robot_position, self.scene.robot_start)
        self.assertEqual(len(state.unmoved_boxes), 5)
        self.assertEqual(state.placed_boxes, ())
        self.assertEqual(state.step_index, 0)
        self.assertEqual(state.remaining_budget_m, 20.0)
        self.assertEqual(state.total_travel_cost_m, 0.0)
        self.assertFalse(state.is_terminal)
        self.assertEqual(state.total_box_count, 5)

    def test_state_is_immutable(self) -> None:
        state = initial_state(self.scene, budget_m=20.0)
        with self.assertRaises(FrozenInstanceError):
            state.step_index = 1  # type: ignore[misc]

    def test_box_lookup_is_explicit(self) -> None:
        state = initial_state(self.scene, budget_m=20.0)
        box = state.unmoved_boxes[0]
        self.assertIs(state.get_unmoved_box(box.box_id), box)
        with self.assertRaisesRegex(KeyError, "not available"):
            state.get_unmoved_box("missing_box")

    def test_invalid_costs_and_step_counts_are_rejected(self) -> None:
        state = initial_state(self.scene, budget_m=20.0)
        with self.assertRaisesRegex(ValueError, "remaining_budget"):
            replace(state, remaining_budget_m=math.nan)
        with self.assertRaisesRegex(ValueError, "empty_travel"):
            replace(state, empty_travel_cost_m=-1.0)
        with self.assertRaisesRegex(ValueError, "step_index"):
            replace(state, step_index=1)

    def test_box_ids_cannot_overlap(self) -> None:
        state = initial_state(self.scene, budget_m=20.0)
        first = state.unmoved_boxes[0]
        placed = PlacedBox(
            box_id=first.box_id,
            rect=Rect(1.0, 1.0, 0.5, 0.35),
            placed_at_step=1,
        )
        with self.assertRaisesRegex(ValueError, "both unmoved and placed"):
            EpisodeState(
                scene_id=state.scene_id,
                robot_position=state.robot_position,
                unmoved_boxes=state.unmoved_boxes,
                placed_boxes=(placed,),
                remaining_budget_m=10.0,
                step_index=1,
            )

    def test_canonical_id_ignores_box_identity_and_placement_order(self) -> None:
        source_boxes = self.scene.initial_boxes
        coordinates = [
            (0.25, 1.175),
            (1.25, 2.175),
            (2.25, 3.175),
            (3.25, 1.175),
            (4.25, 2.175),
        ]

        placed_a = tuple(
            PlacedBox(
                box_id=box.box_id,
                rect=Rect(x - 0.25, y - 0.175, 0.5, 0.35),
                placed_at_step=step,
            )
            for step, (box, (x, y)) in enumerate(
                zip(source_boxes, coordinates),
                start=1,
            )
        )
        placed_b = tuple(
            PlacedBox(
                box_id=box.box_id,
                rect=Rect(x - 0.25, y - 0.175, 0.5, 0.35),
                placed_at_step=step,
            )
            for step, (box, (x, y)) in enumerate(
                zip(reversed(source_boxes), reversed(coordinates)),
                start=1,
            )
        )
        state_a = EpisodeState(
            scene_id=self.scene.scene_id,
            robot_position=(2.0, 2.0),
            unmoved_boxes=(),
            placed_boxes=placed_a,
            remaining_budget_m=0.0,
            empty_travel_cost_m=4.0,
            loaded_travel_cost_m=6.0,
            step_index=5,
        )
        state_b = EpisodeState(
            scene_id=self.scene.scene_id,
            robot_position=(4.0, 4.0),
            unmoved_boxes=(),
            placed_boxes=placed_b,
            remaining_budget_m=0.0,
            empty_travel_cost_m=8.0,
            loaded_travel_cost_m=9.0,
            step_index=5,
        )

        self.assertTrue(state_a.is_terminal)
        self.assertEqual(
            canonical_terminal_state_id(state_a),
            canonical_terminal_state_id(state_b),
        )

    def test_incomplete_state_cannot_claim_terminal_id(self) -> None:
        state = initial_state(self.scene, budget_m=20.0)
        with self.assertRaisesRegex(ValueError, "requires a terminal state"):
            canonical_terminal_state_id(state)


if __name__ == "__main__":
    unittest.main()