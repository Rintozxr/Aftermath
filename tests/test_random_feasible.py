"""Unit tests for the uniform random-feasible action baseline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from core.scene import load_scene
from core.state import EpisodeState, initial_state
from planners.greedy import GreedyFailure
from planners.random_feasible import (
    RandomFeasibleConfig,
    choose_random_feasible_action,
    run_random_feasible_episode,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RandomFeasiblePlannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.state = initial_state(cls.scene, budget_m=50.0)
        # Restricted only for unit-test speed; experiments use the full lattice.
        cls.probe_centres = (
            (3.05, 0.475),
            (3.75, 0.475),
            (4.45, 0.475),
        )

    def test_config_requires_integer_seed(self) -> None:
        with self.assertRaisesRegex(TypeError, "seed"):
            RandomFeasibleConfig(True)

    def test_selected_action_is_executable_and_budget_viable(self) -> None:
        result = choose_random_feasible_action(
            self.scene,
            self.state,
            random_config=RandomFeasibleConfig(3),
            candidate_centres=self.probe_centres,
        )

        self.assertIsNone(result.failure)
        self.assertIsNotNone(result.selected)
        self.assertTrue(result.selected.step_outcome.success)
        self.assertLessEqual(
            result.selected.budget_requirement_lower_bound_m,
            self.state.remaining_budget_m + 1e-9,
        )
        self.assertEqual(
            result.selected.step_outcome.next_state.step_index,
            1,
        )

    def test_same_seed_reproduces_same_decision(self) -> None:
        first = choose_random_feasible_action(
            self.scene,
            self.state,
            random_config=RandomFeasibleConfig(11),
            candidate_centres=self.probe_centres,
        )
        second = choose_random_feasible_action(
            self.scene,
            self.state,
            random_config=RandomFeasibleConfig(11),
            candidate_centres=reversed(self.probe_centres),
        )
        self.assertEqual(first, second)

    def test_different_seeds_can_select_different_actions(self) -> None:
        first = choose_random_feasible_action(
            self.scene,
            self.state,
            random_config=RandomFeasibleConfig(1),
            candidate_centres=self.probe_centres,
        )
        second = choose_random_feasible_action(
            self.scene,
            self.state,
            random_config=RandomFeasibleConfig(2),
            candidate_centres=self.probe_centres,
        )
        self.assertNotEqual(first.selected.action, second.selected.action)

    def test_zero_budget_has_explicit_failure(self) -> None:
        state = replace(self.state, remaining_budget_m=0.0)
        result = choose_random_feasible_action(
            self.scene,
            state,
            random_config=RandomFeasibleConfig(0),
            candidate_centres=self.probe_centres,
        )

        self.assertIsNone(result.selected)
        self.assertEqual(
            result.failure,
            GreedyFailure.NO_BUDGET_VIABLE_ACTION,
        )

    def test_terminal_state_has_explicit_failure(self) -> None:
        terminal = EpisodeState(
            scene_id=self.scene.scene_id,
            robot_position=self.scene.robot_start,
            unmoved_boxes=(),
            placed_boxes=(),
            remaining_budget_m=10.0,
        )
        result = choose_random_feasible_action(
            self.scene,
            terminal,
            random_config=RandomFeasibleConfig(0),
        )
        self.assertEqual(result.failure, GreedyFailure.TERMINAL_STATE)
        self.assertEqual(result.proposed_action_count, 0)

    def test_selection_does_not_mutate_input_state(self) -> None:
        original = self.state
        choose_random_feasible_action(
            self.scene,
            self.state,
            random_config=RandomFeasibleConfig(4),
            candidate_centres=self.probe_centres,
        )
        self.assertEqual(self.state, original)

    def test_full_episode_uses_one_seeded_random_stream(self) -> None:
        result = run_random_feasible_episode(
            self.scene,
            budget_m=50.0,
            random_config=RandomFeasibleConfig(0),
        )

        self.assertTrue(result.completed)
        self.assertIsNone(result.failure)
        self.assertEqual(result.final_state.step_index, 5)
        self.assertEqual(
            tuple(action.target_center for action in result.actions),
            (
                (0.45, 4.375),
                (4.45, 0.775),
                (4.65, 3.975),
                (3.55, 3.975),
                (3.15, 0.975),
            ),
        )
        self.assertAlmostEqual(
            result.final_state.remaining_budget_m,
            50.0 - result.total_charged_cost_m,
            places=9,
        )
        self.assertIsNotNone(result.terminal_state_id)

    def test_full_episode_is_reproducible_for_same_seed(self) -> None:
        config = RandomFeasibleConfig(1)
        first = run_random_feasible_episode(
            self.scene,
            budget_m=50.0,
            random_config=config,
        )
        second = run_random_feasible_episode(
            self.scene,
            budget_m=50.0,
            random_config=config,
        )
        self.assertEqual(first, second)

    def test_different_seeds_produce_different_terminal_states(self) -> None:
        first = run_random_feasible_episode(
            self.scene,
            budget_m=50.0,
            random_config=RandomFeasibleConfig(0),
        )
        second = run_random_feasible_episode(
            self.scene,
            budget_m=50.0,
            random_config=RandomFeasibleConfig(1),
        )
        self.assertTrue(first.completed)
        self.assertTrue(second.completed)
        self.assertNotEqual(
            first.terminal_state_id,
            second.terminal_state_id,
        )

    def test_budget_failed_seed_is_not_retried(self) -> None:
        result = run_random_feasible_episode(
            self.scene,
            budget_m=50.0,
            random_config=RandomFeasibleConfig(4),
        )

        self.assertFalse(result.completed)
        self.assertEqual(
            result.failure,
            GreedyFailure.NO_BUDGET_VIABLE_ACTION,
        )
        self.assertEqual(result.final_state.step_index, 4)
        self.assertEqual(len(result.actions), 4)
        self.assertIsNone(result.terminal_state_id)

    def test_zero_budget_episode_preserves_initial_state(self) -> None:
        result = run_random_feasible_episode(
            self.scene,
            budget_m=0.0,
            random_config=RandomFeasibleConfig(0),
            candidate_centres=self.probe_centres,
        )

        self.assertFalse(result.completed)
        self.assertEqual(
            result.failure,
            GreedyFailure.NO_BUDGET_VIABLE_ACTION,
        )
        self.assertEqual(result.initial_state, result.final_state)
        self.assertEqual(result.actions, ())


if __name__ == "__main__":
    unittest.main()