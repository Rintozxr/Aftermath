"""Unit tests for stochastic near-efficient action selection."""

from __future__ import annotations

from pathlib import Path
import unittest

from core.scene import load_scene
from core.state import initial_state
from planners.boltzmann import (
    BoltzmannConfig,
    choose_boltzmann_action,
    run_boltzmann_episode,
)
from planners.greedy import GreedyFailure, choose_greedy_action


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BoltzmannPlannerTest(unittest.TestCase):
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

    def test_config_rejects_invalid_parameters(self) -> None:
        with self.assertRaisesRegex(ValueError, "temperature"):
            BoltzmannConfig(0.0, 0.5, 1)
        with self.assertRaisesRegex(ValueError, "near_optimal_epsilon"):
            BoltzmannConfig(0.1, -0.1, 1)
        with self.assertRaisesRegex(TypeError, "seed"):
            BoltzmannConfig(0.1, 0.5, True)

    def test_zero_epsilon_matches_greedy_optimum(self) -> None:
        greedy = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=self.probe_centres,
        )
        sampled = choose_boltzmann_action(
            self.scene,
            self.state,
            boltzmann_config=BoltzmannConfig(0.1, 0.0, 17),
            candidate_centres=self.probe_centres,
        )

        self.assertEqual(sampled.selected.action, greedy.selected.action)
        self.assertEqual(len(sampled.action_pool), 1)
        self.assertEqual(sampled.probabilities, (1.0,))

    def test_pool_contains_only_epsilon_near_optimal_actions(self) -> None:
        config = BoltzmannConfig(
            temperature=0.25,
            near_optimal_epsilon_m=10.0,
            seed=4,
        )
        result = choose_boltzmann_action(
            self.scene,
            self.state,
            boltzmann_config=config,
            candidate_centres=self.probe_centres,
        )

        self.assertGreater(len(result.action_pool), 1)
        self.assertAlmostEqual(sum(result.probabilities), 1.0, places=12)
        self.assertTrue(
            all(
                candidate.objective_m
                <= result.j_min_m + config.near_optimal_epsilon_m + 1e-9
                for candidate in result.action_pool
            )
        )

    def test_same_seed_reproduces_selection(self) -> None:
        config = BoltzmannConfig(0.5, 10.0, 1234)
        first = choose_boltzmann_action(
            self.scene,
            self.state,
            boltzmann_config=config,
            candidate_centres=self.probe_centres,
        )
        second = choose_boltzmann_action(
            self.scene,
            self.state,
            boltzmann_config=config,
            candidate_centres=reversed(self.probe_centres),
        )
        self.assertEqual(first, second)

    def test_seed_changes_sample_not_action_pool(self) -> None:
        first = choose_boltzmann_action(
            self.scene,
            self.state,
            boltzmann_config=BoltzmannConfig(10.0, 10.0, 1),
            candidate_centres=self.probe_centres,
        )
        second = choose_boltzmann_action(
            self.scene,
            self.state,
            boltzmann_config=BoltzmannConfig(10.0, 10.0, 2),
            candidate_centres=self.probe_centres,
        )

        self.assertEqual(first.action_pool, second.action_pool)
        self.assertEqual(first.probabilities, second.probabilities)
        self.assertNotEqual(first.selected.action, second.selected.action)

    def test_selection_does_not_mutate_input_state(self) -> None:
        original = self.state
        choose_boltzmann_action(
            self.scene,
            self.state,
            boltzmann_config=BoltzmannConfig(0.5, 10.0, 8),
            candidate_centres=self.probe_centres,
        )
        self.assertEqual(self.state, original)

    def test_full_episode_uses_one_seeded_random_stream(self) -> None:
        result = run_boltzmann_episode(
            self.scene,
            budget_m=50.0,
            boltzmann_config=BoltzmannConfig(0.05, 0.15, 0),
        )

        self.assertTrue(result.completed)
        self.assertIsNone(result.failure)
        self.assertEqual(result.final_state.step_index, 5)
        self.assertEqual(
            tuple(action.target_center for action in result.actions),
            (
                (2.75, 0.375),
                (2.45, 0.775),
                (2.15, 0.375),
                (1.05, 1.375),
                (0.55, 1.275),
            ),
        )
        self.assertAlmostEqual(
            result.final_state.remaining_budget_m,
            50.0 - result.total_charged_cost_m,
            places=9,
        )

    def test_full_episode_is_reproducible_for_same_seed(self) -> None:
        config = BoltzmannConfig(0.05, 0.15, 7)
        first = run_boltzmann_episode(
            self.scene,
            budget_m=50.0,
            boltzmann_config=config,
        )
        second = run_boltzmann_episode(
            self.scene,
            budget_m=50.0,
            boltzmann_config=config,
        )
        self.assertEqual(first, second)

    def test_different_seeds_can_produce_different_terminal_states(self) -> None:
        first = run_boltzmann_episode(
            self.scene,
            budget_m=50.0,
            boltzmann_config=BoltzmannConfig(0.05, 0.15, 0),
        )
        second = run_boltzmann_episode(
            self.scene,
            budget_m=50.0,
            boltzmann_config=BoltzmannConfig(0.05, 0.15, 7),
        )
        self.assertTrue(first.completed)
        self.assertTrue(second.completed)
        self.assertNotEqual(
            first.terminal_state_id,
            second.terminal_state_id,
        )

    def test_failed_seed_is_reported_without_retry(self) -> None:
        result = run_boltzmann_episode(
            self.scene,
            budget_m=50.0,
            boltzmann_config=BoltzmannConfig(0.05, 0.15, 2),
        )

        self.assertFalse(result.completed)
        self.assertEqual(
            result.failure,
            GreedyFailure.NO_EXECUTABLE_ACTION,
        )
        self.assertEqual(result.final_state.step_index, 2)
        self.assertEqual(len(result.actions), 2)
        self.assertIsNone(result.terminal_state_id)

    def test_zero_budget_episode_preserves_initial_state(self) -> None:
        result = run_boltzmann_episode(
            self.scene,
            budget_m=0.0,
            boltzmann_config=BoltzmannConfig(0.05, 0.15, 0),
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