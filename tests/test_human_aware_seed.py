"""Regression tests for replaying a validated human-aware seed plan."""

from __future__ import annotations

from pathlib import Path
import unittest

from core.scene import load_scene
from planners.greedy import run_greedy_episode
from planners.human_aware_oracle import (
    HumanAwareSearchConfig,
    run_human_aware_oracle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_GENERATION_BUDGET_M = 50.0
BELOW_REPLAYED_COST_DELTA_M = 0.01


class HumanAwareSeedTest(unittest.TestCase):
    """Check that a complete plan seed is admitted only after replay."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "final" / "ringb_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )

        seed_result = run_greedy_episode(
            cls.scene,
            budget_m=SEED_GENERATION_BUDGET_M,
        )
        if not seed_result.completed:
            raise RuntimeError(
                "Could not generate a validated complete-plan seed for "
                f"{cls.scene.scene_id}: {seed_result.failure}"
            )

        cls.seed = tuple(seed_result.actions)
        cls.expected_cost_m = seed_result.total_charged_cost_m
        cls.expected_terminal_state_id = (
            seed_result.terminal_state_id
        )

        cls.narrow_config = HumanAwareSearchConfig(
            beam_width=1,
            successors_per_node=1,
            max_evaluations_per_node=1,
            cheapest_proposal_fraction=1.0,
            cost_anchor_fraction=1.0,
        )

    def test_generated_seed_covers_each_initial_box_once(self) -> None:
        initial_box_ids = {
            box.box_id for box in self.scene.initial_boxes
        }
        seed_box_ids = {
            action.box_id for action in self.seed
        }

        self.assertEqual(len(self.seed), len(self.scene.initial_boxes))
        self.assertEqual(seed_box_ids, initial_box_ids)
        self.assertEqual(len(seed_box_ids), len(self.seed))

    def test_replayed_seed_survives_extremely_narrow_search(self) -> None:
        outcome = run_human_aware_oracle(
            self.scene,
            robot_cost_limit_m=self.expected_cost_m,
            search_config=self.narrow_config,
            complete_plan_seed=self.seed,
        )

        self.assertTrue(outcome.completed)
        self.assertIsNone(outcome.failure)
        self.assertEqual(
            len(outcome.actions),
            len(self.scene.initial_boxes),
        )
        self.assertEqual(
            len(outcome.step_outcomes),
            len(self.scene.initial_boxes),
        )
        self.assertAlmostEqual(
            outcome.total_charged_cost_m,
            self.expected_cost_m,
            places=9,
        )
        self.assertEqual(
            outcome.terminal_state_id,
            self.expected_terminal_state_id,
        )
        self.assertTrue(outcome.final_state.is_terminal)
        self.assertIsNotNone(outcome.accessibility)
        self.assertIsNotNone(outcome.externality)

    def test_seed_below_its_replayed_cost_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "complete_plan_seed.*(failed|exceeds)",
        ):
            run_human_aware_oracle(
                self.scene,
                robot_cost_limit_m=(
                    self.expected_cost_m
                    - BELOW_REPLAYED_COST_DELTA_M
                ),
                search_config=self.narrow_config,
                complete_plan_seed=self.seed,
            )

    def test_seed_requires_one_action_per_box(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "exactly one action per initial box",
        ):
            run_human_aware_oracle(
                self.scene,
                robot_cost_limit_m=self.expected_cost_m,
                search_config=self.narrow_config,
                complete_plan_seed=self.seed[:-1],
            )


if __name__ == "__main__":
    unittest.main()
