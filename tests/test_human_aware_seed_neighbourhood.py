"""Smoke tests for deterministic complete-plan seed neighbours."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.actions import PlacementAction
import planners.human_aware_oracle as oracle_module
from planners.human_aware_oracle import (
    SeedNeighbourhoodConfig,
    evaluate_seed_neighbourhood,
    generate_single_replacement_seed_plans,
)


class SeedNeighbourhoodTest(unittest.TestCase):
    def setUp(self) -> None:
        self.seed = (
            PlacementAction("B1", (1.0, 1.0)),
            PlacementAction("B2", (2.0, 2.0)),
        )

    def test_each_plan_replaces_exactly_one_target(self) -> None:
        plans = generate_single_replacement_seed_plans(
            self.seed,
            (
                (1.0, 1.0),
                (1.1, 1.0),
                (0.9, 1.0),
                (2.0, 2.0),
                (2.1, 2.0),
            ),
            config=SeedNeighbourhoodConfig(
                radius_m=0.15,
                max_targets_per_action=10,
            ),
        )

        self.assertEqual(len(plans), 3)
        for plan in plans:
            changed_indices = [
                index
                for index, (original, candidate) in enumerate(
                    zip(self.seed, plan, strict=True)
                )
                if candidate.target_center != original.target_center
            ]
            self.assertEqual(len(changed_indices), 1)
            self.assertEqual(
                tuple(action.box_id for action in plan),
                ("B1", "B2"),
            )

    def test_seed_itself_and_duplicate_centres_are_excluded(self) -> None:
        plans = generate_single_replacement_seed_plans(
            self.seed,
            ((1.0, 1.0), (1.0, 1.0), (1.1, 1.0)),
            config=SeedNeighbourhoodConfig(radius_m=0.2),
        )

        self.assertEqual(len(plans), 1)
        self.assertNotEqual(plans[0], self.seed)

    def test_radius_and_per_action_cap_are_enforced(self) -> None:
        plans = generate_single_replacement_seed_plans(
            self.seed,
            (
                (1.1, 1.0),
                (1.2, 1.0),
                (1.3, 1.0),
                (2.1, 2.0),
                (2.2, 2.0),
                (2.3, 2.0),
            ),
            config=SeedNeighbourhoodConfig(
                radius_m=0.25,
                max_targets_per_action=1,
            ),
        )

        self.assertEqual(len(plans), 2)
        self.assertEqual(plans[0][0].target_center, (1.1, 1.0))
        self.assertEqual(plans[1][1].target_center, (2.1, 2.0))

    def test_output_is_deterministic_across_candidate_order(self) -> None:
        centres = ((1.2, 1.0), (0.9, 1.0), (1.1, 1.0))
        config = SeedNeighbourhoodConfig(radius_m=0.25)

        forward = generate_single_replacement_seed_plans(
            self.seed,
            centres,
            config=config,
        )
        reversed_result = generate_single_replacement_seed_plans(
            self.seed,
            reversed(centres),
            config=config,
        )

        self.assertEqual(forward, reversed_result)

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "radius_m must be greater than zero",
        ):
            SeedNeighbourhoodConfig(radius_m=0.0)

        with self.assertRaisesRegex(
            ValueError,
            "max_targets_per_action must be a positive integer",
        ):
            SeedNeighbourhoodConfig(max_targets_per_action=0)

    def test_evaluation_skips_invalid_neighbour_and_keeps_best(self) -> None:
        class FakeScene:
            initial_boxes = (object(), object())

        seed = (
            PlacementAction("B1", (0.0, 0.0)),
            PlacementAction("B2", (10.0, 10.0)),
        )
        centres = ((0.1, 0.0), (0.2, 0.0), (10.1, 10.0))

        def node(name: str, rank: int, cost: float) -> SimpleNamespace:
            return SimpleNamespace(
                state=SimpleNamespace(name=name),
                actions=seed,
                step_outcomes=(object(), object()),
                charged_cost_m=cost,
                consequence_score=rank,
                accessibility=object(),
                externality=object(),
                rank=rank,
            )

        replay_results = iter(
            (
                (node("seed", 5, 5.0), 1),
                ValueError(
                    "complete_plan_seed failed simulator replay at step "
                    "2: collision."
                ),
                (node("better", 1, 5.2), 1),
                (node("better", 2, 5.3), 0),
            )
        )

        def replay(*args: object, **kwargs: object) -> object:
            result = next(replay_results)
            if isinstance(result, Exception):
                raise result
            return result

        with (
            patch.object(oracle_module, "Scene", FakeScene),
            patch.object(
                oracle_module,
                "_normalise_candidate_centres",
                return_value=centres,
            ),
            patch.object(
                oracle_module,
                "initial_state",
                return_value=object(),
            ),
            patch.object(
                oracle_module,
                "_replay_complete_plan_seed",
                side_effect=replay,
            ),
            patch.object(
                oracle_module,
                "canonical_terminal_state_id",
                side_effect=lambda state: state.name,
            ),
            patch.object(
                oracle_module,
                "_human_node_sort_key",
                side_effect=lambda candidate: (candidate.rank,),
            ),
        ):
            outcome = evaluate_seed_neighbourhood(
                FakeScene(),
                complete_plan_seed=seed,
                robot_cost_limit_m=6.0,
                neighbourhood_config=SeedNeighbourhoodConfig(
                    radius_m=0.25,
                    max_targets_per_action=10,
                ),
            )

        self.assertEqual(outcome.generated_neighbour_count, 3)
        self.assertEqual(outcome.evaluated_plan_count, 4)
        self.assertEqual(outcome.replay_success_count, 3)
        self.assertEqual(outcome.rejected_plan_count, 1)
        self.assertEqual(outcome.unique_terminal_state_count, 2)
        self.assertEqual(outcome.best_plan.terminal_state_id, "better")
        self.assertFalse(outcome.best_plan.is_original_seed)


if __name__ == "__main__":
    unittest.main()