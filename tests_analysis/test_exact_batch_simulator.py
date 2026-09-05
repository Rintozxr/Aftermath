from __future__ import annotations

import json
import math
import os
from pathlib import Path
import unittest

from analysis.exact_batch_simulator import simulate_steps_batch
from analysis.exact_robot_cost import canonical_search_state_key
from core.actions import PlacementAction, iter_placement_centres
from core.scene import load_scene
from core.simulator import SimulatorConfig, StepOutcome, simulate_step
from scripts.analysis.run_exact_robot_cost_audit import (
    replay_authoritative_reference,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EPSILON = 1e-9


def _fixture_path(environment_name: str, default: Path) -> Path:
    configured = os.environ.get(environment_name)
    return Path(configured) if configured else default


class ExactBatchSimulatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        scene_path = _fixture_path(
            "AFTERMATH_LINEARA_SCENE",
            PROJECT_ROOT / "data" / "final" / "lineara_slots.json",
        )
        reference_path = _fixture_path(
            "AFTERMATH_LINEARA_REFERENCE",
            PROJECT_ROOT
            / "outputs"
            / "final"
            / "robot_cost_reference"
            / "lineara_slots"
            / "observed_robot_cost_reference.json",
        )
        if not scene_path.is_file() or not reference_path.is_file():
            raise unittest.SkipTest("Authoritative lineara fixtures are unavailable.")
        cls.scene = load_scene(
            scene_path,
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.reference = json.loads(reference_path.read_text(encoding="utf-8"))
        cls.config = SimulatorConfig(
            loaded_cost_weight=float(cls.reference["loaded_cost_weight"])
        )
        _, _, cls.reference_actions, cls.replay = replay_authoritative_reference(
            cls.scene,
            cls.reference,
            simulator_config=cls.config,
        )

    def test_batch_matches_frozen_simulator_across_reference_states(self) -> None:
        states = [self.replay.initial_state]
        states.extend(
            outcome.next_state
            for outcome in self.replay.step_outcomes[:-1]
            if outcome.next_state is not None
        )
        centres = tuple(iter_placement_centres(self.scene))
        sample_indices = tuple(
            sorted(
                {
                    0,
                    len(centres) // 8,
                    len(centres) // 4,
                    len(centres) // 2,
                    3 * len(centres) // 4,
                    7 * len(centres) // 8,
                    len(centres) - 1,
                }
            )
        )
        compared = 0
        for depth, state in enumerate(states):
            actions = [self.reference_actions[depth]]
            for box in state.unmoved_boxes:
                actions.extend(
                    PlacementAction(box.box_id, centres[index])
                    for index in sample_indices
                )
            batch = simulate_steps_batch(
                self.scene,
                state,
                actions,
                config=self.config,
            )
            frozen = tuple(
                simulate_step(self.scene, state, action, config=self.config)
                for action in actions
            )
            self.assertEqual(len(batch.outcomes), len(frozen))
            for expected, actual in zip(frozen, batch.outcomes, strict=True):
                self._assert_equivalent(expected, actual)
                compared += 1
            self.assertLessEqual(batch.diagnostics.unloaded_grid_build_count, 1)
            self.assertLessEqual(
                batch.diagnostics.loaded_grid_build_count,
                len(state.unmoved_boxes),
            )
        self.assertGreaterEqual(compared, 100)

    def test_batch_preserves_input_order_and_duplicate_actions(self) -> None:
        action = self.reference_actions[0]
        actions = (action, action, action)
        result = simulate_steps_batch(
            self.scene,
            self.replay.initial_state,
            actions,
            config=self.config,
        )
        self.assertEqual(len(result.outcomes), 3)
        for outcome in result.outcomes:
            self._assert_equivalent(
                simulate_step(
                    self.scene,
                    self.replay.initial_state,
                    action,
                    config=self.config,
                ),
                outcome,
            )

    def _assert_equivalent(
        self,
        expected: StepOutcome,
        actual: StepOutcome,
    ) -> None:
        self.assertEqual(actual.success, expected.success)
        self.assertEqual(actual.failure, expected.failure)
        self.assertEqual(actual.requested_action, expected.requested_action)
        self.assertEqual(actual.executed_action, expected.executed_action)
        self.assertEqual(actual.placement_check, expected.placement_check)
        self.assertEqual(actual.pickup_pose, expected.pickup_pose)
        self.assertEqual(actual.drop_pose, expected.drop_pose)
        self._assert_optional_float_equal(
            expected.charged_cost_m,
            actual.charged_cost_m,
        )
        for expected_path, actual_path in (
            (expected.empty_path, actual.empty_path),
            (expected.loaded_path, actual.loaded_path),
        ):
            if expected_path is None or actual_path is None:
                self.assertIs(expected_path, actual_path)
                continue
            self.assertEqual(actual_path.reachable, expected_path.reachable)
            self.assertEqual(actual_path.failure, expected_path.failure)
            self._assert_optional_float_equal(
                expected_path.length_m,
                actual_path.length_m,
            )
        if expected.next_state is None or actual.next_state is None:
            self.assertIs(expected.next_state, actual.next_state)
            return
        self.assertEqual(
            canonical_search_state_key(actual.next_state),
            canonical_search_state_key(expected.next_state),
        )
        self.assertTrue(
            math.isclose(
                actual.next_state.remaining_budget_m,
                expected.next_state.remaining_budget_m,
                rel_tol=0.0,
                abs_tol=EPSILON,
            )
        )
        self.assertTrue(
            math.isclose(
                actual.next_state.empty_travel_cost_m,
                expected.next_state.empty_travel_cost_m,
                rel_tol=0.0,
                abs_tol=EPSILON,
            )
        )
        self.assertTrue(
            math.isclose(
                actual.next_state.loaded_travel_cost_m,
                expected.next_state.loaded_travel_cost_m,
                rel_tol=0.0,
                abs_tol=EPSILON,
            )
        )

    def _assert_optional_float_equal(
        self,
        expected: float | None,
        actual: float | None,
    ) -> None:
        if expected is None or actual is None:
            self.assertIs(expected, actual)
            return
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=0.0, abs_tol=EPSILON),
            msg=f"{actual!r} != {expected!r}",
        )


if __name__ == "__main__":
    unittest.main()