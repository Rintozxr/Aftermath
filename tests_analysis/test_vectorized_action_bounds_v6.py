from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

import numpy as np

from analysis.exact_robot_cost import ExactRobotCostSolver, ExactSearchLimits
from core.scene import load_scene
from core.simulator import SimulatorConfig
from scripts.analysis.run_exact_robot_cost_audit import (
    replay_authoritative_reference,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fixture_path(environment_name: str, default: Path) -> Path:
    configured = os.environ.get(environment_name)
    return Path(configured) if configured else default


class VectorizedActionBoundsTest(unittest.TestCase):
    """Vectorised target bounds must equal the scalar audit oracle."""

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
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        config = SimulatorConfig(
            loaded_cost_weight=float(reference["loaded_cost_weight"])
        )
        cost, terminal_id, actions, replay = replay_authoritative_reference(
            cls.scene,
            reference,
            simulator_config=config,
        )
        cls.replay = replay
        cls.solver = ExactRobotCostSolver(
            cls.scene,
            reference_cost_m=cost,
            reference_terminal_state_id=terminal_id,
            reference_final_state=replay.final_state,
            reference_actions=actions,
            reference_outcomes=replay.step_outcomes,
            simulator_config=config,
            limits=ExactSearchLimits(max_states_expanded=1),
        )

    def test_vectorized_bounds_equal_scalar_bounds_for_every_target(self) -> None:
        states = [self.replay.initial_state]
        states.extend(
            outcome.next_state
            for outcome in self.replay.step_outcomes
            if outcome.next_state is not None and not outcome.next_state.is_terminal
        )
        comparisons = 0
        for state in states:
            pickup_costs_by_box = self.solver._exact_empty_pickup_costs(state)
            for box in state.unmoved_boxes:
                box_id = box.box_id
                pickup_costs = pickup_costs_by_box[box_id]
                pair_bounds = self.solver._two_box_action_bounds(
                    state,
                    box_id,
                    pickup_costs,
                )
                actual = self.solver._action_lower_bounds(
                    state,
                    box_id,
                    pickup_costs,
                    pair_bounds,
                )
                expected = np.asarray(
                    [
                        self.solver._action_lower_bound(
                            state,
                            box_id,
                            target,
                            pickup_costs,
                            (
                                None
                                if pair_bounds is None
                                else float(pair_bounds[index])
                            ),
                        )
                        for index, target in enumerate(
                            self.solver._target_bounds[box_id]
                        )
                    ],
                    dtype=float,
                )
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=0.0,
                    atol=1e-12,
                )
                comparisons += len(expected)
        self.assertGreater(comparisons, 1000)


if __name__ == "__main__":
    unittest.main()
