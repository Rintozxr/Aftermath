from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from analysis.exact_robot_cost import ExactRobotCostSolver, ExactSearchLimits
from core.actions import PlacementAction
from core.geometry import check_box_placement
from core.scene import load_scene
from core.simulator import SimulatorConfig
from scripts.analysis.run_exact_robot_cost_audit import (
    replay_authoritative_reference,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fixture_path(environment_name: str, default: Path) -> Path:
    configured = os.environ.get(environment_name)
    return Path(configured) if configured else default


class FastDynamicPlacementFilterTest(unittest.TestCase):
    """The analysis fast path must equal the frozen placement predicate."""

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
        simulator_config = SimulatorConfig(
            loaded_cost_weight=float(reference["loaded_cost_weight"])
        )
        cost, terminal_id, actions, replay = replay_authoritative_reference(
            cls.scene,
            reference,
            simulator_config=simulator_config,
        )
        cls.replay = replay
        cls.solver = ExactRobotCostSolver(
            cls.scene,
            reference_cost_m=cost,
            reference_terminal_state_id=terminal_id,
            reference_final_state=replay.final_state,
            reference_actions=actions,
            reference_outcomes=replay.step_outcomes,
            simulator_config=simulator_config,
            limits=ExactSearchLimits(max_states_expanded=1),
        )

    def test_fast_filter_matches_frozen_check_on_all_reference_states(self) -> None:
        states = [self.replay.initial_state]
        states.extend(
            outcome.next_state
            for outcome in self.replay.step_outcomes
            if outcome.next_state is not None and not outcome.next_state.is_terminal
        )
        comparisons = 0
        for state in states:
            for box in state.unmoved_boxes:
                for target in self.solver._target_bounds[box.box_id]:
                    action = PlacementAction(box.box_id, target.center)
                    expected = check_box_placement(
                        self.scene,
                        state,
                        action,
                    ).is_legal
                    actual = self.solver._dynamic_target_is_legal(
                        state,
                        box.box_id,
                        target,
                    )
                    self.assertEqual(
                        actual,
                        expected,
                        msg=(state.step_index, box.box_id, target.center),
                    )
                    comparisons += 1
        self.assertGreater(comparisons, 1000)


if __name__ == "__main__":
    unittest.main()
