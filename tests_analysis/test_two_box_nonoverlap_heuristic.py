from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from analysis.exact_robot_cost import ExactRobotCostSolver, ExactSearchLimits
from core.scene import load_scene
from core.simulator import SimulatorConfig
from scripts.analysis.run_exact_robot_cost_audit import (
    replay_authoritative_reference,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TwoBoxNonoverlapHeuristicTest(unittest.TestCase):
    """Real-scene admissibility regression for the depth-3 heuristic."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scene_path = (
            PROJECT_ROOT / "data" / "final" / "lineara_slots.json"
        )
        cls.reference_path = (
            PROJECT_ROOT
            / "outputs"
            / "final"
            / "robot_cost_reference"
            / "lineara_slots"
            / "observed_robot_cost_reference.json"
        )
        if not cls.scene_path.is_file() or not cls.reference_path.is_file():
            raise unittest.SkipTest("Authoritative lineara fixtures are unavailable.")
        cls.scene = load_scene(
            cls.scene_path,
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.reference = json.loads(
            cls.reference_path.read_text(encoding="utf-8")
        )
        cls.simulator_config = SimulatorConfig(
            loaded_cost_weight=float(cls.reference["loaded_cost_weight"])
        )

    def test_two_box_bound_is_admissible_and_not_weaker(self) -> None:
        cost, terminal_id, actions, replay = replay_authoritative_reference(
            self.scene,
            self.reference,
            simulator_config=self.simulator_config,
        )
        solver = ExactRobotCostSolver(
            self.scene,
            reference_cost_m=cost,
            reference_terminal_state_id=terminal_id,
            reference_final_state=replay.final_state,
            reference_actions=actions,
            reference_outcomes=replay.step_outcomes,
            simulator_config=self.simulator_config,
            limits=ExactSearchLimits(max_states_expanded=1),
        )

        two_box_state = replay.step_outcomes[2].next_state
        self.assertIsNotNone(two_box_state)
        assert two_box_state is not None
        self.assertEqual(len(two_box_state.unmoved_boxes), 2)

        components = solver.heuristic_components(two_box_state)
        pair_bound = components["two_box_nonoverlap_sequence_m"]
        archived_suffix = math.fsum(
            float(step.charged_cost_m)
            for step in replay.step_outcomes[3:]
            if step.charged_cost_m is not None
        )

        self.assertGreaterEqual(
            pair_bound + 1e-9,
            components["relaxed_sequence_m"],
        )
        self.assertLessEqual(pair_bound, archived_suffix + 1e-9)
        self.assertEqual(
            components["combined_m"],
            max(
                components["relaxed_sequence_m"],
                components["nonoverlap_loaded_packing_m"],
                pair_bound,
            ),
        )


if __name__ == "__main__":
    unittest.main()