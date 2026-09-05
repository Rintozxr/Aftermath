from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path
import unittest

from analysis.exact_robot_cost import (
    ExactRobotCostSolver,
    ExactSearchLimits,
    SearchNode,
)
from core.scene import load_scene
from core.simulator import SimulatorConfig
from scripts.analysis.run_exact_robot_cost_audit import (
    _build_exact_reference_payload,
    replay_authoritative_reference,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fixture_path(environment_name: str, default: Path) -> Path:
    configured = os.environ.get(environment_name)
    return Path(configured) if configured else default


class LinearaExactAuditSmokeTest(unittest.TestCase):
    """Real-scene integration checks that do not claim an exact certificate."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scene_path = _fixture_path(
            "AFTERMATH_LINEARA_SCENE",
            PROJECT_ROOT / "data" / "final" / "lineara_slots.json",
        )
        cls.reference_path = _fixture_path(
            "AFTERMATH_LINEARA_REFERENCE",
            PROJECT_ROOT
            / "outputs"
            / "final"
            / "robot_cost_reference"
            / "lineara_slots"
            / "observed_robot_cost_reference.json",
        )
        if not cls.scene_path.is_file() or not cls.reference_path.is_file():
            raise unittest.SkipTest("Authoritative lineara fixtures are unavailable.")
        cls.scene = load_scene(
            cls.scene_path,
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.reference = json.loads(cls.reference_path.read_text(encoding="utf-8"))
        cls.simulator_config = SimulatorConfig(
            loaded_cost_weight=float(cls.reference["loaded_cost_weight"])
        )

    def test_authoritative_reference_replays_exactly(self) -> None:
        cost, terminal_id, actions, replay = replay_authoritative_reference(
            self.scene,
            self.reference,
            simulator_config=self.simulator_config,
        )

        self.assertEqual(len(actions), 5)
        self.assertTrue(replay.completed)
        self.assertEqual(replay.terminal_state_id, terminal_id)
        self.assertTrue(
            math.isclose(
                replay.total_charged_cost_m,
                cost,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        )

    def test_relaxed_heuristic_does_not_exceed_archived_plan_suffix(self) -> None:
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
        states = [replay.initial_state]
        states.extend(
            step.next_state
            for step in replay.step_outcomes
            if step.next_state is not None
        )
        step_costs = [
            float(step.charged_cost_m)
            for step in replay.step_outcomes
            if step.charged_cost_m is not None
        ]
        for index, state in enumerate(states):
            archived_suffix_cost = math.fsum(step_costs[index:])
            self.assertLessEqual(
                solver.heuristic(state),
                archived_suffix_cost + 1e-9,
            )

    def test_nonoverlap_packing_bound_is_auditable(self) -> None:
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
        components = solver.heuristic_components(replay.initial_state)
        self.assertGreater(components["nonoverlap_loaded_packing_m"], 0.0)
        self.assertEqual(
            components["combined_m"],
            max(
                components["relaxed_sequence_m"],
                components["nonoverlap_loaded_packing_m"],
            ),
        )
        self.assertLessEqual(components["combined_m"], cost + 1e-9)

    def test_two_box_nonoverlap_bound_is_admissible_and_stronger(self) -> None:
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
        components = solver.heuristic_components(two_box_state)
        archived_suffix = math.fsum(
            float(step.charged_cost_m)
            for step in replay.step_outcomes[3:]
            if step.charged_cost_m is not None
        )
        self.assertGreaterEqual(
            components["two_box_nonoverlap_sequence_m"] + 1e-9,
            components["relaxed_sequence_m"],
        )
        self.assertLessEqual(
            components["two_box_nonoverlap_sequence_m"],
            archived_suffix + 1e-9,
        )
        self.assertEqual(
            components["combined_m"],
            max(
                components["relaxed_sequence_m"],
                components["nonoverlap_loaded_packing_m"],
                components["two_box_nonoverlap_sequence_m"],
            ),
        )

    def test_exact_reference_export_allows_cooptimal_terminal_states(self) -> None:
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
        outcome = solver.solve()
        reference_node = SearchNode(
            state=replay.initial_state,
            g_cost_m=0.0,
            parent=None,
            action=None,
            step_outcome=None,
        )
        cumulative_cost = 0.0
        for action, step in zip(actions, replay.step_outcomes, strict=True):
            self.assertIsNotNone(step.next_state)
            self.assertIsNotNone(step.charged_cost_m)
            assert step.next_state is not None
            assert step.charged_cost_m is not None
            cumulative_cost += step.charged_cost_m
            reference_node = SearchNode(
                state=step.next_state,
                g_cost_m=cumulative_cost,
                parent=reference_node,
                action=action,
                step_outcome=step,
            )
        cooptimal_outcome = replace(
            outcome,
            optimality_proven=True,
            exact_optimal_cost_m=cost,
            optimal_nodes=(reference_node, reference_node),
        )

        payload = _build_exact_reference_payload(
            self.scene,
            cooptimal_outcome,
            simulator_config=self.simulator_config,
        )

        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["optimal_terminal_state_count"], 2)
        self.assertEqual(
            payload["best_plan"]["terminal_state_id"],
            terminal_id,
        )


if __name__ == "__main__":
    unittest.main()
