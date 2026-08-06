from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.consolidate_robot_cost_reference import consolidate_reference


def _episode(
    *,
    scene_id: str = "treeb_slots",
    topology: str = "tree",
    cost: float = 4.0,
    terminal_state_id: str = "treeb_slots|state",
    completed: bool = True,
) -> dict[str, object]:
    return {
        "scene_id": scene_id,
        "topology": topology,
        "planner": "boltzmann",
        "completed": completed,
        "failure": None if completed else "no_executable_action",
        "completed_step_count": 5 if completed else 4,
        "total_charged_cost_m": cost,
        "terminal_state_id": terminal_state_id,
        "placed_centres": [[float(i), 0.0] for i in range(5)],
        "steps": [{"step_number": i + 1} for i in range(5)],
    }


class ConsolidateRobotCostReferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary_directory.name)
        self.beam_path = self.root / "beam_convergence.json"
        beam_episode = _episode(
            cost=4.2,
            terminal_state_id="treeb_slots|beam",
        )
        self._write_json(
            self.beam_path,
            {
                "pilot_type": "beam_width_convergence",
                "scene_id": "treeb_slots",
                "topology": "tree",
                "best_observed_cost_m": 4.2,
                "candidate_space_restricted": False,
                "candidate_center_count": 1400,
                "config": {"loaded_cost_weight": 1.0},
                "runs": [{"episode_record": beam_episode}],
            },
        )

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    @staticmethod
    def _write_json(path: Path, payload: dict[str, object]) -> None:
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_incomplete_beam_run_is_skipped(self) -> None:
        incomplete_episode = _episode(
            cost=0.0,
            terminal_state_id="treeb_slots|incomplete",
            completed=False,
        )
        completed_episode = _episode(
            cost=4.2,
            terminal_state_id="treeb_slots|beam",
        )
        self._write_json(
            self.beam_path,
            {
                "pilot_type": "beam_width_convergence",
                "scene_id": "treeb_slots",
                "topology": "tree",
                "best_observed_cost_m": 4.2,
                "candidate_space_restricted": False,
                "candidate_center_count": 1400,
                "config": {"loaded_cost_weight": 1.0},
                "runs": [
                    {"episode_record": incomplete_episode},
                    {"episode_record": completed_episode},
                ],
            },
        )

        result = consolidate_reference(
            self.beam_path,
            [],
        )

        self.assertEqual(result["best_observed_cost_m"], 4.2)
        self.assertEqual(
            result["best_plan"]["terminal_state_id"],
            "treeb_slots|beam",
        )
        self.assertEqual(
            result["best_plan"]["source_type"],
            "beam_width_convergence",
        )
        self.assertEqual(result["observed_plan_count"], 1)

    def test_cheaper_completed_baseline_episode_becomes_reference(self) -> None:
        baseline_path = self.root / "episodes.json"
        self._write_json(
            baseline_path,
            {
                "batch_config": {"loaded_cost_weight": 1.0},
                "episodes": [
                    _episode(
                        cost=3.9,
                        terminal_state_id="treeb_slots|baseline",
                    ),
                    _episode(
                        cost=3.0,
                        terminal_state_id="treeb_slots|failed",
                        completed=False,
                    ),
                ],
            },
        )

        result = consolidate_reference(
            self.beam_path,
            [],
            baseline_episode_paths=[baseline_path],
        )

        self.assertEqual(result["best_observed_cost_m"], 3.9)
        self.assertEqual(
            result["best_plan"]["source_type"],
            "baseline_batch_episode",
        )
        self.assertEqual(result["observed_plan_count"], 2)
        self.assertEqual(
            result["source_baseline_episode_outputs"],
            [str(baseline_path)],
        )
        self.assertFalse(result["optimality_proven"])

    def test_completed_baseline_episode_must_match_scene(self) -> None:
        baseline_path = self.root / "episodes_wrong_scene.json"
        self._write_json(
            baseline_path,
            {
                "batch_config": {"loaded_cost_weight": 1.0},
                "episodes": [_episode(scene_id="other_scene")],
            },
        )

        with self.assertRaisesRegex(ValueError, "scene_id mismatch"):
            consolidate_reference(
                self.beam_path,
                [],
                baseline_episode_paths=[baseline_path],
            )

    def test_baseline_loaded_cost_weight_must_match(self) -> None:
        baseline_path = self.root / "episodes_wrong_weight.json"
        self._write_json(
            baseline_path,
            {
                "batch_config": {"loaded_cost_weight": 1.5},
                "episodes": [_episode()],
            },
        )

        with self.assertRaisesRegex(ValueError, "loaded_cost_weight mismatch"):
            consolidate_reference(
                self.beam_path,
                [],
                baseline_episode_paths=[baseline_path],
            )


if __name__ == "__main__":
    unittest.main()