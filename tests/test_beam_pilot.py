"""Tests for the beam-width convergence pilot runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from core.scene import load_scene
from planners.greedy import run_greedy_episode
from scripts.run_beam_pilot import (
    BeamPilotConfig,
    _parse_widths,
    run_beam_pilot,
    save_beam_pilot,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BeamPilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        full_greedy = run_greedy_episode(
            cls.scene,
            budget_m=50.0,
        )
        cls.probe_centres = tuple(
            sorted(
                {
                    action.target_center
                    for action in full_greedy.actions
                },
                key=lambda point: (point[1], point[0]),
            )
        )
        cls.config = BeamPilotConfig(
            beam_widths=(1, 2),
            successors_per_node=5,
            max_evaluations_per_node=25,
            budget_m=50.0,
        )
        cls.result = run_beam_pilot(
            cls.scene,
            cls.config,
            candidate_centres=cls.probe_centres,
        )

    def test_all_widths_complete_with_matched_candidate_space(self) -> None:
        self.assertTrue(self.result.greedy_completed)
        self.assertTrue(self.result.candidate_space_restricted)
        self.assertEqual(
            self.result.candidate_center_count,
            len(self.probe_centres),
        )
        self.assertEqual(
            tuple(run.beam_width for run in self.result.runs),
            self.config.beam_widths,
        )
        self.assertTrue(
            all(run.outcome.completed for run in self.result.runs)
        )

    def test_each_run_contains_matching_common_episode_record(self) -> None:
        for run in self.result.runs:
            record = run.episode_record
            self.assertEqual(record.scene_id, self.scene.scene_id)
            self.assertEqual(record.planner, "robot_cost_beam")
            self.assertEqual(
                record.terminal_state_id,
                run.outcome.terminal_state_id,
            )
            self.assertAlmostEqual(
                record.total_charged_cost_m,
                run.outcome.total_charged_cost_m,
                places=9,
            )
            self.assertIsNotNone(run.archive_evaluation)
            self.assertEqual(
                run.archive_evaluation.candidate_count,
                len(run.outcome.terminal_candidates),
            )

    def test_summary_reports_convergence_without_claiming_optimality(self) -> None:
        rows = self.result.summary_rows()
        self.assertEqual(
            [row["beam_width"] for row in rows],
            [1, 2],
        )
        self.assertTrue(all(row["search_truncated"] for row in rows))
        self.assertTrue(
            all(not row["optimality_proven"] for row in rows)
        )
        self.assertEqual(
            [row["terminal_candidate_count"] for row in rows],
            [
                len(run.outcome.terminal_candidates)
                for run in self.result.runs
            ],
        )
        self.assertEqual(
            self.result.best_observed_cost_m,
            min(row["best_found_cost_m"] for row in rows),
        )

    def test_save_writes_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            json_path, csv_path = save_beam_pilot(
                self.result,
                temporary_dir,
                source_scene_path="data/raw/ring_slots.json",
                scanner_config_path="configs/scanner.json",
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            with csv_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                rows = list(csv.DictReader(handle))
            consequence_json_path = (
                Path(temporary_dir)
                / "beam_candidate_consequences.json"
            )
            consequence_csv_path = (
                Path(temporary_dir)
                / "beam_candidate_consequences.csv"
            )
            consequence_payload = json.loads(
                consequence_json_path.read_text(encoding="utf-8")
            )
            with consequence_csv_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                consequence_rows = list(csv.DictReader(handle))

        self.assertEqual(payload["pilot_type"], "beam_width_convergence")
        self.assertEqual(len(payload["runs"]), 2)
        for payload_run, result_run in zip(
            payload["runs"],
            self.result.runs,
        ):
            archive = payload_run["terminal_archive"]
            self.assertEqual(
                archive["candidate_count"],
                len(result_run.outcome.terminal_candidates),
            )
            self.assertEqual(
                archive["candidate_ids"],
                [
                    candidate.terminal_state_id
                    for candidate in result_run.outcome.terminal_candidates
                ],
            )
            self.assertEqual(
                len(archive["candidates"]),
                archive["candidate_count"],
            )
        self.assertIn("not a proven global optimum", payload[
            "important_scope_note"
        ])
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            [int(row["beam_width"]) for row in rows],
            [1, 2],
        )
        self.assertEqual(
            [
                int(row["terminal_candidate_count"])
                for row in rows
            ],
            [
                len(run.outcome.terminal_candidates)
                for run in self.result.runs
            ],
        )
        self.assertEqual(
            consequence_payload["evaluation_type"],
            "beam_terminal_archive_consequences",
        )
        self.assertEqual(
            len(consequence_payload["runs"]),
            len(self.result.runs),
        )
        self.assertEqual(
            len(consequence_rows),
            sum(
                run.archive_evaluation.candidate_count
                for run in self.result.runs
                if run.archive_evaluation is not None
            ),
        )
        self.assertTrue(
            all(
                row["externality_category"]
                for row in consequence_rows
            )
        )

    def test_config_and_cli_width_validation(self) -> None:
        self.assertEqual(_parse_widths("10, 25,50"), (10, 25, 50))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            BeamPilotConfig(
                beam_widths=(10, 5),
                successors_per_node=5,
                max_evaluations_per_node=10,
                budget_m=50.0,
            )
        with self.assertRaisesRegex(ValueError, "duplicates"):
            BeamPilotConfig(
                beam_widths=(10, 10),
                successors_per_node=5,
                max_evaluations_per_node=10,
                budget_m=50.0,
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            BeamPilotConfig(
                beam_widths=(10,),
                successors_per_node=5,
                max_evaluations_per_node=10,
                budget_m=50.0,
                terminal_cost_epsilon_m=-0.01,
            )


if __name__ == "__main__":
    unittest.main()