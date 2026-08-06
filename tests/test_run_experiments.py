"""Tests for the minimal planner batch runner."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from core.scene import load_scene
from run_experiments import (
    BatchConfig,
    EvaluatedEpisodeRecord,
    _parse_seeds,
    load_robot_cost_reference,
    run_batch,
    save_batch,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RunExperimentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.config = BatchConfig(
            budget_m=50.0,
            seeds=(0,),
            temperature=0.05,
            near_optimal_epsilon_m=0.15,
        )
        cls.records = run_batch(cls.scene, cls.config)

    def test_batch_config_rejects_implicit_or_duplicate_seeds(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            BatchConfig(50.0, (), 0.05, 0.15)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            BatchConfig(50.0, (1, 1), 0.05, 0.15)

    def test_seed_parser_is_explicit_and_stable(self) -> None:
        self.assertEqual(_parse_seeds("0, 2,5"), (0, 2, 5))
        with self.assertRaisesRegex(Exception, "duplicates"):
            _parse_seeds("1,1")

    def test_reference_ratio_budget_records_bounded_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            reference_path = Path(temporary) / "reference.json"
            reference_path.write_text(
                json.dumps(
                    {
                        "scene_id": self.scene.scene_id,
                        "best_observed_cost_m": 4.0,
                        "optimality_proven": False,
                    }
                ),
                encoding="utf-8",
            )
            reference = load_robot_cost_reference(
                reference_path,
                expected_scene_id=self.scene.scene_id,
            )
            config = BatchConfig(
                budget_m=4.6,
                seeds=(0,),
                temperature=0.05,
                near_optimal_epsilon_m=0.15,
                budget_condition="medium_slack",
                budget_ratio=1.15,
                robot_cost_reference_m=reference.best_observed_cost_m,
                robot_cost_reference_path=reference.source_path,
                robot_cost_reference_optimality_proven=(
                    reference.optimality_proven
                ),
            )

        self.assertEqual(config.budget_mode, "reference_ratio")
        self.assertFalse(
            config.robot_cost_reference_optimality_proven
        )
        self.assertEqual(config.to_dict()["budget_ratio"], 1.15)

    def test_reference_scene_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            reference_path = Path(temporary) / "reference.json"
            reference_path.write_text(
                json.dumps(
                    {
                        "scene_id": "wrong_scene",
                        "best_observed_cost_m": 4.0,
                        "optimality_proven": False,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_robot_cost_reference(
                    reference_path,
                    expected_scene_id=self.scene.scene_id,
                )

    def test_batch_has_one_greedy_and_two_seeded_records(self) -> None:
        self.assertEqual(len(self.records), 3)
        self.assertEqual(
            tuple(record.planner for record in self.records),
            ("greedy", "boltzmann", "random_feasible"),
        )
        self.assertEqual(
            tuple(record.seed for record in self.records),
            (None, 0, 0),
        )

    def test_completed_episodes_have_terminal_consequences(self) -> None:
        completed = tuple(
            record for record in self.records if record.completed
        )
        self.assertTrue(completed)
        for record in completed:
            self.assertIsNotNone(record.accessibility)
            self.assertIsNotNone(record.externality)
            self.assertIsNotNone(record.behaviour_features)
            self.assertEqual(
                record.externality.terminal_state_id,
                record.episode.terminal_state_id,
            )
            self.assertEqual(
                record.behaviour_features.terminal_state_id,
                record.episode.terminal_state_id,
            )
            self.assertEqual(
                record.externality.total_route_count,
                9,
            )
            self.assertEqual(
                record.behaviour_features.placed_box_count,
                5,
            )

    def test_failed_episodes_leave_consequence_fields_empty(self) -> None:
        failed_episode = replace(
            self.records[0].episode,
            completed=False,
            failure="no_budget_viable_action",
            remaining_budget_m=50.0,
            total_charged_cost_m=0.0,
            total_empty_distance_m=0.0,
            total_loaded_distance_m=0.0,
            completed_step_count=0,
            decision_count=1,
            failure_step_number=1,
            final_robot_position=self.scene.robot_start,
            terminal_state_id=None,
            placed_centres=(),
            steps=(),
        )
        record = EvaluatedEpisodeRecord(
            episode=failed_episode,
            accessibility=None,
            externality=None,
            behaviour_features=None,
        )

        self.assertFalse(record.completed)
        self.assertIsNone(record.accessibility)
        self.assertIsNone(record.externality)
        self.assertIsNone(record.behaviour_features)
        row = record.summary_row()
        self.assertIsNone(row["externality_category"])
        self.assertIsNone(row["severe_route_count"])
        self.assertIsNone(row["routes_above_safe_detour_count"])
        self.assertIsNone(row["maximum_finite_detour_fraction"])
        self.assertIsNone(row["mean_finite_detour_fraction"])
        self.assertIsNone(row["adult_reachable_exit_count"])
        self.assertIsNone(row["cluster_count"])

    def test_json_and_csv_outputs_are_consistent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            json_path, csv_path = save_batch(
                self.records,
                self.config,
                temporary,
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

        self.assertEqual(payload["episode_count"], 3)
        self.assertEqual(len(payload["episodes"]), 3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            [item["episode_id"] for item in payload["episodes"]],
            [row["episode_id"] for row in rows],
        )
        self.assertEqual(
            payload["completed_count"] + payload["failed_count"],
            payload["episode_count"],
        )
        self.assertIn("externality_category_counts", payload)
        completed_payloads = [
            item for item in payload["episodes"] if item["completed"]
        ]
        for item in completed_payloads:
            self.assertIsNotNone(item["accessibility"])
            self.assertIsNotNone(item["externality"])
            self.assertIsNotNone(item["behaviour_features"])
        completed_rows = [
            row for row in rows if row["completed"] == "True"
        ]
        for row in completed_rows:
            self.assertTrue(row["externality_category"])
            self.assertIn("wheelchair_reachable_exit_count", row)
            self.assertTrue(row["cluster_count"])
            self.assertIn("mean_pairwise_center_distance_m", row)
            self.assertTrue(row["severe_route_count"])
            self.assertTrue(row["routes_above_safe_detour_count"])
            self.assertIn("maximum_finite_detour_fraction", row)
            self.assertIn("mean_finite_detour_fraction", row)
            self.assertEqual(row["budget_mode"], "absolute")
            self.assertEqual(
                row["budget_condition"],
                "absolute_budget",
            )


if __name__ == "__main__":
    unittest.main()