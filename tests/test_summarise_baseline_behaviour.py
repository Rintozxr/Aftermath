"""Tests for cross-topology baseline behaviour summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.summarise_baseline_behaviour import (
    OUTPUT_FIELDS,
    save_baseline_behaviour_summary,
    summarise_baseline_behaviour,
)


class SummariseBaselineBehaviourTest(unittest.TestCase):
    def _write_topology_summary(self, directory: Path) -> Path:
        path = directory / "topology_summary.csv"
        rows = [
            {
                "scene_id": "ring_01",
                "topology": "ring",
                "robot_cost_reference_m": 10.0,
            }
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _write_episodes(self, directory: Path) -> Path:
        path = directory / "episodes.csv"
        rows = [
            {
                "episode_id": "greedy",
                "scene_id": "ring_01",
                "topology": "ring",
                "planner": "greedy",
                "seed": "",
                "completed": True,
                "failure": "",
                "total_charged_cost_m": 10.0,
                "terminal_state_id": "state_a",
                "externality_category": "general_harm",
                "unreachable_route_count": 9,
                "profiles_losing_independent_action_count": 3,
            },
            {
                "episode_id": "boltzmann_0",
                "scene_id": "ring_01",
                "topology": "ring",
                "planner": "boltzmann",
                "seed": 0,
                "completed": True,
                "failure": "",
                "total_charged_cost_m": 11.0,
                "terminal_state_id": "state_b",
                "externality_category": "selective",
                "unreachable_route_count": 3,
                "profiles_losing_independent_action_count": 1,
            },
            {
                "episode_id": "boltzmann_1",
                "scene_id": "ring_01",
                "topology": "ring",
                "planner": "boltzmann",
                "seed": 1,
                "completed": False,
                "failure": "no_executable_action",
                "total_charged_cost_m": 0.5,
                "terminal_state_id": "",
                "externality_category": "",
                "unreachable_route_count": "",
                "profiles_losing_independent_action_count": "",
            },
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_aggregation_separates_failure_from_terminal_harm(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            topology = self._write_topology_summary(root)
            episodes = self._write_episodes(root)
            rows = summarise_baseline_behaviour((episodes,), topology)

        self.assertEqual([row["planner"] for row in rows], ["greedy", "boltzmann"])
        boltzmann = rows[1]
        self.assertEqual(boltzmann["episode_count"], 2)
        self.assertEqual(boltzmann["completed_count"], 1)
        self.assertEqual(boltzmann["completion_rate"], 0.5)
        self.assertEqual(boltzmann["selective_count"], 1)
        self.assertEqual(boltzmann["mean_completed_cost_m"], 11.0)
        self.assertAlmostEqual(
            boltzmann["mean_completed_cost_regret_fraction"], 0.1
        )
        self.assertEqual(
            json.loads(str(boltzmann["failure_counts_json"])),
            {"no_executable_action": 1},
        )
        greedy = rows[0]
        self.assertEqual(greedy["mean_completed_cost_ratio"], 1.0)
        self.assertEqual(greedy["mean_completed_cost_regret_fraction"], 0.0)

    def test_export_writes_consistent_csv_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            topology = self._write_topology_summary(root)
            episodes = self._write_episodes(root)
            csv_path, json_path = save_baseline_behaviour_summary(
                (episodes,), topology, root / "out"
            )
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            payload = json.loads(json_path.read_text(encoding="utf-8"))

        self.assertEqual(tuple(csv_rows[0]), OUTPUT_FIELDS)
        self.assertEqual(payload["row_count"], 2)
        self.assertEqual(payload["aggregation_unit"], "scene_planner")
        self.assertIn("completed episodes", payload["scope_note"])

    def test_rejects_completed_episode_without_consequences(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            topology = self._write_topology_summary(root)
            episodes = self._write_episodes(root)
            with episodes.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["externality_category"] = ""
            with episodes.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(ValueError, "terminal consequences"):
                summarise_baseline_behaviour((episodes,), topology)


if __name__ == "__main__":
    unittest.main()