"""Smoke and validation tests for final AFTERMATH result figures."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from scripts.plot_final_results import (
    PLANNER_ORDER,
    TOPOLOGY_ORDER,
    create_final_figures,
    load_and_validate_results,
)


class PlotFinalResultsTest(unittest.TestCase):
    def _write_inputs(
        self,
        root: Path,
        *,
        stale_tree_reference: bool = False,
    ) -> tuple[Path, Path]:
        baseline_path = root / "baseline.csv"
        topology_path = root / "topology.csv"
        baseline_fields = [
            "scene_id",
            "topology",
            "planner",
            "robot_cost_reference_m",
            "episode_count",
            "completed_count",
            "completion_rate",
            "mean_completed_cost_regret_fraction",
            "safe_count",
            "moderate_count",
            "selective_count",
            "general_harm_count",
            "mean_unreachable_route_count_among_completed",
        ]
        with baseline_path.open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=baseline_fields)
            writer.writeheader()
            for topology_index, topology in enumerate(TOPOLOGY_ORDER):
                for planner_index, planner in enumerate(PLANNER_ORDER):
                    completed = 0 if (
                        topology == "linear" and planner == "greedy"
                    ) else (1 if planner == "greedy" else 3)
                    episodes = 1 if planner == "greedy" else 5
                    counts = {
                        "safe_count": 0,
                        "moderate_count": 0,
                        "selective_count": 0,
                        "general_harm_count": completed,
                    }
                    writer.writerow(
                        {
                            "scene_id": f"{topology}b_slots",
                            "topology": topology,
                            "planner": planner,
                            "robot_cost_reference_m": 4.0,
                            "episode_count": episodes,
                            "completed_count": completed,
                            "completion_rate": completed / episodes,
                            "mean_completed_cost_regret_fraction": (
                                "" if completed == 0 else 0.1 + planner_index
                            ),
                            **counts,
                            "mean_unreachable_route_count_among_completed": (
                                "" if completed == 0 else 9 - topology_index
                            ),
                        }
                    )
        with topology_path.open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "scene_id",
                    "topology",
                    "robot_cost_reference_m",
                ],
            )
            writer.writeheader()
            for topology in TOPOLOGY_ORDER:
                reference = (
                    3.9
                    if stale_tree_reference and topology == "tree"
                    else 4.0
                )
                writer.writerow(
                    {
                        "scene_id": f"{topology}b_slots",
                        "topology": topology,
                        "robot_cost_reference_m": reference,
                    }
                )
        return baseline_path, topology_path

    def test_creates_three_non_empty_png_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            baseline, topology = self._write_inputs(root)
            outputs = create_final_figures(
                baseline,
                topology,
                root / "figures",
                dpi=72,
            )
            signatures = [
                path.read_bytes()[:8]
                for path in outputs
            ]
            sizes = [path.stat().st_size for path in outputs]

        self.assertEqual(len(outputs), 3)
        self.assertTrue(all(item == b"\x89PNG\r\n\x1a\n" for item in signatures))
        self.assertTrue(all(size > 1_000 for size in sizes))

    def test_rejects_stale_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            baseline, topology = self._write_inputs(
                root,
                stale_tree_reference=True,
            )
            with self.assertRaisesRegex(
                ValueError,
                "Robot-cost reference mismatch",
            ):
                load_and_validate_results(baseline, topology)


if __name__ == "__main__":
    unittest.main()