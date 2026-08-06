"""Tests for cross-topology counterfactual summaries."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from scripts.summarise_topologies import (
    OUTPUT_FIELDS,
    summarise_counterfactual_files,
)


class SummariseTopologiesTest(unittest.TestCase):
    def test_preserves_dominance_and_tradeoff_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ring.csv"
            self._write_summary(path)

            rows = summarise_counterfactual_files([path])

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertFalse(row["baseline_externally_dominated"])
        self.assertTrue(row["tradeoff_counterfactual_found"])
        self.assertEqual(row["unreachable_route_reduction_observed"], 3)
        self.assertEqual(row["additional_severe_route_burden"], 4)
        self.assertIn("tradeoff_counterfactual_found", OUTPUT_FIELDS)

    @staticmethod
    def _write_summary(path: Path) -> None:
        row = {
            "scene_id": "ringb_slots",
            "topology": "ring",
            "robot_cost_reference_m": "3.0",
            "baseline_total_charged_cost_m": "3.0",
            "baseline_externality_category": "moderate",
            "best_observed_total_charged_cost_m": "3.3",
            "best_observed_cost_ratio": "1.1",
            "best_observed_externality_category": "general_harm",
            "lexicographic_best_observed_total_charged_cost_m": "3.3",
            "lexicographic_best_observed_cost_ratio": "1.1",
            "lexicographic_best_observed_externality_category": (
                "general_harm"
            ),
            "baseline_externally_dominated": "False",
            "tradeoff_counterfactual_found": "True",
            "unreachable_route_reduction_observed": "3",
            "additional_severe_route_burden": "4",
            "avoidable_unreachable_route_count": "3",
            "avoidable_independent_action_loss_count": "1",
            "avoidable_serious_route_burden_count": "0",
            "independent_access_counterfactual_found": "False",
            "minimum_observed_all_reachable_cost_m": "",
            "minimum_observed_all_reachable_cost_ratio": "",
            "safe_counterfactual_found": "False",
            "minimum_observed_safe_cost_m": "",
            "minimum_observed_safe_cost_ratio": "",
        }
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(row))
            writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    unittest.main()