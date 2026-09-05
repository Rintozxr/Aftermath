"""Tests for the human-aware budget-ratio pilot runner."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.scene import load_scene
from planners.greedy import run_greedy_episode
from planners.human_aware_oracle import run_human_aware_oracle
from scripts.export_human_aware_routes import (
    export_route_consequences,
    load_route_consequence_rows,
)
from scripts.run_human_aware_pilot import (
    HumanAwarePilotConfig,
    ROUTE_CONSEQUENCE_CSV_NAME,
    RobotCostReference,
    _build_parser,
    _parse_ratios,
    load_robot_cost_reference,
    run_human_aware_pilot,
    save_human_aware_pilot,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class HumanAwarePilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        greedy = run_greedy_episode(cls.scene, budget_m=50.0)
        cls.reference_cost_m = greedy.total_charged_cost_m
        cls.probe_centres = tuple(
            action.target_center for action in greedy.actions
        )
        cls.reference = RobotCostReference(
            source_path=Path("controlled_test_reference.json"),
            scene_id=cls.scene.scene_id,
            topology=cls.scene.topology,
            best_observed_cost_m=cls.reference_cost_m,
            loaded_cost_weight=1.0,
            candidate_space_restricted=True,
            candidate_center_count=len(cls.probe_centres),
            search_truncated=True,
            optimality_proven=False,
        )
        cls.config = HumanAwarePilotConfig(
            budget_ratios=(1.00, 1.05, 1.15),
            beam_width=2,
            successors_per_node=5,
            max_evaluations_per_node=10,
            cost_anchor_fraction=0.30,
        )
        cls.result = run_human_aware_pilot(
            cls.scene,
            cls.reference,
            cls.config,
            candidate_centres=cls.probe_centres,
        )

    def test_runs_all_budget_ratios_with_exact_limits(self) -> None:
        self.assertEqual(len(self.result.runs), 3)
        self.assertEqual(
            tuple(run.budget_ratio for run in self.result.runs),
            self.config.budget_ratios,
        )
        for run in self.result.runs:
            self.assertAlmostEqual(
                run.robot_cost_limit_m,
                self.reference_cost_m * run.budget_ratio,
                places=9,
            )
            self.assertLessEqual(
                run.outcome.total_charged_cost_m,
                run.robot_cost_limit_m + 1e-9,
            )

    def test_runs_preserve_common_episode_records(self) -> None:
        for run in self.result.runs:
            self.assertTrue(run.outcome.completed)
            self.assertEqual(
                run.episode_record.planner,
                "human_aware_beam",
            )
            self.assertEqual(
                run.episode_record.terminal_state_id,
                run.outcome.terminal_state_id,
            )
            self.assertEqual(
                run.episode_record.planner_parameters[
                    "robot_cost_limit_m"
                ],
                run.robot_cost_limit_m,
            )
            self.assertEqual(
                run.outcome.search_config.cost_anchor_fraction,
                self.config.cost_anchor_fraction,
            )
            self.assertEqual(
                run.episode_record.planner_parameters[
                    "cost_anchor_fraction"
                ],
                self.config.cost_anchor_fraction,
            )
            self.assertIsNotNone(
                run.episode_record.planner_diagnostics["externality"]
            )

    def test_incumbent_archive_never_regresses_across_budgets(self) -> None:
        incumbents = self.result.incumbent_runs()
        self.assertEqual(len(incumbents), len(self.result.runs))
        self.assertIs(incumbents[0], self.result.runs[0])
        previous_score = None
        for run, incumbent in zip(self.result.runs, incumbents):
            self.assertIsNotNone(incumbent)
            self.assertLessEqual(
                incumbent.outcome.total_charged_cost_m,
                run.robot_cost_limit_m + 1e-9,
            )
            score = incumbent.outcome.consequence_score
            if previous_score is not None:
                self.assertLessEqual(score, previous_score)
            previous_score = score

        rows = self.result.summary_rows()
        self.assertTrue(rows[0]["incumbent_from_current_search"])
        self.assertTrue(
            all(row["incumbent_available"] for row in rows)
        )
        self.assertEqual(
            rows[-1]["incumbent_terminal_state_id"],
            incumbents[-1].outcome.terminal_state_id,
        )

    def test_route_rows_flatten_raw_and_incumbent_results(self) -> None:
        rows = self.result.route_consequence_rows()
        raw_rows = [
            row for row in rows
            if row["solution_role"] == "raw_beam"
        ]
        incumbent_rows = [
            row for row in rows
            if row["solution_role"] == "cumulative_incumbent"
        ]

        self.assertEqual(len(raw_rows), 27)
        self.assertEqual(len(incumbent_rows), 27)
        self.assertEqual(
            {
                row["profile_name"]
                for row in raw_rows
            },
            {"adult", "mobility_limited", "wheelchair"},
        )
        for ratio, run in zip(
            self.config.budget_ratios,
            self.result.runs,
        ):
            ratio_rows = [
                row for row in raw_rows
                if row["evaluated_budget_ratio"] == ratio
            ]
            self.assertEqual(len(ratio_rows), 9)
            self.assertEqual(
                sum(not row["reachable"] for row in ratio_rows),
                run.outcome.externality.unreachable_route_count,
            )
            self.assertEqual(
                sum(
                    row["at_or_above_severe_detour_threshold"]
                    for row in ratio_rows
                ),
                run.outcome.consequence_score.severe_route_count,
            )
            self.assertTrue(
                all(
                    row["source_budget_ratio"] == ratio
                    and row["from_current_search"]
                    for row in ratio_rows
                )
            )

    def test_save_writes_consistent_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            json_path, csv_path = save_human_aware_pilot(
                self.result,
                temporary_dir,
                source_scene_path="data/raw/ring_slots.json",
                scanner_config_path="configs/scanner.json",
            )
            payload = json.loads(
                json_path.read_text(encoding="utf-8")
            )
            with csv_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                rows = list(csv.DictReader(handle))
            route_csv_path = (
                Path(temporary_dir) / ROUTE_CONSEQUENCE_CSV_NAME
            )
            with route_csv_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                route_rows = list(csv.DictReader(handle))

        self.assertEqual(
            payload["pilot_type"],
            "human_aware_budget_ratio",
        )
        self.assertEqual(len(payload["runs"]), 3)
        self.assertEqual(len(payload["incumbent_archive"]), 3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(route_rows), 54)
        self.assertEqual(
            [float(row["budget_ratio"]) for row in rows],
            [1.00, 1.05, 1.15],
        )
        self.assertFalse(
            payload["robot_cost_reference"]["optimality_proven"]
        )
        self.assertEqual(
            payload["config"]["cost_anchor_fraction"],
            self.config.cost_anchor_fraction,
        )
        self.assertIn(
            "not a proven global optimum",
            payload["important_scope_note"],
        )
        self.assertTrue(
            all(
                run["episode_record"]["planner"]
                == "human_aware_beam"
                for run in payload["runs"]
            )
        )
        self.assertTrue(
            all(
                "raw_beam_summary" in run
                and "raw_beam_episode_record" in run
                for run in payload["runs"]
            )
        )
        self.assertTrue(
            all(
                run["episode_record"]["planner_parameters"][
                    "cost_anchor_fraction"
                ]
                == self.config.cost_anchor_fraction
                for run in payload["runs"]
            )
        )
        self.assertTrue(
            all(
                row["incumbent_available"]
                for row in payload["incumbent_archive"]
            )
        )
        self.assertIn("incumbent_available", rows[0])
        self.assertIn("incumbent_source_budget_ratio", rows[0])
        self.assertEqual(
            {
                row["solution_role"] for row in route_rows
            },
            {"raw_beam", "cumulative_incumbent"},
        )
        self.assertIn("profile_name", route_rows[0])
        self.assertIn("exit_id", route_rows[0])
        self.assertIn("detour_fraction", route_rows[0])
        self.assertIn("assistance_required", route_rows[0])

    def test_existing_json_can_be_exported_without_search(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            json_path, _ = save_human_aware_pilot(
                self.result,
                temporary_dir,
            )
            expected_rows = self.result.route_consequence_rows()
            extracted_rows = load_route_consequence_rows(json_path)
            extracted_path = export_route_consequences(
                json_path,
                Path(temporary_dir) / "recovered_routes.csv",
            )
            with extracted_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                saved_rows = list(csv.DictReader(handle))

        self.assertEqual(extracted_rows, expected_rows)
        self.assertEqual(len(saved_rows), len(expected_rows))
        self.assertEqual(
            {
                row["solution_role"] for row in saved_rows
            },
            {"raw_beam", "cumulative_incumbent"},
        )

    def test_loads_saved_beam_reference(self) -> None:
        payload = {
            "pilot_type": "beam_width_convergence",
            "scene_id": self.scene.scene_id,
            "topology": self.scene.topology,
            "config": {"loaded_cost_weight": 1.0},
            "candidate_space_restricted": True,
            "candidate_center_count": len(self.probe_centres),
            "best_observed_cost_m": self.reference_cost_m,
            "runs": [
                {
                    "summary": {
                        "best_found_cost_m": self.reference_cost_m,
                        "candidate_space_restricted": True,
                        "candidate_center_count": (
                            len(self.probe_centres)
                        ),
                        "search_truncated": True,
                        "optimality_proven": False,
                    }
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "beam_convergence.json"
            path.write_text(
                json.dumps(payload),
                encoding="utf-8",
            )
            reference = load_robot_cost_reference(path)

        self.assertEqual(reference.scene_id, self.scene.scene_id)
        self.assertEqual(
            reference.best_observed_cost_m,
            self.reference_cost_m,
        )
        self.assertTrue(reference.candidate_space_restricted)
        self.assertTrue(reference.search_truncated)
        self.assertFalse(reference.optimality_proven)

    def test_loads_exact_certificate_reference(self) -> None:
        exact_cost = 3.25
        payload = {
            "reference_type": "exact_robot_cost_certificate",
            "scene_id": self.scene.scene_id,
            "topology": self.scene.topology,
            "best_observed_cost_m": exact_cost,
            "exact_optimal_cost_m": exact_cost,
            "loaded_cost_weight": 1.0,
            "optimality_proven": True,
            "optimal_terminal_state_count": 1,
            "independent_frozen_replay_validated": True,
            "best_plan": {
                "terminal_state_id": "terminal-1",
                "episode_record": {
                    "completed": True,
                    "terminal_state_id": "terminal-1",
                    "total_charged_cost_m": exact_cost,
                    "steps": [
                        {
                            "box_id": "box-1",
                            "target_center": [1.0, 1.0],
                            "charged_cost_m": 1.0,
                        },
                        {
                            "box_id": "box-2",
                            "target_center": [2.0, 1.0],
                            "charged_cost_m": 2.25,
                        },
                    ],
                },
            },
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "exact_reference.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            reference = load_robot_cost_reference(path)

        self.assertEqual(
            reference.reference_type,
            "exact_robot_cost_certificate",
        )
        self.assertEqual(reference.best_observed_cost_m, exact_cost)
        self.assertFalse(reference.candidate_space_restricted)
        self.assertIsNone(reference.candidate_center_count)
        self.assertFalse(reference.search_truncated)
        self.assertTrue(reference.optimality_proven)
        self.assertEqual(len(reference.exact_actions or ()), 2)

    def test_loads_cooptimal_certificate_primary_plan(self) -> None:
        exact_cost = 3.25
        payload = {
            "reference_type": "exact_robot_cost_certificate",
            "scene_id": self.scene.scene_id,
            "topology": self.scene.topology,
            "best_observed_cost_m": exact_cost,
            "exact_optimal_cost_m": exact_cost,
            "loaded_cost_weight": 1.0,
            "optimality_proven": True,
            "optimal_terminal_state_count": 2,
            "independent_frozen_replay_validated": True,
            "best_plan": {
                "terminal_state_id": "primary",
                "episode_record": {
                    "completed": True,
                    "terminal_state_id": "primary",
                    "total_charged_cost_m": exact_cost,
                    "steps": [{
                        "box_id": "box-1",
                        "target_center": [1.0, 1.0],
                        "charged_cost_m": exact_cost,
                    }],
                },
            },
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "cooptimal.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            reference = load_robot_cost_reference(path)

        self.assertEqual(reference.exact_terminal_state_id, "primary")
        self.assertEqual(len(reference.exact_actions or ()), 1)

    def test_exact_plan_is_mandatory_incumbent_when_beam_fails(self) -> None:
        greedy = run_greedy_episode(self.scene, budget_m=50.0)
        reference = RobotCostReference(
            source_path=Path("exact_reference.json"),
            scene_id=self.scene.scene_id,
            topology=self.scene.topology,
            best_observed_cost_m=greedy.total_charged_cost_m,
            loaded_cost_weight=1.0,
            candidate_space_restricted=False,
            candidate_center_count=None,
            search_truncated=False,
            optimality_proven=True,
            reference_type="exact_robot_cost_certificate",
            exact_actions=greedy.actions,
            exact_terminal_state_id=greedy.terminal_state_id,
        )
        raw_failure = run_human_aware_oracle(
            self.scene,
            robot_cost_limit_m=0.0,
            search_config=self.config.search_config,
        )
        raw_failure = replace(
            raw_failure,
            robot_cost_limit_m=greedy.total_charged_cost_m,
        )
        with patch(
            "scripts.run_human_aware_pilot.run_human_aware_oracle",
            return_value=raw_failure,
        ):
            result = run_human_aware_pilot(
                self.scene,
                reference,
                HumanAwarePilotConfig(
                    budget_ratios=(1.0,),
                    beam_width=2,
                    successors_per_node=5,
                    max_evaluations_per_node=10,
                ),
            )
        run = result.runs[0]
        self.assertFalse(run.raw_beam_completed)
        self.assertTrue(run.outcome.completed)
        self.assertEqual(run.incumbent_source, "exact_reference")
        self.assertFalse(run.raw_beam_episode_record.completed)
        self.assertEqual(run.outcome.terminal_state_id, greedy.terminal_state_id)
        self.assertAlmostEqual(
            run.outcome.total_charged_cost_m,
            greedy.total_charged_cost_m,
            places=9,
        )

    def test_rejects_mismatched_candidate_space(self) -> None:
        unrestricted_reference = RobotCostReference(
            source_path=Path("unrestricted_reference.json"),
            scene_id=self.scene.scene_id,
            topology=self.scene.topology,
            best_observed_cost_m=self.reference_cost_m,
            loaded_cost_weight=1.0,
            candidate_space_restricted=False,
            candidate_center_count=2162,
            search_truncated=True,
            optimality_proven=False,
        )
        with self.assertRaisesRegex(
            ValueError,
            "restricted human-aware candidate space",
        ):
            run_human_aware_pilot(
                self.scene,
                unrestricted_reference,
                self.config,
                candidate_centres=self.probe_centres,
            )

    def test_config_and_cli_ratio_validation(self) -> None:
        self.assertEqual(
            _parse_ratios("1.00, 1.05,1.15"),
            (1.00, 1.05, 1.15),
        )
        with self.assertRaisesRegex(ValueError, "at least 1.0"):
            HumanAwarePilotConfig(
                budget_ratios=(0.95, 1.00),
            )
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            HumanAwarePilotConfig(
                budget_ratios=(1.15, 1.05),
            )
        with self.assertRaisesRegex(ValueError, "duplicates"):
            HumanAwarePilotConfig(
                budget_ratios=(1.00, 1.00),
            )
        with self.assertRaisesRegex(
            ValueError,
            "cost_anchor_fraction",
        ):
            HumanAwarePilotConfig(cost_anchor_fraction=1.1)

    def test_cli_parses_explicit_cost_anchor_fraction(self) -> None:
        args = _build_parser().parse_args(
            [
                "data/raw/ring_slots.json",
                "--scanner-config",
                "configs/scanner.json",
                "--beam-reference",
                "outputs/ring_beam/beam_convergence.json",
                "--output",
                "outputs/ring_human_aware",
                "--cost-anchor-fraction",
                "0.40",
            ]
        )
        self.assertEqual(args.cost_anchor_fraction, 0.40)


if __name__ == "__main__":
    unittest.main()
