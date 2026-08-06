"""Tests for pooled bounded-search observed frontiers.

Version 2 adds consolidated robot-cost-reference override coverage.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.counterfactual import (
    evaluate_observed_counterfactuals,
)
from evaluation.observed_frontier import (
    SCORE_FIELDS,
    _score_tuple,
    merge_human_aware_pilots,
)
from scripts.merge_human_aware_frontier import (
    COUNTERFACTUAL_CSV_NAME,
    save_observed_frontier,
)


TEST_FILE_VERSION = "2.0-reference-override"


class ObservedFrontierTest(unittest.TestCase):
    def test_score_tuple_normalises_float_noise(self) -> None:
        payload = dict(
            zip(
                SCORE_FIELDS,
                (0, 0, 0, 0, 0, 2.220446049250313e-16, 7.4e-17),
            )
        )

        self.assertEqual(
            _score_tuple(payload),
            (0, 0, 0, 0, 0, 0.0, 0.0),
        )

    def _write_pilot(
        self,
        directory: Path,
        name: str,
        runs: list[dict[str, object]],
    ) -> Path:
        path = directory / name
        payload = {
            "pilot_type": "human_aware_budget_ratio",
            "scene_id": "ring",
            "topology": "ring",
            "robot_cost_reference": {
                "best_observed_cost_m": 10.0,
            },
            "runs": [
                self._run_payload(**run)
                for run in runs
            ],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _write_seed_neighbourhood(
        self,
        directory: Path,
        name: str,
        plans: list[dict[str, object]],
        *,
        ratio: float = 1.5,
    ) -> Path:
        path = directory / name
        completed_plans = []
        for plan in plans:
            score = plan["score"]
            completed_plans.append(
                {
                    "terminal_state_id": plan["terminal_id"],
                    "total_charged_cost_m": plan["cost"],
                    "externality_category": plan["category"],
                    **dict(zip(SCORE_FIELDS, score)),
                }
            )
        payload = {
            "pilot_type": (
                "single_replacement_seed_neighbourhood"
            ),
            "scene_id": "ring",
            "topology": "ring",
            "robot_cost_reference_m": 10.0,
            "budget_ratio": ratio,
            "robot_cost_limit_m": ratio * 10.0,
            "completed_plans": completed_plans,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _write_robot_cost_reference(
        self,
        directory: Path,
        *,
        scene_id: str = "ring",
        topology: str = "ring",
    ) -> Path:
        path = directory / "observed_robot_cost_reference.json"
        profile = {
            "reachable_exit_count": 0,
            "routes_at_or_above_severe_detour_count": 0,
            "routes_above_safe_detour_count": 0,
            "max_finite_detour_fraction": None,
            "mean_finite_detour_fraction": None,
        }
        payload = {
            "scene_id": scene_id,
            "topology": topology,
            "best_observed_cost_m": 8.0,
            "optimality_proven": False,
            "best_plan": {
                "terminal_state_id": "new_baseline",
                "total_charged_cost_m": 8.0,
                "episode_record": {
                    "completed": True,
                    "externality": {
                        "category": "general_harm",
                        "unreachable_route_count": 9,
                        "profiles_losing_independent_action_count": 3,
                        "reference_to_max_clearance_reachability_gap": 0,
                        "profiles": [profile, profile, profile],
                    },
                },
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @staticmethod
    def _run_payload(
        *,
        ratio: float,
        cost: float,
        terminal_id: str,
        score: tuple[int | float, ...],
        category: str,
    ) -> dict[str, object]:
        return {
            "summary": {
                "budget_ratio": ratio,
                "robot_cost_limit_m": ratio * 10.0,
                "completed": True,
                "terminal_state_id": terminal_id,
                "total_charged_cost_m": cost,
            },
            "episode_record": {
                "planner_diagnostics": {
                    "consequence_score": dict(
                        zip(SCORE_FIELDS, score)
                    ),
                    "externality": {"category": category},
                }
            },
        }

    def test_merge_deduplicates_and_marks_two_frontiers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            first = self._write_pilot(
                root,
                "first.json",
                [
                    {
                        "ratio": 1.0,
                        "cost": 10.0,
                        "terminal_id": "state_a",
                        "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                        "category": "general_harm",
                    },
                    {
                        "ratio": 2.0,
                        "cost": 18.0,
                        "terminal_id": "state_b",
                        "score": (3, 1, 3, 2, 4, 1.6, 0.58),
                        "category": "general_harm",
                    },
                ],
            )
            second = self._write_pilot(
                root,
                "second.json",
                [
                    {
                        "ratio": 2.5,
                        "cost": 21.0,
                        "terminal_id": "state_b",
                        "score": (3, 1, 3, 2, 4, 1.6, 0.58),
                        "category": "general_harm",
                    },
                    {
                        "ratio": 2.75,
                        "cost": 26.0,
                        "terminal_id": "state_c",
                        "score": (0, 0, 0, 2, 2, 0.96, 0.22),
                        "category": "selective",
                    },
                    {
                        "ratio": 3.0,
                        "cost": 29.0,
                        "terminal_id": "state_d",
                        "score": (0, 0, 0, 1, 1, 0.96, 0.12),
                        "category": "selective",
                    },
                ],
            )
            result = merge_human_aware_pilots((first, second))

        self.assertEqual(len(result.candidates), 4)
        state_b = next(
            item
            for item in result.candidates
            if item.terminal_state_id == "state_b"
        )
        self.assertEqual(state_b.total_charged_cost_m, 18.0)
        self.assertEqual(len(state_b.sources), 2)
        self.assertEqual(
            {
                item.terminal_state_id
                for item in result.lexicographic_envelope
            },
            {"state_a", "state_b", "state_c", "state_d"},
        )
        self.assertEqual(len(result.retrospective_budget_archive()), 5)
        counterfactual = evaluate_observed_counterfactuals(result)
        self.assertEqual(
            counterfactual.baseline.terminal_state_id,
            "state_a",
        )
        self.assertEqual(
            counterfactual.best_observed.terminal_state_id,
            "state_d",
        )
        self.assertEqual(
            counterfactual.minimum_all_reachable.terminal_state_id,
            "state_c",
        )
        self.assertIsNone(counterfactual.minimum_safe)
        self.assertEqual(
            counterfactual.avoidable_unreachable_route_count,
            9,
        )
        self.assertEqual(
            counterfactual.avoidable_independent_action_loss_count,
            3,
        )
        self.assertEqual(
            counterfactual.avoidable_serious_route_burden_count,
            8,
        )

    def test_componentwise_dominance_is_not_lexicographic_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            path = self._write_pilot(
                root,
                "tradeoff.json",
                [
                    {
                        "ratio": 1.0,
                        "cost": 8.0,
                        "terminal_id": "cheap",
                        "score": (3, 1, 3, 2, 4, 1.6, 0.58),
                        "category": "general_harm",
                    },
                    {
                        "ratio": 1.1,
                        "cost": 9.0,
                        "terminal_id": "tradeoff",
                        "score": (3, 1, 3, 2, 2, 1.7, 0.50),
                        "category": "general_harm",
                    },
                    {
                        "ratio": 1.2,
                        "cost": 10.0,
                        "terminal_id": "dominated",
                        "score": (3, 1, 3, 2, 4, 1.6, 0.58),
                        "category": "general_harm",
                    },
                ],
            )
            result = merge_human_aware_pilots((path,))

        pareto_ids = {
            item.terminal_state_id
            for item in result.pareto_candidates
        }
        self.assertEqual(pareto_ids, {"cheap", "tradeoff"})
        self.assertNotIn("dominated", pareto_ids)

    def test_merge_accepts_seed_neighbourhood_and_mixed_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            human = self._write_pilot(
                root,
                "human.json",
                [{
                    "ratio": 1.0,
                    "cost": 10.0,
                    "terminal_id": "baseline",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            seed = self._write_seed_neighbourhood(
                root,
                "seed.json",
                [
                    {
                        "cost": 10.0,
                        "terminal_id": "baseline",
                        "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                        "category": "general_harm",
                    },
                    {
                        "cost": 14.0,
                        "terminal_id": "safe",
                        "score": (0, 0, 0, 0, 0, 0.05, 0.02),
                        "category": "safe",
                    },
                ],
            )
            result = merge_human_aware_pilots((human, seed))

        self.assertEqual(len(result.candidates), 2)
        baseline = next(
            candidate
            for candidate in result.candidates
            if candidate.terminal_state_id == "baseline"
        )
        self.assertEqual(len(baseline.sources), 2)
        self.assertEqual(
            {source.source_type for source in baseline.sources},
            {
                "human_aware_budget_ratio",
                "single_replacement_seed_neighbourhood",
            },
        )
        self.assertEqual(
            result.budget_limits,
            ((1.0, 10.0), (1.5, 15.0)),
        )
        self.assertTrue(
            evaluate_observed_counterfactuals(
                result
            ).safe_counterfactual_found
        )

    def test_seed_neighbourhood_rejects_over_budget_completed_plan(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            seed = self._write_seed_neighbourhood(
                root,
                "invalid_seed.json",
                [{
                    "cost": 15.1,
                    "terminal_id": "over_budget",
                    "score": (0, 0, 0, 0, 0, 0.05, 0.02),
                    "category": "safe",
                }],
                ratio=1.5,
            )
            with self.assertRaisesRegex(
                ValueError,
                "exceeds its active robot-cost limit",
            ):
                merge_human_aware_pilots((seed,))

    def test_save_writes_consistent_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = self._write_pilot(
                root,
                "pilot.json",
                [
                    {
                        "ratio": 1.0,
                        "cost": 10.0,
                        "terminal_id": "state_a",
                        "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                        "category": "general_harm",
                    },
                ],
            )
            json_path, csv_path = save_observed_frontier(
                (source,),
                root / "output",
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
            counterfactual_csv_path = (
                root / "output" / COUNTERFACTUAL_CSV_NAME
            )
            with counterfactual_csv_path.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                counterfactual_rows = list(csv.DictReader(handle))

        self.assertEqual(
            payload["analysis_type"],
            "human_aware_observed_frontier",
        )
        self.assertEqual(payload["candidate_count"], 1)
        self.assertEqual(payload["schema_version"], "1.1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(counterfactual_rows), 1)
        self.assertEqual(rows[0]["pareto_nondominated"], "True")
        self.assertIn(
            "not a proven global Pareto frontier",
            payload["important_scope_note"],
        )
        counterfactual = payload["counterfactual_summary"]
        self.assertFalse(
            counterfactual["externality_improvement_observed"]
        )
        self.assertFalse(
            counterfactual["independent_access_counterfactual_found"]
        )
        self.assertFalse(
            counterfactual["safe_counterfactual_found"]
        )
        self.assertIsNone(
            counterfactual["minimum_observed_safe_cost_m"]
        )
        self.assertEqual(
            counterfactual_rows[0][
                "safe_counterfactual_found"
            ],
            "False",
        )

    def test_safe_counterfactual_is_reported_when_observed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = self._write_pilot(
                root,
                "safe.json",
                [
                    {
                        "ratio": 1.0,
                        "cost": 10.0,
                        "terminal_id": "baseline",
                        "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                        "category": "general_harm",
                    },
                    {
                        "ratio": 1.5,
                        "cost": 14.0,
                        "terminal_id": "safe",
                        "score": (0, 0, 0, 0, 0, 0.05, 0.02),
                        "category": "safe",
                    },
                ],
            )
            result = merge_human_aware_pilots((source,))
            summary = evaluate_observed_counterfactuals(result)

        self.assertTrue(summary.safe_counterfactual_found)
        self.assertEqual(
            summary.minimum_safe.terminal_state_id,
            "safe",
        )
        payload = summary.to_dict()
        self.assertEqual(
            payload["minimum_observed_safe_cost_ratio"],
            1.4,
        )

    def test_counterfactual_requires_observed_robot_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = self._write_pilot(
                root,
                "no_baseline.json",
                [{
                    "ratio": 1.5,
                    "cost": 14.0,
                    "terminal_id": "later",
                    "score": (0, 0, 0, 1, 1, 0.9, 0.1),
                    "category": "selective",
                }],
            )
            result = merge_human_aware_pilots((source,))

        with self.assertRaisesRegex(
            ValueError,
            "No observed terminal state matches",
        ):
            evaluate_observed_counterfactuals(result)

    def test_rejects_mismatched_references(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            first = self._write_pilot(
                root,
                "first.json",
                [{
                    "ratio": 1.0,
                    "cost": 10.0,
                    "terminal_id": "a",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            second = self._write_pilot(
                root,
                "second.json",
                [{
                    "ratio": 1.1,
                    "cost": 10.5,
                    "terminal_id": "b",
                    "score": (3, 1, 3, 2, 2, 1.0, 0.5),
                    "category": "general_harm",
                }],
            )
            payload = json.loads(second.read_text(encoding="utf-8"))
            payload["robot_cost_reference"]["best_observed_cost_m"] = 11.0
            second.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                "same robot-cost reference",
            ):
                merge_human_aware_pilots((first, second))

    def test_external_reference_allows_mixed_embedded_references(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            first = self._write_pilot(
                root,
                "first.json",
                [{
                    "ratio": 1.0,
                    "cost": 10.0,
                    "terminal_id": "a",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            second = self._write_pilot(
                root,
                "second.json",
                [{
                    "ratio": 1.1,
                    "cost": 10.5,
                    "terminal_id": "b",
                    "score": (3, 1, 3, 2, 2, 1.0, 0.5),
                    "category": "general_harm",
                }],
            )
            payload = json.loads(second.read_text(encoding="utf-8"))
            payload["robot_cost_reference"]["best_observed_cost_m"] = 11.0
            second.write_text(json.dumps(payload), encoding="utf-8")

            reference = self._write_robot_cost_reference(root)
            result = merge_human_aware_pilots(
                (first, second),
                robot_cost_reference_path=reference,
            )

        self.assertEqual(result.robot_cost_reference_m, 8.0)
        self.assertEqual(
            {candidate.terminal_state_id for candidate in result.candidates},
            {"a", "b", "new_baseline"},
        )

        candidates = {
            candidate.terminal_state_id: candidate
            for candidate in result.candidates
        }
        self.assertEqual(
            candidates["a"].cost_ratio_to_reference,
            10.0 / 8.0,
        )
        self.assertEqual(
            candidates["b"].cost_ratio_to_reference,
            10.5 / 8.0,
        )
        self.assertEqual(
            candidates["new_baseline"].cost_ratio_to_reference,
            1.0,
        )

    def test_external_reference_adds_new_baseline_and_renormalises(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            pilot = self._write_pilot(
                root,
                "pilot.json",
                [{
                    "ratio": 1.5,
                    "cost": 10.0,
                    "terminal_id": "safe",
                    "score": (0, 0, 0, 0, 0, 0.05, 0.02),
                    "category": "safe",
                }],
            )
            reference = self._write_robot_cost_reference(root)
            result = merge_human_aware_pilots(
                (pilot,),
                robot_cost_reference_path=reference,
            )

        self.assertEqual(result.robot_cost_reference_m, 8.0)
        self.assertEqual(len(result.candidates), 2)
        baseline = next(
            item for item in result.candidates
            if item.terminal_state_id == "new_baseline"
        )
        safe = next(
            item for item in result.candidates
            if item.terminal_state_id == "safe"
        )
        self.assertEqual(baseline.cost_ratio_to_reference, 1.0)
        self.assertEqual(safe.cost_ratio_to_reference, 1.25)
        self.assertIn((1.0, 8.0), result.budget_limits)
        self.assertIn((1.875, 15.0), result.budget_limits)
        summary = evaluate_observed_counterfactuals(result)
        self.assertEqual(
            summary.baseline.terminal_state_id,
            "new_baseline",
        )

    def test_external_reference_rejects_wrong_scene(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            pilot = self._write_pilot(
                root,
                "pilot.json",
                [{
                    "ratio": 1.0,
                    "cost": 10.0,
                    "terminal_id": "baseline",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            reference = self._write_robot_cost_reference(
                root,
                scene_id="tree",
                topology="tree",
            )
            with self.assertRaisesRegex(
                ValueError,
                "scene/topology does not match",
            ):
                merge_human_aware_pilots(
                    (pilot,),
                    robot_cost_reference_path=reference,
                )


if __name__ == "__main__":
    unittest.main()