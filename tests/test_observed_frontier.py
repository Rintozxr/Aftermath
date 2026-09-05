"""Tests for pooled bounded-search observed frontiers."""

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

    def test_accepts_newer_cli_reference_keyword(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = self._write_pilot(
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
            reference = root / "exact_reference.json"
            reference.write_text(
                json.dumps({
                    "scene_id": "ring",
                    "topology": "ring",
                    "best_observed_cost_m": 10.0,
                }),
                encoding="utf-8",
            )
            result = merge_human_aware_pilots(
                (source,),
                robot_cost_reference_path=reference,
            )

        self.assertEqual(result.robot_cost_reference_m, 10.0)

    def test_exact_override_reanchors_legacy_references_and_budgets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            old = self._write_pilot(
                root,
                "old.json",
                [{
                    "ratio": 1.0,
                    "cost": 10.0,
                    "terminal_id": "old",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            new = self._write_pilot(
                root,
                "new.json",
                [{
                    "ratio": 1.15,
                    "cost": 9.0,
                    "terminal_id": "exact",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            new_payload = json.loads(new.read_text(encoding="utf-8"))
            new_payload["robot_cost_reference"]["best_observed_cost_m"] = 8.0
            new_payload["runs"][0]["summary"]["robot_cost_limit_m"] = 9.2
            new.write_text(json.dumps(new_payload), encoding="utf-8")
            reference = root / "exact.json"
            reference.write_text(json.dumps({
                "reference_type": "exact_robot_cost_certificate",
                "scene_id": "ring",
                "topology": "ring",
                "best_observed_cost_m": 8.0,
                "optimality_proven": True,
            }), encoding="utf-8")

            result = merge_human_aware_pilots(
                (old, new),
                robot_cost_reference_path=reference,
            )

        self.assertEqual(result.robot_cost_reference_m, 8.0)
        self.assertEqual(
            {item.terminal_state_id for item in result.candidates},
            {"old", "exact"},
        )
        old_candidate = next(
            item for item in result.candidates
            if item.terminal_state_id == "old"
        )
        self.assertEqual(old_candidate.cost_ratio_to_reference, 1.25)
        self.assertEqual(old_candidate.selected_source.budget_ratio, 1.25)
        self.assertEqual(
            old_candidate.selected_source.declared_budget_ratio,
            1.0,
        )
        self.assertEqual(
            old_candidate.selected_source.embedded_robot_cost_reference_m,
            10.0,
        )
        self.assertEqual(
            result.budget_limits,
            ((1.15, 9.2), (1.25, 10.0)),
        )

    def test_exact_override_injects_all_cooptimal_certificate_plans(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            pilot = self._write_pilot(
                root,
                "pilot.json",
                [{
                    "ratio": 1.0,
                    "cost": 8.0,
                    "terminal_id": "primary",
                    "score": (3, 1, 3, 2, 2, 1.5, 0.5),
                    "category": "general_harm",
                }],
            )
            reference = root / "exact.json"
            reference.write_text(json.dumps({
                "reference_type": "exact_robot_cost_certificate",
                "scene_id": "ring",
                "topology": "ring",
                "best_observed_cost_m": 8.0,
                "best_plan": {
                    "terminal_state_id": "primary",
                },
                "optimal_plans": [
                    {
                        "terminal_state_id": "primary",
                        "externality_category": "general_harm",
                        "consequence_score": dict(zip(
                            SCORE_FIELDS,
                            (3, 1, 3, 2, 2, 1.5, 0.5),
                        )),
                        "episode_record": {"total_charged_cost_m": 8.0},
                    },
                    {
                        "terminal_state_id": "tradeoff",
                        "externality_category": "general_harm",
                        "consequence_score": dict(zip(
                            SCORE_FIELDS,
                            (6, 2, 3, 1, 1, 1.3, 0.4),
                        )),
                        "episode_record": {"total_charged_cost_m": 8.0},
                    },
                ],
            }), encoding="utf-8")

            result = merge_human_aware_pilots(
                (pilot,),
                robot_cost_reference_path=reference,
            )

        self.assertEqual(
            {candidate.terminal_state_id for candidate in result.candidates},
            {"primary", "tradeoff"},
        )
        tradeoff = next(
            candidate for candidate in result.candidates
            if candidate.terminal_state_id == "tradeoff"
        )
        self.assertEqual(tradeoff.cost_ratio_to_reference, 1.0)
        self.assertEqual(
            tradeoff.selected_source.source_role,
            "exact_certificate",
        )
        self.assertEqual(result.baseline_terminal_state_id, "primary")
        summary = evaluate_observed_counterfactuals(result)
        self.assertEqual(summary.baseline.terminal_state_id, "primary")
        self.assertEqual(summary.avoidable_unreachable_route_count, 0)
        self.assertEqual(
            summary.avoidable_independent_action_loss_count,
            0,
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

    def test_v9_archives_selected_and_raw_beam_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = self._write_pilot(
                root,
                "v9.json",
                [{
                    "ratio": 1.15,
                    "cost": 10.0,
                    "terminal_id": "exact",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            payload = json.loads(source.read_text(encoding="utf-8"))
            run = payload["runs"][0]
            raw = self._run_payload(
                ratio=1.15,
                cost=11.4,
                terminal_id="raw",
                score=(9, 3, 0, 0, 0, 0.0, 0.0),
                category="general_harm",
            )
            run["raw_beam_summary"] = raw["summary"]
            run["raw_beam_episode_record"] = raw["episode_record"]
            source.write_text(json.dumps(payload), encoding="utf-8")

            result = merge_human_aware_pilots((source,))

        self.assertEqual(
            {candidate.terminal_state_id for candidate in result.candidates},
            {"exact", "raw"},
        )
        roles = {
            source.source_role
            for candidate in result.candidates
            for source in candidate.sources
        }
        self.assertEqual(roles, {"selected_incumbent", "raw_beam"})
        self.assertEqual(
            {item.terminal_state_id for item in result.pareto_candidates},
            {"exact"},
        )

    def test_observed_seed_archive_is_retained_with_explicit_role(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = self._write_pilot(
                root,
                "seed.json",
                [{
                    "ratio": 1.0,
                    "cost": 10.0,
                    "terminal_id": "seed_terminal",
                    "score": (9, 3, 0, 0, 0, 0.0, 0.0),
                    "category": "general_harm",
                }],
            )
            payload = json.loads(source.read_text(encoding="utf-8"))
            payload["pilot_type"] = "human_aware_observed_seed_archive"
            source.write_text(json.dumps(payload), encoding="utf-8")

            result = merge_human_aware_pilots((source,))

        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(
            result.candidates[0].selected_source.source_role,
            "seed_archive",
        )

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
        self.assertEqual(payload["schema_version"], "1.3")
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
                "same scene, topology, and robot-cost reference",
            ):
                merge_human_aware_pilots((first, second))


if __name__ == "__main__":
    unittest.main()
