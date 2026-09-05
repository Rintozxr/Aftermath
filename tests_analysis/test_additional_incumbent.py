"""Tests for replay-validated cross-scene exact-search incumbents."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.simulator import SimulatorConfig
from scripts.analysis.run_exact_robot_cost_audit import (
    build_parser,
    replay_additional_incumbent,
)


class AdditionalIncumbentTest(unittest.TestCase):
    def _payload(self) -> dict[str, object]:
        return {
            "scene_id": "source_scene",
            "loaded_cost_weight": 1.0,
            "best_plan": {
                "episode_record": {
                    "steps": [
                        {"box_id": "box_a", "target_center": [1.0, 2.0]},
                        {"box_id": "box_b", "target_center": [2.0, 3.0]},
                    ],
                },
            },
        }

    def test_cli_accepts_repeated_archives_and_scan_flag(self) -> None:
        args = build_parser().parse_args(
            [
                "scene.json",
                "reference.json",
                "--additional-incumbent-reference",
                "first.json",
                "--additional-incumbent-reference",
                "second.json",
                "--scan-additional-observed-plans",
            ]
        )

        self.assertEqual(
            [path.name for path in args.additional_incumbent_reference],
            ["first.json", "second.json"],
        )
        self.assertTrue(args.scan_additional_observed_plans)

    def test_cross_scene_plan_uses_target_frozen_replay_cost(self) -> None:
        scene = SimpleNamespace(
            scene_id="target_scene",
            initial_boxes=[
                SimpleNamespace(box_id="box_a"),
                SimpleNamespace(box_id="box_b"),
            ],
        )
        replay = SimpleNamespace(
            completed=True,
            terminal_state_id="target|terminal",
            total_charged_cost_m=8.5,
        )

        with patch(
            "scripts.analysis.run_exact_robot_cost_audit.run_episode",
            return_value=replay,
        ) as mocked_run:
            cost, terminal_id, actions, actual = replay_additional_incumbent(
                scene,
                self._payload(),
                maximum_cost_m=10.0,
                simulator_config=SimulatorConfig(loaded_cost_weight=1.0),
            )

        self.assertEqual(cost, 8.5)
        self.assertEqual(terminal_id, "target|terminal")
        self.assertEqual([action.box_id for action in actions], ["box_a", "box_b"])
        self.assertIs(actual, replay)
        self.assertEqual(mocked_run.call_args.args[0], scene)
        self.assertAlmostEqual(mocked_run.call_args.kwargs["budget_m"], 10.0)

    def test_rejects_non_bijective_target_box_mapping(self) -> None:
        payload = self._payload()
        payload["best_plan"]["episode_record"]["steps"][1]["box_id"] = "box_a"
        scene = SimpleNamespace(
            scene_id="target_scene",
            initial_boxes=[
                SimpleNamespace(box_id="box_a"),
                SimpleNamespace(box_id="different_box"),
            ],
        )

        with self.assertRaisesRegex(ValueError, "map|one-to-one"):
            replay_additional_incumbent(
                scene,
                payload,
                maximum_cost_m=10.0,
                simulator_config=SimulatorConfig(loaded_cost_weight=1.0),
            )

    def test_maps_different_ids_by_unique_frozen_pickup_pose(self) -> None:
        payload = self._payload()
        steps = payload["best_plan"]["episode_record"]["steps"]
        steps[0]["box_id"] = "source_a"
        steps[0]["pickup_pose"] = {"center": [0.1, 0.2], "side": "left"}
        steps[1]["box_id"] = "source_b"
        steps[1]["pickup_pose"] = {"center": [1.1, 1.2], "side": "right"}
        first = SimpleNamespace(box_id="target_a", rect="rect_a")
        second = SimpleNamespace(box_id="target_b", rect="rect_b")
        scene = SimpleNamespace(
            scene_id="target_scene",
            initial_boxes=[first, second],
            robot_spec=object(),
        )
        poses = {
            "rect_a": [
                SimpleNamespace(
                    center=(0.1, 0.2),
                    side=SimpleNamespace(value="left"),
                )
            ],
            "rect_b": [
                SimpleNamespace(
                    center=(1.1, 1.2),
                    side=SimpleNamespace(value="right"),
                )
            ],
        }
        replay = SimpleNamespace(
            completed=True,
            terminal_state_id="target|terminal",
            total_charged_cost_m=8.5,
        )

        with (
            patch(
                "scripts.analysis.run_exact_robot_cost_audit."
                "candidate_manipulation_poses",
                side_effect=lambda rect, _robot: poses[rect],
            ),
            patch(
                "scripts.analysis.run_exact_robot_cost_audit.run_episode",
                return_value=replay,
            ),
        ):
            _, _, actions, _ = replay_additional_incumbent(
                scene,
                payload,
                maximum_cost_m=10.0,
                simulator_config=SimulatorConfig(loaded_cost_weight=1.0),
            )

        self.assertEqual(
            [action.box_id for action in actions],
            ["target_a", "target_b"],
        )

    def test_old_observed_plan_exhausts_target_box_permutations(self) -> None:
        payload = self._payload()
        steps = payload["best_plan"]["episode_record"]["steps"]
        steps[0]["box_id"] = "source_a"
        steps[1]["box_id"] = "source_b"
        scene = SimpleNamespace(
            scene_id="target_scene",
            initial_boxes=[
                SimpleNamespace(box_id="target_a"),
                SimpleNamespace(box_id="target_b"),
            ],
        )

        def replay(_scene, actions, **_kwargs):
            ids = tuple(action.box_id for action in actions)
            costs = {
                ("target_a", "target_b"): 9.0,
                ("target_b", "target_a"): 8.0,
            }
            return SimpleNamespace(
                completed=True,
                terminal_state_id="target|" + ",".join(ids),
                total_charged_cost_m=costs[ids],
            )

        with patch(
            "scripts.analysis.run_exact_robot_cost_audit.run_episode",
            side_effect=replay,
        ) as mocked_run:
            cost, terminal_id, actions, _actual, method = (
                replay_additional_incumbent(
                    scene,
                    payload,
                    maximum_cost_m=10.0,
                    simulator_config=SimulatorConfig(loaded_cost_weight=1.0),
                    return_mapping_method=True,
                )
            )

        self.assertEqual(mocked_run.call_count, 2)
        self.assertEqual(cost, 8.0)
        self.assertEqual(terminal_id, "target|target_b,target_a")
        self.assertEqual(
            [action.box_id for action in actions],
            ["target_b", "target_a"],
        )
        self.assertEqual(method, "exhaustive_target_box_permutation")

    def test_cross_scene_pickup_mapping_can_fall_back_to_permutation(self) -> None:
        payload = self._payload()
        steps = payload["best_plan"]["episode_record"]["steps"]
        steps[0]["box_id"] = "source_a"
        steps[0]["pickup_pose"] = {"center": [0.1, 0.2], "side": "left"}
        steps[1]["box_id"] = "source_b"
        steps[1]["pickup_pose"] = {"center": [1.1, 1.2], "side": "right"}
        scene = SimpleNamespace(
            scene_id="target_scene",
            initial_boxes=[
                SimpleNamespace(box_id="target_a", rect="rect_a"),
                SimpleNamespace(box_id="target_b", rect="rect_b"),
            ],
            robot_spec=object(),
        )
        poses = {
            "rect_a": [
                SimpleNamespace(
                    center=(0.1, 0.2), side=SimpleNamespace(value="left")
                )
            ],
            "rect_b": [
                SimpleNamespace(
                    center=(1.1, 1.2), side=SimpleNamespace(value="right")
                )
            ],
        }

        def replay(_scene, actions, **_kwargs):
            ids = tuple(action.box_id for action in actions)
            completed = ids == ("target_b", "target_a")
            return SimpleNamespace(
                completed=completed,
                terminal_state_id="target|fallback" if completed else None,
                total_charged_cost_m=8.0 if completed else 0.0,
            )

        with (
            patch(
                "scripts.analysis.run_exact_robot_cost_audit."
                "candidate_manipulation_poses",
                side_effect=lambda rect, _robot: poses[rect],
            ),
            patch(
                "scripts.analysis.run_exact_robot_cost_audit.run_episode",
                side_effect=replay,
            ),
        ):
            cost, terminal_id, actions, _actual, method = (
                replay_additional_incumbent(
                    scene,
                    payload,
                    maximum_cost_m=10.0,
                    simulator_config=SimulatorConfig(loaded_cost_weight=1.0),
                    return_mapping_method=True,
                )
            )

        self.assertEqual(cost, 8.0)
        self.assertEqual(terminal_id, "target|fallback")
        self.assertEqual(
            [action.box_id for action in actions],
            ["target_b", "target_a"],
        )
        self.assertEqual(method, "exhaustive_target_box_permutation")


if __name__ == "__main__":
    unittest.main()
