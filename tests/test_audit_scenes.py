"""Regression tests for formal scene-audit route semantics."""

from __future__ import annotations

import unittest

from core.scene import BoxSpec, NamedRect, Rect, RobotSpec, Scene
from scripts.audit_scenes import route_audit


def _bottleneck_scene(*, gap_m: float) -> Scene:
    """Create a Star-like route whose only passage has a chosen clear gap."""

    lower_left_obstacle = Rect(0.25, 1.90, 0.80, 0.80)
    lower_right_x = lower_left_obstacle.right + gap_m
    obstacles = (
        NamedRect("obstacle_01", "OB1", Rect(lower_right_x, 3.10, 0.80, 1.80)),
        NamedRect("obstacle_02", "OB4", lower_left_obstacle),
    )
    initial_box = BoxSpec("box_01", "B1", Rect(3.60, 0.30, 0.50, 0.35))
    return Scene(
        scene_id=f"gap_{gap_m:.2f}",
        topology="star",
        room=Rect(0.0, 0.0, 5.0, 5.0),
        fixed_obstacles=obstacles,
        initial_boxes=(initial_box,),
        entrance=NamedRect("entrance_01", "AE", Rect(0.50, 0.05, 1.00, 0.50)),
        exits=(NamedRect("exit_01", "AS", Rect(0.75, 4.45, 0.90, 0.50)),),
        diagnostic_slots=(),
        robot_start=(2.31, 0.61),
        robot_spec=RobotSpec(),
        box_size=(0.50, 0.35),
        pickup_bbox=initial_box.rect,
        source_offset=(0.0, 0.0),
        placement_step=0.10,
        path_grid_step=0.05,
    )


CONFIG = {
    "adult_width_m": 0.60,
    "limited_width_m": 0.75,
    "wheelchair_width_m": 0.90,
}


class AuditRouteSemanticsTest(unittest.TestCase):
    def test_narrow_gap_does_not_allow_wheelchair_corner_cutting(self) -> None:
        routes = route_audit("narrow", _bottleneck_scene(gap_m=0.86), CONFIG)
        adult = routes.loc[routes["profile"] == "adult"].iloc[0]
        wheelchair = routes.loc[routes["profile"] == "wheelchair"].iloc[0]

        self.assertTrue(bool(adult["reachable"]))
        self.assertFalse(bool(wheelchair["reachable"]))

    def test_widened_gap_restores_wheelchair_route(self) -> None:
        routes = route_audit("wide", _bottleneck_scene(gap_m=1.06), CONFIG)
        wheelchair = routes.loc[routes["profile"] == "wheelchair"].iloc[0]

        self.assertTrue(bool(wheelchair["reachable"]))
        self.assertGreaterEqual(float(wheelchair["path_to_straight_ratio"]), 1.0)


if __name__ == "__main__":
    unittest.main()
