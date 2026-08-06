"""Smoke tests for the current Ring scene export."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from core.scene import load_scene, normalise_scene


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RingSceneSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )

    def test_expected_scene_contents(self) -> None:
        self.assertAlmostEqual(self.scene.room.width, 5.0, places=6)
        self.assertAlmostEqual(self.scene.room.height, 5.0, places=6)
        self.assertEqual(len(self.scene.fixed_obstacles), 4)
        self.assertEqual(len(self.scene.initial_boxes), 5)
        self.assertEqual(len(self.scene.exits), 3)
        self.assertEqual(len(self.scene.diagnostic_slots), 0)
        self.assertAlmostEqual(self.scene.box_size[0], 0.50, places=6)
        self.assertAlmostEqual(self.scene.box_size[1], 0.35, places=6)
        self.assertAlmostEqual(self.scene.robot_start[0], 2.31, places=6)
        self.assertAlmostEqual(self.scene.robot_start[1], 0.61, places=6)
        self.assertAlmostEqual(
            self.scene.robot_spec.unloaded_collision_radius,
            0.30,
            places=9,
        )
        self.assertAlmostEqual(
            self.scene.robot_spec.loaded_collision_radius,
            0.33,
            places=9,
        )

    def test_coordinates_are_room_local(self) -> None:
        self.assertEqual(self.scene.room.x, 0.0)
        self.assertEqual(self.scene.room.y, 0.0)
        self.assertAlmostEqual(self.scene.source_offset[0], 1.97, places=6)
        self.assertAlmostEqual(self.scene.source_offset[1], 2.00, places=6)
        self.assertAlmostEqual(self.scene.entrance.rect.x, 0.50, places=6)
        self.assertAlmostEqual(self.scene.entrance.rect.y, 0.05, places=6)

        for obstacle in self.scene.fixed_obstacles:
            self.assertGreaterEqual(obstacle.rect.x, 0.0)
            self.assertGreaterEqual(obstacle.rect.y, 0.0)
        for box in self.scene.initial_boxes:
            self.assertGreaterEqual(box.rect.x, 0.0)
            self.assertGreaterEqual(box.rect.y, 0.0)

    def test_resolution_comes_from_config(self) -> None:
        self.assertAlmostEqual(self.scene.placement_step, 0.10, places=9)
        self.assertAlmostEqual(self.scene.path_grid_step, 0.05, places=9)

    def test_formal_names_are_supported(self) -> None:
        source = PROJECT_ROOT / "data" / "raw" / "ring_slots.json"
        raw = json.loads(source.read_text(encoding="utf-8"))
        counters = {"OB": 0, "B": 0, "exit": 0}
        for element in raw["elements"]:
            name = element["name"]
            if name == "Room":
                element["name"] = "room"
            elif name.startswith("OB") and name[2:].isdigit():
                counters["OB"] += 1
                element["name"] = f"obstacle_{counters['OB']:02d}"
            elif name.startswith("B") and name[1:].isdigit():
                counters["B"] += 1
                element["name"] = f"box_{counters['B']:02d}"
            elif name == "AE":
                element["name"] = "entrance_01"
            elif name in {"AS", "AB", "AK"}:
                counters["exit"] += 1
                element["name"] = f"exit_{counters['exit']:02d}"
            elif element.get("kind") == "robot_start":
                element["name"] = "robot_start_01"
                element["kind"] = "unknown"
        raw["rooms"][0]["name"] = "room"

        scene = normalise_scene(raw)

        self.assertEqual(len(scene.fixed_obstacles), 4)
        self.assertEqual(len(scene.initial_boxes), 5)
        self.assertEqual(len(scene.exits), 3)


if __name__ == "__main__":
    unittest.main()
