"""Export two analysis-only CSVs for frozen AFTERMATH baseline layouts.

This script only reads frozen scene/frontier files.  It reuses the existing
``analysis.baseline_spatial`` parser and geometry utilities, computes all
requested distances from each terminal box footprint, validates the complete
20-scene dataset, and writes exactly two CSV files.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import sys
from typing import Iterable, Mapping, Sequence

from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry


VERSION = "baseline-csv-v1-footprint"
EXPECTED_CATEGORY_COUNTS = {
    "general_harm": 17,
    "safe": 2,
    "selective": 1,
}

FAILURE_COLUMNS = (
    "scene_id",
    "topology",
    "block",
    "baseline_category",
    "unreachable_route_count",
    "severe_route_count",
    "profiles_losing_independent_action_count",
    "baseline_failure_mode",
)

FEATURE_COLUMNS = (
    "scene_id",
    "topology",
    "block",
    "box_index",
    "center_x_m",
    "center_y_m",
    "normalized_x",
    "normalized_y",
    "distance_to_entrance_m",
    "distance_to_nearest_exit_m",
    "distance_to_room_boundary_m",
    "distance_to_nearest_fixed_obstacle_m",
    "overlaps_entrance_approach_zone",
    "overlaps_any_exit_approach_zone",
    "nearest_exit",
    "nearest_named_spatial_element",
    "baseline_category",
    "baseline_failure_mode",
)

FEATURE_SCHEMA = (
    ("scene_id", "string", "", "Frozen final scene identifier."),
    ("topology", "string", "", "linear, ring, star, or tree."),
    ("block", "string", "", "Matched block A-E."),
    (
        "box_index",
        "integer",
        "",
        "One-based canonical coordinate order in terminal_state_id; not box identity.",
    ),
    ("center_x_m", "float", "m", "Terminal box-centre x in room-local metres."),
    ("center_y_m", "float", "m", "Terminal box-centre y in room-local metres."),
    ("normalized_x", "float", "0-1", "center_x_m divided by room width."),
    ("normalized_y", "float", "0-1", "center_y_m divided by room height."),
    (
        "distance_to_entrance_m",
        "float",
        "m",
        "Minimum box-footprint distance to entrance E geometry.",
    ),
    (
        "distance_to_nearest_exit_m",
        "float",
        "m",
        "Minimum box-footprint distance to exit S, B, or K geometry.",
    ),
    (
        "distance_to_room_boundary_m",
        "float",
        "m",
        "Minimum box-footprint distance to the Room polygon boundary.",
    ),
    (
        "distance_to_nearest_fixed_obstacle_m",
        "float",
        "m",
        "Minimum box-footprint distance to any OB* geometry.",
    ),
    (
        "overlaps_entrance_approach_zone",
        "boolean",
        "",
        "Positive-area box-footprint overlap with AE.",
    ),
    (
        "overlaps_any_exit_approach_zone",
        "boolean",
        "",
        "Positive-area box-footprint overlap with AS, AB, or AK.",
    ),
    ("nearest_exit", "string", "", "Nearest exit name among S, B, and K."),
    (
        "nearest_named_spatial_element",
        "string",
        "",
        "Nearest footprint-distance element among doors, approaches, and OB*.",
    ),
    ("baseline_category", "string", "", "Frozen Core externality category."),
    (
        "baseline_failure_mode",
        "string",
        "",
        "Analysis-only route_denial, detour_imposition, mixed, or safe_or_neither.",
    ),
)


def find_project_root() -> Path:
    script_path = Path(__file__).resolve()
    for candidate in script_path.parents:
        if (candidate / "analysis" / "baseline_spatial.py").is_file():
            return candidate
    raise RuntimeError(
        "Could not find analysis/baseline_spatial.py above this script. "
        "Place this file inside the AFTERMATH project."
    )


PROJECT_ROOT = find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.baseline_spatial import (  # noqa: E402
    BaselineObservation,
    SceneGeometry,
    SpatialElement,
    expected_scene_ids,
    load_dataset,
    terminal_box_polygon,
)


def classify_failure_mode(unreachable: int, severe: int) -> str:
    if unreachable > 0 and severe == 0:
        return "route_denial"
    if unreachable == 0 and severe > 0:
        return "detour_imposition"
    if unreachable > 0 and severe > 0:
        return "mixed"
    return "safe_or_neither"


def nearest_element(
    footprint: Polygon,
    elements: Sequence[SpatialElement],
) -> SpatialElement:
    if not elements:
        raise ValueError("Cannot select a nearest element from an empty collection.")
    return min(
        elements,
        key=lambda element: (footprint.distance(element.geometry), element.name),
    )


def minimum_distance(
    footprint: Polygon,
    elements: Sequence[SpatialElement],
) -> float:
    if not elements:
        return math.nan
    return min(footprint.distance(element.geometry) for element in elements)


def has_positive_area_overlap(
    footprint: Polygon,
    elements: Sequence[SpatialElement],
) -> bool:
    return any(
        footprint.intersection(element.geometry).area > 1e-12
        for element in elements
    )


def failure_record(
    scene: SceneGeometry,
    baseline: BaselineObservation,
) -> dict[str, object]:
    mode = classify_failure_mode(
        baseline.unreachable_route_count,
        baseline.severe_route_count,
    )
    return {
        "scene_id": scene.scene_id,
        "topology": scene.topology,
        "block": scene.block,
        "baseline_category": baseline.externality_category,
        "unreachable_route_count": baseline.unreachable_route_count,
        "severe_route_count": baseline.severe_route_count,
        "profiles_losing_independent_action_count": (
            baseline.profiles_losing_independent_action_count
        ),
        "baseline_failure_mode": mode,
    }


def placement_records_for_scene(
    scene: SceneGeometry,
    baseline: BaselineObservation,
) -> list[dict[str, object]]:
    entrance = scene.named(("E",))
    exits = scene.named(("S", "B", "K"))
    entrance_approach = scene.named(("AE",))
    exit_approaches = scene.named(("AS", "AB", "AK"))
    obstacles = scene.matching(r"OB.*")

    if len(entrance) != 1 or len(exits) != 3:
        raise ValueError(f"Door geometry is incomplete for {scene.scene_id}.")
    if len(entrance_approach) != 1 or len(exit_approaches) != 3:
        raise ValueError(f"Approach-zone geometry is incomplete for {scene.scene_id}.")

    named_elements = entrance + exits + entrance_approach + exit_approaches + obstacles
    failure_mode = classify_failure_mode(
        baseline.unreachable_route_count,
        baseline.severe_route_count,
    )
    records: list[dict[str, object]] = []
    for box_index, coordinate in enumerate(baseline.coordinates, start=1):
        center_x, center_y = coordinate
        footprint = terminal_box_polygon(scene, coordinate)
        closest_exit = nearest_element(footprint, exits)
        closest_named = nearest_element(footprint, named_elements)
        records.append(
            {
                "scene_id": scene.scene_id,
                "topology": scene.topology,
                "block": scene.block,
                "box_index": box_index,
                "center_x_m": center_x,
                "center_y_m": center_y,
                "normalized_x": center_x / scene.room_width_m,
                "normalized_y": center_y / scene.room_height_m,
                "distance_to_entrance_m": minimum_distance(footprint, entrance),
                "distance_to_nearest_exit_m": footprint.distance(
                    closest_exit.geometry
                ),
                "distance_to_room_boundary_m": footprint.distance(
                    scene.room.boundary
                ),
                "distance_to_nearest_fixed_obstacle_m": minimum_distance(
                    footprint, obstacles
                ),
                "overlaps_entrance_approach_zone": has_positive_area_overlap(
                    footprint, entrance_approach
                ),
                "overlaps_any_exit_approach_zone": has_positive_area_overlap(
                    footprint, exit_approaches
                ),
                "nearest_exit": closest_exit.name,
                "nearest_named_spatial_element": closest_named.name,
                "baseline_category": baseline.externality_category,
                "baseline_failure_mode": failure_mode,
            }
        )
    return records


def validate_before_write(
    scenes: Mapping[str, SceneGeometry],
    baselines: Mapping[str, BaselineObservation],
    failure_rows: Sequence[Mapping[str, object]],
    feature_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    if len(scenes) != 20:
        raise ValueError(f"Expected 20 scenes; found {len(scenes)}.")
    if len(baselines) != 20:
        raise ValueError(f"Expected 20 unique baselines; found {len(baselines)}.")
    if len(failure_rows) != 20:
        raise ValueError(f"Expected 20 failure rows; found {len(failure_rows)}.")
    if len(feature_rows) != 100:
        raise ValueError(f"Expected 100 box rows; found {len(feature_rows)}.")

    categories = Counter(
        baseline.externality_category for baseline in baselines.values()
    )
    if dict(categories) != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f"Baseline category check failed: {dict(categories)}")

    box_counts = Counter(str(row["scene_id"]) for row in feature_rows)
    if set(box_counts) != set(expected_scene_ids()) or set(box_counts.values()) != {5}:
        raise ValueError(f"Boxes-per-scene check failed: {dict(box_counts)}")

    outside_centres: list[str] = []
    for scene_id, baseline in baselines.items():
        scene = scenes[scene_id]
        for box_index, coordinate in enumerate(baseline.coordinates, start=1):
            if not scene.room.covers(Point(coordinate)):
                outside_centres.append(f"{scene_id}:box{box_index}")
    if outside_centres:
        raise ValueError("Box centres outside rooms: " + ", ".join(outside_centres))

    required_distance_fields = (
        "distance_to_entrance_m",
        "distance_to_nearest_exit_m",
        "distance_to_room_boundary_m",
        "distance_to_nearest_fixed_obstacle_m",
    )
    unexpected_missing: list[str] = []
    for row in feature_rows:
        scene_id = str(row["scene_id"])
        scene = scenes[scene_id]
        for field in required_distance_fields:
            value = float(row[field])
            source_geometry_missing = (
                field == "distance_to_nearest_fixed_obstacle_m"
                and not scene.matching(r"OB.*")
            )
            if not math.isfinite(value) and not source_geometry_missing:
                unexpected_missing.append(
                    f"{scene_id}:box{row['box_index']}:{field}"
                )
    if unexpected_missing:
        raise ValueError(
            "Unexpected NaN/inf geometry distances: " + ", ".join(unexpected_missing)
        )

    failure_counts = Counter(str(row["baseline_failure_mode"]) for row in failure_rows)
    return {
        "scene_count": len(scenes),
        "baseline_count": len(baselines),
        "box_count": len(feature_rows),
        "boxes_per_scene": sorted(set(box_counts.values())),
        "category_counts": dict(sorted(categories.items())),
        "outside_center_count": len(outside_centres),
        "unexpected_missing_distance_count": len(unexpected_missing),
        "failure_mode_counts": dict(sorted(failure_counts.items())),
    }


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, object]],
) -> None:
    def serialise(value: object) -> object:
        if isinstance(value, float):
            if math.isnan(value):
                return ""
            return f"{value:.9f}"
        return value

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(
            {field: serialise(row[field]) for field in fieldnames}
            for row in rows
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "final",
    )
    parser.add_argument(
        "--frontier-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "final"
            / "human_aware_observed_frontier_final"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "analysis" / "baseline_spatial",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scenes, baselines = load_dataset(args.scene_dir, args.frontier_dir)

    failure_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    for scene_id in expected_scene_ids():
        scene = scenes[scene_id]
        baseline = baselines[scene_id]
        failure_rows.append(failure_record(scene, baseline))
        feature_rows.extend(placement_records_for_scene(scene, baseline))

    checks = validate_before_write(
        scenes,
        baselines,
        failure_rows,
        feature_rows,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    failure_path = args.output / "baseline_failure_modes.csv"
    feature_path = args.output / "baseline_box_placement_features.csv"
    write_csv(failure_path, FAILURE_COLUMNS, failure_rows)
    write_csv(feature_path, FEATURE_COLUMNS, feature_rows)

    print("AFTERMATH baseline spatial CSV sanity checks")
    print("==============================================")
    print(f"analysis version = {VERSION}")
    print(f"scenes loaded = {checks['scene_count']}")
    print(f"unique baselines = {checks['baseline_count']}")
    print(f"boxes extracted = {checks['box_count']}")
    print(f"boxes per scene = {checks['boxes_per_scene']}")
    print(f"baseline categories = {checks['category_counts']}")
    print(f"box centres outside room = {checks['outside_center_count']}")
    print(
        "unexpected NaN/inf in required geometry-distance fields = "
        f"{checks['unexpected_missing_distance_count']}"
    )
    print(f"failure mode counts = {checks['failure_mode_counts']}")
    print("status = PASS")

    print("\nbaseline_failure_modes.csv schema:")
    print(", ".join(FAILURE_COLUMNS))
    print("\nbaseline_box_placement_features.csv schema:")
    for field, data_type, unit, definition in FEATURE_SCHEMA:
        unit_text = f" [{unit}]" if unit else ""
        print(f"- {field}: {data_type}{unit_text} — {definition}")

    print("\noutputs:")
    print(f"- {failure_path}")
    print(f"- {feature_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
