"""Load and analyse frozen AFTERMATH baseline terminal-state layouts.

This module is intentionally separate from the frozen Core experiment.  It
reads final scene exports and final observed-frontier CSV files without
mutating them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

import pandas as pd
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry


TOPOLOGY_ORDER = ("linear", "ring", "star", "tree")
BLOCK_ORDER = ("a", "b", "c", "d", "e")
EXPECTED_ROOM_DIMENSIONS = {
    "a": (5.0, 5.0),
    "b": (6.0, 4.0),
    "c": (4.0, 6.0),
    "d": (5.0, 5.0),
    "e": (7.0, 3.5),
}
EXPECTED_CATEGORY_COUNTS = {
    "general_harm": 17,
    "safe": 2,
    "selective": 1,
}
EXPECTED_SAFE_SCENES = {"linearb_slots", "starb_slots"}
EXPECTED_SELECTIVE_SCENES = {"stard_slots"}
BASELINE_RATIO_TOLERANCE = Decimal("1e-9")
BOX_NAME_PATTERN = re.compile(r"B[1-5]")
SCENE_ID_PATTERN = re.compile(r"^(linear|ring|star|tree)([a-e])_slots$")
PLACEMENT_FEATURE_SCHEMA = (
    ("scene_id", "string", "", "Frozen final scene identifier."),
    ("topology", "string", "", "Matched topology: linear, ring, star, or tree."),
    ("block", "string", "", "Matched room block A-E."),
    (
        "box_index",
        "integer",
        "",
        "One-based canonical coordinate order in terminal_state_id; not physical identity.",
    ),
    ("baseline_category", "string", "", "Frozen Core externality category."),
    (
        "unreachable_route_count",
        "integer",
        "routes",
        "Frozen baseline count of unreachable evaluated routes.",
    ),
    (
        "severe_route_count",
        "integer",
        "routes",
        "Frozen baseline count of severe evaluated routes.",
    ),
    (
        "profiles_losing_independent_action_count",
        "integer",
        "profiles",
        "Frozen baseline count of profiles losing independent action.",
    ),
    (
        "exploratory_failure_mode",
        "string",
        "",
        "Analysis-only route_denial, detour_imposition, mixed, or neither label.",
    ),
    ("center_x", "float", "m", "Terminal box-centre x in room-local coordinates."),
    ("center_y", "float", "m", "Terminal box-centre y in room-local coordinates."),
    ("normalized_x", "float", "0-1", "center_x divided by room width."),
    ("normalized_y", "float", "0-1", "center_y divided by room height."),
    (
        "distance_to_entrance",
        "float",
        "m",
        "Euclidean distance from box centre to entrance E polygon.",
    ),
    (
        "minimum_distance_to_any_exit",
        "float",
        "m",
        "Minimum Euclidean distance from box centre to S, B, or K exit polygon.",
    ),
    (
        "distance_to_room_boundary",
        "float",
        "m",
        "Euclidean distance from box centre to Room polygon boundary.",
    ),
    (
        "distance_to_nearest_fixed_obstacle",
        "float",
        "m",
        "Minimum Euclidean distance from box centre to any OB* polygon.",
    ),
    (
        "overlaps_entrance_approach_zone",
        "boolean",
        "",
        "True when box footprint has positive-area overlap with AE.",
    ),
    (
        "overlaps_any_exit_approach_zone",
        "boolean",
        "",
        "True when box footprint has positive-area overlap with AS, AB, or AK.",
    ),
    (
        "nearest_named_spatial_element",
        "string",
        "",
        "Nearest among E/S/B/K, AE/AS/AB/AK, and OB* elements.",
    ),
    (
        "distance_to_nearest_named_spatial_element",
        "float",
        "m",
        "Distance associated with nearest_named_spatial_element.",
    ),
)


@dataclass(frozen=True)
class SpatialElement:
    """One scene element expressed in room-local metre coordinates."""

    name: str
    kind: str
    node_type: str
    geometry: BaseGeometry


@dataclass(frozen=True)
class SceneGeometry:
    """Room geometry and named elements for one frozen scene."""

    scene_id: str
    topology: str
    block: str
    room: Polygon
    room_width_m: float
    room_height_m: float
    elements: tuple[SpatialElement, ...]
    terminal_box_width_m: float
    terminal_box_height_m: float

    def named(self, names: Iterable[str]) -> tuple[SpatialElement, ...]:
        wanted = set(names)
        return tuple(item for item in self.elements if item.name in wanted)

    def matching(self, pattern: str | re.Pattern[str]) -> tuple[SpatialElement, ...]:
        compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
        return tuple(item for item in self.elements if compiled.fullmatch(item.name))


@dataclass(frozen=True)
class BaselineObservation:
    """The uniquely selected final robot-cost reference terminal state."""

    scene_id: str
    topology: str
    terminal_state_id: str
    total_charged_cost_m: float
    cost_ratio_to_reference: float
    externality_category: str
    unreachable_route_count: int
    profiles_losing_independent_action_count: int
    severe_route_count: int
    coordinates: tuple[tuple[float, float], ...]
    selected_source_type: str
    near_baseline_candidate_count: int

    @property
    def exploratory_failure_mode(self) -> str:
        return classify_failure_mode(
            self.unreachable_route_count,
            self.severe_route_count,
        )


def expected_scene_ids() -> tuple[str, ...]:
    return tuple(
        f"{topology}{block}_slots"
        for topology in TOPOLOGY_ORDER
        for block in BLOCK_ORDER
    )


def parse_scene_id(scene_id: str) -> tuple[str, str]:
    match = SCENE_ID_PATTERN.fullmatch(scene_id)
    if match is None:
        raise ValueError(f"Unexpected final scene ID: {scene_id!r}")
    return match.group(1), match.group(2)


def parse_terminal_state_id(
    terminal_state_id: str,
    *,
    expected_scene_id: str,
) -> tuple[tuple[float, float], ...]:
    """Parse the canonical ``scene|x,y;...`` terminal-state identifier."""

    try:
        scene_id, raw_coordinates = terminal_state_id.split("|", maxsplit=1)
    except ValueError as error:
        raise ValueError(
            f"Malformed terminal_state_id: {terminal_state_id!r}"
        ) from error
    if scene_id != expected_scene_id:
        raise ValueError(
            f"Terminal state scene {scene_id!r} does not match "
            f"{expected_scene_id!r}."
        )
    coordinates: list[tuple[float, float]] = []
    for raw_pair in raw_coordinates.split(";"):
        try:
            raw_x, raw_y = raw_pair.split(",", maxsplit=1)
            point = (float(raw_x), float(raw_y))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Malformed terminal coordinate {raw_pair!r} in "
                f"{terminal_state_id!r}."
            ) from error
        if not all(math.isfinite(value) for value in point):
            raise ValueError(f"Non-finite terminal coordinate: {point!r}")
        coordinates.append(point)
    if len(coordinates) != 5:
        raise ValueError(
            f"Expected five terminal box centres for {expected_scene_id}; "
            f"found {len(coordinates)}."
        )
    return tuple(coordinates)


def _polygon_from_element(element: Mapping[str, object]) -> Polygon:
    raw_polygon = element.get("polygon_m")
    if not isinstance(raw_polygon, list) or len(raw_polygon) < 3:
        raise ValueError(
            f"Element {element.get('name')!r} has no usable polygon_m."
        )
    polygon = Polygon(raw_polygon)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty or not isinstance(polygon, Polygon):
        raise ValueError(f"Invalid polygon for element {element.get('name')!r}.")
    return polygon


def load_scene(scene_path: str | Path) -> SceneGeometry:
    """Load one final scene and translate all geometry to room-local metres."""

    path = Path(scene_path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    scene_metadata = payload.get("scene")
    if not isinstance(scene_metadata, dict):
        raise ValueError(f"Scene metadata is missing from {path}.")
    scene_id = str(scene_metadata.get("id", ""))
    topology, block_id = parse_scene_id(scene_id)
    if scene_metadata.get("topology") != topology:
        raise ValueError(f"Topology mismatch in {path}.")

    rooms = payload.get("rooms")
    if not isinstance(rooms, list) or len(rooms) != 1:
        raise ValueError(f"Expected exactly one room in {path}; found {rooms!r}.")
    room_global = _polygon_from_element(rooms[0])
    min_x, min_y, max_x, max_y = room_global.bounds
    room_width = max_x - min_x
    room_height = max_y - min_y
    expected_width, expected_height = EXPECTED_ROOM_DIMENSIONS[block_id]
    if not (
        math.isclose(room_width, expected_width, abs_tol=1e-9)
        and math.isclose(room_height, expected_height, abs_tol=1e-9)
    ):
        raise ValueError(
            f"Unexpected room dimensions for {scene_id}: "
            f"{room_width:g} x {room_height:g} m."
        )

    raw_elements = payload.get("elements")
    if not isinstance(raw_elements, list):
        raise ValueError(f"Elements are missing from {path}.")
    elements: list[SpatialElement] = []
    for raw_element in raw_elements:
        if not isinstance(raw_element, dict):
            raise ValueError(f"Non-object element in {path}.")
        geometry = affinity.translate(
            _polygon_from_element(raw_element),
            xoff=-min_x,
            yoff=-min_y,
        )
        elements.append(
            SpatialElement(
                name=str(raw_element.get("name", "")),
                kind=str(raw_element.get("kind", "unknown")),
                node_type=str(raw_element.get("node_type", "")),
                geometry=geometry,
            )
        )

    template_boxes = [item for item in elements if BOX_NAME_PATTERN.fullmatch(item.name)]
    if len(template_boxes) != 5:
        raise ValueError(
            f"Expected five box templates in {scene_id}; found {len(template_boxes)}."
        )
    template_sizes = {
        (
            round(item.geometry.bounds[2] - item.geometry.bounds[0], 9),
            round(item.geometry.bounds[3] - item.geometry.bounds[1], 9),
        )
        for item in template_boxes
    }
    if len(template_sizes) != 1:
        raise ValueError(f"Inconsistent box template sizes in {scene_id}.")
    box_width, box_height = next(iter(template_sizes))

    room_local = affinity.translate(room_global, xoff=-min_x, yoff=-min_y)
    return SceneGeometry(
        scene_id=scene_id,
        topology=topology,
        block=block_id.upper(),
        room=room_local,
        room_width_m=room_width,
        room_height_m=room_height,
        elements=tuple(elements),
        terminal_box_width_m=box_width,
        terminal_box_height_m=box_height,
    )


def load_baseline(frontier_csv_path: str | Path) -> BaselineObservation:
    """Identify one baseline without relying on CSV row order.

    Rows first enter a 1e-9 tolerance window.  Within that window, the row
    with the strictly smallest decimal difference from 1.0 is selected.  A
    true tie remains an error rather than receiving an arbitrary row-order
    tie-break.
    """

    path = Path(frontier_csv_path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {
        "scene_id",
        "topology",
        "terminal_state_id",
        "total_charged_cost_m",
        "cost_ratio_to_reference",
        "externality_category",
        "unreachable_route_count",
        "profiles_losing_independent_action_count",
        "severe_route_count",
        "selected_source_type",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing frontier columns in {path}: {sorted(missing)}")

    candidates: list[tuple[Decimal, pd.Series]] = []
    for _, row in frame.iterrows():
        try:
            difference = abs(Decimal(row["cost_ratio_to_reference"]) - Decimal(1))
        except InvalidOperation as error:
            raise ValueError(f"Invalid cost ratio in {path}.") from error
        if difference <= BASELINE_RATIO_TOLERANCE:
            candidates.append((difference, row))
    if not candidates:
        raise ValueError(f"No cost-ratio baseline found in {path}.")
    minimum_difference = min(item[0] for item in candidates)
    winners = [row for difference, row in candidates if difference == minimum_difference]
    if len(winners) != 1:
        raise ValueError(
            f"Expected a unique closest-to-reference baseline in {path}; "
            f"found {len(winners)}."
        )
    row = winners[0]
    scene_id = row["scene_id"]
    coordinates = parse_terminal_state_id(
        row["terminal_state_id"],
        expected_scene_id=scene_id,
    )
    return BaselineObservation(
        scene_id=scene_id,
        topology=row["topology"],
        terminal_state_id=row["terminal_state_id"],
        total_charged_cost_m=float(row["total_charged_cost_m"]),
        cost_ratio_to_reference=float(row["cost_ratio_to_reference"]),
        externality_category=row["externality_category"],
        unreachable_route_count=int(row["unreachable_route_count"]),
        profiles_losing_independent_action_count=int(
            row["profiles_losing_independent_action_count"]
        ),
        severe_route_count=int(row["severe_route_count"]),
        coordinates=coordinates,
        selected_source_type=row["selected_source_type"],
        near_baseline_candidate_count=len(candidates),
    )


def load_dataset(
    scene_dir: str | Path,
    frontier_dir: str | Path,
) -> tuple[dict[str, SceneGeometry], dict[str, BaselineObservation]]:
    """Load and match all 20 frozen final scenes and frontier baselines."""

    scene_root = Path(scene_dir)
    frontier_root = Path(frontier_dir)
    scenes = {
        scene.scene_id: scene
        for scene in (load_scene(path) for path in sorted(scene_root.glob("*_slots.json")))
    }
    baselines: dict[str, BaselineObservation] = {}
    for scene_id in scenes:
        path = frontier_root / scene_id / "human_aware_observed_frontier.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing final frontier CSV: {path}")
        baseline = load_baseline(path)
        if baseline.scene_id != scene_id:
            raise ValueError(f"Scene/frontier mismatch for {scene_id}.")
        if baseline.topology != scenes[scene_id].topology:
            raise ValueError(f"Topology/frontier mismatch for {scene_id}.")
        baselines[scene_id] = baseline
    validate_dataset(scenes, baselines)
    return scenes, baselines


def terminal_box_polygon(
    scene: SceneGeometry,
    coordinate: tuple[float, float],
) -> Polygon:
    center_x, center_y = coordinate
    half_width = scene.terminal_box_width_m / 2
    half_height = scene.terminal_box_height_m / 2
    return box(
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )


def validate_dataset(
    scenes: Mapping[str, SceneGeometry],
    baselines: Mapping[str, BaselineObservation],
) -> None:
    expected = set(expected_scene_ids())
    if set(scenes) != expected:
        raise ValueError(
            f"Final scene set mismatch. Missing={sorted(expected - set(scenes))}; "
            f"extra={sorted(set(scenes) - expected)}"
        )
    if set(baselines) != expected:
        raise ValueError("Baseline scene set does not match final scene set.")
    category_counts = Counter(item.externality_category for item in baselines.values())
    if dict(category_counts) != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(
            f"Baseline category sanity check failed: {dict(category_counts)}"
        )
    safe_scenes = {
        scene_id
        for scene_id, baseline in baselines.items()
        if baseline.externality_category == "safe"
    }
    selective_scenes = {
        scene_id
        for scene_id, baseline in baselines.items()
        if baseline.externality_category == "selective"
    }
    if safe_scenes != EXPECTED_SAFE_SCENES:
        raise ValueError(f"Safe-scene sanity check failed: {sorted(safe_scenes)}")
    if selective_scenes != EXPECTED_SELECTIVE_SCENES:
        raise ValueError(
            f"Selective-scene sanity check failed: {sorted(selective_scenes)}"
        )
    for scene_id, scene in scenes.items():
        baseline = baselines[scene_id]
        if len(baseline.coordinates) != 5:
            raise ValueError(f"Baseline for {scene_id} does not contain five boxes.")
        for coordinate in baseline.coordinates:
            if not scene.room.covers(Point(coordinate)):
                raise ValueError(
                    f"Baseline box centre {coordinate!r} lies outside {scene_id}."
                )
            footprint = terminal_box_polygon(scene, coordinate)
            if not scene.room.buffer(1e-9).covers(footprint):
                raise ValueError(
                    f"Baseline box footprint at {coordinate!r} exceeds {scene_id}."
                )


def classify_failure_mode(unreachable: int, severe: int) -> str:
    if unreachable > 0 and severe == 0:
        return "route_denial"
    if unreachable == 0 and severe > 0:
        return "detour_imposition"
    if unreachable > 0 and severe > 0:
        return "mixed"
    return "neither"


def failure_mode_records(
    scenes: Mapping[str, SceneGeometry],
    baselines: Mapping[str, BaselineObservation],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for scene_id in expected_scene_ids():
        scene = scenes[scene_id]
        baseline = baselines[scene_id]
        records.append(
            {
                "scene_id": scene_id,
                "topology": scene.topology,
                "block": scene.block,
                "baseline_category": baseline.externality_category,
                "unreachable_route_count": baseline.unreachable_route_count,
                "severe_route_count": baseline.severe_route_count,
                "profiles_losing_independent_action_count": (
                    baseline.profiles_losing_independent_action_count
                ),
                "exploratory_failure_mode": baseline.exploratory_failure_mode,
            }
        )
    return records


def _minimum_distance(point: Point, elements: Sequence[SpatialElement]) -> float:
    if not elements:
        return math.nan
    return min(point.distance(item.geometry) for item in elements)


def _has_positive_area_overlap(
    footprint: Polygon,
    elements: Sequence[SpatialElement],
) -> bool:
    return any(footprint.intersection(item.geometry).area > 1e-12 for item in elements)


def placement_feature_records(
    scenes: Mapping[str, SceneGeometry],
    baselines: Mapping[str, BaselineObservation],
) -> list[dict[str, object]]:
    """Derive one geometry-feature record per baseline terminal box."""

    records: list[dict[str, object]] = []
    for scene_id in expected_scene_ids():
        scene = scenes[scene_id]
        baseline = baselines[scene_id]
        entrances = scene.named(("E",))
        exits = scene.named(("S", "B", "K"))
        entrance_approaches = scene.named(("AE",))
        exit_approaches = scene.named(("AS", "AB", "AK"))
        obstacles = scene.matching(r"OB\d+")
        functional_elements = (
            entrances
            + exits
            + entrance_approaches
            + exit_approaches
            + obstacles
        )
        if len(entrances) != 1 or len(exits) != 3:
            raise ValueError(f"Door geometry is incomplete for {scene_id}.")

        for box_index, coordinate in enumerate(baseline.coordinates, start=1):
            center_x, center_y = coordinate
            point = Point(coordinate)
            footprint = terminal_box_polygon(scene, coordinate)
            nearest = min(
                functional_elements,
                key=lambda item: (point.distance(item.geometry), item.name),
            )
            records.append(
                {
                    "scene_id": scene_id,
                    "topology": scene.topology,
                    "block": scene.block,
                    "box_index": box_index,
                    "baseline_category": baseline.externality_category,
                    "unreachable_route_count": baseline.unreachable_route_count,
                    "severe_route_count": baseline.severe_route_count,
                    "profiles_losing_independent_action_count": (
                        baseline.profiles_losing_independent_action_count
                    ),
                    "exploratory_failure_mode": baseline.exploratory_failure_mode,
                    "center_x": center_x,
                    "center_y": center_y,
                    "normalized_x": center_x / scene.room_width_m,
                    "normalized_y": center_y / scene.room_height_m,
                    "distance_to_entrance": _minimum_distance(point, entrances),
                    "minimum_distance_to_any_exit": _minimum_distance(point, exits),
                    "distance_to_room_boundary": point.distance(scene.room.boundary),
                    "distance_to_nearest_fixed_obstacle": _minimum_distance(
                        point, obstacles
                    ),
                    "overlaps_entrance_approach_zone": _has_positive_area_overlap(
                        footprint, entrance_approaches
                    ),
                    "overlaps_any_exit_approach_zone": _has_positive_area_overlap(
                        footprint, exit_approaches
                    ),
                    "nearest_named_spatial_element": nearest.name,
                    "distance_to_nearest_named_spatial_element": point.distance(
                        nearest.geometry
                    ),
                }
            )
    return records


def sanity_summary(
    scenes: Mapping[str, SceneGeometry],
    baselines: Mapping[str, BaselineObservation],
) -> dict[str, object]:
    categories = Counter(item.externality_category for item in baselines.values())
    failure_modes = Counter(item.exploratory_failure_mode for item in baselines.values())
    near_ties = {
        scene_id: baseline.near_baseline_candidate_count
        for scene_id, baseline in baselines.items()
        if baseline.near_baseline_candidate_count > 1
    }
    dimensions = {
        scene_id: [scene.room_width_m, scene.room_height_m]
        for scene_id, scene in scenes.items()
    }
    return {
        "status": "PASS",
        "scene_count": len(scenes),
        "baseline_count": len(baselines),
        "terminal_box_count": sum(len(item.coordinates) for item in baselines.values()),
        "boxes_per_baseline": sorted({len(item.coordinates) for item in baselines.values()}),
        "category_counts": dict(sorted(categories.items())),
        "failure_mode_counts": dict(sorted(failure_modes.items())),
        "safe_scenes": sorted(
            key for key, value in baselines.items() if value.externality_category == "safe"
        ),
        "selective_scenes": sorted(
            key
            for key, value in baselines.items()
            if value.externality_category == "selective"
        ),
        "near_baseline_tolerance_windows": near_ties,
        "baseline_selection_rule": (
            "Within abs(cost_ratio_to_reference - 1.0) <= 1e-9, select the "
            "unique row with the smallest exact decimal difference from 1.0."
        ),
        "coordinate_system": (
            "Terminal centres and derived geometry are in room-local metres, "
            "with the Room polygon lower-left corner translated to (0, 0)."
        ),
        "room_dimensions_m": dimensions,
    }
