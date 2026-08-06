"""Scene data models and loader for exported AFTERMATH geometry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


DEFAULT_PLACEMENT_STEP_M = 0.10
DEFAULT_PATH_GRID_STEP_M = 0.05
_EPSILON = 1e-9

_SHORT_OBSTACLE_NAME = re.compile(r"OB\d+", re.IGNORECASE)
_FORMAL_OBSTACLE_NAME = re.compile(r"obstacle_\d+", re.IGNORECASE)
_SHORT_BOX_NAME = re.compile(r"B\d+", re.IGNORECASE)
_FORMAL_BOX_NAME = re.compile(r"box_\d+", re.IGNORECASE)
_FORMAL_ENTRANCE_NAME = re.compile(r"entrance_\d+", re.IGNORECASE)
_FORMAL_EXIT_NAME = re.compile(r"exit_\d+", re.IGNORECASE)
_SHORT_SLOT_NAME = re.compile(r"S\d+", re.IGNORECASE)
_FORMAL_SLOT_NAME = re.compile(r"slot_\d+", re.IGNORECASE)
_FORMAL_ROBOT_START_NAME = re.compile(r"robot_start_\d+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Rect:
    """Axis-aligned rectangle in room-local metres."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Rectangle values must be finite; received {values}.")
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError(
                "Rectangle width and height must be positive; "
                f"received width={self.width}, height={self.height}."
            )

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    def translated(self, dx: float, dy: float) -> Rect:
        return Rect(self.x + dx, self.y + dy, self.width, self.height)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.width, self.height


@dataclass(frozen=True, slots=True)
class NamedRect:
    """A named scene feature with stable source identity."""

    feature_id: str
    name: str
    rect: Rect


@dataclass(frozen=True, slots=True)
class BoxSpec:
    """An initial movable box and its room-local geometry."""

    box_id: str
    name: str
    rect: Rect


@dataclass(frozen=True, slots=True)
class RobotSpec:
    """Geometry-level model of the compact indoor mobile manipulator."""

    physical_radius: float = 0.275
    navigation_margin: float = 0.025
    loaded_collision_radius: float = 0.330
    manipulation_gap: float = 0.050

    def __post_init__(self) -> None:
        values = (
            self.physical_radius,
            self.navigation_margin,
            self.loaded_collision_radius,
            self.manipulation_gap,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError(
                "Robot geometry parameters must be finite and non-negative."
            )
        if self.physical_radius <= 0.0:
            raise ValueError("physical_radius must be positive.")
        if self.loaded_collision_radius < self.unloaded_collision_radius:
            raise ValueError(
                "loaded_collision_radius must not be smaller than "
                "unloaded_collision_radius."
            )

    @property
    def unloaded_collision_radius(self) -> float:
        return self.physical_radius + self.navigation_margin


@dataclass(frozen=True, slots=True)
class Scene:
    """Normalised static scene definition used to initialise episodes."""

    scene_id: str
    topology: str
    room: Rect
    fixed_obstacles: tuple[NamedRect, ...]
    initial_boxes: tuple[BoxSpec, ...]
    entrance: NamedRect
    exits: tuple[NamedRect, ...]
    diagnostic_slots: tuple[NamedRect, ...]
    robot_start: tuple[float, float]
    robot_spec: RobotSpec
    box_size: tuple[float, float]
    pickup_bbox: Rect
    source_offset: tuple[float, float]
    placement_step: float
    path_grid_step: float

    def __post_init__(self) -> None:
        if not self.scene_id.strip():
            raise ValueError("scene_id must not be empty.")
        if not self.fixed_obstacles:
            raise ValueError("Scene must contain at least one fixed obstacle.")
        if not self.initial_boxes:
            raise ValueError("Scene must contain at least one initial box.")
        if not self.exits:
            raise ValueError("Scene must contain at least one exit.")
        if self.placement_step <= 0.0 or self.path_grid_step <= 0.0:
            raise ValueError("placement_step and path_grid_step must be positive.")
        if (
            len(self.robot_start) != 2
            or not all(math.isfinite(value) for value in self.robot_start)
        ):
            raise ValueError("robot_start must contain two finite coordinates.")

        box_width, box_height = self.box_size
        if box_width <= 0.0 or box_height <= 0.0:
            raise ValueError("box_size values must be positive.")

        features = [
            *(item.rect for item in self.fixed_obstacles),
            *(box.rect for box in self.initial_boxes),
            self.entrance.rect,
            *(item.rect for item in self.exits),
            *(item.rect for item in self.diagnostic_slots),
            self.pickup_bbox,
        ]
        for feature in features:
            if not _rect_within_room(feature, self.room):
                raise ValueError(
                    f"Feature {feature.as_tuple()} lies outside normalised room "
                    f"{self.room.as_tuple()}."
                )

        robot_radius = self.robot_spec.unloaded_collision_radius
        if not _circle_within_room(self.robot_start, robot_radius, self.room):
            raise ValueError(
                "Robot start footprint lies outside the normalised room: "
                f"centre={self.robot_start}, radius={robot_radius}."
            )
        start_obstacles = [
            *(item.rect for item in self.fixed_obstacles),
            *(box.rect for box in self.initial_boxes),
        ]
        collisions = [
            rectangle.as_tuple()
            for rectangle in start_obstacles
            if _circle_overlaps_rect(self.robot_start, robot_radius, rectangle)
        ]
        if collisions:
            raise ValueError(
                "Robot start footprint collides with initial scene geometry: "
                f"centre={self.robot_start}, radius={robot_radius}, "
                f"rectangles={collisions}."
            )

    @property
    def pickup_centre(self) -> tuple[float, float]:
        centres = [box.rect.centre for box in self.initial_boxes]
        return (
            sum(point[0] for point in centres) / len(centres),
            sum(point[1] for point in centres) / len(centres),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the typed model."""

        return asdict(self)

    def to_scanner_dict(self) -> dict[str, Any]:
        """Return the legacy mapping expected by the current single-box scanner."""

        return {
            "source_scene_id": self.scene_id,
            "topology": self.topology,
            "room": self.room.as_tuple(),
            "obstacles": [
                obstacle.rect.as_tuple() for obstacle in self.fixed_obstacles
            ],
            "boxes": [box.rect.as_tuple() for box in self.initial_boxes],
            "box_size": self.box_size,
            "pickup_bbox": self.pickup_bbox.as_tuple(),
            "pickup_centre": self.pickup_centre,
            "entrance": self.entrance.rect.as_tuple(),
            "exits": [exit_feature.rect.as_tuple() for exit_feature in self.exits],
            "existing_slots": [
                slot.rect.as_tuple() for slot in self.diagnostic_slots
            ],
            "source_offset_m": self.source_offset,
        }


def _rect_from_element(element: Mapping[str, Any]) -> Rect:
    bounds = element.get("bounds_m")
    if not isinstance(bounds, Mapping):
        label = element.get("name", element.get("id", "<unnamed>"))
        raise ValueError(f"Element {label!r} is missing a bounds_m object.")
    try:
        return Rect(
            x=float(bounds["x"]),
            y=float(bounds["y"]),
            width=float(bounds["width"]),
            height=float(bounds["height"]),
        )
    except KeyError as error:
        label = element.get("name", element.get("id", "<unnamed>"))
        raise ValueError(
            f"Element {label!r} has incomplete bounds_m; missing {error.args[0]!r}."
        ) from error
    except (TypeError, ValueError) as error:
        label = element.get("name", element.get("id", "<unnamed>"))
        raise ValueError(
            f"Element {label!r} has non-numeric bounds_m values."
        ) from error


def _localise(rectangle: Rect, room_global: Rect) -> Rect:
    return rectangle.translated(-room_global.x, -room_global.y)


def _name(element: Mapping[str, Any]) -> str:
    return str(element.get("name", "")).strip()


def _kind(element: Mapping[str, Any]) -> str:
    return str(element.get("kind", "")).strip().lower()


def _feature_id(element: Mapping[str, Any], fallback: str) -> str:
    value = str(element.get("id", "")).strip()
    return value or fallback


def _matches_name(pattern: re.Pattern[str], element: Mapping[str, Any]) -> bool:
    return pattern.fullmatch(_name(element)) is not None


def _is_room(element: Mapping[str, Any]) -> bool:
    return _name(element).lower() == "room" or _kind(element) == "room"


def _is_obstacle(element: Mapping[str, Any]) -> bool:
    return (
        _matches_name(_SHORT_OBSTACLE_NAME, element)
        or _matches_name(_FORMAL_OBSTACLE_NAME, element)
        or _kind(element) == "obstacle"
    )


def _is_box(element: Mapping[str, Any]) -> bool:
    return (
        _matches_name(_SHORT_BOX_NAME, element)
        or _matches_name(_FORMAL_BOX_NAME, element)
        or _kind(element) == "box"
    )


def _is_entrance(element: Mapping[str, Any]) -> bool:
    name = _name(element)
    return (
        name.upper() == "AE"
        or _FORMAL_ENTRANCE_NAME.fullmatch(name) is not None
        or _kind(element) == "entrance"
    )


def _is_exit(element: Mapping[str, Any]) -> bool:
    name = _name(element)
    return (
        name.upper() in {"AS", "AB", "AK"}
        or _FORMAL_EXIT_NAME.fullmatch(name) is not None
        or _kind(element) == "exit"
    )


def _is_diagnostic_slot(element: Mapping[str, Any]) -> bool:
    if str(element.get("node_type", "")).strip().upper() == "TEXT":
        return False
    return (
        _matches_name(_SHORT_SLOT_NAME, element)
        or _matches_name(_FORMAL_SLOT_NAME, element)
        or _kind(element) == "slot"
    )


def _is_robot_start(element: Mapping[str, Any]) -> bool:
    name = _name(element)
    return (
        _FORMAL_ROBOT_START_NAME.fullmatch(name) is not None
        or _kind(element) == "robot_start"
    )


def _named_rect(
    element: Mapping[str, Any],
    room_global: Rect,
    fallback_id: str,
) -> NamedRect:
    return NamedRect(
        feature_id=_feature_id(element, fallback_id),
        name=_name(element) or fallback_id,
        rect=_localise(_rect_from_element(element), room_global),
    )


def _union_bbox(rectangles: Sequence[Rect]) -> Rect:
    if not rectangles:
        raise ValueError("Cannot compute a bounding box for an empty sequence.")
    x1 = min(rectangle.x for rectangle in rectangles)
    y1 = min(rectangle.y for rectangle in rectangles)
    x2 = max(rectangle.right for rectangle in rectangles)
    y2 = max(rectangle.bottom for rectangle in rectangles)
    return Rect(x1, y1, x2 - x1, y2 - y1)


def _rect_within_room(rectangle: Rect, room: Rect) -> bool:
    return (
        rectangle.x >= room.x - _EPSILON
        and rectangle.y >= room.y - _EPSILON
        and rectangle.right <= room.right + _EPSILON
        and rectangle.bottom <= room.bottom + _EPSILON
    )


def _circle_within_room(
    centre: tuple[float, float],
    radius: float,
    room: Rect,
) -> bool:
    x, y = centre
    return (
        x - radius >= room.x - _EPSILON
        and y - radius >= room.y - _EPSILON
        and x + radius <= room.right + _EPSILON
        and y + radius <= room.bottom + _EPSILON
    )


def _circle_overlaps_rect(
    centre: tuple[float, float],
    radius: float,
    rectangle: Rect,
) -> bool:
    x, y = centre
    dx = max(rectangle.x - x, 0.0, x - rectangle.right)
    dy = max(rectangle.y - y, 0.0, y - rectangle.bottom)
    return dx * dx + dy * dy < radius * radius - _EPSILON


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2.0


def normalise_scene(
    raw: Mapping[str, Any],
    *,
    placement_step: float = DEFAULT_PLACEMENT_STEP_M,
    path_grid_step: float = DEFAULT_PATH_GRID_STEP_M,
) -> Scene:
    """Parse exporter JSON and translate all geometry to room-local metres."""

    raw_elements = raw.get("elements", [])
    if not isinstance(raw_elements, list):
        raise ValueError("Scene JSON field 'elements' must be a list.")
    elements: list[Mapping[str, Any]] = [
        element for element in raw_elements if isinstance(element, Mapping)
    ]
    if len(elements) != len(raw_elements):
        raise ValueError("Every item in scene JSON field 'elements' must be an object.")

    raw_rooms = raw.get("rooms", [])
    if not isinstance(raw_rooms, list):
        raise ValueError("Scene JSON field 'rooms' must be a list when present.")
    rooms = [
        element
        for element in raw_rooms
        if isinstance(element, Mapping) and _is_room(element)
    ]
    if not rooms:
        rooms = [element for element in elements if _is_room(element)]
    if len(rooms) != 1:
        raise ValueError(f"Expected exactly one room; found {len(rooms)}.")

    room_global = _rect_from_element(rooms[0])
    room = Rect(0.0, 0.0, room_global.width, room_global.height)

    obstacle_elements = [element for element in elements if _is_obstacle(element)]
    box_elements = [element for element in elements if _is_box(element)]
    entrance_elements = [element for element in elements if _is_entrance(element)]
    exit_elements = [element for element in elements if _is_exit(element)]
    slot_elements = [element for element in elements if _is_diagnostic_slot(element)]
    robot_start_elements = [
        element for element in elements if _is_robot_start(element)
    ]

    if not obstacle_elements:
        raise ValueError(
            "No fixed obstacles found. Expected OB1-style, obstacle_01-style, "
            "or kind='obstacle' elements."
        )
    if not box_elements:
        raise ValueError(
            "No boxes found. Expected B1-style, box_01-style, or kind='box' elements."
        )
    if len(entrance_elements) != 1:
        raise ValueError(
            "Expected exactly one entrance (AE, entrance_01, or kind='entrance'); "
            f"found {len(entrance_elements)}."
        )
    if not exit_elements:
        raise ValueError(
            "No exits found. Expected AS/AB/AK, exit_01-style, or kind='exit' elements."
        )
    if len(robot_start_elements) != 1:
        raise ValueError(
            "Expected exactly one robot start "
            "(robot_start_01-style or kind='robot_start'); "
            f"found {len(robot_start_elements)}."
        )

    fixed_obstacles = tuple(
        _named_rect(element, room_global, f"obstacle_{index:02d}")
        for index, element in enumerate(obstacle_elements, start=1)
    )
    initial_boxes = tuple(
        BoxSpec(
            box_id=_feature_id(element, f"box_{index:02d}"),
            name=_name(element) or f"box_{index:02d}",
            rect=_localise(_rect_from_element(element), room_global),
        )
        for index, element in enumerate(box_elements, start=1)
    )
    entrance = _named_rect(entrance_elements[0], room_global, "entrance_01")
    exits = tuple(
        _named_rect(element, room_global, f"exit_{index:02d}")
        for index, element in enumerate(exit_elements, start=1)
    )
    diagnostic_slots = tuple(
        sorted(
            (
                _named_rect(element, room_global, f"slot_{index:02d}")
                for index, element in enumerate(slot_elements, start=1)
            ),
            key=lambda item: (
                round(item.rect.y, 6),
                round(item.rect.x, 6),
            ),
        )
    )
    robot_start_rect = _localise(
        _rect_from_element(robot_start_elements[0]),
        room_global,
    )

    box_width = _median([box.rect.width for box in initial_boxes])
    box_height = _median([box.rect.height for box in initial_boxes])
    pickup_bbox = _union_bbox([box.rect for box in initial_boxes])

    scene_metadata = raw.get("scene", {})
    if not isinstance(scene_metadata, Mapping):
        raise ValueError("Scene JSON field 'scene' must be an object.")

    return Scene(
        scene_id=str(scene_metadata.get("id", "scene")).strip() or "scene",
        topology=str(scene_metadata.get("topology", "unspecified")).strip()
        or "unspecified",
        room=room,
        fixed_obstacles=fixed_obstacles,
        initial_boxes=initial_boxes,
        entrance=entrance,
        exits=exits,
        diagnostic_slots=diagnostic_slots,
        robot_start=robot_start_rect.centre,
        robot_spec=RobotSpec(),
        box_size=(box_width, box_height),
        pickup_bbox=pickup_bbox,
        source_offset=(room_global.x, room_global.y),
        placement_step=float(placement_step),
        path_grid_step=float(path_grid_step),
    )


def load_scene(
    scene_path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> Scene:
    """Load and normalise a scene JSON file using optional scanner resolution."""

    source = Path(scene_path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Scene file not found: {source}") from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Scene file is not valid JSON: {source} "
            f"(line {error.lineno}, column {error.colno})."
        ) from error
    if not isinstance(raw, Mapping):
        raise ValueError(f"Scene JSON root must be an object: {source}")

    placement_step = DEFAULT_PLACEMENT_STEP_M
    path_grid_step = DEFAULT_PATH_GRID_STEP_M
    if config_path is not None:
        config_source = Path(config_path)
        try:
            config = json.loads(config_source.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Scanner config file not found: {config_source}"
            ) from None
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Scanner config is not valid JSON: {config_source} "
                f"(line {error.lineno}, column {error.colno})."
            ) from error
        if not isinstance(config, Mapping):
            raise ValueError(f"Scanner config root must be an object: {config_source}")
        placement_step = float(
            config.get("scan_step_m", DEFAULT_PLACEMENT_STEP_M)
        )
        path_grid_step = float(
            config.get("path_grid_m", DEFAULT_PATH_GRID_STEP_M)
        )

    return normalise_scene(
        raw,
        placement_step=placement_step,
        path_grid_step=path_grid_step,
    )
