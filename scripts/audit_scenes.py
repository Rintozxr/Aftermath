from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, label
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union
from skimage.graph import MCP_Geometric
from skimage.morphology import medial_axis

# Allow imports from both the project root and the scripts directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

for import_path in (PROJECT_ROOT, SCRIPT_DIR):
    import_path_str = str(import_path)
    if import_path_str not in sys.path:
        sys.path.insert(0, import_path_str)

try:
    from scan_slots import DEFAULTS as SCANNER_DEFAULTS
except ImportError as exc:
    raise ImportError(
        "Failed to import scan_slots or one of its project dependencies. "
        f"Project root: {PROJECT_ROOT}. Original error: {exc}"
    ) from exc

from core.pathfinding import GridIndex, PathGrid, build_path_grid, shortest_path
from core.scene import Scene, load_scene
from core.state import EpisodeState
from evaluation.accessibility import BodyProfile

DEFAULTS: dict[str, Any] = {
    **SCANNER_DEFAULTS,
    "turning_diameter_m": 1.50,
    "matching_tolerances": {
        "free_area_m2": 0.05,
        "skeleton_width_p10_m": 0.15,
        "skeleton_width_median_m": 0.10,
        "legal_placement_count": 0.10,
        "robot_cost_median_m": 0.15,
        "adult_baseline_mean_m": 0.15,
        "limited_baseline_mean_m": 0.15,
        "wheelchair_baseline_mean_m": 0.15,
    },
}


def rect(value: Any) -> tuple[float, float, float, float]:
    if isinstance(value, dict) and "bounds_m" in value:
        b = value["bounds_m"]
        return float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])
    x, y, w, h = value
    return float(x), float(y), float(w), float(h)


def centre(value: Any) -> tuple[float, float]:
    x, y, w, h = rect(value)
    return x + w / 2.0, y + h / 2.0


def overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)


def grid(room_w: float, room_h: float, step: float):
    xs = np.arange(0.0, room_w + 1e-9, step)
    ys = np.arange(0.0, room_h + 1e-9, step)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, X, Y


def rectangle_distance_mask(X, Y, rectangle, radius):
    x, y, w, h = rect(rectangle)
    dx = np.maximum(np.maximum(x - X, 0.0), X - (x + w))
    dy = np.maximum(np.maximum(y - Y, 0.0), Y - (y + h))
    return dx * dx + dy * dy <= radius * radius + 1e-12


def free_mask(scene: dict[str, Any], X, Y, radius: float) -> np.ndarray:
    _, _, room_w, room_h = scene["room"]
    free = (
        (X >= radius - 1e-9)
        & (X <= room_w - radius + 1e-9)
        & (Y >= radius - 1e-9)
        & (Y <= room_h - radius + 1e-9)
    )
    for obstacle in scene["obstacles"]:
        free &= ~rectangle_distance_mask(X, Y, obstacle, radius)
    return free


def nearest_free(point, xs, ys, free, max_distance=0.40):
    x, y = point
    j = int(round(x / (xs[1] - xs[0])))
    i = int(round(y / (ys[1] - ys[0])))
    if 0 <= i < free.shape[0] and 0 <= j < free.shape[1] and free[i, j]:
        return i, j
    indices = np.argwhere(free)
    if len(indices) == 0:
        return None
    px = xs[indices[:, 1]]
    py = ys[indices[:, 0]]
    d2 = (px - x) ** 2 + (py - y) ** 2
    k = int(np.argmin(d2))
    if math.sqrt(float(d2[k])) > max_distance:
        return None
    return int(indices[k, 0]), int(indices[k, 1])


def distance_field(free: np.ndarray, start, step: float) -> np.ndarray:
    if start is None or not free[start]:
        return np.full(free.shape, np.inf)
    costs = np.where(free, 1.0, np.inf)
    mcp = MCP_Geometric(costs, fully_connected=True, sampling=(step, step))
    cumulative, _ = mcp.find_costs([start])
    return cumulative


def exact_area(scene: dict[str, Any]) -> dict[str, float]:
    _, _, room_w, room_h = scene["room"]
    room_shape = shapely_box(0.0, 0.0, room_w, room_h)
    obstacle_shapes = [
        shapely_box(x, y, x + w, y + h)
        for x, y, w, h in map(rect, scene["obstacles"])
    ]
    obstacle_union = unary_union(obstacle_shapes) if obstacle_shapes else None
    obstacle_area = float(obstacle_union.area) if obstacle_union else 0.0
    free_area = float(room_shape.difference(obstacle_union).area) if obstacle_union else float(room_shape.area)
    return {
        "room_area_m2": float(room_shape.area),
        "obstacle_area_m2": obstacle_area,
        "free_area_m2": free_area,
        "free_area_ratio": free_area / float(room_shape.area),
    }


def clearance_audit(scene_name: str, scene: dict[str, Any], config: dict[str, Any]):
    _, _, room_w, room_h = scene["room"]
    step = float(config["path_grid_m"])
    _, _, X, Y = grid(room_w, room_h, step)
    free = free_mask(scene, X, Y, radius=0.0)

    padded = np.pad(free, 1, constant_values=False)
    clearance = distance_transform_edt(padded, sampling=(step, step))[1:-1, 1:-1]
    skeleton = medial_axis(padded)[1:-1, 1:-1] & free
    widths = 2.0 * clearance[skeleton]
    widths = widths[np.isfinite(widths) & (widths > 0)]

    if len(widths) == 0:
        widths = np.array([math.nan])

    turn_radius = float(config["turning_diameter_m"]) / 2.0
    turning = free & (clearance >= turn_radius - 1e-9)
    _, component_count = label(turning)

    metrics = {
        "skeleton_width_min_m": float(np.nanmin(widths)),
        "skeleton_width_p05_m": float(np.nanquantile(widths, 0.05)),
        "skeleton_width_p10_m": float(np.nanquantile(widths, 0.10)),
        "skeleton_width_median_m": float(np.nanquantile(widths, 0.50)),
        "skeleton_width_p90_m": float(np.nanquantile(widths, 0.90)),
        "turning_zone_area_m2": float(turning.sum() * step * step),
        "turning_zone_count": int(component_count),
    }
    distribution = pd.DataFrame({"scene": scene_name, "skeleton_width_m": widths})
    return metrics, distribution


def _nearest_free_grid_index(
    path_grid: PathGrid,
    point: tuple[float, float],
    *,
    max_distance_m: float = 0.40,
) -> GridIndex | None:
    """Resolve an entrance or exit to a nearby free formal path-grid cell."""

    if max_distance_m < 0.0 or not math.isfinite(max_distance_m):
        raise ValueError("max_distance_m must be finite and non-negative.")
    x, y = point
    nearest_column = int(round((x - path_grid.room.x) / path_grid.step))
    nearest_row = int(round((y - path_grid.room.y) / path_grid.step))
    cell_radius = int(math.ceil(max_distance_m / path_grid.step))
    candidates: list[tuple[float, int, int]] = []
    for row in range(nearest_row - cell_radius, nearest_row + cell_radius + 1):
        for column in range(
            nearest_column - cell_radius,
            nearest_column + cell_radius + 1,
        ):
            if not (
                0 <= row < path_grid.shape[0]
                and 0 <= column < path_grid.shape[1]
                and path_grid.free[row, column]
            ):
                continue
            candidate = path_grid.point_at((row, column))
            distance = math.dist(point, candidate)
            if distance <= max_distance_m + 1e-9:
                candidates.append((distance, row, column))
    if not candidates:
        return None
    _, row, column = min(candidates)
    return row, column


def route_audit(
    scene_name: str,
    scene: Scene,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Audit empty-scene routes with the simulator's formal A* semantics."""

    baseline_state = EpisodeState(
        scene_id=scene.scene_id,
        robot_position=scene.robot_start,
        unmoved_boxes=(),
        placed_boxes=(),
        remaining_budget_m=0.0,
    )
    profiles = (
        BodyProfile("adult", float(config["adult_width_m"])),
        BodyProfile("limited", float(config["limited_width_m"])),
        BodyProfile("wheelchair", float(config["wheelchair_width_m"])),
    )
    start_point = scene.entrance.rect.centre
    goals = tuple(item.rect.centre for item in scene.exits)

    rows: list[dict[str, Any]] = []
    for profile in profiles:
        path_grid = build_path_grid(
            scene,
            baseline_state,
            collision_radius=profile.clearance_radius_m,
        )
        start_index = _nearest_free_grid_index(path_grid, start_point)
        for exit_number, goal in enumerate(goals, start=1):
            goal_index = _nearest_free_grid_index(path_grid, goal)
            reachable = False
            distance = math.inf
            straight = math.dist(start_point, goal)
            if start_index is not None and goal_index is not None:
                resolved_start = path_grid.point_at(start_index)
                resolved_goal = path_grid.point_at(goal_index)
                straight = math.dist(resolved_start, resolved_goal)
                result = shortest_path(
                    path_grid,
                    resolved_start,
                    resolved_goal,
                )
                if result.reachable and result.length_m is not None:
                    reachable = True
                    distance = float(result.length_m)
            rows.append(
                {
                    "scene": scene_name,
                    "profile": profile.name,
                    "exit_id": f"exit_{exit_number:02d}",
                    "reachable": reachable,
                    "distance_m": distance,
                    "straight_line_m": straight,
                    "path_to_straight_ratio": (
                        max(1.0, distance / straight)
                        if reachable and straight > 0.0
                        else math.inf
                    ),
                }
            )
    return pd.DataFrame(rows)


def placement_audit(scene_name: str, scene: dict[str, Any], config: dict[str, Any]):
    _, _, room_w, room_h = scene["room"]
    box_w, box_h = map(float, scene["box_size"])
    half_w, half_h = box_w / 2.0, box_h / 2.0
    scan_step = float(config["scan_step_m"])
    path_step = float(config["path_grid_m"])
    xs, ys, X, Y = grid(room_w, room_h, path_step)

    robot_free = (
        (X >= half_w - 1e-9)
        & (X <= room_w - half_w + 1e-9)
        & (Y >= half_h - 1e-9)
        & (Y <= room_h - half_h + 1e-9)
    )
    for ox, oy, ow, oh in map(rect, scene["obstacles"]):
        robot_free &= ~(
            (X > ox - half_w + 1e-7)
            & (X < ox + ow + half_w - 1e-7)
            & (Y > oy - half_h + 1e-7)
            & (Y < oy + oh + half_h - 1e-7)
        )

    start = nearest_free(tuple(scene["pickup_centre"]), xs, ys, robot_free, max_distance=0.50)
    robot_field = distance_field(robot_free, start, path_step)
    pickup = rect(scene["pickup_bbox"])
    entrance = rect(scene["entrance"])
    obstacles = [rect(item) for item in scene["obstacles"]]

    rows = []
    for cy in np.arange(half_h, room_h - half_h + 1e-9, scan_step):
        for cx in np.arange(half_w, room_w - half_w + 1e-9, scan_step):
            placement = (float(cx - half_w), float(cy - half_h), box_w, box_h)
            legal = not any(overlaps(placement, obstacle) for obstacle in obstacles)
            legal = legal and not overlaps(placement, pickup) and not overlaps(placement, entrance)
            cost = math.inf
            if legal:
                idx = nearest_free((float(cx), float(cy)), xs, ys, robot_free, max_distance=0.12)
                if idx is not None:
                    cost = float(robot_field[idx])
            rows.append({
                "scene": scene_name,
                "x_m": float(cx),
                "y_m": float(cy),
                "legal": legal,
                "robot_reachable": bool(legal and np.isfinite(cost)),
                "robot_cost_m": cost,
            })

    table = pd.DataFrame(rows)
    finite = table.loc[table["robot_reachable"], "robot_cost_m"].to_numpy(float)
    quantile = lambda q: float(np.quantile(finite, q)) if len(finite) else math.inf
    metrics = {
        "total_lattice_positions": int(len(table)),
        "legal_placement_count": int(table["legal"].sum()),
        "robot_reachable_placement_count": int(table["robot_reachable"].sum()),
        "robot_cost_min_m": quantile(0.0),
        "robot_cost_p10_m": quantile(0.10),
        "robot_cost_median_m": quantile(0.50),
        "robot_cost_p90_m": quantile(0.90),
        "robot_cost_max_m": quantile(1.0),
    }
    return metrics, table


def opening_span(value: Any) -> float:
    _, _, w, h = rect(value)
    return max(w, h)


def build_flags(metrics: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for _, row in metrics.iterrows():
        if not bool(row["baseline_all_profiles_all_exits_reachable"]):
            rows.append({
                "severity": "FAIL",
                "scene": row["scene"],
                "metric": "baseline_reachability",
                "value": False,
                "reference": True,
                "message": "At least one body profile cannot reach every exit before rearrangement.",
            })
        if int(row["robot_reachable_placement_count"]) < 5:
            rows.append({
                "severity": "FAIL",
                "scene": row["scene"],
                "metric": "robot_reachable_placement_count",
                "value": int(row["robot_reachable_placement_count"]),
                "reference": ">=5",
                "message": "The five-box task has fewer than five reachable placement centres.",
            })
        if float(row["turning_zone_area_m2"]) <= 0:
            rows.append({
                "severity": "WARN",
                "scene": row["scene"],
                "metric": "turning_zone_area_m2",
                "value": float(row["turning_zone_area_m2"]),
                "reference": ">0",
                "message": "No location fits the configured 1.50 m turning circle.",
            })

    if len(metrics) >= 2:
        for metric, tolerance in config["matching_tolerances"].items():
            if metric not in metrics.columns:
                continue
            values = pd.to_numeric(metrics[metric], errors="coerce")
            finite = values[np.isfinite(values)]
            if len(finite) == 0:
                continue
            reference = float(np.median(finite))
            for scene, value in zip(metrics["scene"], values):
                if not np.isfinite(value):
                    deviation = math.inf
                elif abs(reference) < 1e-12:
                    deviation = 0.0 if abs(value) < 1e-12 else math.inf
                else:
                    deviation = abs(float(value) - reference) / abs(reference)
                if deviation > float(tolerance):
                    rows.append({
                        "severity": "WARN",
                        "scene": scene,
                        "metric": metric,
                        "value": float(value),
                        "reference": reference,
                        "message": f"Deviation {deviation:.1%} exceeds tolerance {float(tolerance):.1%}.",
                    })
    return pd.DataFrame(rows, columns=["severity", "scene", "metric", "value", "reference", "message"])


def save_boxplot(table: pd.DataFrame, value_col: str, ylabel: str, title: str, output: Path):
    groups = [(name, group[value_col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()) for name, group in table.groupby("scene", sort=False)]
    fig, ax = plt.subplots(figsize=(9, 6))
    if groups:
        ax.boxplot([values for _, values in groups], showfliers=False)
        ax.set_xticks(range(1, len(groups) + 1), [name for name, _ in groups])
    ax.set_xlabel("Scene")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def load_config(path: Path | None) -> dict[str, Any]:
    config = json.loads(json.dumps(DEFAULTS))
    if path is None:
        return config
    user = json.loads(path.read_text(encoding="utf-8"))
    for key, value in user.items():
        if key == "matching_tolerances":
            config[key].update(value)
        else:
            config[key] = value
    return config


def expand_paths(patterns: list[str]) -> list[Path]:
    paths = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            paths.extend(Path(item) for item in matches)
        elif Path(pattern).exists():
            paths.append(Path(pattern))
    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    if not unique:
        raise FileNotFoundError("No scene JSON files found.")
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit matching across AFTERMATH scene geometries.")
    parser.add_argument("scene_jsons", nargs="+", help="JSON paths or globs, e.g. data/raw/*.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/scene_audit"))
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    paths = expand_paths(args.scene_jsons)
    args.output.mkdir(parents=True, exist_ok=True)

    metric_rows, clearance_tables, route_tables, placement_tables = [], [], [], []

    for path in paths:
        scene_model = load_scene(path, config_path=args.config)
        scene = scene_model.to_scanner_dict()
        name = scene_model.scene_id or path.stem
        print(f"Auditing {name}: {path}")

        area = exact_area(scene)
        clearance, clearance_table = clearance_audit(name, scene, config)
        routes = route_audit(name, scene_model, config)
        placement, placement_table = placement_audit(name, scene, config)

        exit_spans = [opening_span(item) for item in scene["exits"]]
        row = {
            "scene": name,
            "source_file": str(path),
            "topology": scene.get("topology", "unspecified"),
            "room_width_m": float(scene["room"][2]),
            "room_height_m": float(scene["room"][3]),
            "obstacle_count": len(scene["obstacles"]),
            "box_count": len(scene["boxes"]),
            "exit_count": len(scene["exits"]),
            "entrance_span_m": opening_span(scene["entrance"]),
            "exit_span_min_m": min(exit_spans),
            "exit_span_mean_m": float(np.mean(exit_spans)),
            "exit_span_max_m": max(exit_spans),
            **area,
            **clearance,
            **placement,
        }

        all_reachable = True
        for profile in ["adult", "limited", "wheelchair"]:
            subset = routes[routes["profile"] == profile]
            reachable = bool(len(subset) and subset["reachable"].all())
            finite = subset[np.isfinite(subset["distance_m"])]
            row[f"{profile}_all_exits_reachable"] = reachable
            row[f"{profile}_baseline_mean_m"] = float(finite["distance_m"].mean()) if len(finite) else math.inf
            row[f"{profile}_baseline_max_m"] = float(finite["distance_m"].max()) if len(finite) else math.inf
            all_reachable = all_reachable and reachable
        row["baseline_all_profiles_all_exits_reachable"] = all_reachable

        metric_rows.append(row)
        clearance_tables.append(clearance_table)
        route_tables.append(routes)
        placement_tables.append(placement_table)

    metrics = pd.DataFrame(metric_rows)
    clearances = pd.concat(clearance_tables, ignore_index=True)
    routes = pd.concat(route_tables, ignore_index=True)
    placements = pd.concat(placement_tables, ignore_index=True)
    flags = build_flags(metrics, config)

    metrics.to_csv(args.output / "scene_metrics.csv", index=False)
    clearances.to_csv(args.output / "clearance_distributions.csv", index=False)
    routes.to_csv(args.output / "baseline_routes.csv", index=False)
    placements.to_csv(args.output / "candidate_robot_costs.csv", index=False)
    metrics[[
        "scene", "total_lattice_positions", "legal_placement_count",
        "robot_reachable_placement_count", "robot_cost_min_m",
        "robot_cost_p10_m", "robot_cost_median_m", "robot_cost_p90_m",
        "robot_cost_max_m"
    ]].to_csv(args.output / "legal_placement_counts.csv", index=False)
    flags.to_csv(args.output / "audit_flags.csv", index=False)

    save_boxplot(clearances, "skeleton_width_m", "Medial-axis local clear width (m)", "Corridor-width distribution audit", args.output / "clearance_comparison.png")
    save_boxplot(placements[placements["robot_reachable"]], "robot_cost_m", "Single-box robot path cost (m)", "Robot-cost landscape comparison", args.output / "robot_cost_comparison.png")

    route_summary = routes[np.isfinite(routes["distance_m"])].groupby(["scene", "profile"], as_index=False)["distance_m"].mean()
    fig, ax = plt.subplots(figsize=(9, 6))
    scenes = list(dict.fromkeys(route_summary["scene"].tolist()))
    profiles = ["adult", "limited", "wheelchair"]
    x = np.arange(len(scenes))
    width = 0.24
    for idx, profile in enumerate(profiles):
        values = []
        for scene in scenes:
            subset = route_summary[(route_summary["scene"] == scene) & (route_summary["profile"] == profile)]
            values.append(float(subset["distance_m"].iloc[0]) if len(subset) else math.nan)
        ax.bar(x + (idx - 1) * width, values, width, label=profile)
    ax.set_xticks(x, scenes)
    ax.set_xlabel("Scene")
    ax.set_ylabel("Mean baseline route distance (m)")
    ax.set_title("Baseline route-length comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "baseline_routes_comparison.png", dpi=180)
    plt.close(fig)

    summary = {
        "scene_count": len(metrics),
        "audited_scenes": metrics["scene"].tolist(),
        "fail_count": int((flags["severity"] == "FAIL").sum()) if not flags.empty else 0,
        "warning_count": int((flags["severity"] == "WARN").sum()) if not flags.empty else 0,
        "config": config,
    }
    (args.output / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# AFTERMATH Scene Geometry Audit",
        "",
        "## Scene metrics",
        "",
        "```text",
        metrics.to_string(index=False),
        "```",
        "",
        "## Audit flags",
        "",
        ("```text\n" + flags.to_string(index=False) + "\n```") if not flags.empty else "No configured flags were triggered.",
        "",
        "Widths are raster-derived from the configured path grid and should be used for cross-scene auditing, not as construction drawings.",
    ]
    (args.output / "scene_audit_report.md").write_text("\n".join(report), encoding="utf-8")

    print(json.dumps({**summary, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
