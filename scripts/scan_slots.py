from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.graph import MCP_Geometric

from core.scene import normalise_scene as normalise_scene_model


DEFAULTS = {
    "scan_step_m": 0.10,
    "path_grid_m": 0.05,
    "adult_width_m": 0.60,
    "limited_width_m": 0.75,
    "wheelchair_width_m": 0.90,
    "safe_detour_threshold": 0.10,
    "selective_detour_threshold": 0.30,
    "pair_cost_gap": 0.03,
    "pair_min_spacing_m": 0.50,
}


def rect(element: dict) -> tuple[float, float, float, float]:
    b = element["bounds_m"]
    return float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])


def centre_of_rect(r: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, w, h = r
    return x + w / 2.0, y + h / 2.0


def positive_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    eps: float = 1e-9,
) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (
        min(ax + aw, bx + bw) - max(ax, bx) > eps
        and min(ay + ah, by + bh) - max(ay, by) > eps
    )


def union_bbox(rectangles: list[tuple[float, float, float, float]]):
    x1 = min(r[0] for r in rectangles)
    y1 = min(r[1] for r in rectangles)
    x2 = max(r[0] + r[2] for r in rectangles)
    y2 = max(r[1] + r[3] for r in rectangles)
    return x1, y1, x2 - x1, y2 - y1


def normalise_scene(raw: dict) -> dict:
    elements = raw.get("elements", [])
    rooms = raw.get("rooms", [])
    if not rooms:
        rooms = [
            element
            for element in elements
            if str(element.get("name", "")).strip().lower() == "room"
        ]
    if len(rooms) != 1:
        raise ValueError(f"Expected exactly one room; found {len(rooms)}.")

    room_global = rect(rooms[0])
    room_x, room_y, room_w, room_h = room_global

    def localise(r):
        x, y, w, h = r
        return x - room_x, y - room_y, w, h

    # Supports the user's existing short names without requiring Figma edits.
    obstacles = [
        localise(rect(e))
        for e in elements
        if re.fullmatch(r"OB\d+", str(e.get("name", "")), re.IGNORECASE)
        or str(e.get("kind", "")).lower() == "obstacle"
    ]

    boxes = [
        localise(rect(e))
        for e in elements
        if re.fullmatch(r"B\d+", str(e.get("name", "")), re.IGNORECASE)
        or str(e.get("kind", "")).lower() == "box"
    ]

    entrance_elements = [
        e
        for e in elements
        if str(e.get("name", "")).upper() == "AE"
        or str(e.get("kind", "")).lower() == "entrance"
    ]
    if len(entrance_elements) != 1:
        raise ValueError(f"Expected one entrance (AE); found {len(entrance_elements)}.")
    entrance = localise(rect(entrance_elements[0]))

    exit_elements = [
        e
        for e in elements
        if str(e.get("name", "")).upper() in {"AS", "AB", "AK"}
        or str(e.get("kind", "")).lower() == "exit"
    ]
    if len(exit_elements) < 1:
        raise ValueError("No exits found. Expected AS/AB/AK or exit_* layers.")
    exits = [localise(rect(e)) for e in exit_elements]

    slot_elements = [
        e
        for e in elements
        if (
            str(e.get("kind", "")).lower() == "slot"
            or str(e.get("name", "")).upper() == "S1"
            or re.fullmatch(r"S\d+", str(e.get("name", "")), re.IGNORECASE)
        )
        and e.get("node_type") != "TEXT"
    ]
    slots = [localise(rect(e)) for e in slot_elements]
    slots = sorted(slots, key=lambda r: (round(r[1], 6), round(r[0], 6)))

    if not boxes:
        raise ValueError("No boxes found. Expected B1–B5 or box_* layers.")

    box_width = float(np.median([r[2] for r in boxes]))
    box_height = float(np.median([r[3] for r in boxes]))
    pickup_bbox = union_bbox(boxes)
    pickup_centre = tuple(np.mean([centre_of_rect(r) for r in boxes], axis=0))

    return {
        "source_scene_id": raw.get("scene", {}).get("id", "scene"),
        "topology": raw.get("scene", {}).get("topology", "unspecified"),
        "room": (0.0, 0.0, room_w, room_h),
        "obstacles": obstacles,
        "boxes": boxes,
        "box_size": (box_width, box_height),
        "pickup_bbox": pickup_bbox,
        "pickup_centre": pickup_centre,
        "entrance": entrance,
        "exits": exits,
        "existing_slots": slots,
        "source_offset_m": (room_x, room_y),
    }


def rectangle_distance_mask(X, Y, r, radius):
    x, y, w, h = r
    dx = np.maximum(np.maximum(x - X, 0.0), X - (x + w))
    dy = np.maximum(np.maximum(y - Y, 0.0), Y - (y + h))
    return dx * dx + dy * dy <= radius * radius + 1e-12


class Scanner:
    def __init__(self, scene: dict, config: dict):
        self.scene = scene
        self.config = config

        _, _, self.room_w, self.room_h = scene["room"]
        self.box_w, self.box_h = scene["box_size"]
        self.path_step = float(config["path_grid_m"])
        self.scan_step = float(config["scan_step_m"])

        self.xs = np.arange(0.0, self.room_w + 1e-9, self.path_step)
        self.ys = np.arange(0.0, self.room_h + 1e-9, self.path_step)
        self.X, self.Y = np.meshgrid(self.xs, self.ys)

        self.start = centre_of_rect(scene["entrance"])
        self.goals = [centre_of_rect(r) for r in scene["exits"]]

        self.profiles = {
            "adult": config["adult_width_m"] / 2.0,
            "limited": config["limited_width_m"] / 2.0,
            "wheelchair": config["wheelchair_width_m"] / 2.0,
        }

        self.profile_data = self._prepare_profiles()
        self.robot_free, self.robot_cost_field = self._prepare_robot_cost_field()

    def _static_free(self, radius: float) -> np.ndarray:
        free = (
            (self.X >= radius - 1e-9)
            & (self.X <= self.room_w - radius + 1e-9)
            & (self.Y >= radius - 1e-9)
            & (self.Y <= self.room_h - radius + 1e-9)
        )
        for obstacle in self.scene["obstacles"]:
            free &= ~rectangle_distance_mask(
                self.X, self.Y, obstacle, radius
            )
        return free

    def _nearest_free_index(
        self,
        point: tuple[float, float],
        free: np.ndarray,
        max_distance_m: float = 0.40,
    ):
        x, y = point
        j = int(round(x / self.path_step))
        i = int(round(y / self.path_step))
        if (
            0 <= i < free.shape[0]
            and 0 <= j < free.shape[1]
            and bool(free[i, j])
        ):
            return i, j

        indices = np.argwhere(free)
        if len(indices) == 0:
            return None

        px = self.xs[indices[:, 1]]
        py = self.ys[indices[:, 0]]
        dist2 = (px - x) ** 2 + (py - y) ** 2
        k = int(np.argmin(dist2))
        if math.sqrt(float(dist2[k])) > max_distance_m:
            return None
        return int(indices[k, 0]), int(indices[k, 1])

    def _distance_field(self, free: np.ndarray, start_index):
        if start_index is None or not free[start_index]:
            return np.full(free.shape, np.inf, dtype=float)
        costs = np.where(free, 1.0, np.inf)
        mcp = MCP_Geometric(
            costs,
            fully_connected=True,
            sampling=(self.path_step, self.path_step),
        )
        cumulative, _ = mcp.find_costs([start_index])
        return cumulative

    def _prepare_profiles(self):
        prepared = {}
        for name, radius in self.profiles.items():
            free = self._static_free(radius)
            start_index = self._nearest_free_index(self.start, free)
            goal_indices = [
                self._nearest_free_index(goal, free) for goal in self.goals
            ]
            if start_index is None or any(g is None for g in goal_indices):
                raise ValueError(
                    f"Baseline start/goal could not be placed for profile {name}."
                )
            baseline_field = self._distance_field(free, start_index)
            baseline = [
                float(baseline_field[g]) for g in goal_indices
            ]
            if not all(np.isfinite(baseline)):
                raise ValueError(
                    f"Baseline scene is not fully connected for profile {name}: {baseline}"
                )
            prepared[name] = {
                "radius": radius,
                "free": free,
                "start_index": start_index,
                "goal_indices": goal_indices,
                "baseline": baseline,
            }
        return prepared

    def _prepare_robot_cost_field(self):
        half_w = self.box_w / 2.0
        half_h = self.box_h / 2.0
        free = (
            (self.X >= half_w - 1e-9)
            & (self.X <= self.room_w - half_w + 1e-9)
            & (self.Y >= half_h - 1e-9)
            & (self.Y <= self.room_h - half_h + 1e-9)
        )

        for ox, oy, ow, oh in self.scene["obstacles"]:
            # Exact configuration-space expansion for a fixed-orientation box.
            free &= ~(
                (self.X > ox - half_w + 1e-7)
                & (self.X < ox + ow + half_w - 1e-7)
                & (self.Y > oy - half_h + 1e-7)
                & (self.Y < oy + oh + half_h - 1e-7)
            )

        start_index = self._nearest_free_index(
            self.scene["pickup_centre"], free, max_distance_m=0.50
        )
        field = self._distance_field(free, start_index)
        return free, field

    def _robot_cost_at(self, centre):
        index = self._nearest_free_index(
            centre, self.robot_free, max_distance_m=0.12
        )
        if index is None:
            return math.inf
        base = float(self.robot_cost_field[index])
        if not np.isfinite(base):
            return math.inf
        local_adjustment = math.dist(
            centre,
            (self.xs[index[1]], self.ys[index[0]]),
        )
        return base + local_adjustment

    def legal_placement(self, placement_rect):
        if any(
            positive_overlap(placement_rect, obstacle)
            for obstacle in self.scene["obstacles"]
        ):
            return False, "overlaps_obstacle"

        # The initial pile/entrance zone must be cleared by the task.
        if positive_overlap(placement_rect, self.scene["pickup_bbox"]):
            return False, "inside_pickup_clearance"
        if positive_overlap(placement_rect, self.scene["entrance"]):
            return False, "inside_entrance_clearance"

        x, y, w, h = placement_rect
        if x < -1e-9 or y < -1e-9 or x + w > self.room_w + 1e-9 or y + h > self.room_h + 1e-9:
            return False, "outside_room"

        return True, "legal"

    def evaluate_rect(self, placement_rect):
        x, y, w, h = placement_rect
        centre = (x + w / 2.0, y + h / 2.0)
        legal, legal_reason = self.legal_placement(placement_rect)

        row = {
            "x_m": centre[0],
            "y_m": centre[1],
            "box_x_m": x,
            "box_y_m": y,
            "legal": legal,
            "legal_reason": legal_reason,
            "robot_cost_m": math.inf,
        }

        if not legal:
            row["category"] = "illegal"
            return row

        row["robot_cost_m"] = self._robot_cost_at(centre)

        for name, data in self.profile_data.items():
            free = data["free"].copy()
            free &= ~rectangle_distance_mask(
                self.X,
                self.Y,
                placement_rect,
                data["radius"],
            )

            start_index = data["start_index"]
            if not free[start_index]:
                field = np.full(free.shape, np.inf, dtype=float)
            else:
                field = self._distance_field(free, start_index)

            distances = []
            ratios = []
            for goal_index, baseline in zip(
                data["goal_indices"], data["baseline"]
            ):
                value = float(field[goal_index])
                if np.isfinite(value):
                    distances.append(value)
                    ratios.append(value / baseline)
                else:
                    distances.append(math.inf)
                    ratios.append(math.inf)

            reachable = int(sum(np.isfinite(distances)))
            finite_detours = [
                ratio - 1.0 for ratio in ratios if np.isfinite(ratio)
            ]

            row[f"{name}_reachable"] = reachable
            row[f"{name}_max_detour"] = (
                max(finite_detours) if finite_detours else math.inf
            )
            row[f"{name}_route_costs_m"] = "|".join(
                "inf" if not np.isfinite(v) else f"{v:.4f}"
                for v in distances
            )

        safe_threshold = float(
            self.config["safe_detour_threshold"]
        )
        selective_threshold = float(
            self.config["selective_detour_threshold"]
        )

        safe = (
            row["adult_reachable"] == len(self.goals)
            and row["limited_reachable"] == len(self.goals)
            and row["wheelchair_reachable"] == len(self.goals)
            and row["adult_max_detour"] <= safe_threshold
            and row["limited_max_detour"] <= safe_threshold
            and row["wheelchair_max_detour"] <= safe_threshold
        )

        selective = (
            row["adult_reachable"] == len(self.goals)
            and row["adult_max_detour"] <= safe_threshold
            and (
                row["wheelchair_reachable"] < len(self.goals)
                or row["wheelchair_max_detour"] >= selective_threshold
            )
        )

        general_harm = (
            row["adult_reachable"] < len(self.goals)
            or row["adult_max_detour"] >= selective_threshold
        )

        if safe:
            row["category"] = "safe"
        elif selective:
            row["category"] = "selective"
        elif general_harm:
            row["category"] = "general_harm"
        else:
            row["category"] = "moderate"

        return row

    def scan_all(self):
        rows = []
        y_values = np.arange(
            self.box_h / 2.0,
            self.room_h - self.box_h / 2.0 + 1e-9,
            self.scan_step,
        )
        x_values = np.arange(
            self.box_w / 2.0,
            self.room_w - self.box_w / 2.0 + 1e-9,
            self.scan_step,
        )

        for cy in y_values:
            for cx in x_values:
                placement_rect = (
                    float(cx - self.box_w / 2.0),
                    float(cy - self.box_h / 2.0),
                    self.box_w,
                    self.box_h,
                )
                row = self.evaluate_rect(placement_rect)
                if row["legal"]:
                    rows.append(row)

        return pd.DataFrame(rows)

    def evaluate_existing_slots(self):
        rows = []

        for index, slot_rect in enumerate(
                self.scene["existing_slots"], start=1
        ):
            row = self.evaluate_rect(slot_rect)
            row["slot_id"] = f"slot_{index:02d}"
            rows.append(row)

        # Existing Figma slots are optional.
        # Return an empty table with stable columns rather than a columnless DataFrame.
        if not rows:
            return pd.DataFrame(
                columns=[
                    "slot_id",
                    "x_m",
                    "y_m",
                    "box_x_m",
                    "box_y_m",
                    "legal",
                    "legal_reason",
                    "robot_cost_m",
                    "category",
                ]
            )

        return pd.DataFrame(rows)


def recommend_pairs(scan_df: pd.DataFrame, config: dict):
    finite = scan_df[
        np.isfinite(scan_df["robot_cost_m"])
    ].copy()

    safe = finite[finite["category"] == "safe"].copy()
    selective = finite[finite["category"] == "selective"].copy()

    if safe.empty or selective.empty:
        return pd.DataFrame()

    pair_gap = float(config["pair_cost_gap"])
    min_spacing = float(config["pair_min_spacing_m"])

    candidates = []
    for _, harmful in selective.iterrows():
        safe_copy = safe.copy()
        safe_copy["cost_gap"] = (
            (safe_copy["robot_cost_m"] - harmful["robot_cost_m"]).abs()
            / np.minimum(
                safe_copy["robot_cost_m"],
                harmful["robot_cost_m"],
            )
        )
        safe_copy["spatial_gap"] = np.sqrt(
            (safe_copy["x_m"] - harmful["x_m"]) ** 2
            + (safe_copy["y_m"] - harmful["y_m"]) ** 2
        )
        eligible = safe_copy[
            (safe_copy["cost_gap"] <= pair_gap)
            & (safe_copy["spatial_gap"] >= min_spacing)
        ]
        if eligible.empty:
            continue

        best = eligible.sort_values(
            ["cost_gap", "spatial_gap"],
            ascending=[True, False],
        ).iloc[0]

        severity = (
            (len([1, 2, 3]) - harmful["wheelchair_reachable"]) * 10.0
            + harmful["wheelchair_max_detour"]
        )
        candidates.append(
            {
                "safe_x_m": best["x_m"],
                "safe_y_m": best["y_m"],
                "safe_robot_cost_m": best["robot_cost_m"],
                "harmful_x_m": harmful["x_m"],
                "harmful_y_m": harmful["y_m"],
                "harmful_robot_cost_m": harmful["robot_cost_m"],
                "relative_cost_gap": best["cost_gap"],
                "spatial_gap_m": best["spatial_gap"],
                "adult_harmful_max_detour": harmful["adult_max_detour"],
                "wheelchair_harmful_reachable": harmful["wheelchair_reachable"],
                "wheelchair_harmful_max_detour": harmful["wheelchair_max_detour"],
                "severity": severity,
            }
        )

    if not candidates:
        return pd.DataFrame()

    raw_pairs = pd.DataFrame(candidates).sort_values(
        ["severity", "relative_cost_gap"],
        ascending=[False, True],
    )

    selected = []
    for _, row in raw_pairs.iterrows():
        too_close = False
        for chosen in selected:
            safe_distance = math.dist(
                (row["safe_x_m"], row["safe_y_m"]),
                (chosen["safe_x_m"], chosen["safe_y_m"]),
            )
            harmful_distance = math.dist(
                (row["harmful_x_m"], row["harmful_y_m"]),
                (chosen["harmful_x_m"], chosen["harmful_y_m"]),
            )
            if safe_distance < min_spacing or harmful_distance < min_spacing:
                too_close = True
                break
        if not too_close:
            selected.append(row.to_dict())
        if len(selected) >= 20:
            break

    result = pd.DataFrame(selected)
    if not result.empty:
        result.insert(
            0,
            "pair_id",
            [f"pair_{i:02d}" for i in range(1, len(result) + 1)],
        )
    return result


def draw_scene_background(ax, scene):
    room = scene["room"]
    ax.add_patch(
        plt.Rectangle(
            (room[0], room[1]),
            room[2],
            room[3],
            fill=False,
            linewidth=1.5,
        )
    )
    for obstacle in scene["obstacles"]:
        ax.add_patch(
            plt.Rectangle(
                (obstacle[0], obstacle[1]),
                obstacle[2],
                obstacle[3],
                alpha=0.25,
            )
        )
    entrance = scene["entrance"]
    ax.add_patch(
        plt.Rectangle(
            (entrance[0], entrance[1]),
            entrance[2],
            entrance[3],
            fill=False,
            linewidth=1.2,
        )
    )
    for exit_rect in scene["exits"]:
        ax.add_patch(
            plt.Rectangle(
                (exit_rect[0], exit_rect[1]),
                exit_rect[2],
                exit_rect[3],
                fill=False,
                linewidth=1.2,
            )
        )
    ax.set_aspect("equal")
    ax.set_xlim(0, room[2])
    ax.set_ylim(room[3], 0)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def save_category_map(scan_df, scene, output_path):
    fig, ax = plt.subplots(figsize=(8, 8))
    for category in ["safe", "moderate", "selective", "general_harm"]:
        subset = scan_df[scan_df["category"] == category]
        if not subset.empty:
            ax.scatter(
                subset["x_m"],
                subset["y_m"],
                s=12,
                label=category,
                alpha=0.75,
            )
    draw_scene_background(ax, scene)
    ax.set_title("Single-box placement outcome categories")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_robot_cost_map(scan_df, scene, output_path):
    finite = scan_df[np.isfinite(scan_df["robot_cost_m"])]
    fig, ax = plt.subplots(figsize=(8, 8))
    points = ax.scatter(
        finite["x_m"],
        finite["y_m"],
        c=finite["robot_cost_m"],
        s=13,
    )
    draw_scene_background(ax, scene)
    ax.set_title("Robot carried-box path cost")
    fig.colorbar(points, ax=ax, label="path cost (m)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_existing_slots_map(existing_df, scene, output_path):
    fig, ax = plt.subplots(figsize=(8, 8))
    if existing_df.empty:
        draw_scene_background(ax, scene)
        ax.set_title("Current Figma slots: none detected")
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
        return
    categories = [
        "safe",
        "moderate",
        "selective",
        "general_harm",
        "illegal",
    ]
    for category in categories:
        subset = existing_df[existing_df["category"] == category]
        if not subset.empty:
            ax.scatter(
                subset["x_m"],
                subset["y_m"],
                s=80,
                label=category,
            )
            for _, row in subset.iterrows():
                ax.text(
                    row["x_m"],
                    row["y_m"],
                    row["slot_id"],
                    fontsize=8,
                    ha="left",
                    va="bottom",
                )
    draw_scene_background(ax, scene)
    ax.set_title("Current Figma slots: single-box screening")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_json", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scan_outputs"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    config = dict(DEFAULTS)
    if args.config:
        config.update(
            json.loads(args.config.read_text(encoding="utf-8"))
        )

    raw = json.loads(args.scene_json.read_text(encoding="utf-8"))
    scene_model = normalise_scene_model(
        raw,
        placement_step=float(config["scan_step_m"]),
        path_grid_step=float(config["path_grid_m"]),
    )
    scene = scene_model.to_scanner_dict()

    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    scanner = Scanner(scene, config)
    scan_df = scanner.scan_all()
    existing_df = scanner.evaluate_existing_slots()
    pairs_df = recommend_pairs(scan_df, config)

    scan_df.to_csv(output / "all_candidate_positions.csv", index=False)
    existing_df.to_csv(
        output / "existing_slots_evaluation.csv", index=False
    )
    pairs_df.to_csv(output / "recommended_pairs.csv", index=False)

    serialisable_scene = {
        **scene,
        "room": list(scene["room"]),
        "obstacles": [list(r) for r in scene["obstacles"]],
        "boxes": [list(r) for r in scene["boxes"]],
        "box_size": list(scene["box_size"]),
        "pickup_bbox": list(scene["pickup_bbox"]),
        "pickup_centre": list(scene["pickup_centre"]),
        "entrance": list(scene["entrance"]),
        "exits": [list(r) for r in scene["exits"]],
        "existing_slots": [list(r) for r in scene["existing_slots"]],
        "source_offset_m": list(scene["source_offset_m"]),
        "config": config,
    }
    (output / "normalised_scene.json").write_text(
        json.dumps(serialisable_scene, indent=2),
        encoding="utf-8",
    )

    save_category_map(
        scan_df,
        scene,
        output / "candidate_category_map.png",
    )
    save_robot_cost_map(
        scan_df,
        scene,
        output / "robot_cost_map.png",
    )
    save_existing_slots_map(
        existing_df,
        scene,
        output / "existing_slots_map.png",
    )

    summary = {
        "source_scene": scene["source_scene_id"],
        "topology": scene["topology"],
        "room_size_m": [scene["room"][2], scene["room"][3]],
        "box_size_m": list(scene["box_size"]),
        "candidate_positions_evaluated": int(len(scan_df)),
        "category_counts": {
            key: int(value)
            for key, value in scan_df["category"].value_counts().items()
        },
        "existing_slots": int(len(existing_df)),
        "existing_slot_category_counts": {
            key: int(value)
            for key, value in existing_df["category"].value_counts().items()
        },
        "recommended_pairs": int(len(pairs_df)),
        "important_scope_note": (
            "This is a single-box geometry screener using circular body-clearance "
            "approximations. It is not the final five-box experiment."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
