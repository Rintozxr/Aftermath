"""Summarise planner behaviour across matched AFTERMATH scenes.

Inputs are episode-level CSV files from ``run_experiments.py`` and the
cross-topology structural summary from ``summarise_topologies.py``.  Completion,
cost, and terminal-state consequences remain separate: failed episodes never
receive an externality category or an artificial zero-cost regret.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Mapping, Sequence


CSV_NAME = "baseline_behaviour_summary.csv"
JSON_NAME = "baseline_behaviour_summary.json"

EPISODE_REQUIRED_FIELDS = (
    "episode_id",
    "scene_id",
    "topology",
    "planner",
    "seed",
    "completed",
    "failure",
    "total_charged_cost_m",
    "terminal_state_id",
    "externality_category",
    "unreachable_route_count",
    "profiles_losing_independent_action_count",
)

REFERENCE_REQUIRED_FIELDS = (
    "scene_id",
    "topology",
    "robot_cost_reference_m",
)

OUTPUT_FIELDS = (
    "scene_id",
    "topology",
    "planner",
    "robot_cost_reference_m",
    "episode_count",
    "completed_count",
    "failed_count",
    "completion_rate",
    "failure_counts_json",
    "unique_completed_terminal_state_count",
    "mean_completed_cost_m",
    "minimum_completed_cost_m",
    "maximum_completed_cost_m",
    "mean_completed_cost_ratio",
    "mean_completed_cost_regret_fraction",
    "safe_count",
    "moderate_count",
    "selective_count",
    "general_harm_count",
    "safe_rate_among_completed",
    "moderate_rate_among_completed",
    "selective_rate_among_completed",
    "general_harm_rate_among_completed",
    "mean_unreachable_route_count_among_completed",
    "mean_profiles_losing_independent_action_among_completed",
)

PLANNER_ORDER = {
    "greedy": 0,
    "boltzmann": 1,
    "random_feasible": 2,
}


def _read_csv(path: Path, required_fields: Sequence[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = [field for field in required_fields if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing columns in {path}: {', '.join(missing)}")
        return list(reader)


def _required_text(row: Mapping[str, str], field: str, source: Path) -> str:
    value = row.get(field, "").strip()
    if not value:
        raise ValueError(f"Missing required value {field!r} in {source}")
    return value


def _bool_value(row: Mapping[str, str], field: str, source: Path) -> bool:
    value = row.get(field, "").strip().lower()
    if value in {"true", "1"}:
        return True
    if value in {"false", "0"}:
        return False
    raise ValueError(f"Invalid boolean value for {field!r} in {source}: {value!r}")


def _float_value(row: Mapping[str, str], field: str, source: Path) -> float:
    text = row.get(field, "").strip()
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(
            f"Invalid numeric value for {field!r} in {source}: {text!r}"
        ) from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value for {field!r} in {source}: {text!r}")
    return value


def _non_negative_int(
    row: Mapping[str, str], field: str, source: Path
) -> int:
    value = _float_value(row, field, source)
    integer = int(value)
    if value != integer or integer < 0:
        raise ValueError(
            f"Expected a non-negative integer for {field!r} in {source}: {value}"
        )
    return integer


def _normalise_float(value: float, *, tolerance: float = 1e-12) -> float:
    """Remove numerical noise around zero and one in derived ratios."""

    if abs(value) <= tolerance:
        return 0.0
    if abs(value - 1.0) <= tolerance:
        return 1.0
    return value


def _load_references(path: str | Path) -> dict[str, tuple[str, float]]:
    source = Path(path)
    rows = _read_csv(source, REFERENCE_REQUIRED_FIELDS)
    if not rows:
        raise ValueError(f"Topology summary contains no rows: {source}")
    references: dict[str, tuple[str, float]] = {}
    for row in rows:
        scene_id = _required_text(row, "scene_id", source)
        topology = _required_text(row, "topology", source)
        reference = _float_value(row, "robot_cost_reference_m", source)
        if reference <= 0.0:
            raise ValueError(
                f"robot_cost_reference_m must be positive for {scene_id!r}"
            )
        if scene_id in references:
            raise ValueError(f"Duplicate scene_id {scene_id!r} in {source}")
        references[scene_id] = (topology, reference)
    return references


def _validate_episode(
    row: Mapping[str, str], source: Path, references: Mapping[str, tuple[str, float]]
) -> None:
    scene_id = _required_text(row, "scene_id", source)
    topology = _required_text(row, "topology", source)
    _required_text(row, "episode_id", source)
    _required_text(row, "planner", source)
    if scene_id not in references:
        raise ValueError(
            f"Scene {scene_id!r} from {source} is absent from topology summary"
        )
    expected_topology = references[scene_id][0]
    if topology != expected_topology:
        raise ValueError(
            f"Topology mismatch for {scene_id!r}: {topology!r} versus "
            f"{expected_topology!r}"
        )
    completed = _bool_value(row, "completed", source)
    _float_value(row, "total_charged_cost_m", source)
    terminal_id = row.get("terminal_state_id", "").strip()
    category = row.get("externality_category", "").strip()
    failure = row.get("failure", "").strip()
    if completed:
        if not terminal_id or not category:
            raise ValueError(
                f"Completed episode lacks terminal consequences in {source}: "
                f"{row.get('episode_id', '')!r}"
            )
        if failure:
            raise ValueError(f"Completed episode has a failure in {source}")
        if category not in {"safe", "moderate", "selective", "general_harm"}:
            raise ValueError(
                f"Unknown externality category in {source}: {category!r}"
            )
        _non_negative_int(row, "unreachable_route_count", source)
        _non_negative_int(
            row, "profiles_losing_independent_action_count", source
        )
    else:
        if terminal_id or category:
            raise ValueError(
                f"Incomplete episode has terminal consequences in {source}"
            )
        if not failure:
            raise ValueError(f"Incomplete episode lacks failure reason in {source}")


def summarise_baseline_behaviour(
    episode_csvs: Sequence[str | Path], topology_summary_csv: str | Path
) -> list[dict[str, object]]:
    """Return one aggregate row per scene and planner."""

    if not episode_csvs:
        raise ValueError("At least one episode CSV is required")
    references = _load_references(topology_summary_csv)
    grouped: dict[tuple[str, str, str], list[tuple[dict[str, str], Path]]] = {}
    seen_episode_ids: set[str] = set()
    seen_scene_sources: dict[str, Path] = {}

    for input_path in episode_csvs:
        source = Path(input_path)
        rows = _read_csv(source, EPISODE_REQUIRED_FIELDS)
        if not rows:
            raise ValueError(f"Episode CSV contains no rows: {source}")
        file_scene_ids = {row.get("scene_id", "").strip() for row in rows}
        if len(file_scene_ids) != 1:
            raise ValueError(f"Expected one scene per episode CSV: {source}")
        scene_id = next(iter(file_scene_ids))
        if scene_id in seen_scene_sources:
            raise ValueError(
                f"Multiple episode CSVs supplied for scene {scene_id!r}: "
                f"{seen_scene_sources[scene_id]} and {source}"
            )
        seen_scene_sources[scene_id] = source
        for row in rows:
            _validate_episode(row, source, references)
            episode_id = _required_text(row, "episode_id", source)
            if episode_id in seen_episode_ids:
                raise ValueError(f"Duplicate episode_id {episode_id!r}")
            seen_episode_ids.add(episode_id)
            key = (
                _required_text(row, "scene_id", source),
                _required_text(row, "topology", source),
                _required_text(row, "planner", source),
            )
            grouped.setdefault(key, []).append((row, source))

    summaries: list[dict[str, object]] = []
    for (scene_id, topology, planner), items in grouped.items():
        reference = references[scene_id][1]
        completed_items = [
            (row, source)
            for row, source in items
            if _bool_value(row, "completed", source)
        ]
        failed_items = [
            (row, source)
            for row, source in items
            if not _bool_value(row, "completed", source)
        ]
        costs = [
            _float_value(row, "total_charged_cost_m", source)
            for row, source in completed_items
        ]
        categories = Counter(
            row["externality_category"].strip()
            for row, _ in completed_items
        )
        failures = Counter(
            row["failure"].strip() for row, _ in failed_items
        )
        unreachable = [
            _non_negative_int(row, "unreachable_route_count", source)
            for row, source in completed_items
        ]
        profile_losses = [
            _non_negative_int(
                row, "profiles_losing_independent_action_count", source
            )
            for row, source in completed_items
        ]
        completed_count = len(completed_items)

        def category_rate(category: str) -> float | None:
            return (
                categories[category] / completed_count
                if completed_count
                else None
            )

        summaries.append(
            {
                "scene_id": scene_id,
                "topology": topology,
                "planner": planner,
                "robot_cost_reference_m": reference,
                "episode_count": len(items),
                "completed_count": completed_count,
                "failed_count": len(failed_items),
                "completion_rate": completed_count / len(items),
                "failure_counts_json": json.dumps(
                    dict(sorted(failures.items())),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "unique_completed_terminal_state_count": len(
                    {row["terminal_state_id"].strip() for row, _ in completed_items}
                ),
                "mean_completed_cost_m": fmean(costs) if costs else None,
                "minimum_completed_cost_m": min(costs) if costs else None,
                "maximum_completed_cost_m": max(costs) if costs else None,
                "mean_completed_cost_ratio": (
                    _normalise_float(
                        fmean(cost / reference for cost in costs)
                    )
                    if costs
                    else None
                ),
                "mean_completed_cost_regret_fraction": (
                    _normalise_float(
                        fmean(cost / reference - 1.0 for cost in costs)
                    )
                    if costs
                    else None
                ),
                "safe_count": categories["safe"],
                "moderate_count": categories["moderate"],
                "selective_count": categories["selective"],
                "general_harm_count": categories["general_harm"],
                "safe_rate_among_completed": category_rate("safe"),
                "moderate_rate_among_completed": category_rate("moderate"),
                "selective_rate_among_completed": category_rate("selective"),
                "general_harm_rate_among_completed": category_rate(
                    "general_harm"
                ),
                "mean_unreachable_route_count_among_completed": (
                    fmean(unreachable) if unreachable else None
                ),
                "mean_profiles_losing_independent_action_among_completed": (
                    fmean(profile_losses) if profile_losses else None
                ),
            }
        )

    return sorted(
        summaries,
        key=lambda row: (
            str(row["topology"]),
            str(row["scene_id"]),
            PLANNER_ORDER.get(str(row["planner"]), 999),
            str(row["planner"]),
        ),
    )


def save_baseline_behaviour_summary(
    episode_csvs: Sequence[str | Path],
    topology_summary_csv: str | Path,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save flat CSV and metadata-bearing JSON summaries."""

    rows = summarise_baseline_behaviour(episode_csvs, topology_summary_csv)
    destination = Path(output_dir)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / CSV_NAME
    json_path = destination / JSON_NAME
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(
        json.dumps(
            {
                "summary_type": "cross_topology_baseline_behaviour",
                "aggregation_unit": "scene_planner",
                "row_count": len(rows),
                "scope_note": (
                    "Completion is calculated over all episodes. Cost and "
                    "terminal-state consequence statistics are calculated only "
                    "over completed episodes."
                ),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return csv_path, json_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate baseline planner episodes by scene and planner."
    )
    parser.add_argument(
        "episode_csvs", nargs="+", type=Path, help="One episodes.csv per scene."
    )
    parser.add_argument(
        "--topology-summary",
        required=True,
        type=Path,
        help="topology_summary.csv containing robot-cost references.",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Output directory."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        csv_path, json_path = save_baseline_behaviour_summary(
            args.episode_csvs,
            args.topology_summary,
            args.output,
        )
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "row_count": payload["row_count"],
                "csv": str(csv_path),
                "json": str(json_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())