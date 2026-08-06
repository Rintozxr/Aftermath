"""Combine matched scene-level counterfactual summaries across topologies.

This script reports observations from bounded search.  Missing safe states remain
missing; they are not interpreted as evidence that no safe state exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Mapping, Sequence


CSV_NAME = "topology_summary.csv"
JSON_NAME = "topology_summary.json"

REQUIRED_FIELDS = (
    "scene_id",
    "topology",
    "robot_cost_reference_m",
    "baseline_total_charged_cost_m",
    "baseline_externality_category",
    "best_observed_total_charged_cost_m",
    "best_observed_cost_ratio",
    "best_observed_externality_category",
    "lexicographic_best_observed_total_charged_cost_m",
    "lexicographic_best_observed_cost_ratio",
    "lexicographic_best_observed_externality_category",
    "baseline_externally_dominated",
    "tradeoff_counterfactual_found",
    "unreachable_route_reduction_observed",
    "additional_severe_route_burden",
    "avoidable_unreachable_route_count",
    "avoidable_independent_action_loss_count",
    "avoidable_serious_route_burden_count",
    "independent_access_counterfactual_found",
    "minimum_observed_all_reachable_cost_m",
    "minimum_observed_all_reachable_cost_ratio",
    "safe_counterfactual_found",
    "minimum_observed_safe_cost_m",
    "minimum_observed_safe_cost_ratio",
)

OUTPUT_FIELDS = (
    "scene_id",
    "topology",
    "robot_cost_reference_m",
    "baseline_total_charged_cost_m",
    "baseline_externality_category",
    "best_observed_total_charged_cost_m",
    "best_observed_cost_ratio",
    "best_observed_externality_category",
    "lexicographic_best_observed_total_charged_cost_m",
    "lexicographic_best_observed_cost_ratio",
    "lexicographic_best_observed_externality_category",
    "baseline_externally_dominated",
    "tradeoff_counterfactual_found",
    "unreachable_route_reduction_observed",
    "additional_severe_route_burden",
    "avoidable_unreachable_route_count",
    "avoidable_independent_action_loss_count",
    "avoidable_serious_route_burden_count",
    "independent_access_counterfactual_found",
    "minimum_observed_all_reachable_cost_m",
    "minimum_observed_all_reachable_cost_ratio",
    "safe_counterfactual_found",
    "minimum_observed_safe_cost_m",
    "minimum_observed_safe_cost_ratio",
    "minimum_observed_safe_cost_premium_m",
    "minimum_observed_safe_cost_premium_fraction",
)


def _required_text(row: Mapping[str, str], field: str, source: Path) -> str:
    value = row.get(field, "").strip()
    if not value:
        raise ValueError(f"Missing required value {field!r} in {source}")
    return value


def _float_value(
    row: Mapping[str, str],
    field: str,
    source: Path,
    *,
    optional: bool = False,
) -> float | None:
    text = row.get(field, "").strip()
    if not text and optional:
        return None
    if not text:
        raise ValueError(f"Missing required value {field!r} in {source}")
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(
            f"Invalid numeric value for {field!r} in {source}: {text!r}"
        ) from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value for {field!r} in {source}: {text!r}")
    return value


def _int_value(row: Mapping[str, str], field: str, source: Path) -> int:
    value = _float_value(row, field, source)
    assert value is not None
    integer = int(value)
    if value != integer or integer < 0:
        raise ValueError(
            f"Expected a non-negative integer for {field!r} in {source}: {value}"
        )
    return integer


def _bool_value(row: Mapping[str, str], field: str, source: Path) -> bool:
    text = row.get(field, "").strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"Invalid boolean value for {field!r} in {source}: {text!r}")


def _read_single_row(path: str | Path) -> dict[str, str]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {source}")
        missing = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing columns in {source}: {', '.join(missing)}")
        rows = list(reader)
    if len(rows) != 1:
        raise ValueError(
            f"Expected exactly one scene summary row in {source}; found {len(rows)}"
        )
    return rows[0]


def summarise_counterfactual_files(
    input_paths: Sequence[str | Path],
) -> list[dict[str, object]]:
    """Load one summary per scene and derive observed safe-cost premiums."""

    if not input_paths:
        raise ValueError("At least one counterfactual summary CSV is required")
    summaries: list[dict[str, object]] = []
    seen_scene_ids: set[str] = set()
    for input_path in input_paths:
        source = Path(input_path)
        raw = _read_single_row(source)
        scene_id = _required_text(raw, "scene_id", source)
        if scene_id in seen_scene_ids:
            raise ValueError(f"Duplicate scene_id {scene_id!r}: {source}")
        seen_scene_ids.add(scene_id)

        reference = _float_value(raw, "robot_cost_reference_m", source)
        safe_found = _bool_value(raw, "safe_counterfactual_found", source)
        safe_cost = _float_value(
            raw, "minimum_observed_safe_cost_m", source, optional=True
        )
        safe_ratio = _float_value(
            raw, "minimum_observed_safe_cost_ratio", source, optional=True
        )
        if safe_found != (safe_cost is not None and safe_ratio is not None):
            raise ValueError(
                "safe_counterfactual_found is inconsistent with observed safe "
                f"cost fields in {source}"
            )
        assert reference is not None
        premium_m = None if safe_cost is None else safe_cost - reference
        premium_fraction = None if safe_ratio is None else safe_ratio - 1.0

        best_cost = _float_value(
            raw, "best_observed_total_charged_cost_m", source
        )
        best_ratio = _float_value(raw, "best_observed_cost_ratio", source)
        best_category = _required_text(
            raw, "best_observed_externality_category", source
        )
        lexicographic_best_cost = _float_value(
            raw,
            "lexicographic_best_observed_total_charged_cost_m",
            source,
        )
        lexicographic_best_ratio = _float_value(
            raw,
            "lexicographic_best_observed_cost_ratio",
            source,
        )
        lexicographic_best_category = _required_text(
            raw,
            "lexicographic_best_observed_externality_category",
            source,
        )
        assert best_cost is not None
        assert best_ratio is not None
        assert lexicographic_best_cost is not None
        assert lexicographic_best_ratio is not None
        if not math.isclose(
            best_cost,
            lexicographic_best_cost,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Legacy best_observed cost disagrees with the explicit "
                f"lexicographic best in {source}"
            )
        if not math.isclose(
            best_ratio,
            lexicographic_best_ratio,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Legacy best_observed ratio disagrees with the explicit "
                f"lexicographic best in {source}"
            )
        if best_category != lexicographic_best_category:
            raise ValueError(
                "Legacy best_observed category disagrees with the explicit "
                f"lexicographic best in {source}"
            )

        route_reduction = _int_value(
            raw, "unreachable_route_reduction_observed", source
        )
        legacy_route_reduction = _int_value(
            raw, "avoidable_unreachable_route_count", source
        )
        if route_reduction != legacy_route_reduction:
            raise ValueError(
                "Legacy avoidable_unreachable_route_count disagrees with "
                f"unreachable_route_reduction_observed in {source}"
            )

        summaries.append(
            {
                "scene_id": scene_id,
                "topology": _required_text(raw, "topology", source),
                "robot_cost_reference_m": reference,
                "baseline_total_charged_cost_m": _float_value(
                    raw, "baseline_total_charged_cost_m", source
                ),
                "baseline_externality_category": _required_text(
                    raw, "baseline_externality_category", source
                ),
                "best_observed_total_charged_cost_m": best_cost,
                "best_observed_cost_ratio": best_ratio,
                "best_observed_externality_category": best_category,
                "lexicographic_best_observed_total_charged_cost_m": (
                    lexicographic_best_cost
                ),
                "lexicographic_best_observed_cost_ratio": (
                    lexicographic_best_ratio
                ),
                "lexicographic_best_observed_externality_category": (
                    lexicographic_best_category
                ),
                "baseline_externally_dominated": _bool_value(
                    raw, "baseline_externally_dominated", source
                ),
                "tradeoff_counterfactual_found": _bool_value(
                    raw, "tradeoff_counterfactual_found", source
                ),
                "unreachable_route_reduction_observed": route_reduction,
                "additional_severe_route_burden": _int_value(
                    raw, "additional_severe_route_burden", source
                ),
                "avoidable_unreachable_route_count": (
                    legacy_route_reduction
                ),
                "avoidable_independent_action_loss_count": _int_value(
                    raw, "avoidable_independent_action_loss_count", source
                ),
                "avoidable_serious_route_burden_count": _int_value(
                    raw, "avoidable_serious_route_burden_count", source
                ),
                "independent_access_counterfactual_found": _bool_value(
                    raw, "independent_access_counterfactual_found", source
                ),
                "minimum_observed_all_reachable_cost_m": _float_value(
                    raw,
                    "minimum_observed_all_reachable_cost_m",
                    source,
                    optional=True,
                ),
                "minimum_observed_all_reachable_cost_ratio": _float_value(
                    raw,
                    "minimum_observed_all_reachable_cost_ratio",
                    source,
                    optional=True,
                ),
                "safe_counterfactual_found": safe_found,
                "minimum_observed_safe_cost_m": safe_cost,
                "minimum_observed_safe_cost_ratio": safe_ratio,
                "minimum_observed_safe_cost_premium_m": premium_m,
                "minimum_observed_safe_cost_premium_fraction": premium_fraction,
            }
        )
    return sorted(summaries, key=lambda row: (str(row["topology"]), str(row["scene_id"])))


def save_topology_summary(
    input_paths: Sequence[str | Path], output_dir: str | Path
) -> tuple[Path, Path]:
    """Write a flat CSV and metadata-bearing JSON summary."""

    rows = summarise_counterfactual_files(input_paths)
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
                "summary_type": "cross_topology_bounded_search_observations",
                "scene_count": len(rows),
                "scope_note": (
                    "Results are observations from bounded search; missing safe "
                    "states do not establish that no safe state exists. "
                    "Lexicographic improvement, componentwise externality "
                    "dominance, and trade-off counterfactuals are reported "
                    "separately."
                ),
                "scenes": rows,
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
        description="Combine matched scene counterfactual summaries by topology."
    )
    parser.add_argument(
        "counterfactual_csvs",
        nargs="+",
        type=Path,
        help="One-row human_aware_counterfactual_summary.csv files.",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Output directory."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        csv_path, json_path = save_topology_summary(
            args.counterfactual_csvs, args.output
        )
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "scene_count": payload["scene_count"],
                "csv": str(csv_path),
                "json": str(json_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())