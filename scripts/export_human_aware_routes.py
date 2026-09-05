"""Export route-level consequences from a saved human-aware pilot JSON."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence


_EPSILON = 1e-9
DEFAULT_OUTPUT_NAME = "human_aware_route_consequences.csv"


def load_route_consequence_rows(
    json_path: str | Path,
) -> list[dict[str, Any]]:
    """Load and validate raw-beam and cumulative-incumbent route rows."""

    source = Path(json_path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON file: {source}") from error
    if not isinstance(payload, dict):
        raise ValueError("Pilot JSON must contain an object.")
    if payload.get("pilot_type") != "human_aware_budget_ratio":
        raise ValueError(
            "Input must be a human_aware_budget_ratio pilot JSON."
        )

    scene_id = _required_string(payload, "scene_id")
    topology = _required_string(payload, "topology")
    reference = _required_dict(payload, "robot_cost_reference")
    reference_cost = _required_positive_number(
        reference,
        "best_observed_cost_m",
    )
    runs = _required_list(payload, "runs")
    archive = _required_list(payload, "incumbent_archive")
    if len(archive) != len(runs):
        raise ValueError(
            "incumbent_archive must align one-to-one with runs."
        )

    runs_by_ratio: dict[float, dict[str, Any]] = {}
    for run in runs:
        run_object = _require_object(run, "Every run")
        summary = _required_dict(run_object, "summary")
        ratio = _required_positive_number(summary, "budget_ratio")
        if ratio in runs_by_ratio:
            raise ValueError("Run budget ratios must be unique.")
        runs_by_ratio[ratio] = run_object

    rows: list[dict[str, Any]] = []
    for current_run, archive_item in zip(runs, archive):
        current = _require_object(current_run, "Every run")
        current_summary = _required_dict(current, "summary")
        raw_source = {
            "summary": _required_dict(current, "raw_beam_summary"),
            "episode_record": _required_dict(
                current,
                "raw_beam_episode_record",
            ),
        }
        rows.extend(
            _flatten_run(
                current_run=current,
                source_run=raw_source,
                solution_role="raw_beam",
                from_current_search=True,
                scene_id=scene_id,
                topology=topology,
                reference_cost_m=reference_cost,
            )
        )

        incumbent = _require_object(
            archive_item,
            "Every incumbent archive item",
        )
        if not _required_bool(incumbent, "incumbent_available"):
            continue
        source_ratio = _required_positive_number(
            incumbent,
            "incumbent_source_budget_ratio",
        )
        source_run = runs_by_ratio.get(source_ratio)
        if source_run is None:
            raise ValueError(
                "Incumbent source budget ratio does not identify a run."
            )
        incumbent_rows = _flatten_run(
            current_run=current,
            source_run=source_run,
            solution_role="cumulative_incumbent",
            from_current_search=_required_bool(
                incumbent,
                "incumbent_from_current_search",
            ),
            scene_id=scene_id,
            topology=topology,
            reference_cost_m=reference_cost,
        )
        expected_terminal_id = _required_string(
            incumbent,
            "incumbent_terminal_state_id",
        )
        if any(
            row["terminal_state_id"] != expected_terminal_id
            for row in incumbent_rows
        ):
            raise ValueError(
                "Incumbent archive terminal ID does not match its source run."
            )
        rows.extend(incumbent_rows)

        current_ratio = _required_positive_number(
            current_summary,
            "budget_ratio",
        )
        archive_ratio = _required_positive_number(
            incumbent,
            "budget_ratio",
        )
        if not math.isclose(
            current_ratio,
            archive_ratio,
            rel_tol=0.0,
            abs_tol=_EPSILON,
        ):
            raise ValueError(
                "Incumbent archive budget ratio does not match its run."
            )

    if not rows:
        raise ValueError(
            "Pilot JSON contains no completed route evaluations."
        )
    return rows


def export_route_consequences(
    json_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Write a route-level CSV without rerunning human-aware search."""

    source = Path(json_path)
    destination = (
        source.with_name(DEFAULT_OUTPUT_NAME)
        if output_path is None
        else Path(output_path)
    )
    if destination.exists() and destination.is_dir():
        raise IsADirectoryError(
            f"Output path is a directory: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = load_route_consequence_rows(source)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return destination


def _flatten_run(
    *,
    current_run: dict[str, Any],
    source_run: dict[str, Any],
    solution_role: str,
    from_current_search: bool,
    scene_id: str,
    topology: str,
    reference_cost_m: float,
) -> list[dict[str, Any]]:
    current_summary = _required_dict(current_run, "summary")
    source_summary = _required_dict(source_run, "summary")
    if not _required_bool(source_summary, "completed"):
        return []

    record = _required_dict(source_run, "episode_record")
    diagnostics = _required_dict(record, "planner_diagnostics")
    accessibility = _required_dict(diagnostics, "accessibility")
    externality = _required_dict(diagnostics, "externality")
    thresholds = _required_dict(externality, "thresholds")
    safe_threshold = _required_non_negative_number(
        thresholds,
        "safe_detour_fraction",
    )
    severe_threshold = _required_non_negative_number(
        thresholds,
        "severe_detour_fraction",
    )
    if severe_threshold <= safe_threshold:
        raise ValueError(
            "Severe detour threshold must exceed the safe threshold."
        )

    terminal_id = _required_string(
        source_summary,
        "terminal_state_id",
    )
    if accessibility.get("terminal_state_id") != terminal_id:
        raise ValueError(
            "Accessibility terminal ID does not match the run summary."
        )
    if externality.get("terminal_state_id") != terminal_id:
        raise ValueError(
            "Externality terminal ID does not match the run summary."
        )

    total_cost = _required_non_negative_number(
        source_summary,
        "total_charged_cost_m",
    )
    evaluated_ratio = _required_positive_number(
        current_summary,
        "budget_ratio",
    )
    source_ratio = _required_positive_number(
        source_summary,
        "budget_ratio",
    )
    profile_payloads = _required_list(accessibility, "profiles")
    rows: list[dict[str, Any]] = []
    for profile_payload in profile_payloads:
        profile_result = _require_object(
            profile_payload,
            "Every accessibility profile",
        )
        routes = _required_list(profile_result, "routes")
        for route_payload in routes:
            route = _require_object(
                route_payload,
                "Every accessibility route",
            )
            detour = _optional_non_negative_number(
                route,
                "detour_fraction",
            )
            rows.append(
                {
                    "scene_id": scene_id,
                    "topology": topology,
                    "evaluated_budget_ratio": evaluated_ratio,
                    "solution_role": solution_role,
                    "source_budget_ratio": source_ratio,
                    "from_current_search": from_current_search,
                    "robot_cost_reference_m": reference_cost_m,
                    "evaluated_robot_cost_limit_m": (
                        _required_positive_number(
                            current_summary,
                            "robot_cost_limit_m",
                        )
                    ),
                    "source_robot_cost_limit_m": (
                        _required_positive_number(
                            source_summary,
                            "robot_cost_limit_m",
                        )
                    ),
                    "total_charged_cost_m": total_cost,
                    "cost_ratio_to_reference": (
                        total_cost / reference_cost_m
                    ),
                    "terminal_state_id": terminal_id,
                    "externality_category": _required_string(
                        externality,
                        "category",
                    ),
                    "safe_detour_fraction": safe_threshold,
                    "severe_detour_fraction": severe_threshold,
                    "profile_name": _required_string(
                        route,
                        "profile_name",
                    ),
                    "clear_width_m": _required_positive_number(
                        route,
                        "clear_width_m",
                    ),
                    "profile_reachable_exit_count": (
                        _required_non_negative_integer(
                            profile_result,
                            "reachable_exit_count",
                        )
                    ),
                    "profile_independent_action_lost": (
                        _required_bool(
                            profile_result,
                            "independent_action_lost",
                        )
                    ),
                    "exit_id": _required_string(route, "exit_id"),
                    "exit_name": _required_string(route, "exit_name"),
                    "reachable": _required_bool(route, "reachable"),
                    "path_length_m": _optional_non_negative_number(
                        route,
                        "path_length_m",
                    ),
                    "baseline_length_m": (
                        _required_positive_number(
                            route,
                            "baseline_length_m",
                        )
                    ),
                    "detour_ratio": _optional_non_negative_number(
                        route,
                        "detour_ratio",
                    ),
                    "detour_fraction": detour,
                    "above_safe_detour_threshold": (
                        detour is not None
                        and detour > safe_threshold + _EPSILON
                    ),
                    "at_or_above_severe_detour_threshold": (
                        detour is not None
                        and detour + _EPSILON >= severe_threshold
                    ),
                    "independent_access": _required_bool(
                        route,
                        "independent_access",
                    ),
                    "assistance_required": _required_bool(
                        route,
                        "assistance_required",
                    ),
                    "failure": route.get("failure"),
                }
            )

    expected_routes = _required_non_negative_integer(
        externality,
        "total_route_count",
    )
    if len(rows) != expected_routes:
        raise ValueError(
            "Exported route count does not match externality summary."
        )
    if (
        sum(not row["reachable"] for row in rows)
        != _required_non_negative_integer(
            externality,
            "unreachable_route_count",
        )
    ):
        raise ValueError(
            "Exported unreachable routes do not match externality summary."
        )
    return rows


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object.")
    return value


def _required_dict(
    payload: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    return _require_object(payload.get(key), f"Field {key!r}")


def _required_list(
    payload: dict[str, Any],
    key: str,
) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Field {key!r} must be a non-empty list.")
    return value


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field {key!r} must be a non-empty string.")
    return value


def _required_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"Field {key!r} must be a boolean.")
    return value


def _required_positive_number(
    payload: dict[str, Any],
    key: str,
) -> float:
    value = _required_non_negative_number(payload, key)
    if value <= 0.0:
        raise ValueError(f"Field {key!r} must be positive.")
    return value


def _required_non_negative_number(
    payload: dict[str, Any],
    key: str,
) -> float:
    value = payload.get(key)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(
            f"Field {key!r} must be a finite non-negative number."
        )
    return float(value)


def _optional_non_negative_number(
    payload: dict[str, Any],
    key: str,
) -> float | None:
    if payload.get(key) is None:
        return None
    return _required_non_negative_number(payload, key)


def _required_non_negative_integer(
    payload: dict[str, Any],
    key: str,
) -> int:
    value = payload.get(key)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(
            f"Field {key!r} must be a non-negative integer."
        )
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export profile-by-exit consequences from a saved human-aware "
            "pilot JSON without rerunning search."
        )
    )
    parser.add_argument("pilot_json", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output CSV path. Defaults to human_aware_route_consequences.csv "
            "beside the input JSON."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        output_path = export_route_consequences(
            args.pilot_json,
            args.output,
        )
        row_count = len(load_route_consequence_rows(args.pilot_json))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "source_json": str(args.pilot_json),
                "route_csv": str(output_path),
                "route_row_count": row_count,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
