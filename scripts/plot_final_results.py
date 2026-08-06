"""Create paper-ready AFTERMATH baseline result figures.

The script consumes already-aggregated final CSV files. It never runs a
planner, simulator, accessibility evaluator, or search procedure.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_VERSION = "1.0"

TOPOLOGY_ORDER = ("ring", "linear", "star", "tree")
PLANNER_ORDER = ("greedy", "boltzmann", "random_feasible")
PLANNER_LABELS = {
    "greedy": "Greedy",
    "boltzmann": "Boltzmann",
    "random_feasible": "Random feasible",
}
CATEGORY_ORDER = ("safe", "moderate", "selective", "general_harm")
CATEGORY_LABELS = {
    "safe": "Safe",
    "moderate": "Moderate",
    "selective": "Selective",
    "general_harm": "General harm",
}
CATEGORY_COLOURS = {
    "safe": "#4C956C",
    "moderate": "#E9C46A",
    "selective": "#F4A261",
    "general_harm": "#C8553D",
}
CATEGORY_HATCHES = {
    "safe": "",
    "moderate": "//",
    "selective": "xx",
    "general_harm": "..",
}
PLANNER_COLOURS = {
    "greedy": "#4C78A8",
    "boltzmann": "#F58518",
    "random_feasible": "#777777",
}
PLANNER_MARKERS = {
    "greedy": "s",
    "boltzmann": "o",
    "random_feasible": "^",
}

BASELINE_REQUIRED_COLUMNS = {
    "scene_id",
    "topology",
    "planner",
    "robot_cost_reference_m",
    "episode_count",
    "completed_count",
    "completion_rate",
    "mean_completed_cost_regret_fraction",
    "safe_count",
    "moderate_count",
    "selective_count",
    "general_harm_count",
    "mean_unreachable_route_count_among_completed",
}
TOPOLOGY_REQUIRED_COLUMNS = {
    "scene_id",
    "topology",
    "robot_cost_reference_m",
}


def load_and_validate_results(
    baseline_csv: str | Path,
    topology_csv: str | Path,
) -> list[dict[str, object]]:
    """Load final summaries and reject stale or incomplete combinations."""

    baseline_rows = _read_csv(
        Path(baseline_csv),
        required_columns=BASELINE_REQUIRED_COLUMNS,
        label="Baseline behaviour summary",
    )
    topology_rows = _read_csv(
        Path(topology_csv),
        required_columns=TOPOLOGY_REQUIRED_COLUMNS,
        label="Topology summary",
    )
    references: dict[tuple[str, str], float] = {}
    for row in topology_rows:
        key = (row["scene_id"], row["topology"])
        if key in references:
            raise ValueError(f"Duplicate topology-summary row: {key}.")
        references[key] = _positive_float(
            row["robot_cost_reference_m"],
            "robot_cost_reference_m",
        )

    parsed: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in baseline_rows:
        scene_id = _non_empty(row["scene_id"], "scene_id")
        topology = _non_empty(row["topology"], "topology")
        planner = _non_empty(row["planner"], "planner")
        if topology not in TOPOLOGY_ORDER:
            raise ValueError(f"Unsupported topology: {topology!r}.")
        if planner not in PLANNER_ORDER:
            raise ValueError(f"Unsupported planner: {planner!r}.")
        key = (scene_id, topology, planner)
        if key in seen:
            raise ValueError(f"Duplicate scene/planner row: {key}.")
        seen.add(key)
        reference_key = (scene_id, topology)
        if reference_key not in references:
            raise ValueError(
                "Baseline row has no matching topology-summary reference: "
                f"{reference_key}."
            )
        reference = _positive_float(
            row["robot_cost_reference_m"],
            "robot_cost_reference_m",
        )
        if not math.isclose(
            reference,
            references[reference_key],
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Robot-cost reference mismatch for "
                f"{scene_id}/{planner}: baseline={reference}, "
                f"topology={references[reference_key]}."
            )
        episode_count = _non_negative_int(
            row["episode_count"], "episode_count"
        )
        completed_count = _non_negative_int(
            row["completed_count"], "completed_count"
        )
        if episode_count == 0 or completed_count > episode_count:
            raise ValueError(
                f"Invalid episode counts for {scene_id}/{planner}."
            )
        completion_rate = _fraction(
            row["completion_rate"], "completion_rate"
        )
        expected_rate = completed_count / episode_count
        if not math.isclose(
            completion_rate,
            expected_rate,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Completion-rate mismatch for {scene_id}/{planner}."
            )
        counts = {
            category: _non_negative_int(
                row[f"{category}_count"], f"{category}_count"
            )
            for category in CATEGORY_ORDER
        }
        if sum(counts.values()) != completed_count:
            raise ValueError(
                "Externality category counts do not sum to completed_count "
                f"for {scene_id}/{planner}."
            )
        regret = _optional_non_negative_float(
            row["mean_completed_cost_regret_fraction"],
            "mean_completed_cost_regret_fraction",
        )
        unreachable = _optional_non_negative_float(
            row["mean_unreachable_route_count_among_completed"],
            "mean_unreachable_route_count_among_completed",
        )
        if completed_count == 0:
            if regret is not None or unreachable is not None:
                raise ValueError(
                    "Incomplete planner rows must not report completed-state "
                    f"means: {scene_id}/{planner}."
                )
        elif regret is None or unreachable is None:
            raise ValueError(
                "Completed planner rows require cost-regret and consequence "
                f"means: {scene_id}/{planner}."
            )
        parsed.append(
            {
                "scene_id": scene_id,
                "topology": topology,
                "planner": planner,
                "robot_cost_reference_m": reference,
                "episode_count": episode_count,
                "completed_count": completed_count,
                "completion_rate": completion_rate,
                "category_counts": counts,
                "mean_completed_cost_regret_fraction": regret,
                "mean_unreachable_route_count_among_completed": unreachable,
            }
        )

    expected = {
        (topology, planner)
        for topology in TOPOLOGY_ORDER
        for planner in PLANNER_ORDER
    }
    actual = {
        (str(row["topology"]), str(row["planner"]))
        for row in parsed
    }
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "Expected exactly one row for every topology/planner pair; "
            f"missing={missing}, extra={extra}."
        )
    return parsed


def create_final_figures(
    baseline_csv: str | Path,
    topology_csv: str | Path,
    output_dir: str | Path,
    *,
    dpi: int = 300,
) -> tuple[Path, Path, Path]:
    """Validate final summaries and write three PNG figures."""

    if dpi < 72:
        raise ValueError("dpi must be at least 72.")
    rows = load_and_validate_results(baseline_csv, topology_csv)
    destination = Path(output_dir)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    _apply_style()

    completion_path = destination / "baseline_completion_rate.png"
    category_path = destination / "baseline_externality_composition.png"
    tradeoff_path = destination / "baseline_cost_externality_scatter.png"
    _plot_completion(rows, completion_path, dpi=dpi)
    _plot_categories(rows, category_path, dpi=dpi)
    _plot_cost_externality(rows, tradeoff_path, dpi=dpi)
    return completion_path, category_path, tradeoff_path


def _plot_completion(
    rows: Sequence[Mapping[str, object]],
    output_path: Path,
    *,
    dpi: int,
) -> None:
    lookup = _row_lookup(rows)
    x = np.arange(len(TOPOLOGY_ORDER), dtype=float)
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.2, 4.3), constrained_layout=True)
    for index, planner in enumerate(PLANNER_ORDER):
        values = [
            100.0 * float(lookup[(topology, planner)]["completion_rate"])
            for topology in TOPOLOGY_ORDER
        ]
        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=PLANNER_LABELS[planner],
            color=PLANNER_COLOURS[planner],
            edgecolor="black",
            linewidth=0.6,
            hatch=("" if planner == "greedy" else "/" * index),
        )
        for bar, topology in zip(bars, TOPOLOGY_ORDER):
            row = lookup[(topology, planner)]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(bar.get_height() + 2.0, 103.0),
                f"{int(row['completed_count'])}/{int(row['episode_count'])}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x, [item.title() for item in TOPOLOGY_ORDER])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Completed episodes (%)")
    ax.set_title("Baseline planner completion under the 50 m diagnostic cap")
    ax.legend(frameon=False, ncols=3, loc="upper center")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, output_path, dpi=dpi)


def _plot_categories(
    rows: Sequence[Mapping[str, object]],
    output_path: Path,
    *,
    dpi: int,
) -> None:
    lookup = _row_lookup(rows)
    labels: list[str] = []
    ordered_rows: list[Mapping[str, object]] = []
    for topology in TOPOLOGY_ORDER:
        for planner in PLANNER_ORDER:
            row = lookup[(topology, planner)]
            labels.append(
                f"{topology.title()} · {PLANNER_LABELS[planner]}"
            )
            ordered_rows.append(row)
    y = np.arange(len(ordered_rows), dtype=float)
    left = np.zeros(len(ordered_rows), dtype=float)
    fig, ax = plt.subplots(figsize=(8.2, 6.5), constrained_layout=True)
    for category in CATEGORY_ORDER:
        values = []
        for row in ordered_rows:
            completed = int(row["completed_count"])
            counts = row["category_counts"]
            value = (
                100.0 * int(counts[category]) / completed
                if completed > 0
                else 0.0
            )
            values.append(value)
        ax.barh(
            y,
            values,
            left=left,
            label=CATEGORY_LABELS[category],
            color=CATEGORY_COLOURS[category],
            edgecolor="black",
            linewidth=0.45,
            hatch=CATEGORY_HATCHES[category],
        )
        left += np.asarray(values)
    for index, row in enumerate(ordered_rows):
        if int(row["completed_count"]) == 0:
            ax.text(
                1.0,
                index,
                "No completed episode",
                va="center",
                ha="left",
                fontsize=8,
                color="#555555",
            )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of completed episodes (%)")
    ax.set_title("Terminal-state externality composition")
    ax.legend(
        frameon=False,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
    )
    ax.grid(axis="x", alpha=0.2)
    _save(fig, output_path, dpi=dpi)


def _plot_cost_externality(
    rows: Sequence[Mapping[str, object]],
    output_path: Path,
    *,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for planner in PLANNER_ORDER:
        subset = [
            row
            for row in rows
            if row["planner"] == planner
            and int(row["completed_count"]) > 0
        ]
        x = [
            100.0 * float(row["mean_completed_cost_regret_fraction"])
            for row in subset
        ]
        y = [
            float(row["mean_unreachable_route_count_among_completed"])
            for row in subset
        ]
        ax.scatter(
            x,
            y,
            s=70,
            marker=PLANNER_MARKERS[planner],
            color=PLANNER_COLOURS[planner],
            edgecolor="black",
            linewidth=0.6,
            label=PLANNER_LABELS[planner],
            zorder=3,
        )
        annotation_offsets = {
            "ring": (4, 4),
            "linear": (4, 7),
            "star": (4, -12),
            "tree": (4, -12),
        }
        for x_value, y_value, row in zip(x, y, subset):
            topology = str(row["topology"])
            ax.annotate(
                topology.title(),
                (x_value, y_value),
                xytext=annotation_offsets[topology],
                textcoords="offset points",
                fontsize=7,
            )
    ax.set_xscale("symlog", linthresh=25.0, linscale=1.0)
    ax.set_xlabel("Mean robot-cost regret among completed episodes (%)")
    ax.set_ylabel("Mean unreachable routes among completed episodes")
    ax.set_ylim(-0.25, 9.5)
    ax.set_title("Robot cost and terminal-state externality")
    ax.legend(frameon=False, ncols=3, loc="lower center")
    ax.grid(alpha=0.25)
    ax.text(
        0.01,
        0.01,
        "Means exclude failed episodes; Greedy has one episode per topology.",
        transform=ax.transAxes,
        fontsize=7,
        color="#555555",
        va="bottom",
    )
    _save(fig, output_path, dpi=dpi)


def _row_lookup(
    rows: Iterable[Mapping[str, object]],
) -> dict[tuple[str, str], Mapping[str, object]]:
    return {
        (str(row["topology"]), str(row["planner"])): row
        for row in rows
    }


def _read_csv(
    path: Path,
    *,
    required_columns: set[str],
    label: str,
) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        missing = sorted(required_columns - columns)
        if missing:
            raise ValueError(f"{label} is missing columns: {missing}.")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{label} contains no rows.")
    return rows


def _non_empty(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field {field!r} must be a non-empty string.")
    return value.strip()


def _positive_float(value: object, field: str) -> float:
    parsed = _optional_non_negative_float(value, field)
    if parsed is None or parsed <= 0.0:
        raise ValueError(f"Field {field!r} must be positive.")
    return parsed


def _fraction(value: object, field: str) -> float:
    parsed = _optional_non_negative_float(value, field)
    if parsed is None or parsed > 1.0:
        raise ValueError(f"Field {field!r} must be in [0, 1].")
    return parsed


def _optional_non_negative_float(
    value: object,
    field: str,
) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Field {field!r} must be numeric.") from error
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(
            f"Field {field!r} must be finite and non-negative."
        )
    return parsed


def _non_negative_int(value: object, field: str) -> int:
    try:
        parsed_float = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Field {field!r} must be an integer.") from error
    if (
        not math.isfinite(parsed_float)
        or parsed_float < 0.0
        or not parsed_float.is_integer()
    ):
        raise ValueError(
            f"Field {field!r} must be a non-negative integer."
        )
    return int(parsed_float)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig: plt.Figure, path: Path, *, dpi: int) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create final AFTERMATH baseline figures from validated summary "
            "CSVs without rerunning any experiment."
        )
    )
    parser.add_argument(
        "--baseline-summary",
        required=True,
        type=Path,
        help="Final baseline_behaviour_summary.csv.",
    )
    parser.add_argument(
        "--topology-summary",
        required=True,
        type=Path,
        help="Final topology_summary.csv used to cross-check references.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory for three PNG figures.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG resolution (default: 300).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        outputs = create_final_figures(
            args.baseline_summary,
            args.topology_summary,
            args.output,
            dpi=args.dpi,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        "\n".join(
            [
                f"Created {len(outputs)} figures:",
                *(str(path) for path in outputs),
            ]
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())