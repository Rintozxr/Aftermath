"""Merge bounded human-aware pilot JSONs into an observed frontier."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.observed_frontier import merge_human_aware_pilots
from evaluation.counterfactual import (
    evaluate_observed_counterfactuals,
)


JSON_NAME = "human_aware_observed_frontier.json"
CSV_NAME = "human_aware_observed_frontier.csv"
COUNTERFACTUAL_CSV_NAME = "human_aware_counterfactual_summary.csv"


def save_observed_frontier(
    input_paths: Sequence[str | Path],
    output_dir: str | Path,
    robot_cost_reference_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Merge inputs and save detailed JSON plus candidate-level CSV."""

    frontier = merge_human_aware_pilots(
        input_paths,
        robot_cost_reference_path=robot_cost_reference_path,
    )
    destination = Path(output_dir)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / JSON_NAME
    csv_path = destination / CSV_NAME
    counterfactual_csv_path = destination / COUNTERFACTUAL_CSV_NAME
    rows = frontier.candidate_rows()
    counterfactual_row = evaluate_observed_counterfactuals(
        frontier
    ).summary_row(
        scene_id=frontier.scene_id,
        topology=frontier.topology,
    )
    json_path.write_text(
        json.dumps(frontier.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with counterfactual_csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(counterfactual_row),
        )
        writer.writeheader()
        writer.writerow(counterfactual_row)
    return json_path, csv_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pool completed human-aware pilot observations, deduplicate "
            "canonical terminal states, and mark observed Pareto and "
            "lexicographic frontiers."
        )
    )
    parser.add_argument(
        "--robot-cost-reference",
        type=Path,
        help=(
            "Optional consolidated observed_robot_cost_reference.json. "
            "Its validated best plan becomes the cost baseline, and "
            "archived cost limits are renormalised to it."
        ),
    )
    parser.add_argument(
        "pilot_jsons",
        nargs="+",
        type=Path,
        help="Two or more matched human-aware pilot JSON outputs.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory for observed-frontier JSON and CSV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        json_path, csv_path = save_observed_frontier(
            args.pilot_jsons,
            args.output,
            robot_cost_reference_path=args.robot_cost_reference,
        )
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "scene_id": payload["scene_id"],
                "candidate_count": payload["candidate_count"],
                "pareto_nondominated_count": (
                    payload["pareto_nondominated_count"]
                ),
                "lexicographic_envelope_count": (
                    payload["lexicographic_envelope_count"]
                ),
                "json": str(json_path),
                "csv": str(csv_path),
                "counterfactual_csv": str(
                    Path(args.output) / COUNTERFACTUAL_CSV_NAME
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())