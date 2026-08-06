"""Export post-hoc spatial features for observed frontier terminal states."""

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

from core.scene import load_scene
from evaluation.behaviour_features import BehaviourFeatureConfig
from evaluation.frontier_behaviour import (
    extract_frontier_behaviour_records,
    load_frontier_payload,
)


JSON_NAME = "human_aware_frontier_behaviour_features.json"
CANDIDATE_CSV_NAME = "human_aware_frontier_behaviour_features.csv"
EXIT_CSV_NAME = "human_aware_frontier_exit_distances.csv"


def save_frontier_behaviour(
    scene_json: str | Path,
    frontier_json: str | Path,
    output_dir: str | Path,
    *,
    scanner_config: str | Path | None = None,
    feature_config: BehaviourFeatureConfig | None = None,
) -> tuple[Path, Path, Path]:
    """Load one scene and export candidate- and exit-level features."""

    scene = load_scene(scene_json, config_path=scanner_config)
    payload = load_frontier_payload(frontier_json)
    records = extract_frontier_behaviour_records(
        scene,
        payload,
        config=feature_config,
    )
    destination = Path(output_dir)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / JSON_NAME
    candidate_csv_path = destination / CANDIDATE_CSV_NAME
    exit_csv_path = destination / EXIT_CSV_NAME
    candidate_rows = [record.candidate_row() for record in records]
    exit_rows = [
        row for record in records for row in record.exit_rows()
    ]
    output_payload = {
        "schema_version": "1.0",
        "analysis_type": "human_aware_frontier_behaviour_features",
        "scene_id": scene.scene_id,
        "topology": scene.topology,
        "source_scene_path": str(scene_json),
        "source_frontier_path": str(frontier_json),
        "candidate_count": len(records),
        "important_scope_note": (
            "These are post-hoc descriptive geometric features. They do not "
            "assign behaviour labels and were not available to robot-only "
            "planners or used by human-aware search."
        ),
        "records": [record.to_dict() for record in records],
    }
    json_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(candidate_csv_path, candidate_rows)
    _write_csv(exit_csv_path, exit_rows)
    return json_path, candidate_csv_path, exit_csv_path


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    if not rows:
        raise ValueError("Cannot write an empty feature CSV.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct observed terminal states and export post-hoc "
            "descriptive placement geometry."
        )
    )
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("frontier_json", type=Path)
    parser.add_argument("--scanner-config", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cluster-gap-m",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--wall-gap-m",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--fixed-obstacle-gap-m",
        type=float,
        default=0.10,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        paths = save_frontier_behaviour(
            args.scene_json,
            args.frontier_json,
            args.output,
            scanner_config=args.scanner_config,
            feature_config=BehaviourFeatureConfig(
                cluster_gap_m=args.cluster_gap_m,
                wall_gap_m=args.wall_gap_m,
                fixed_obstacle_gap_m=args.fixed_obstacle_gap_m,
            ),
        )
        payload = json.loads(paths[0].read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "scene_id": payload["scene_id"],
                "candidate_count": payload["candidate_count"],
                "json": str(paths[0]),
                "candidate_csv": str(paths[1]),
                "exit_csv": str(paths[2]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())