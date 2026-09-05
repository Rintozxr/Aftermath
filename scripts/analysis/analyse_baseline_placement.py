#!/usr/bin/env python3
"""Export baseline failure labels and per-box placement geometry features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.baseline_spatial import (  # noqa: E402
    PLACEMENT_FEATURE_SCHEMA,
    failure_mode_records,
    load_dataset,
    placement_feature_records,
    sanity_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--frontier-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/analysis/baseline_spatial"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scenes, baselines = load_dataset(args.scene_dir, args.frontier_dir)
    args.output.mkdir(parents=True, exist_ok=True)

    failure_path = args.output / "baseline_failure_modes.csv"
    feature_path = args.output / "baseline_box_placement_features.csv"
    schema_path = args.output / "baseline_box_placement_feature_schema.csv"
    sanity_json_path = args.output / "sanity_check.json"
    sanity_text_path = args.output / "sanity_check.txt"

    pd.DataFrame(failure_mode_records(scenes, baselines)).to_csv(
        failure_path, index=False
    )
    pd.DataFrame(placement_feature_records(scenes, baselines)).to_csv(
        feature_path, index=False, float_format="%.9f"
    )
    pd.DataFrame(
        PLACEMENT_FEATURE_SCHEMA,
        columns=("field", "data_type", "unit", "definition"),
    ).to_csv(schema_path, index=False)
    summary = sanity_summary(scenes, baselines)
    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    sanity_json_path.write_text(rendered + "\n", encoding="utf-8")
    sanity_text_path.write_text(
        "AFTERMATH baseline spatial analysis sanity check\n"
        "================================================\n"
        f"Status: {summary['status']}\n"
        f"Scenes: {summary['scene_count']} / 20\n"
        f"Unique selected baselines: {summary['baseline_count']} / 20\n"
        f"Terminal boxes: {summary['terminal_box_count']} / 100\n"
        f"Boxes per baseline: {summary['boxes_per_baseline']}\n"
        f"Categories: {summary['category_counts']}\n"
        f"Safe scenes: {summary['safe_scenes']}\n"
        f"Selective scenes: {summary['selective_scenes']}\n"
        f"Exploratory failure modes: {summary['failure_mode_counts']}\n"
        "Near-baseline tolerance windows: "
        f"{summary['near_baseline_tolerance_windows']}\n"
        f"Selection rule: {summary['baseline_selection_rule']}\n"
        f"Coordinates: {summary['coordinate_system']}\n",
        encoding="utf-8",
    )

    print(rendered)
    print(
        json.dumps(
            {
                "failure_modes_csv": str(failure_path),
                "placement_features_csv": str(feature_path),
                "placement_feature_schema_csv": str(schema_path),
                "sanity_check": str(sanity_text_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
