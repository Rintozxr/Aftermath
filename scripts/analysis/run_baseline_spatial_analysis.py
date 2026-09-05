#!/usr/bin/env python3
"""One-click PyCharm entry point for AFTERMATH baseline spatial analysis.

Run this file from anywhere inside the AFTERMATH project. By default it reads
the frozen final inputs already present in the repository and writes only to
``outputs/analysis/baseline_spatial``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "final",
    )
    parser.add_argument(
        "--frontier-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "final"
            / "human_aware_observed_frontier_final"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "analysis" / "baseline_spatial",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def _require_directory(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} directory does not exist: {path}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scene_dir = args.scene_dir.resolve()
    frontier_dir = args.frontier_dir.resolve()
    output_dir = args.output.resolve()
    _require_directory(scene_dir, "Final scene")
    _require_directory(frontier_dir, "Final frontier")

    environment = os.environ.copy()
    environment.setdefault(
        "MPLCONFIGDIR",
        str(PROJECT_ROOT / ".matplotlib-cache"),
    )
    shared = [
        "--scene-dir",
        str(scene_dir),
        "--frontier-dir",
        str(frontier_dir),
        "--output",
        str(output_dir),
    ]

    print("[1/2] Deriving failure modes and placement features...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "analysis" / "analyse_baseline_placement.py"),
            *shared,
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )

    print("[2/2] Rendering matrix and individual layouts...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "analysis" / "plot_baseline_layouts.py"),
            *shared,
            "--dpi",
            str(args.dpi),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )

    print("\nPASS - baseline spatial analysis complete")
    print(f"Outputs: {output_dir}")
    print(f"Matrix:  {output_dir / 'baseline_layout_matrix.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())