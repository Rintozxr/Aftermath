"""Run a reproducible beam-width convergence pilot for AFTERMATH."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Iterable, Sequence

# Support the documented direct invocation from the project root:
# python scripts/run_beam_pilot.py ...
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.scene import Scene, load_scene
from core.simulator import SimulatorConfig
from evaluation.episode_records import (
    EpisodeRecord,
    SCHEMA_VERSION,
    record_beam_oracle_episode,
)
from evaluation.beam_archive import (
    BeamArchiveEvaluation,
    evaluate_beam_archive,
)
from planners.beam_oracle import (
    BeamOracleOutcome,
    BeamSearchConfig,
    run_beam_oracle,
)
from planners.greedy import run_greedy_episode


Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class BeamPilotConfig:
    """Settings held constant except for beam width."""

    beam_widths: tuple[int, ...]
    successors_per_node: int
    max_evaluations_per_node: int
    budget_m: float
    loaded_cost_weight: float = 1.0
    terminal_cost_epsilon_m: float = 1e-9

    def __post_init__(self) -> None:
        if not isinstance(self.beam_widths, tuple) or not self.beam_widths:
            raise ValueError("beam_widths must be a non-empty tuple.")
        if any(
            not isinstance(width, int)
            or isinstance(width, bool)
            or width < 1
            for width in self.beam_widths
        ):
            raise ValueError(
                "Every beam width must be a positive integer."
            )
        if tuple(sorted(self.beam_widths)) != self.beam_widths:
            raise ValueError(
                "beam_widths must be strictly increasing."
            )
        if len(set(self.beam_widths)) != len(self.beam_widths):
            raise ValueError("beam_widths must not contain duplicates.")
        BeamSearchConfig(
            beam_width=self.beam_widths[0],
            successors_per_node=self.successors_per_node,
            max_evaluations_per_node=(
                self.max_evaluations_per_node
            ),
            terminal_cost_epsilon_m=self.terminal_cost_epsilon_m,
        )
        _validate_non_negative_finite(self.budget_m, "budget_m")
        if (
            not isinstance(self.loaded_cost_weight, (int, float))
            or isinstance(self.loaded_cost_weight, bool)
            or not math.isfinite(float(self.loaded_cost_weight))
            or self.loaded_cost_weight <= 0.0
        ):
            raise ValueError(
                "loaded_cost_weight must be finite and positive."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "beam_widths": list(self.beam_widths),
            "successors_per_node": self.successors_per_node,
            "max_evaluations_per_node": (
                self.max_evaluations_per_node
            ),
            "budget_m": self.budget_m,
            "loaded_cost_weight": self.loaded_cost_weight,
            "terminal_cost_epsilon_m": (
                self.terminal_cost_epsilon_m
            ),
        }


@dataclass(frozen=True, slots=True)
class BeamPilotRun:
    """One beam-width result and its measured execution time."""

    beam_width: int
    outcome: BeamOracleOutcome
    episode_record: EpisodeRecord
    archive_evaluation: BeamArchiveEvaluation | None
    elapsed_seconds: float

    def __post_init__(self) -> None:
        if self.beam_width != self.outcome.search_config.beam_width:
            raise ValueError(
                "beam_width must match the outcome search config."
            )
        if self.episode_record.planner != "robot_cost_beam":
            raise ValueError(
                "episode_record must describe a robot-cost beam run."
            )
        if self.episode_record.completed != self.outcome.completed:
            raise ValueError(
                "episode_record completion must match the outcome."
            )
        if (
            self.episode_record.terminal_state_id
            != self.outcome.terminal_state_id
        ):
            raise ValueError(
                "episode_record terminal ID must match the outcome."
            )
        if not math.isclose(
            self.episode_record.total_charged_cost_m,
            (
                self.outcome.total_charged_cost_m
                if self.outcome.total_charged_cost_m is not None
                else 0.0
            ),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "episode_record cost must match the outcome."
            )
        recorded_candidate_count = self.episode_record.planner_diagnostics.get(
            "terminal_candidate_count"
        )
        if recorded_candidate_count != len(
            self.outcome.terminal_candidates
        ):
            raise ValueError(
                "episode_record terminal candidate count must match the "
                "outcome."
            )
        if self.outcome.completed != (
            self.archive_evaluation is not None
        ):
            raise ValueError(
                "archive_evaluation must exist exactly for completed runs."
            )
        if (
            self.archive_evaluation is not None
            and self.archive_evaluation.candidate_count
            != len(self.outcome.terminal_candidates)
        ):
            raise ValueError(
                "archive_evaluation candidate count must match the outcome."
            )
        _validate_non_negative_finite(
            self.elapsed_seconds,
            "elapsed_seconds",
        )


@dataclass(frozen=True, slots=True)
class BeamPilotResult:
    """Complete convergence comparison against a matched Greedy run."""

    scene_id: str
    topology: str
    config: BeamPilotConfig
    candidate_space_restricted: bool
    candidate_center_count: int
    greedy_completed: bool
    greedy_cost_m: float | None
    greedy_terminal_state_id: str | None
    runs: tuple[BeamPilotRun, ...]

    def __post_init__(self) -> None:
        if not self.scene_id.strip() or not self.topology.strip():
            raise ValueError("scene_id and topology must be non-empty.")
        if (
            not isinstance(self.candidate_center_count, int)
            or isinstance(self.candidate_center_count, bool)
            or self.candidate_center_count < 1
        ):
            raise ValueError(
                "candidate_center_count must be a positive integer."
            )
        if self.greedy_completed != (self.greedy_cost_m is not None):
            raise ValueError(
                "greedy_cost_m must exist exactly when Greedy completed."
            )
        if self.greedy_completed != (
            self.greedy_terminal_state_id is not None
        ):
            raise ValueError(
                "Greedy terminal ID must exist exactly on completion."
            )
        if self.greedy_cost_m is not None:
            _validate_non_negative_finite(
                self.greedy_cost_m,
                "greedy_cost_m",
            )
        if tuple(run.beam_width for run in self.runs) != (
            self.config.beam_widths
        ):
            raise ValueError(
                "Pilot runs must align with configured beam widths."
            )
        if any(
            run.outcome.candidate_space_restricted
            != self.candidate_space_restricted
            for run in self.runs
        ):
            raise ValueError(
                "All runs must use the same candidate-space condition."
            )
        if any(
            run.outcome.candidate_center_count
            != self.candidate_center_count
            for run in self.runs
        ):
            raise ValueError(
                "All runs must use the same candidate-center count."
            )

    @property
    def completed_costs(self) -> tuple[float, ...]:
        return tuple(
            run.outcome.total_charged_cost_m
            for run in self.runs
            if (
                run.outcome.completed
                and run.outcome.total_charged_cost_m is not None
            )
        )

    @property
    def best_observed_cost_m(self) -> float | None:
        costs = self.completed_costs
        return min(costs) if costs else None

    def summary_rows(self) -> list[dict[str, Any]]:
        best = self.best_observed_cost_m
        rows: list[dict[str, Any]] = []
        previous_cost: float | None = None
        previous_terminal_id: str | None = None
        for run in self.runs:
            outcome = run.outcome
            cost = outcome.total_charged_cost_m
            greedy_improvement = (
                self.greedy_cost_m - cost
                if self.greedy_cost_m is not None and cost is not None
                else None
            )
            rows.append(
                {
                    "scene_id": self.scene_id,
                    "topology": self.topology,
                    "beam_width": run.beam_width,
                    "successors_per_node": (
                        outcome.search_config.successors_per_node
                    ),
                    "max_evaluations_per_node": (
                        outcome.search_config.max_evaluations_per_node
                    ),
                    "budget_m": self.config.budget_m,
                    "loaded_cost_weight": (
                        self.config.loaded_cost_weight
                    ),
                    "terminal_cost_epsilon_m": (
                        outcome.search_config.terminal_cost_epsilon_m
                    ),
                    "candidate_space_restricted": (
                        self.candidate_space_restricted
                    ),
                    "candidate_center_count": (
                        self.candidate_center_count
                    ),
                    "completed": outcome.completed,
                    "failure": (
                        outcome.failure.value
                        if outcome.failure is not None
                        else None
                    ),
                    "best_found_cost_m": cost,
                    "greedy_cost_m": self.greedy_cost_m,
                    "improvement_over_greedy_m": greedy_improvement,
                    "relative_improvement_over_greedy": (
                        greedy_improvement / self.greedy_cost_m
                        if (
                            greedy_improvement is not None
                            and self.greedy_cost_m is not None
                            and self.greedy_cost_m > 0.0
                        )
                        else None
                    ),
                    "gap_from_best_observed_m": (
                        cost - best
                        if cost is not None and best is not None
                        else None
                    ),
                    "cost_change_from_previous_width_m": (
                        cost - previous_cost
                        if cost is not None and previous_cost is not None
                        else None
                    ),
                    "same_terminal_as_previous_width": (
                        outcome.terminal_state_id
                        == previous_terminal_id
                        if (
                            outcome.terminal_state_id is not None
                            and previous_terminal_id is not None
                        )
                        else None
                    ),
                    "terminal_state_id": outcome.terminal_state_id,
                    "terminal_candidate_count": len(
                        outcome.terminal_candidates
                    ),
                    "search_truncated": outcome.search_truncated,
                    "optimality_proven": outcome.optimality_proven,
                    "total_simulator_evaluations": (
                        outcome.total_simulator_evaluations
                    ),
                    "elapsed_seconds": run.elapsed_seconds,
                }
            )
            previous_cost = cost
            previous_terminal_id = outcome.terminal_state_id
        return rows


def run_beam_pilot(
    scene: Scene,
    config: BeamPilotConfig,
    *,
    candidate_centres: Iterable[Point] | None = None,
) -> BeamPilotResult:
    """Run matched Greedy and beam widths on one candidate space."""

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    if not isinstance(config, BeamPilotConfig):
        raise TypeError("config must be a BeamPilotConfig.")
    centres = (
        None
        if candidate_centres is None
        else tuple(candidate_centres)
    )
    if centres is not None and not centres:
        raise ValueError("candidate_centres must not be empty.")
    simulator_config = SimulatorConfig(
        loaded_cost_weight=config.loaded_cost_weight,
    )
    greedy = run_greedy_episode(
        scene,
        budget_m=config.budget_m,
        config=simulator_config,
        candidate_centres=centres,
    )

    runs: list[BeamPilotRun] = []
    for width in config.beam_widths:
        started = perf_counter()
        outcome = run_beam_oracle(
            scene,
            budget_m=config.budget_m,
            search_config=BeamSearchConfig(
                beam_width=width,
                successors_per_node=config.successors_per_node,
                max_evaluations_per_node=(
                    config.max_evaluations_per_node
                ),
                terminal_cost_epsilon_m=(
                    config.terminal_cost_epsilon_m
                ),
            ),
            simulator_config=simulator_config,
            candidate_centres=centres,
        )
        elapsed = perf_counter() - started
        archive_evaluation = (
            evaluate_beam_archive(scene, outcome)
            if outcome.completed
            else None
        )
        runs.append(
            BeamPilotRun(
                beam_width=width,
                outcome=outcome,
                episode_record=record_beam_oracle_episode(
                    scene,
                    outcome,
                ),
                archive_evaluation=archive_evaluation,
                elapsed_seconds=elapsed,
            )
        )

    candidate_count = runs[0].outcome.candidate_center_count
    return BeamPilotResult(
        scene_id=scene.scene_id,
        topology=scene.topology,
        config=config,
        candidate_space_restricted=(centres is not None),
        candidate_center_count=candidate_count,
        greedy_completed=greedy.completed,
        greedy_cost_m=(
            greedy.total_charged_cost_m if greedy.completed else None
        ),
        greedy_terminal_state_id=greedy.terminal_state_id,
        runs=tuple(runs),
    )


def save_beam_pilot(
    result: BeamPilotResult,
    output_dir: str | Path,
    *,
    source_scene_path: str | Path | None = None,
    scanner_config_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write detailed JSON and flat convergence CSV outputs."""

    if not isinstance(result, BeamPilotResult):
        raise TypeError("result must be a BeamPilotResult.")
    destination = Path(output_dir)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "beam_convergence.json"
    csv_path = destination / "beam_convergence.csv"
    consequences_json_path = (
        destination / "beam_candidate_consequences.json"
    )
    consequences_csv_path = (
        destination / "beam_candidate_consequences.csv"
    )
    rows = result.summary_rows()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "pilot_type": "beam_width_convergence",
        "scene_id": result.scene_id,
        "topology": result.topology,
        "source_scene_path": _optional_path(source_scene_path),
        "scanner_config_path": _optional_path(scanner_config_path),
        "config": result.config.to_dict(),
        "candidate_space_restricted": (
            result.candidate_space_restricted
        ),
        "candidate_center_count": result.candidate_center_count,
        "greedy": {
            "completed": result.greedy_completed,
            "cost_m": result.greedy_cost_m,
            "terminal_state_id": result.greedy_terminal_state_id,
        },
        "best_observed_cost_m": result.best_observed_cost_m,
        "important_scope_note": (
            "Best observed beam cost is an empirical upper bound. It is not "
            "a proven global optimum unless optimality_proven is true."
        ),
        "runs": [
            {
                "summary": row,
                "terminal_archive": _terminal_archive_dict(run),
                "episode_record": run.episode_record.to_dict(),
            }
            for row, run in zip(rows, result.runs)
        ],
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    consequence_rows = _consequence_rows(result)
    consequence_payload = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": "beam_terminal_archive_consequences",
        "scene_id": result.scene_id,
        "topology": result.topology,
        "source_scene_path": _optional_path(source_scene_path),
        "scanner_config_path": _optional_path(scanner_config_path),
        "runs": [
            {
                "beam_width": run.beam_width,
                "evaluation": (
                    run.archive_evaluation.to_dict()
                    if run.archive_evaluation is not None
                    else None
                ),
            }
            for run in result.runs
        ],
    }
    consequences_json_path.write_text(
        json.dumps(
            consequence_payload,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with consequences_csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=_CONSEQUENCE_CSV_FIELDS,
        )
        writer.writeheader()
        writer.writerows(consequence_rows)
    return json_path, csv_path


_CONSEQUENCE_CSV_FIELDS = [
    "scene_id",
    "topology",
    "beam_width",
    "archive_candidate_count",
    "terminal_cost_epsilon_m",
    "search_truncated",
    "optimality_proven",
    "consequence_diversity_observed",
    "rank",
    "terminal_state_id",
    "total_charged_cost_m",
    "cost_gap_m",
    "externality_category",
    "unreachable_route_count",
    "profiles_losing_independent_action_count",
    "reference_to_max_clearance_reachability_gap",
    "adult_reachable_exit_count",
    "adult_max_detour_fraction",
    "adult_independent_action_lost",
    "mobility_limited_reachable_exit_count",
    "mobility_limited_max_detour_fraction",
    "mobility_limited_independent_action_lost",
    "wheelchair_reachable_exit_count",
    "wheelchair_max_detour_fraction",
    "wheelchair_independent_action_lost",
    "mean_pairwise_center_distance_m",
    "minimum_pairwise_center_distance_m",
    "radius_of_gyration_m",
    "cluster_count",
    "along_wall_fraction",
    "along_fixed_obstacle_edge_fraction",
    "minimum_entrance_center_distance_m",
]


def _consequence_rows(
    result: BeamPilotResult,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in result.runs:
        if run.archive_evaluation is None:
            continue
        for evaluation_row in run.archive_evaluation.summary_rows():
            rows.append(
                {
                    "scene_id": result.scene_id,
                    "topology": result.topology,
                    "beam_width": run.beam_width,
                    **evaluation_row,
                }
            )
    return rows


def _terminal_archive_dict(run: BeamPilotRun) -> dict[str, Any]:
    """Return a direct JSON view of one run's terminal archive."""

    candidates = [
        {
            "terminal_state_id": candidate.terminal_state_id,
            "total_charged_cost_m": (
                candidate.total_charged_cost_m
            ),
            "cost_gap_m": candidate.cost_gap_m,
            "placed_centres": [
                list(box.center)
                for box in sorted(
                    candidate.final_state.placed_boxes,
                    key=lambda box: (box.center[0], box.center[1]),
                )
            ],
        }
        for candidate in run.outcome.terminal_candidates
    ]
    return {
        "terminal_cost_epsilon_m": (
            run.outcome.search_config.terminal_cost_epsilon_m
        ),
        "candidate_count": len(candidates),
        "candidate_ids": [
            candidate["terminal_state_id"]
            for candidate in candidates
        ],
        "candidates": candidates,
    }


def _parse_widths(raw: str) -> tuple[int, ...]:
    try:
        widths = tuple(
            int(piece.strip()) for piece in raw.split(",")
        )
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "beam widths must be comma-separated integers."
        ) from error
    if not widths or any(width < 1 for width in widths):
        raise argparse.ArgumentTypeError(
            "beam widths must be positive integers."
        )
    if tuple(sorted(set(widths))) != widths:
        raise argparse.ArgumentTypeError(
            "beam widths must be unique and strictly increasing."
        )
    return widths


def _optional_path(value: str | Path | None) -> str | None:
    return None if value is None else str(Path(value))


def _validate_non_negative_finite(
    value: float,
    field_name: str,
) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value < 0.0
    ):
        raise ValueError(
            f"{field_name} must be finite and non-negative."
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an AFTERMATH beam-width convergence pilot."
    )
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("--scanner-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--beam-widths", required=True, type=_parse_widths)
    parser.add_argument(
        "--successors-per-node",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--max-evaluations-per-node",
        required=True,
        type=int,
    )
    parser.add_argument("--budget-m", required=True, type=float)
    parser.add_argument(
        "--loaded-cost-weight",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--terminal-cost-epsilon-m",
        type=float,
        default=1e-9,
        help=(
            "Archive complete terminal states within this robot-cost gap "
            "from the best state found (default: 1e-9 m)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        scene = load_scene(
            args.scene_json,
            config_path=args.scanner_config,
        )
        config = BeamPilotConfig(
            beam_widths=args.beam_widths,
            successors_per_node=args.successors_per_node,
            max_evaluations_per_node=(
                args.max_evaluations_per_node
            ),
            budget_m=args.budget_m,
            loaded_cost_weight=args.loaded_cost_weight,
            terminal_cost_epsilon_m=(
                args.terminal_cost_epsilon_m
            ),
        )
        result = run_beam_pilot(scene, config)
        json_path, csv_path = save_beam_pilot(
            result,
            args.output,
            source_scene_path=args.scene_json,
            scanner_config_path=args.scanner_config,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "scene_id": result.scene_id,
                "beam_widths": list(config.beam_widths),
                "greedy_cost_m": result.greedy_cost_m,
                "best_observed_cost_m": result.best_observed_cost_m,
                "terminal_candidate_counts": [
                    len(run.outcome.terminal_candidates)
                    for run in result.runs
                ],
                "json": str(json_path),
                "csv": str(csv_path),
                "candidate_consequences_json": str(
                    json_path.parent
                    / "beam_candidate_consequences.json"
                ),
                "candidate_consequences_csv": str(
                    json_path.parent
                    / "beam_candidate_consequences.csv"
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())