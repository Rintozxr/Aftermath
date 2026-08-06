"""Minimal reproducible batch runner for AFTERMATH planner baselines."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

from core.scene import Scene, load_scene
from core.simulator import SimulatorConfig
from core.state import EpisodeState
from evaluation.accessibility import (
    AccessibilityEvaluation,
    evaluate_accessibility,
)
from evaluation.behaviour_features import (
    BehaviourFeatureConfig,
    BehaviourFeatures,
    extract_behaviour_features,
)
from evaluation.episode_records import (
    EpisodeRecord,
    SCHEMA_VERSION,
    record_boltzmann_episode,
    record_greedy_episode,
    record_random_feasible_episode,
)
from evaluation.externality import (
    ExternalityCategory,
    ExternalityEvaluation,
    ExternalityThresholds,
    evaluate_externality,
)
from planners.boltzmann import (
    BoltzmannConfig,
    run_boltzmann_episode,
)
from planners.greedy import run_greedy_episode
from planners.random_feasible import (
    RandomFeasibleConfig,
    run_random_feasible_episode,
)


@dataclass(frozen=True, slots=True)
class BatchConfig:
    """Explicit settings for one minimal planner comparison batch."""

    budget_m: float
    seeds: tuple[int, ...]
    temperature: float
    near_optimal_epsilon_m: float
    loaded_cost_weight: float = 1.0
    budget_condition: str = "absolute_budget"
    budget_ratio: float | None = None
    robot_cost_reference_m: float | None = None
    robot_cost_reference_path: str | None = None
    robot_cost_reference_optimality_proven: bool | None = None

    def __post_init__(self) -> None:
        for field_name, value, allow_zero in (
            ("budget_m", self.budget_m, True),
            ("temperature", self.temperature, False),
            (
                "near_optimal_epsilon_m",
                self.near_optimal_epsilon_m,
                True,
            ),
            ("loaded_cost_weight", self.loaded_cost_weight, False),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value < 0.0
                or (not allow_zero and value == 0.0)
            ):
                qualifier = "non-negative" if allow_zero else "positive"
                raise ValueError(
                    f"{field_name} must be finite and {qualifier}."
                )
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ValueError("seeds must be a non-empty tuple.")
        if any(
            not isinstance(seed, int) or isinstance(seed, bool)
            for seed in self.seeds
        ):
            raise TypeError("Every seed must be an integer.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates.")
        if (
            not isinstance(self.budget_condition, str)
            or not self.budget_condition.strip()
        ):
            raise ValueError("budget_condition must be a non-empty string.")

        reference_values = (
            self.budget_ratio,
            self.robot_cost_reference_m,
            self.robot_cost_reference_path,
            self.robot_cost_reference_optimality_proven,
        )
        if all(value is None for value in reference_values):
            return
        if any(value is None for value in reference_values):
            raise ValueError(
                "Reference-ratio budgets require budget_ratio, "
                "robot_cost_reference_m, robot_cost_reference_path, and "
                "robot_cost_reference_optimality_proven."
            )
        assert self.budget_ratio is not None
        assert self.robot_cost_reference_m is not None
        assert self.robot_cost_reference_path is not None
        if (
            not math.isfinite(self.budget_ratio)
            or self.budget_ratio <= 0.0
        ):
            raise ValueError("budget_ratio must be finite and positive.")
        if (
            not math.isfinite(self.robot_cost_reference_m)
            or self.robot_cost_reference_m <= 0.0
        ):
            raise ValueError(
                "robot_cost_reference_m must be finite and positive."
            )
        if not self.robot_cost_reference_path.strip():
            raise ValueError(
                "robot_cost_reference_path must be a non-empty string."
            )
        if not isinstance(
            self.robot_cost_reference_optimality_proven,
            bool,
        ):
            raise TypeError(
                "robot_cost_reference_optimality_proven must be boolean."
            )
        expected_budget = (
            self.robot_cost_reference_m * self.budget_ratio
        )
        if not math.isclose(
            self.budget_m,
            expected_budget,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "budget_m must equal robot_cost_reference_m * "
                "budget_ratio."
            )

    @property
    def budget_mode(self) -> str:
        return (
            "reference_ratio"
            if self.robot_cost_reference_m is not None
            else "absolute"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_m": self.budget_m,
            "seeds": list(self.seeds),
            "temperature": self.temperature,
            "near_optimal_epsilon_m": self.near_optimal_epsilon_m,
            "loaded_cost_weight": self.loaded_cost_weight,
            "budget_mode": self.budget_mode,
            "budget_condition": self.budget_condition,
            "budget_ratio": self.budget_ratio,
            "robot_cost_reference_m": self.robot_cost_reference_m,
            "robot_cost_reference_path": self.robot_cost_reference_path,
            "robot_cost_reference_optimality_proven": (
                self.robot_cost_reference_optimality_proven
            ),
        }


@dataclass(frozen=True, slots=True)
class RobotCostReference:
    """Observed robot-cost anchor loaded from a consolidated archive."""

    scene_id: str
    best_observed_cost_m: float
    optimality_proven: bool
    source_path: str


@dataclass(frozen=True, slots=True)
class EvaluatedEpisodeRecord:
    """One planner record plus terminal-state consequence evaluation."""

    episode: EpisodeRecord
    accessibility: AccessibilityEvaluation | None
    externality: ExternalityEvaluation | None
    behaviour_features: BehaviourFeatures | None

    def __post_init__(self) -> None:
        if not isinstance(self.episode, EpisodeRecord):
            raise TypeError("episode must be an EpisodeRecord.")
        if self.episode.completed:
            if (
                self.accessibility is None
                or self.externality is None
                or self.behaviour_features is None
            ):
                raise ValueError(
                    "A completed episode requires accessibility, externality, "
                    "and behaviour-feature evaluation."
                )
            evaluation_ids = (
                self.accessibility.terminal_state_id,
                self.externality.terminal_state_id,
                self.behaviour_features.terminal_state_id,
            )
            if any(
                terminal_id != self.episode.terminal_state_id
                for terminal_id in evaluation_ids
            ):
                raise ValueError(
                    "All terminal evaluations must match the episode's "
                    "terminal state."
                )
        elif any(
            value is not None
            for value in (
                self.accessibility,
                self.externality,
                self.behaviour_features,
            )
        ):
            raise ValueError(
                "An incomplete episode cannot have terminal-state "
                "evaluation."
            )

    @property
    def planner(self) -> str:
        return self.episode.planner

    @property
    def seed(self) -> int | None:
        return self.episode.seed

    @property
    def completed(self) -> bool:
        return self.episode.completed

    @property
    def scene_id(self) -> str:
        return self.episode.scene_id

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.episode.to_dict(),
            "accessibility": (
                self.accessibility.to_dict()
                if self.accessibility is not None
                else None
            ),
            "externality": (
                self.externality.to_dict()
                if self.externality is not None
                else None
            ),
            "behaviour_features": (
                self.behaviour_features.to_dict()
                if self.behaviour_features is not None
                else None
            ),
        }

    def summary_row(self) -> dict[str, Any]:
        """Return one flat CSV row with stable consequence columns."""

        row = self.episode.summary_row()
        externality = self.externality
        row.update(
            {
                "externality_category": (
                    externality.category.value
                    if externality is not None
                    else None
                ),
                "unreachable_route_count": (
                    externality.unreachable_route_count
                    if externality is not None
                    else None
                ),
                "profiles_losing_independent_action_count": (
                    externality.profiles_losing_independent_action_count
                    if externality is not None
                    else None
                ),
                "reference_to_max_clearance_reachability_gap": (
                    externality.reference_to_max_clearance_reachability_gap
                    if externality is not None
                    else None
                ),
                "severe_route_count": (
                    sum(
                        profile.routes_at_or_above_severe_detour_count
                        for profile in externality.profiles
                    )
                    if externality is not None
                    else None
                ),
                "routes_above_safe_detour_count": (
                    sum(
                        profile.routes_above_safe_detour_count
                        for profile in externality.profiles
                    )
                    if externality is not None
                    else None
                ),
                "maximum_finite_detour_fraction": (
                    _maximum_finite_detour_fraction(externality)
                    if externality is not None
                    else None
                ),
                "mean_finite_detour_fraction": (
                    _mean_finite_detour_fraction(externality)
                    if externality is not None
                    else None
                ),
            }
        )
        profile_by_name = (
            {
                profile.profile_name: profile
                for profile in externality.profiles
            }
            if externality is not None
            else {}
        )
        for profile_name in (
            "adult",
            "mobility_limited",
            "wheelchair",
        ):
            profile = profile_by_name.get(profile_name)
            prefix = profile_name
            row[f"{prefix}_reachable_exit_count"] = (
                profile.reachable_exit_count
                if profile is not None
                else None
            )
            row[f"{prefix}_max_detour_fraction"] = (
                profile.max_finite_detour_fraction
                if profile is not None
                else None
            )
            row[f"{prefix}_independent_action_lost"] = (
                profile.independent_action_lost
                if profile is not None
                else None
            )
        features = self.behaviour_features
        for field_name in (
            "mean_pairwise_center_distance_m",
            "minimum_pairwise_center_distance_m",
            "maximum_pairwise_center_distance_m",
            "radius_of_gyration_m",
            "x_span_m",
            "y_span_m",
            "cluster_count",
            "largest_cluster_size",
            "singleton_cluster_count",
            "along_wall_count",
            "along_wall_fraction",
            "along_fixed_obstacle_edge_count",
            "along_fixed_obstacle_edge_fraction",
            "minimum_entrance_center_distance_m",
            "mean_entrance_center_distance_m",
        ):
            row[field_name] = (
                getattr(features, field_name)
                if features is not None
                else None
            )
        return row


def run_batch(
    scene: Scene,
    config: BatchConfig,
    *,
    externality_thresholds: ExternalityThresholds | None = None,
    behaviour_feature_config: BehaviourFeatureConfig | None = None,
) -> tuple[EvaluatedEpisodeRecord, ...]:
    """Run Greedy once and both stochastic planners for every seed."""

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    if not isinstance(config, BatchConfig):
        raise TypeError("config must be a BatchConfig.")

    simulator_config = SimulatorConfig(
        loaded_cost_weight=config.loaded_cost_weight,
    )
    thresholds = (
        ExternalityThresholds()
        if externality_thresholds is None
        else externality_thresholds
    )
    if not isinstance(thresholds, ExternalityThresholds):
        raise TypeError(
            "externality_thresholds must be ExternalityThresholds."
        )
    feature_config = (
        BehaviourFeatureConfig()
        if behaviour_feature_config is None
        else behaviour_feature_config
    )
    if not isinstance(feature_config, BehaviourFeatureConfig):
        raise TypeError(
            "behaviour_feature_config must be BehaviourFeatureConfig."
        )
    records: list[EvaluatedEpisodeRecord] = []

    greedy_outcome = run_greedy_episode(
        scene,
        budget_m=config.budget_m,
        config=simulator_config,
    )
    records.append(
        _evaluate_episode_record(
            scene,
            greedy_outcome.final_state,
            record_greedy_episode(
                scene,
                greedy_outcome,
                simulator_config=simulator_config,
            ),
            thresholds,
            feature_config,
        )
    )

    for seed in config.seeds:
        outcome = run_boltzmann_episode(
            scene,
            budget_m=config.budget_m,
            boltzmann_config=BoltzmannConfig(
                temperature=config.temperature,
                near_optimal_epsilon_m=(
                    config.near_optimal_epsilon_m
                ),
                seed=seed,
            ),
            simulator_config=simulator_config,
        )
        records.append(
            _evaluate_episode_record(
                scene,
                outcome.final_state,
                record_boltzmann_episode(
                    scene,
                    outcome,
                    simulator_config=simulator_config,
                ),
                thresholds,
                feature_config,
            )
        )

    for seed in config.seeds:
        outcome = run_random_feasible_episode(
            scene,
            budget_m=config.budget_m,
            random_config=RandomFeasibleConfig(seed),
            simulator_config=simulator_config,
        )
        records.append(
            _evaluate_episode_record(
                scene,
                outcome.final_state,
                record_random_feasible_episode(
                    scene,
                    outcome,
                    simulator_config=simulator_config,
                ),
                thresholds,
                feature_config,
            )
        )

    return tuple(records)


def save_batch(
    records: Sequence[EvaluatedEpisodeRecord],
    config: BatchConfig,
    output_dir: str | Path,
    *,
    source_scene_path: str | Path | None = None,
    scanner_config_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write full JSON records and a flat CSV episode table."""

    if not records:
        raise ValueError("records must not be empty.")
    if not all(
        isinstance(record, EvaluatedEpisodeRecord)
        for record in records
    ):
        raise TypeError(
            "Every record must be an EvaluatedEpisodeRecord."
        )
    scene_ids = {record.scene_id for record in records}
    if len(scene_ids) != 1:
        raise ValueError(
            "One minimal batch output must contain exactly one scene."
        )

    destination = Path(output_dir)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "episodes.json"
    csv_path = destination / "episodes.csv"

    indexed_records = [
        {
            "episode_index": index,
            "episode_id": _episode_id(record),
            **record.to_dict(),
        }
        for index, record in enumerate(records, start=1)
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "batch_config": config.to_dict(),
        "source_scene_path": _optional_path_string(source_scene_path),
        "scanner_config_path": _optional_path_string(scanner_config_path),
        "episode_count": len(indexed_records),
        "completed_count": sum(
            record.completed for record in records
        ),
        "failed_count": sum(
            not record.completed for record in records
        ),
        "externality_category_counts": _category_counts(records),
        "episodes": indexed_records,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    rows = [
        {
            "episode_index": index,
            "episode_id": _episode_id(record),
            **record.summary_row(),
            "budget_mode": config.budget_mode,
            "budget_condition": config.budget_condition,
            "budget_m": config.budget_m,
            "budget_ratio": config.budget_ratio,
            "robot_cost_reference_m": (
                config.robot_cost_reference_m
            ),
            "robot_cost_reference_path": (
                config.robot_cost_reference_path
            ),
            "robot_cost_reference_optimality_proven": (
                config.robot_cost_reference_optimality_proven
            ),
        }
        for index, record in enumerate(records, start=1)
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


def _parse_seeds(raw: str) -> tuple[int, ...]:
    pieces = [piece.strip() for piece in raw.split(",")]
    if not pieces or any(not piece for piece in pieces):
        raise argparse.ArgumentTypeError(
            "seeds must be comma-separated integers, for example 0,1,2."
        )
    try:
        seeds = tuple(int(piece) for piece in pieces)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "seeds must contain only comma-separated integers."
        ) from error
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds must not contain duplicates.")
    return seeds


def _evaluate_episode_record(
    scene: Scene,
    final_state: EpisodeState,
    episode: EpisodeRecord,
    thresholds: ExternalityThresholds,
    feature_config: BehaviourFeatureConfig,
) -> EvaluatedEpisodeRecord:
    if not episode.completed:
        return EvaluatedEpisodeRecord(
            episode=episode,
            accessibility=None,
            externality=None,
            behaviour_features=None,
        )
    accessibility = evaluate_accessibility(scene, final_state)
    externality = evaluate_externality(
        accessibility,
        thresholds=thresholds,
    )
    behaviour_features = extract_behaviour_features(
        scene,
        final_state,
        config=feature_config,
    )
    return EvaluatedEpisodeRecord(
        episode=episode,
        accessibility=accessibility,
        externality=externality,
        behaviour_features=behaviour_features,
    )


def _category_counts(
    records: Sequence[EvaluatedEpisodeRecord],
) -> dict[str, int]:
    counts = {
        category.value: 0
        for category in ExternalityCategory
    }
    for record in records:
        if record.externality is not None:
            counts[record.externality.category.value] += 1
    return counts


def _maximum_finite_detour_fraction(
    externality: ExternalityEvaluation,
) -> float | None:
    values = tuple(
        profile.max_finite_detour_fraction
        for profile in externality.profiles
        if profile.max_finite_detour_fraction is not None
    )
    return max(values) if values else None


def _mean_finite_detour_fraction(
    externality: ExternalityEvaluation,
) -> float | None:
    weighted_sum = 0.0
    reachable_count = 0
    for profile in externality.profiles:
        if profile.mean_finite_detour_fraction is None:
            continue
        weighted_sum += (
            profile.mean_finite_detour_fraction
            * profile.reachable_exit_count
        )
        reachable_count += profile.reachable_exit_count
    return (
        weighted_sum / reachable_count
        if reachable_count > 0
        else None
    )


def load_robot_cost_reference(
    path: str | Path,
    *,
    expected_scene_id: str,
) -> RobotCostReference:
    """Load one bounded best-observed cost anchor with provenance."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid robot-cost reference JSON: {source}"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError(
            f"Robot-cost reference must contain an object: {source}"
        )
    scene_id = payload.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise ValueError("Robot-cost reference scene_id is missing.")
    if scene_id != expected_scene_id:
        raise ValueError(
            "Robot-cost reference scene_id does not match the loaded "
            f"scene: {scene_id!r} != {expected_scene_id!r}."
        )
    cost = payload.get("best_observed_cost_m")
    if (
        not isinstance(cost, (int, float))
        or isinstance(cost, bool)
        or not math.isfinite(float(cost))
        or float(cost) <= 0.0
    ):
        raise ValueError(
            "Robot-cost reference best_observed_cost_m must be finite "
            "and positive."
        )
    optimality_proven = payload.get("optimality_proven")
    if not isinstance(optimality_proven, bool):
        raise ValueError(
            "Robot-cost reference optimality_proven must be boolean."
        )
    return RobotCostReference(
        scene_id=scene_id,
        best_observed_cost_m=float(cost),
        optimality_proven=optimality_proven,
        source_path=str(source),
    )


def _episode_id(record: EvaluatedEpisodeRecord) -> str:
    seed_label = (
        "deterministic" if record.seed is None else str(record.seed)
    )
    return (
        f"{record.scene_id}__{record.planner}__seed_{seed_label}"
    )


def _optional_path_string(value: str | Path | None) -> str | None:
    return None if value is None else str(Path(value))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one explicit AFTERMATH Greedy/Boltzmann/Random batch."
        )
    )
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("--scanner-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    budget_group = parser.add_mutually_exclusive_group(required=True)
    budget_group.add_argument("--budget-m", type=float)
    budget_group.add_argument(
        "--robot-cost-reference",
        type=Path,
        help=(
            "Consolidated observed_robot_cost_reference.json used as a "
            "bounded best-observed cost anchor."
        ),
    )
    parser.add_argument(
        "--budget-ratio",
        type=float,
        help="Budget multiplier applied to --robot-cost-reference.",
    )
    parser.add_argument(
        "--budget-condition",
        type=str,
        help="Explicit condition label such as strict or medium_slack.",
    )
    parser.add_argument("--seeds", required=True, type=_parse_seeds)
    parser.add_argument("--temperature", required=True, type=float)
    parser.add_argument(
        "--near-optimal-epsilon-m",
        required=True,
        type=float,
    )
    parser.add_argument(
        "--loaded-cost-weight",
        type=float,
        default=1.0,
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
        if args.robot_cost_reference is None:
            if args.budget_ratio is not None:
                raise ValueError(
                    "--budget-ratio requires --robot-cost-reference."
                )
            config = BatchConfig(
                budget_m=args.budget_m,
                seeds=args.seeds,
                temperature=args.temperature,
                near_optimal_epsilon_m=args.near_optimal_epsilon_m,
                loaded_cost_weight=args.loaded_cost_weight,
                budget_condition=(
                    args.budget_condition or "absolute_budget"
                ),
            )
        else:
            if args.budget_ratio is None:
                raise ValueError(
                    "--robot-cost-reference requires --budget-ratio."
                )
            if not args.budget_condition:
                raise ValueError(
                    "--robot-cost-reference requires "
                    "--budget-condition."
                )
            reference = load_robot_cost_reference(
                args.robot_cost_reference,
                expected_scene_id=scene.scene_id,
            )
            config = BatchConfig(
                budget_m=(
                    reference.best_observed_cost_m
                    * args.budget_ratio
                ),
                seeds=args.seeds,
                temperature=args.temperature,
                near_optimal_epsilon_m=args.near_optimal_epsilon_m,
                loaded_cost_weight=args.loaded_cost_weight,
                budget_condition=args.budget_condition,
                budget_ratio=args.budget_ratio,
                robot_cost_reference_m=(
                    reference.best_observed_cost_m
                ),
                robot_cost_reference_path=reference.source_path,
                robot_cost_reference_optimality_proven=(
                    reference.optimality_proven
                ),
            )
        records = run_batch(scene, config)
        json_path, csv_path = save_batch(
            records,
            config,
            args.output,
            source_scene_path=args.scene_json,
            scanner_config_path=args.scanner_config,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    summary = {
        "scene_id": scene.scene_id,
        "topology": scene.topology,
        "episode_count": len(records),
        "completed_count": sum(record.completed for record in records),
        "failed_count": sum(not record.completed for record in records),
        "budget_mode": config.budget_mode,
        "budget_condition": config.budget_condition,
        "budget_m": config.budget_m,
        "budget_ratio": config.budget_ratio,
        "robot_cost_reference_m": config.robot_cost_reference_m,
        "robot_cost_reference_optimality_proven": (
            config.robot_cost_reference_optimality_proven
        ),
        "json": str(json_path),
        "csv": str(csv_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())