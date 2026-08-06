"""Run a bounded human-aware budget-ratio pilot for AFTERMATH."""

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

# Support direct invocation from the project root:
# python scripts/run_human_aware_pilot.py ...
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.actions import PlacementAction
from core.scene import Scene, load_scene
from core.simulator import SimulatorConfig
from evaluation.episode_records import (
    EpisodeRecord,
    SCHEMA_VERSION,
    record_human_aware_episode,
)
from planners.human_aware_oracle import (
    HumanAwareOutcome,
    HumanAwareSearchConfig,
    run_human_aware_oracle,
)


Point = tuple[float, float]
_EPSILON = 1e-9
ROUTE_CONSEQUENCE_CSV_NAME = "human_aware_route_consequences.csv"
SEED_ARCHIVE_RUNNER_VERSION = "2.1-seed-archive"


@dataclass(frozen=True, slots=True)
class ObservedPlanSeed:
    """One validated complete plan retained in the observed archive."""

    total_charged_cost_m: float
    terminal_state_id: str
    actions: tuple[PlacementAction, ...]

    def __post_init__(self) -> None:
        _validate_positive_finite(
            self.total_charged_cost_m,
            "observed seed total_charged_cost_m",
        )
        if not self.terminal_state_id.strip():
            raise ValueError("Observed seed terminal_state_id must be set.")
        if len(self.actions) != 5:
            raise ValueError("An observed plan seed must contain five actions.")


@dataclass(frozen=True, slots=True)
class RobotCostReference:
    """Empirical robot-cost reference loaded from validated searches."""

    source_path: Path
    scene_id: str
    topology: str
    best_observed_cost_m: float
    loaded_cost_weight: float
    candidate_space_restricted: bool
    candidate_center_count: int
    search_truncated: bool
    optimality_proven: bool
    reference_type: str = "beam_width_convergence"
    complete_plan_seed: tuple[PlacementAction, ...] | None = None
    observed_plan_seeds: tuple[ObservedPlanSeed, ...] = ()

    def __post_init__(self) -> None:
        if not self.scene_id.strip() or not self.topology.strip():
            raise ValueError("Reference scene_id and topology must be set.")
        _validate_positive_finite(
            self.best_observed_cost_m,
            "best_observed_cost_m",
        )
        _validate_positive_finite(
            self.loaded_cost_weight,
            "loaded_cost_weight",
        )
        if (
            not isinstance(self.candidate_center_count, int)
            or isinstance(self.candidate_center_count, bool)
            or self.candidate_center_count < 1
        ):
            raise ValueError(
                "candidate_center_count must be a positive integer."
            )
        if not self.reference_type.strip():
            raise ValueError("reference_type must be set.")
        if self.complete_plan_seed is not None:
            if len(self.complete_plan_seed) != 5:
                raise ValueError(
                    "complete_plan_seed must contain exactly five actions."
                )
            if not all(
                isinstance(action, PlacementAction)
                for action in self.complete_plan_seed
            ):
                raise TypeError(
                    "Every complete_plan_seed item must be a PlacementAction."
                )
        if not all(
            isinstance(seed, ObservedPlanSeed)
            for seed in self.observed_plan_seeds
        ):
            raise TypeError(
                "Every observed_plan_seeds item must be an ObservedPlanSeed."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "reference_type": self.reference_type,
            "scene_id": self.scene_id,
            "topology": self.topology,
            "best_observed_cost_m": self.best_observed_cost_m,
            "loaded_cost_weight": self.loaded_cost_weight,
            "candidate_space_restricted": (
                self.candidate_space_restricted
            ),
            "candidate_center_count": self.candidate_center_count,
            "search_truncated": self.search_truncated,
            "optimality_proven": self.optimality_proven,
            "complete_plan_seed_available": (
                self.complete_plan_seed is not None
            ),
            "complete_plan_seed": (
                None
                if self.complete_plan_seed is None
                else [
                    {
                        "box_id": action.box_id,
                        "target_center": list(action.target_center),
                    }
                    for action in self.complete_plan_seed
                ]
            ),
            "observed_plan_seed_count": len(self.observed_plan_seeds),
            "observed_plan_seeds": [
                {
                    "total_charged_cost_m": seed.total_charged_cost_m,
                    "terminal_state_id": seed.terminal_state_id,
                    "actions": [
                        {
                            "box_id": action.box_id,
                            "target_center": list(action.target_center),
                        }
                        for action in seed.actions
                    ],
                }
                for seed in self.observed_plan_seeds
            ],
        }


@dataclass(frozen=True, slots=True)
class HumanAwarePilotConfig:
    """Human-aware search settings varied only by budget ratio."""

    budget_ratios: tuple[float, ...] = (1.00, 1.05, 1.15)
    beam_width: int = 25
    successors_per_node: int = 25
    max_evaluations_per_node: int = 250
    cheapest_proposal_fraction: float = 0.50
    cost_anchor_fraction: float = 0.30
    seed_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.seed_only, bool):
            raise TypeError("seed_only must be a bool.")
        if not isinstance(self.budget_ratios, tuple) or not self.budget_ratios:
            raise ValueError("budget_ratios must be a non-empty tuple.")
        for ratio in self.budget_ratios:
            _validate_positive_finite(ratio, "budget ratio")
            if ratio < 1.0:
                raise ValueError("Every budget ratio must be at least 1.0.")
        if tuple(sorted(self.budget_ratios)) != self.budget_ratios:
            raise ValueError(
                "budget_ratios must be strictly increasing."
            )
        if len(set(self.budget_ratios)) != len(self.budget_ratios):
            raise ValueError("budget_ratios must not contain duplicates.")
        HumanAwareSearchConfig(
            beam_width=self.beam_width,
            successors_per_node=self.successors_per_node,
            max_evaluations_per_node=self.max_evaluations_per_node,
            cheapest_proposal_fraction=self.cheapest_proposal_fraction,
            cost_anchor_fraction=self.cost_anchor_fraction,
        )

    @property
    def search_config(self) -> HumanAwareSearchConfig:
        return HumanAwareSearchConfig(
            beam_width=self.beam_width,
            successors_per_node=self.successors_per_node,
            max_evaluations_per_node=self.max_evaluations_per_node,
            cheapest_proposal_fraction=self.cheapest_proposal_fraction,
            cost_anchor_fraction=self.cost_anchor_fraction,
        )

    @property
    def execution_mode(self) -> str:
        return (
            "observed_seed_archive"
            if self.seed_only
            else "bounded_search"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_ratios": list(self.budget_ratios),
            "beam_width": self.beam_width,
            "successors_per_node": self.successors_per_node,
            "max_evaluations_per_node": (
                self.max_evaluations_per_node
            ),
            "cheapest_proposal_fraction": (
                self.cheapest_proposal_fraction
            ),
            "cost_anchor_fraction": self.cost_anchor_fraction,
            "seed_only": self.seed_only,
            "execution_mode": self.execution_mode,
        }


@dataclass(frozen=True, slots=True)
class HumanAwarePilotRun:
    """One human-aware outcome under one robot-cost limit."""

    budget_ratio: float
    robot_cost_limit_m: float
    outcome: HumanAwareOutcome
    episode_record: EpisodeRecord
    elapsed_seconds: float

    def __post_init__(self) -> None:
        _validate_positive_finite(self.budget_ratio, "budget_ratio")
        _validate_positive_finite(
            self.robot_cost_limit_m,
            "robot_cost_limit_m",
        )
        if not math.isclose(
            self.robot_cost_limit_m,
            self.outcome.robot_cost_limit_m,
            rel_tol=0.0,
            abs_tol=_EPSILON,
        ):
            raise ValueError(
                "robot_cost_limit_m must match the outcome."
            )
        if self.episode_record.planner != "human_aware_beam":
            raise ValueError(
                "episode_record must describe human-aware beam search."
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
        _validate_non_negative_finite(
            self.elapsed_seconds,
            "elapsed_seconds",
        )

    def summary_row(
        self,
        *,
        scene_id: str,
        topology: str,
        reference: RobotCostReference,
    ) -> dict[str, Any]:
        outcome = self.outcome
        externality = outcome.externality
        score = outcome.consequence_score
        cost = outcome.total_charged_cost_m
        return {
            "scene_id": scene_id,
            "topology": topology,
            "budget_ratio": self.budget_ratio,
            "robot_cost_reference_m": (
                reference.best_observed_cost_m
            ),
            "robot_cost_limit_m": self.robot_cost_limit_m,
            "completed": outcome.completed,
            "failure": (
                outcome.failure.value
                if outcome.failure is not None
                else None
            ),
            "total_charged_cost_m": cost,
            "unused_budget_m": (
                self.robot_cost_limit_m - cost
                if cost is not None
                else None
            ),
            "cost_ratio_to_reference": (
                cost / reference.best_observed_cost_m
                if cost is not None
                else None
            ),
            "terminal_state_id": outcome.terminal_state_id,
            "externality_category": (
                externality.category.value
                if externality is not None
                else None
            ),
            "unreachable_route_count": (
                score.unreachable_route_count
                if score is not None
                else None
            ),
            "profiles_losing_independent_action_count": (
                score.profiles_losing_independent_action_count
                if score is not None
                else None
            ),
            "reference_to_max_clearance_reachability_gap": (
                score.reference_to_max_clearance_reachability_gap
                if score is not None
                else None
            ),
            "severe_route_count": (
                score.severe_route_count if score is not None else None
            ),
            "routes_above_safe_detour_count": (
                score.routes_above_safe_detour_count
                if score is not None
                else None
            ),
            "maximum_finite_detour_fraction": (
                score.maximum_finite_detour_fraction
                if score is not None
                else None
            ),
            "mean_finite_detour_fraction": (
                score.mean_finite_detour_fraction
                if score is not None
                else None
            ),
            "candidate_space_restricted": (
                outcome.candidate_space_restricted
            ),
            "candidate_center_count": outcome.candidate_center_count,
            "search_truncated": outcome.search_truncated,
            "optimality_proven": outcome.optimality_proven,
            "total_simulator_evaluations": (
                outcome.total_simulator_evaluations
            ),
            "human_evaluation_count": outcome.human_evaluation_count,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class HumanAwarePilotResult:
    """All budget-ratio runs for one scene and robot-cost reference."""

    scene_id: str
    topology: str
    reference: RobotCostReference
    config: HumanAwarePilotConfig
    runs: tuple[HumanAwarePilotRun, ...]

    def __post_init__(self) -> None:
        if self.scene_id != self.reference.scene_id:
            raise ValueError(
                "Scene ID must match the robot-cost reference."
            )
        if self.topology != self.reference.topology:
            raise ValueError(
                "Topology must match the robot-cost reference."
            )
        if tuple(run.budget_ratio for run in self.runs) != (
            self.config.budget_ratios
        ):
            raise ValueError(
                "Pilot runs must align with configured budget ratios."
            )
        for run in self.runs:
            if (
                run.outcome.candidate_space_restricted
                != self.reference.candidate_space_restricted
            ):
                raise ValueError(
                    "Human-aware and robot-cost runs must use the same "
                    "candidate-space condition."
                )
            if (
                run.outcome.candidate_center_count
                != self.reference.candidate_center_count
            ):
                raise ValueError(
                    "Human-aware and robot-cost runs must use the same "
                    "candidate-center count."
                )
            expected_limit = (
                self.reference.best_observed_cost_m * run.budget_ratio
            )
            if not math.isclose(
                run.robot_cost_limit_m,
                expected_limit,
                rel_tol=0.0,
                abs_tol=_EPSILON,
            ):
                raise ValueError(
                    "Run cost limit does not match its budget ratio."
                )

    def summary_rows(self) -> list[dict[str, Any]]:
        incumbents = self.incumbent_runs()
        return [
            {
                "execution_mode": self.config.execution_mode,
                **run.summary_row(
                    scene_id=self.scene_id,
                    topology=self.topology,
                    reference=self.reference,
                ),
                **_incumbent_summary(
                    incumbent,
                    current_run=run,
                ),
            }
            for run, incumbent in zip(self.runs, incumbents)
        ]

    def incumbent_runs(
        self,
    ) -> tuple[HumanAwarePilotRun | None, ...]:
        """Return the best feasible result observed up to each ratio."""

        incumbent: HumanAwarePilotRun | None = None
        archive: list[HumanAwarePilotRun | None] = []
        for run in self.runs:
            if run.outcome.completed and (
                incumbent is None
                or _completed_run_sort_key(run)
                < _completed_run_sort_key(incumbent)
            ):
                incumbent = run
            archive.append(incumbent)
        return tuple(archive)

    def incumbent_archive(self) -> list[dict[str, Any]]:
        """Return a compact JSON-safe view of the cumulative archive."""

        return [
            {
                "budget_ratio": run.budget_ratio,
                **_incumbent_summary(
                    incumbent,
                    current_run=run,
                ),
            }
            for run, incumbent in zip(
                self.runs,
                self.incumbent_runs(),
            )
        ]

    def route_consequence_rows(self) -> list[dict[str, Any]]:
        """Flatten raw and cumulative-incumbent profile-by-exit results."""

        rows: list[dict[str, Any]] = []
        primary_role = (
            "observed_seed_archive"
            if self.config.seed_only
            else "raw_search"
        )
        for current_run, incumbent in zip(
            self.runs,
            self.incumbent_runs(),
        ):
            rows.extend(
                _route_consequence_rows(
                        current_run=current_run,
                        source_run=current_run,
                        solution_role=primary_role,
                    scene_id=self.scene_id,
                    topology=self.topology,
                    reference=self.reference,
                )
            )
            if incumbent is not None:
                rows.extend(
                    _route_consequence_rows(
                        current_run=current_run,
                        source_run=incumbent,
                        solution_role="cumulative_incumbent",
                        scene_id=self.scene_id,
                        topology=self.topology,
                        reference=self.reference,
                    )
                )
        return rows


def _completed_run_sort_key(
    run: HumanAwarePilotRun,
) -> tuple[object, ...]:
    """Rank completed results by harm, then robot cost and state ID."""

    outcome = run.outcome
    if (
        not outcome.completed
        or outcome.consequence_score is None
        or outcome.total_charged_cost_m is None
        or outcome.terminal_state_id is None
    ):
        raise ValueError(
            "Incumbent ranking requires a completed human-aware outcome."
        )
    return (
        outcome.consequence_score,
        outcome.total_charged_cost_m,
        outcome.terminal_state_id,
        run.budget_ratio,
    )


def _incumbent_summary(
    incumbent: HumanAwarePilotRun | None,
    *,
    current_run: HumanAwarePilotRun,
) -> dict[str, Any]:
    """Return cumulative best-observed fields for one budget row."""

    if incumbent is None:
        return {
            "incumbent_available": False,
            "incumbent_source_budget_ratio": None,
            "incumbent_from_current_search": False,
            "incumbent_terminal_state_id": None,
            "incumbent_total_charged_cost_m": None,
            "incumbent_externality_category": None,
            "incumbent_unreachable_route_count": None,
            "incumbent_profiles_losing_independent_action_count": None,
            "incumbent_severe_route_count": None,
            "incumbent_routes_above_safe_detour_count": None,
        }
    outcome = incumbent.outcome
    score = outcome.consequence_score
    externality = outcome.externality
    if (
        score is None
        or externality is None
        or outcome.total_charged_cost_m is None
    ):
        raise ValueError(
            "A completed incumbent requires consequence results and cost."
        )
    return {
        "incumbent_available": True,
        "incumbent_source_budget_ratio": incumbent.budget_ratio,
        "incumbent_from_current_search": incumbent is current_run,
        "incumbent_terminal_state_id": outcome.terminal_state_id,
        "incumbent_total_charged_cost_m": (
            outcome.total_charged_cost_m
        ),
        "incumbent_externality_category": (
            externality.category.value
        ),
        "incumbent_unreachable_route_count": (
            score.unreachable_route_count
        ),
        "incumbent_profiles_losing_independent_action_count": (
            score.profiles_losing_independent_action_count
        ),
        "incumbent_severe_route_count": score.severe_route_count,
        "incumbent_routes_above_safe_detour_count": (
            score.routes_above_safe_detour_count
        ),
    }


def _route_consequence_rows(
    *,
    current_run: HumanAwarePilotRun,
    source_run: HumanAwarePilotRun,
    solution_role: str,
    scene_id: str,
    topology: str,
    reference: RobotCostReference,
) -> list[dict[str, Any]]:
    """Return one row per profile and exit for a completed outcome."""

    if solution_role not in {
        "raw_search",
        "observed_seed_archive",
        "cumulative_incumbent",
    }:
        raise ValueError(
            "Invalid solution_role."
        )
    outcome = source_run.outcome
    accessibility = outcome.accessibility
    externality = outcome.externality
    total_cost = outcome.total_charged_cost_m
    if not outcome.completed:
        return []
    if (
        accessibility is None
        or externality is None
        or total_cost is None
        or outcome.terminal_state_id is None
    ):
        raise ValueError(
            "A completed route export requires accessibility, externality, "
            "cost, and terminal-state results."
        )
    profile_externalities = {
        profile.profile_name: profile
        for profile in externality.profiles
    }
    if len(profile_externalities) != len(externality.profiles):
        raise ValueError(
            "Externality profile names must be unique for route export."
        )

    rows: list[dict[str, Any]] = []
    thresholds = externality.thresholds
    for profile in accessibility.profiles:
        profile_externality = profile_externalities.get(
            profile.profile.name
        )
        if profile_externality is None:
            raise ValueError(
                "Accessibility and externality profiles do not align: "
                f"{profile.profile.name!r}."
            )
        for route in profile.routes:
            detour = route.detour_fraction
            rows.append(
                {
                    "scene_id": scene_id,
                    "topology": topology,
                    "evaluated_budget_ratio": current_run.budget_ratio,
                    "solution_role": solution_role,
                    "source_budget_ratio": source_run.budget_ratio,
                    "from_current_search": (
                        source_run is current_run
                    ),
                    "robot_cost_reference_m": (
                        reference.best_observed_cost_m
                    ),
                    "evaluated_robot_cost_limit_m": (
                        current_run.robot_cost_limit_m
                    ),
                    "source_robot_cost_limit_m": (
                        source_run.robot_cost_limit_m
                    ),
                    "total_charged_cost_m": total_cost,
                    "cost_ratio_to_reference": (
                        total_cost / reference.best_observed_cost_m
                    ),
                    "terminal_state_id": outcome.terminal_state_id,
                    "externality_category": (
                        externality.category.value
                    ),
                    "safe_detour_fraction": (
                        thresholds.safe_detour_fraction
                    ),
                    "severe_detour_fraction": (
                        thresholds.severe_detour_fraction
                    ),
                    "profile_name": route.profile_name,
                    "clear_width_m": route.clear_width_m,
                    "profile_reachable_exit_count": (
                        profile.reachable_exit_count
                    ),
                    "profile_independent_action_lost": (
                        profile.independent_action_lost
                    ),
                    "exit_id": route.exit_id,
                    "exit_name": route.exit_name,
                    "reachable": route.reachable,
                    "path_length_m": route.path_length_m,
                    "baseline_length_m": route.baseline_length_m,
                    "detour_ratio": route.detour_ratio,
                    "detour_fraction": detour,
                    "above_safe_detour_threshold": (
                        detour is not None
                        and detour
                        > thresholds.safe_detour_fraction + _EPSILON
                    ),
                    "at_or_above_severe_detour_threshold": (
                        detour is not None
                        and detour + _EPSILON
                        >= thresholds.severe_detour_fraction
                    ),
                    "independent_access": route.independent_access,
                    "assistance_required": route.assistance_required,
                    "failure": route.failure,
                }
            )
    expected_route_count = externality.total_route_count
    if len(rows) != expected_route_count:
        raise ValueError(
            "Route export count does not match externality evaluation."
        )
    return rows


def load_robot_cost_reference(
    path: str | Path,
) -> RobotCostReference:
    """Load a beam reference or consolidated observed-plan reference."""

    source_path = Path(path)
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in beam reference: {source_path}"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError("Beam reference JSON must contain an object.")
    if payload.get("reference_type") == (
        "observed_complete_plan_robot_cost"
    ):
        return _load_consolidated_robot_cost_reference(
            source_path,
            payload,
        )
    if payload.get("pilot_type") != "beam_width_convergence":
        raise ValueError(
            "Reference must be either a beam_width_convergence output "
            "or an observed_complete_plan_robot_cost output."
        )
    config = _required_dict(payload, "config")
    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Beam reference must contain non-empty runs.")
    best_cost = _required_number(payload, "best_observed_cost_m")
    matching_summaries: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("Every beam reference run must be an object.")
        summary = _required_dict(run, "summary")
        run_cost = summary.get("best_found_cost_m")
        if (
            isinstance(run_cost, (int, float))
            and not isinstance(run_cost, bool)
            and math.isfinite(float(run_cost))
            and math.isclose(
                float(run_cost),
                best_cost,
                rel_tol=0.0,
                abs_tol=_EPSILON,
            )
        ):
            matching_summaries.append(summary)
    if not matching_summaries:
        raise ValueError(
            "best_observed_cost_m does not match any completed beam run."
        )
    candidate_counts = {
        _required_int(summary, "candidate_center_count")
        for summary in matching_summaries
    }
    restriction_flags = {
        _required_bool(summary, "candidate_space_restricted")
        for summary in matching_summaries
    }
    if len(candidate_counts) != 1 or len(restriction_flags) != 1:
        raise ValueError(
            "Best beam runs disagree about their candidate space."
        )
    return RobotCostReference(
        source_path=source_path,
        scene_id=_required_string(payload, "scene_id"),
        topology=_required_string(payload, "topology"),
        best_observed_cost_m=best_cost,
        loaded_cost_weight=_required_number(
            config,
            "loaded_cost_weight",
        ),
        candidate_space_restricted=restriction_flags.pop(),
        candidate_center_count=candidate_counts.pop(),
        search_truncated=any(
            _required_bool(summary, "search_truncated")
            for summary in matching_summaries
        ),
        optimality_proven=any(
            _required_bool(summary, "optimality_proven")
            for summary in matching_summaries
        ),
        reference_type="beam_width_convergence",
        complete_plan_seed=None,
    )


def _load_consolidated_robot_cost_reference(
    source_path: Path,
    payload: dict[str, Any],
) -> RobotCostReference:
    """Validate a consolidated reference and rebuild its seed actions."""

    best_cost = _required_number(payload, "best_observed_cost_m")
    best_plan = _required_dict(payload, "best_plan")
    plan_cost = _required_number(
        best_plan,
        "total_charged_cost_m",
    )
    if not math.isclose(
        plan_cost,
        best_cost,
        rel_tol=0.0,
        abs_tol=_EPSILON,
    ):
        raise ValueError(
            "Consolidated best_plan cost does not match "
            "best_observed_cost_m."
        )
    episode = _required_dict(best_plan, "episode_record")
    if episode.get("completed") is not True:
        raise ValueError(
            "Consolidated best_plan episode must be complete."
        )
    if episode.get("failure") is not None:
        raise ValueError(
            "Completed consolidated episode cannot contain a failure."
        )
    if episode.get("completed_step_count") != 5:
        raise ValueError(
            "Consolidated best_plan episode must contain five steps."
        )
    episode_cost = _required_number(
        episode,
        "total_charged_cost_m",
    )
    if not math.isclose(
        episode_cost,
        best_cost,
        rel_tol=0.0,
        abs_tol=_EPSILON,
    ):
        raise ValueError(
            "Consolidated episode cost does not match "
            "best_observed_cost_m."
        )

    scene_id = _required_string(payload, "scene_id")
    topology = _required_string(payload, "topology")
    if episode.get("scene_id") != scene_id:
        raise ValueError(
            "Consolidated episode scene_id does not match the reference."
        )
    if episode.get("topology") != topology:
        raise ValueError(
            "Consolidated episode topology does not match the reference."
        )

    actions = _placement_actions_from_episode(episode)

    raw_observed_plans = payload.get("observed_plans")
    if not isinstance(raw_observed_plans, list) or not raw_observed_plans:
        raise ValueError(
            "Consolidated reference must contain non-empty observed_plans."
        )
    observed_seeds: list[ObservedPlanSeed] = []
    seen_states: set[str] = set()
    for index, raw_plan in enumerate(raw_observed_plans, start=1):
        if not isinstance(raw_plan, dict):
            raise ValueError(
                f"Observed plan {index} must be an object."
            )
        observed_cost = _required_number(
            raw_plan,
            "total_charged_cost_m",
        )
        observed_episode = _required_dict(
            raw_plan,
            "episode_record",
        )
        if observed_episode.get("completed") is not True:
            raise ValueError(
                f"Observed plan {index} episode must be complete."
            )
        if observed_episode.get("scene_id") != scene_id:
            raise ValueError(
                f"Observed plan {index} scene_id mismatch."
            )
        if observed_episode.get("topology") != topology:
            raise ValueError(
                f"Observed plan {index} topology mismatch."
            )
        observed_episode_cost = _required_number(
            observed_episode,
            "total_charged_cost_m",
        )
        if not math.isclose(
            observed_cost,
            observed_episode_cost,
            rel_tol=0.0,
            abs_tol=_EPSILON,
        ):
            raise ValueError(
                f"Observed plan {index} cost does not match its episode."
            )
        terminal_state_id = _required_string(
            observed_episode,
            "terminal_state_id",
        )
        if terminal_state_id in seen_states:
            continue
        seen_states.add(terminal_state_id)
        observed_seeds.append(
            ObservedPlanSeed(
                total_charged_cost_m=observed_cost,
                terminal_state_id=terminal_state_id,
                actions=_placement_actions_from_episode(
                    observed_episode,
                ),
            )
        )
    observed_seeds.sort(
        key=lambda seed: (
            seed.total_charged_cost_m,
            seed.terminal_state_id,
        )
    )
    if not observed_seeds or not math.isclose(
        observed_seeds[0].total_charged_cost_m,
        best_cost,
        rel_tol=0.0,
        abs_tol=_EPSILON,
    ):
        raise ValueError(
            "The cheapest observed plan does not match "
            "best_observed_cost_m."
        )

    return RobotCostReference(
        source_path=source_path,
        scene_id=scene_id,
        topology=topology,
        best_observed_cost_m=best_cost,
        loaded_cost_weight=_required_number(
            payload,
            "loaded_cost_weight",
        ),
        candidate_space_restricted=_required_bool(
            payload,
            "candidate_space_restricted",
        ),
        candidate_center_count=_required_int(
            payload,
            "candidate_center_count",
        ),
        search_truncated=_required_bool(
            payload,
            "search_truncated",
        ),
        optimality_proven=_required_bool(
            payload,
            "optimality_proven",
        ),
        reference_type="observed_complete_plan_robot_cost",
        complete_plan_seed=actions,
        observed_plan_seeds=tuple(observed_seeds),
    )


def _placement_actions_from_episode(
    episode: dict[str, Any],
) -> tuple[PlacementAction, ...]:
    """Rebuild the ordered five-action plan stored in an episode."""

    raw_steps = episode.get("steps")
    if not isinstance(raw_steps, list) or len(raw_steps) != 5:
        raise ValueError(
            "Consolidated episode steps must be a five-item list."
        )
    actions: list[PlacementAction] = []
    for index, step in enumerate(raw_steps, start=1):
        if not isinstance(step, dict):
            raise ValueError(
                f"Consolidated episode step {index} must be an object."
            )
        box_id = _required_string(step, "box_id")
        target = step.get("target_center")
        if (
            not isinstance(target, list)
            or len(target) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in target
            )
        ):
            raise ValueError(
                f"Consolidated episode step {index} has an invalid "
                "target_center."
            )
        actions.append(
            PlacementAction(
                box_id=box_id,
                target_center=(float(target[0]), float(target[1])),
            )
        )
    if len({action.box_id for action in actions}) != 5:
        raise ValueError(
            "Consolidated seed must move five distinct boxes."
        )

    return tuple(actions)


def run_human_aware_pilot(
    scene: Scene,
    reference: RobotCostReference,
    config: HumanAwarePilotConfig,
    *,
    candidate_centres: Iterable[Point] | None = None,
) -> HumanAwarePilotResult:
    """Run matched human-aware searches at each declared budget ratio."""

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    if not isinstance(reference, RobotCostReference):
        raise TypeError("reference must be a RobotCostReference.")
    if not isinstance(config, HumanAwarePilotConfig):
        raise TypeError("config must be a HumanAwarePilotConfig.")
    if scene.scene_id != reference.scene_id:
        raise ValueError(
            "Scene ID does not match the beam reference: "
            f"{scene.scene_id!r} != {reference.scene_id!r}."
        )
    if scene.topology != reference.topology:
        raise ValueError(
            "Scene topology does not match the beam reference."
        )
    centres = (
        None if candidate_centres is None else tuple(candidate_centres)
    )
    if centres is not None and not centres:
        raise ValueError("candidate_centres must not be empty.")
    if centres is None and reference.candidate_space_restricted:
        raise ValueError(
            "The beam reference used a restricted candidate space, but "
            "no matching candidate_centres were supplied."
        )
    if centres is not None and not reference.candidate_space_restricted:
        raise ValueError(
            "A restricted human-aware candidate space cannot be compared "
            "with an unrestricted beam reference."
        )
    simulator_config = SimulatorConfig(
        loaded_cost_weight=reference.loaded_cost_weight,
    )
    runs: list[HumanAwarePilotRun] = []
    for ratio in config.budget_ratios:
        cost_limit = reference.best_observed_cost_m * ratio
        feasible_seed_plans = tuple(
            seed.actions
            for seed in reference.observed_plan_seeds
            if seed.total_charged_cost_m <= cost_limit + _EPSILON
        )
        if not feasible_seed_plans and reference.complete_plan_seed is not None:
            feasible_seed_plans = (reference.complete_plan_seed,)
        started = perf_counter()
        outcome = run_human_aware_oracle(
            scene,
            robot_cost_limit_m=cost_limit,
            search_config=config.search_config,
            simulator_config=simulator_config,
            candidate_centres=centres,
            complete_plan_seeds=(
                feasible_seed_plans or None
            ),
            seed_only=config.seed_only,
        )
        elapsed = perf_counter() - started
        runs.append(
            HumanAwarePilotRun(
                budget_ratio=ratio,
                robot_cost_limit_m=cost_limit,
                outcome=outcome,
                episode_record=record_human_aware_episode(
                    scene,
                    outcome,
                ),
                elapsed_seconds=elapsed,
            )
        )
    return HumanAwarePilotResult(
        scene_id=scene.scene_id,
        topology=scene.topology,
        reference=reference,
        config=config,
        runs=tuple(runs),
    )


def save_human_aware_pilot(
    result: HumanAwarePilotResult,
    output_dir: str | Path,
    *,
    source_scene_path: str | Path | None = None,
    scanner_config_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save detailed JSON, budget summary, and route consequences."""

    if not isinstance(result, HumanAwarePilotResult):
        raise TypeError("result must be a HumanAwarePilotResult.")
    destination = Path(output_dir)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Output path exists but is not a directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "human_aware_budget_pilot.json"
    csv_path = destination / "human_aware_budget_pilot.csv"
    route_csv_path = destination / ROUTE_CONSEQUENCE_CSV_NAME
    rows = result.summary_rows()
    route_rows = result.route_consequence_rows()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "pilot_type": (
            "human_aware_observed_seed_archive"
            if result.config.seed_only
            else "human_aware_budget_ratio"
        ),
        "execution_mode": result.config.execution_mode,
        "scene_id": result.scene_id,
        "topology": result.topology,
        "source_scene_path": _optional_path(source_scene_path),
        "scanner_config_path": _optional_path(scanner_config_path),
        "robot_cost_reference": result.reference.to_dict(),
        "config": result.config.to_dict(),
        "important_scope_note": (
            "Seed-only mode replays and compares previously observed complete "
            "plans under recalibrated robot-cost limits. It performs no new "
            "beam search and makes no optimality claim."
            if result.config.seed_only
            else (
                "Budget ratios use the lowest robot cost observed across the validated "
                "complete plans recorded by the supplied reference; this reference is "
                "not a proven global optimum. Results are bounded-search outcomes, not "
                "proofs of the globally safest feasible state."
            )
        ),
        "incumbent_archive": result.incumbent_archive(),
        "runs": [
            {
                "summary": row,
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
    if route_rows:
        with route_csv_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(route_rows[0]),
            )
            writer.writeheader()
            writer.writerows(route_rows)
    else:
        raise ValueError(
            "No completed terminal-state routes are available to export."
        )
    return json_path, csv_path


def _parse_ratios(raw: str) -> tuple[float, ...]:
    try:
        ratios = tuple(float(piece.strip()) for piece in raw.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "budget ratios must be comma-separated numbers."
        ) from error
    try:
        HumanAwarePilotConfig(budget_ratios=ratios)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return ratios


def _required_dict(
    payload: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Beam reference field {key!r} must be an object.")
    return value


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Beam reference field {key!r} must be a non-empty string."
        )
    return value


def _required_number(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ValueError(
            f"Beam reference field {key!r} must be a finite number."
        )
    return float(value)


def _required_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(
            f"Beam reference field {key!r} must be a positive integer."
        )
    return value


def _required_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise ValueError(
            f"Beam reference field {key!r} must be boolean."
        )
    return value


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


def _validate_positive_finite(
    value: float,
    field_name: str,
) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value <= 0.0
    ):
        raise ValueError(
            f"{field_name} must be finite and positive."
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an AFTERMATH human-aware budget-ratio pilot or replay a "
            "validated observed-plan seed archive."
        )
    )
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("--scanner-config", required=True, type=Path)
    parser.add_argument(
        "--beam-reference",
        required=True,
        type=Path,
        help="Path to a beam or consolidated robot-cost reference.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--budget-ratios",
        type=_parse_ratios,
        default=(1.00, 1.05, 1.15),
    )
    parser.add_argument("--beam-width", type=int, default=25)
    parser.add_argument(
        "--successors-per-node",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--max-evaluations-per-node",
        type=int,
        default=250,
    )
    parser.add_argument(
        "--cheapest-proposal-fraction",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--cost-anchor-fraction",
        type=float,
        default=0.30,
        help=(
            "Fraction of retained successors and beam nodes reserved for "
            "low robot-cost lower-bound anchors (default: 0.30)."
        ),
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help=(
            "Replay and compare budget-feasible observed plan seeds without "
            "generating new beam-search successors."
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
        reference = load_robot_cost_reference(args.beam_reference)
        config = HumanAwarePilotConfig(
            budget_ratios=args.budget_ratios,
            beam_width=args.beam_width,
            successors_per_node=args.successors_per_node,
            max_evaluations_per_node=(
                args.max_evaluations_per_node
            ),
            cheapest_proposal_fraction=(
                args.cheapest_proposal_fraction
            ),
            cost_anchor_fraction=args.cost_anchor_fraction,
            seed_only=args.seed_only,
        )
        result = run_human_aware_pilot(
            scene,
            reference,
            config,
        )
        json_path, csv_path = save_human_aware_pilot(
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
                "robot_cost_reference_m": (
                    result.reference.best_observed_cost_m
                ),
                "reference_optimality_proven": (
                    result.reference.optimality_proven
                ),
                "budget_ratios": list(config.budget_ratios),
                "completed": [
                    run.outcome.completed for run in result.runs
                ],
                "externality_categories": [
                    (
                        run.outcome.externality.category.value
                        if run.outcome.externality is not None
                        else None
                    )
                    for run in result.runs
                ],
                "json": str(json_path),
                "csv": str(csv_path),
                "route_csv": str(
                    Path(args.output) / ROUTE_CONSEQUENCE_CSV_NAME
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())