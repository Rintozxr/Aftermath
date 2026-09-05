"""Run a bounded human-aware budget-ratio pilot for AFTERMATH."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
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

from core.actions import PlacementAction, iter_placement_centres
from core.episode import run_episode
from core.scene import Scene, load_scene
from core.simulator import SimulatorConfig
from evaluation.accessibility import evaluate_accessibility
from evaluation.episode_records import (
    EpisodeRecord,
    SCHEMA_VERSION,
    record_human_aware_episode,
)
from planners.human_aware_oracle import (
    HumanAwareOutcome,
    HumanAwareSearchConfig,
    _consequence_score,
    run_human_aware_oracle,
)
from evaluation.externality import evaluate_externality


Point = tuple[float, float]
_EPSILON = 1e-9
ROUTE_CONSEQUENCE_CSV_NAME = "human_aware_route_consequences.csv"
HUMAN_AWARE_PILOT_IMPLEMENTATION_VERSION = "raw_beam_archive_v9"


@dataclass(frozen=True, slots=True)
class RobotCostReference:
    """Robot-cost anchor loaded from a beam pilot or exact certificate."""

    source_path: Path
    scene_id: str
    topology: str
    best_observed_cost_m: float
    loaded_cost_weight: float
    candidate_space_restricted: bool
    candidate_center_count: int | None
    search_truncated: bool
    optimality_proven: bool
    reference_type: str = "beam_width_convergence"
    exact_actions: tuple[PlacementAction, ...] | None = None
    exact_terminal_state_id: str | None = None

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
        if self.candidate_center_count is not None and (
            not isinstance(self.candidate_center_count, int)
            or isinstance(self.candidate_center_count, bool)
            or self.candidate_center_count < 1
        ):
            raise ValueError(
                "candidate_center_count must be None or a positive integer."
            )
        if self.reference_type not in {
            "beam_width_convergence",
            "exact_robot_cost_certificate",
        }:
            raise ValueError("Unsupported robot-cost reference_type.")
        if self.reference_type == "exact_robot_cost_certificate" and (
            self.candidate_space_restricted
            or self.search_truncated
            or not self.optimality_proven
        ):
            raise ValueError(
                "An exact reference must be unrestricted, untruncated, and proven."
            )
        if self.reference_type == "exact_robot_cost_certificate" and (
            not self.exact_actions or self.exact_terminal_state_id is None
        ):
            raise ValueError(
                "An exact reference must contain a replayable optimal plan."
            )
        if self.reference_type != "exact_robot_cost_certificate" and (
            self.exact_actions is not None
            or self.exact_terminal_state_id is not None
        ):
            raise ValueError(
                "Only an exact reference may contain an exact optimal plan."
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
            "exact_plan_available": self.exact_actions is not None,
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

    def __post_init__(self) -> None:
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
        }


@dataclass(frozen=True, slots=True)
class HumanAwarePilotRun:
    """One human-aware outcome under one robot-cost limit."""

    budget_ratio: float
    robot_cost_limit_m: float
    outcome: HumanAwareOutcome
    episode_record: EpisodeRecord
    elapsed_seconds: float
    raw_beam_completed: bool
    incumbent_source: str
    raw_beam_outcome: HumanAwareOutcome
    raw_beam_episode_record: EpisodeRecord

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
        if self.incumbent_source not in {
            "human_aware_beam",
            "exact_reference",
        }:
            raise ValueError("Unsupported incumbent_source.")
        if self.incumbent_source == "human_aware_beam" and (
            self.raw_beam_completed != self.outcome.completed
        ):
            raise ValueError(
                "A beam incumbent must preserve raw beam completion."
            )
        if self.incumbent_source == "exact_reference" and (
            not self.outcome.completed
        ):
            raise ValueError("An exact-reference incumbent must be complete.")
        if self.raw_beam_completed != self.raw_beam_outcome.completed:
            raise ValueError(
                "raw_beam_completed must match raw_beam_outcome."
            )
        if not math.isclose(
            self.raw_beam_outcome.robot_cost_limit_m,
            self.robot_cost_limit_m,
            rel_tol=0.0,
            abs_tol=_EPSILON,
        ):
            raise ValueError(
                "Raw beam and selected outcomes must use the same cost limit."
            )
        if (
            self.raw_beam_episode_record.completed
            != self.raw_beam_outcome.completed
            or self.raw_beam_episode_record.terminal_state_id
            != self.raw_beam_outcome.terminal_state_id
        ):
            raise ValueError(
                "Raw beam episode record must match raw_beam_outcome."
            )

    def raw_beam_run(self) -> HumanAwarePilotRun:
        """Return a self-describing view of the unmodified beam result."""

        return HumanAwarePilotRun(
            budget_ratio=self.budget_ratio,
            robot_cost_limit_m=self.robot_cost_limit_m,
            outcome=self.raw_beam_outcome,
            episode_record=self.raw_beam_episode_record,
            elapsed_seconds=self.elapsed_seconds,
            raw_beam_completed=self.raw_beam_completed,
            incumbent_source="human_aware_beam",
            raw_beam_outcome=self.raw_beam_outcome,
            raw_beam_episode_record=self.raw_beam_episode_record,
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
            "raw_beam_completed": self.raw_beam_completed,
            "incumbent_source": self.incumbent_source,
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
        for current_run, incumbent in zip(
            self.runs,
            self.incumbent_runs(),
        ):
            raw_run = current_run.raw_beam_run()
            rows.extend(
                _route_consequence_rows(
                    current_run=current_run,
                    source_run=raw_run,
                    solution_role="raw_beam",
                    from_current_search=True,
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
                        from_current_search=(incumbent is current_run),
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
    from_current_search: bool,
    scene_id: str,
    topology: str,
    reference: RobotCostReference,
) -> list[dict[str, Any]]:
    """Return one row per profile and exit for a completed outcome."""

    if solution_role not in {"raw_beam", "cumulative_incumbent"}:
        raise ValueError(
            "solution_role must be raw_beam or cumulative_incumbent."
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
                        from_current_search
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
    """Load and validate a beam-convergence or exact robot-cost anchor."""

    source_path = Path(path)
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in robot-cost reference: {source_path}"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError("Robot-cost reference JSON must contain an object.")
    if payload.get("reference_type") == "exact_robot_cost_certificate":
        return _load_exact_robot_cost_reference(source_path, payload)
    if payload.get("pilot_type") != "beam_width_convergence":
        raise ValueError("Unsupported robot-cost reference format.")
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
    )


def _load_exact_robot_cost_reference(
    source_path: Path,
    payload: dict[str, Any],
) -> RobotCostReference:
    """Validate the self-contained certificate archive before anchoring runs."""

    if _required_bool(payload, "optimality_proven") is not True:
        raise ValueError("Exact reference must have optimality_proven=true.")
    if _required_bool(
        payload,
        "independent_frozen_replay_validated",
    ) is not True:
        raise ValueError("Exact reference must have a validated frozen replay.")
    _required_int(payload, "optimal_terminal_state_count")
    exact_cost = _required_number(payload, "exact_optimal_cost_m")
    observed_cost = _required_number(payload, "best_observed_cost_m")
    if not math.isclose(
        exact_cost,
        observed_cost,
        rel_tol=0.0,
        abs_tol=_EPSILON,
    ):
        raise ValueError("Exact and observed reference costs disagree.")
    best_plan = _required_dict(payload, "best_plan")
    terminal_id = _required_string(best_plan, "terminal_state_id")
    episode = _required_dict(best_plan, "episode_record")
    if _required_bool(episode, "completed") is not True:
        raise ValueError("Exact reference episode must be complete.")
    if _required_string(episode, "terminal_state_id") != terminal_id:
        raise ValueError("Exact reference terminal IDs disagree.")
    if not math.isclose(
        _required_number(episode, "total_charged_cost_m"),
        exact_cost,
        rel_tol=0.0,
        abs_tol=_EPSILON,
    ):
        raise ValueError("Exact reference episode cost disagrees with certificate.")
    steps = episode.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Exact reference episode must contain non-empty steps.")
    if not all(isinstance(step, dict) for step in steps):
        raise ValueError("Every exact reference step must be an object.")
    step_cost = math.fsum(
        _required_number(step, "charged_cost_m") for step in steps
    )
    if not math.isclose(step_cost, exact_cost, rel_tol=0.0, abs_tol=_EPSILON):
        raise ValueError("Exact reference step costs do not sum to the optimum.")
    exact_actions: list[PlacementAction] = []
    for step in steps:
        box_id = _required_string(step, "box_id")
        target_raw = step.get("target_center")
        if (
            not isinstance(target_raw, list)
            or len(target_raw) != 2
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                for value in target_raw
            )
        ):
            raise ValueError(
                "Every exact reference step requires a finite target_center."
            )
        exact_actions.append(
            PlacementAction(
                box_id=box_id,
                target_center=(float(target_raw[0]), float(target_raw[1])),
            )
        )
    candidate_count_raw = payload.get("candidate_center_count")
    candidate_count = (
        None
        if candidate_count_raw is None
        else _required_int(payload, "candidate_center_count")
    )
    return RobotCostReference(
        source_path=source_path,
        scene_id=_required_string(payload, "scene_id"),
        topology=_required_string(payload, "topology"),
        best_observed_cost_m=exact_cost,
        loaded_cost_weight=_required_number(payload, "loaded_cost_weight"),
        candidate_space_restricted=False,
        candidate_center_count=candidate_count,
        search_truncated=False,
        optimality_proven=True,
        reference_type="exact_robot_cost_certificate",
        exact_actions=tuple(exact_actions),
        exact_terminal_state_id=terminal_id,
    )


def _replay_exact_reference_incumbent(
    scene: Scene,
    reference: RobotCostReference,
    *,
    robot_cost_limit_m: float,
    raw_beam_outcome: HumanAwareOutcome,
) -> HumanAwareOutcome:
    """Replay and evaluate the certified plan under the current budget."""

    if reference.exact_actions is None or reference.exact_terminal_state_id is None:
        raise ValueError("Exact reference does not contain a replayable plan.")
    replay = run_episode(
        scene,
        reference.exact_actions,
        budget_m=robot_cost_limit_m,
        config=raw_beam_outcome.simulator_config,
    )
    if not replay.completed or replay.terminal_state_id is None:
        raise ValueError("Certified exact plan failed frozen replay.")
    if replay.terminal_state_id != reference.exact_terminal_state_id:
        raise ValueError("Certified exact plan replay terminal ID mismatch.")
    if not math.isclose(
        replay.total_charged_cost_m,
        reference.best_observed_cost_m,
        rel_tol=0.0,
        abs_tol=_EPSILON,
    ):
        raise ValueError("Certified exact plan replay cost mismatch.")
    accessibility = evaluate_accessibility(scene, replay.final_state)
    externality = evaluate_externality(accessibility)
    return HumanAwareOutcome(
        completed=True,
        initial_state=replay.initial_state,
        final_state=replay.final_state,
        actions=tuple(
            step.executed_action
            for step in replay.step_outcomes
            if step.executed_action is not None
        ),
        step_outcomes=replay.step_outcomes,
        total_charged_cost_m=replay.total_charged_cost_m,
        terminal_state_id=replay.terminal_state_id,
        consequence_score=_consequence_score(externality),
        accessibility=accessibility,
        externality=externality,
        failure=None,
        robot_cost_limit_m=robot_cost_limit_m,
        search_config=raw_beam_outcome.search_config,
        simulator_config=raw_beam_outcome.simulator_config,
        layer_stats=raw_beam_outcome.layer_stats,
        human_evaluation_count=raw_beam_outcome.human_evaluation_count + 1,
        search_truncated=raw_beam_outcome.search_truncated,
        candidate_center_count=raw_beam_outcome.candidate_center_count,
        candidate_space_restricted=raw_beam_outcome.candidate_space_restricted,
    )


def _completed_outcome_sort_key(
    outcome: HumanAwareOutcome,
) -> tuple[object, ...]:
    """Rank feasible outcomes by harm, then cost and terminal ID."""

    if (
        not outcome.completed
        or outcome.consequence_score is None
        or outcome.total_charged_cost_m is None
        or outcome.terminal_state_id is None
    ):
        raise ValueError("Outcome ranking requires a complete outcome.")
    return (
        outcome.consequence_score,
        outcome.total_charged_cost_m,
        outcome.terminal_state_id,
    )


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
            "Scene ID does not match the robot-cost reference: "
            f"{scene.scene_id!r} != {reference.scene_id!r}."
        )
    if scene.topology != reference.topology:
        raise ValueError(
            "Scene topology does not match the robot-cost reference."
        )
    if (
        reference.reference_type == "exact_robot_cost_certificate"
        and reference.candidate_center_count is None
    ):
        reference = replace(
            reference,
            candidate_center_count=sum(1 for _ in iter_placement_centres(scene)),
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
        started = perf_counter()
        raw_beam_outcome = run_human_aware_oracle(
            scene,
            robot_cost_limit_m=cost_limit,
            search_config=config.search_config,
            simulator_config=simulator_config,
            candidate_centres=centres,
        )
        outcome = raw_beam_outcome
        incumbent_source = "human_aware_beam"
        if reference.reference_type == "exact_robot_cost_certificate":
            exact_outcome = _replay_exact_reference_incumbent(
                scene,
                reference,
                robot_cost_limit_m=cost_limit,
                raw_beam_outcome=raw_beam_outcome,
            )
            if (
                not raw_beam_outcome.completed
                or _completed_outcome_sort_key(exact_outcome)
                < _completed_outcome_sort_key(raw_beam_outcome)
            ):
                outcome = exact_outcome
                incumbent_source = "exact_reference"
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
                raw_beam_completed=raw_beam_outcome.completed,
                incumbent_source=incumbent_source,
                raw_beam_outcome=raw_beam_outcome,
                raw_beam_episode_record=record_human_aware_episode(
                    scene,
                    raw_beam_outcome,
                ),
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
        "pilot_type": "human_aware_budget_ratio",
        "scene_id": result.scene_id,
        "topology": result.topology,
        "source_scene_path": _optional_path(source_scene_path),
        "scanner_config_path": _optional_path(scanner_config_path),
        "robot_cost_reference": result.reference.to_dict(),
        "config": result.config.to_dict(),
        "important_scope_note": (
            "Budget ratios use the declared robot-cost reference; exact "
            "certificates are proven anchors, while legacy beam references "
            "may remain bounded estimates and are not a proven global optimum. "
            "Human-aware beam results are not "
            "proofs of the globally safest feasible state. When an exact "
            "reference is available, its independently replayed plan is a "
            "mandatory feasible incumbent; raw_beam_completed and "
            "incumbent_source preserve search provenance."
        ),
        "incumbent_archive": result.incumbent_archive(),
        "runs": [
            {
                "summary": row,
                "episode_record": run.episode_record.to_dict(),
                "raw_beam_summary": run.raw_beam_run().summary_row(
                    scene_id=result.scene_id,
                    topology=result.topology,
                    reference=result.reference,
                ),
                "raw_beam_episode_record": (
                    run.raw_beam_episode_record.to_dict()
                ),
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
            "Run an AFTERMATH human-aware budget-ratio pilot from a "
            "saved beam or exact robot-cost reference."
        )
    )
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("--scanner-config", required=True, type=Path)
    parser.add_argument(
        "--beam-reference",
        "--robot-cost-reference",
        required=True,
        type=Path,
        dest="beam_reference",
        help="Path to a beam-convergence or exact-certificate JSON output.",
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
                "raw_beam_completed": [
                    run.raw_beam_completed for run in result.runs
                ],
                "incumbent_source": [
                    run.incumbent_source for run in result.runs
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
