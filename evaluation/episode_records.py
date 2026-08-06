"""Planner-neutral episode records for AFTERMATH experiments."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

from core.scene import Scene
from core.simulator import SimulatorConfig, StepOutcome
from core.state import EpisodeState
from planners.beam_oracle import BeamLayerStats, BeamOracleOutcome
from planners.boltzmann import (
    BoltzmannDecision,
    BoltzmannEpisodeOutcome,
)
from planners.greedy import (
    GreedyDecision,
    GreedyEpisodeOutcome,
)
from planners.human_aware_oracle import (
    HumanAwareLayerStats,
    HumanAwareOutcome,
)
from planners.random_feasible import (
    RandomFeasibleDecision,
    RandomFeasibleEpisodeOutcome,
)


Point = tuple[float, float]
SCHEMA_VERSION = "1.1"


@dataclass(frozen=True, slots=True)
class StepRecord:
    """JSON-safe information about one successfully executed action."""

    step_number: int
    box_id: str
    box_name: str
    target_center: Point
    empty_distance_m: float
    loaded_distance_m: float
    charged_cost_m: float
    remaining_budget_m: float
    robot_position: Point
    proposed_action_count: int | None
    simulator_evaluation_count: int | None
    near_optimal_pool_size: int | None
    selected_probability: float | None
    selected_objective_m: float | None
    j_min_m: float | None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.step_number, int)
            or isinstance(self.step_number, bool)
            or self.step_number < 1
        ):
            raise ValueError("step_number must be a positive integer.")
        if not self.box_id.strip() or not self.box_name.strip():
            raise ValueError("box_id and box_name must be non-empty.")
        _validate_point(self.target_center, "target_center")
        _validate_point(self.robot_position, "robot_position")
        for field_name, value in (
            ("empty_distance_m", self.empty_distance_m),
            ("loaded_distance_m", self.loaded_distance_m),
            ("charged_cost_m", self.charged_cost_m),
            ("remaining_budget_m", self.remaining_budget_m),
        ):
            _validate_non_negative(value, field_name)
        for field_name, value in (
            ("proposed_action_count", self.proposed_action_count),
            ("simulator_evaluation_count", self.simulator_evaluation_count),
            ("near_optimal_pool_size", self.near_optimal_pool_size),
        ):
            if value is not None and (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be None or a non-negative integer."
                )
        for field_name, value in (
            ("selected_objective_m", self.selected_objective_m),
            ("j_min_m", self.j_min_m),
        ):
            if value is not None:
                _validate_non_negative(value, field_name)
        if self.selected_probability is not None and (
            not math.isfinite(self.selected_probability)
            or not 0.0 <= self.selected_probability <= 1.0
        ):
            raise ValueError(
                "selected_probability must be None or between zero and one."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary with stable field names."""

        return {
            "step_number": self.step_number,
            "box_id": self.box_id,
            "box_name": self.box_name,
            "target_center": list(self.target_center),
            "empty_distance_m": self.empty_distance_m,
            "loaded_distance_m": self.loaded_distance_m,
            "charged_cost_m": self.charged_cost_m,
            "remaining_budget_m": self.remaining_budget_m,
            "robot_position": list(self.robot_position),
            "proposed_action_count": self.proposed_action_count,
            "simulator_evaluation_count": (
                self.simulator_evaluation_count
            ),
            "near_optimal_pool_size": self.near_optimal_pool_size,
            "selected_probability": self.selected_probability,
            "selected_objective_m": self.selected_objective_m,
            "j_min_m": self.j_min_m,
        }


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """Common record emitted by every planner family."""

    schema_version: str
    scene_id: str
    topology: str
    planner: str
    seed: int | None
    completed: bool
    failure: str | None
    initial_budget_m: float
    remaining_budget_m: float
    total_charged_cost_m: float
    total_empty_distance_m: float
    total_loaded_distance_m: float
    completed_step_count: int
    decision_count: int
    failure_step_number: int | None
    final_robot_position: Point
    terminal_state_id: str | None
    placed_centres: tuple[Point, ...]
    planner_parameters: dict[str, int | float]
    planner_diagnostics: dict[str, Any]
    steps: tuple[StepRecord, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {SCHEMA_VERSION!r}."
            )
        for field_name, value in (
            ("scene_id", self.scene_id),
            ("topology", self.topology),
            ("planner", self.planner),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
        if self.seed is not None and (
            not isinstance(self.seed, int) or isinstance(self.seed, bool)
        ):
            raise TypeError("seed must be an integer or None.")
        if self.completed != (self.terminal_state_id is not None):
            raise ValueError(
                "terminal_state_id must exist exactly for completed episodes."
            )
        if self.completed == (self.failure is not None):
            raise ValueError(
                "failure must exist exactly for incomplete episodes."
            )
        for field_name, value in (
            ("initial_budget_m", self.initial_budget_m),
            ("remaining_budget_m", self.remaining_budget_m),
            ("total_charged_cost_m", self.total_charged_cost_m),
            ("total_empty_distance_m", self.total_empty_distance_m),
            ("total_loaded_distance_m", self.total_loaded_distance_m),
        ):
            _validate_non_negative(value, field_name)
        if self.completed_step_count != len(self.steps):
            raise ValueError(
                "completed_step_count must equal the number of step records."
            )
        if (
            not isinstance(self.decision_count, int)
            or isinstance(self.decision_count, bool)
            or self.decision_count < self.completed_step_count
        ):
            raise ValueError(
                "decision_count must be an integer no smaller than the "
                "completed step count."
            )
        if self.completed:
            if self.decision_count != self.completed_step_count:
                raise ValueError(
                    "A completed episode has one decision per completed step."
                )
            if self.failure_step_number is not None:
                raise ValueError(
                    "A completed episode cannot have failure_step_number."
                )
        else:
            if self.decision_count != self.completed_step_count + 1:
                raise ValueError(
                    "An incomplete episode must end with one failed decision."
                )
            if self.failure_step_number != self.decision_count:
                raise ValueError(
                    "failure_step_number must identify the final decision."
                )
        if len(self.placed_centres) != self.completed_step_count:
            raise ValueError(
                "placed_centres must contain one centre per completed step."
            )
        _validate_point(
            self.final_robot_position,
            "final_robot_position",
        )
        if not isinstance(self.planner_parameters, dict):
            raise TypeError("planner_parameters must be a dict.")
        if not isinstance(self.planner_diagnostics, dict):
            raise TypeError("planner_diagnostics must be a dict.")
        try:
            json.dumps(self.planner_diagnostics)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "planner_diagnostics must be JSON serialisable."
            ) from error

    def to_dict(self) -> dict[str, Any]:
        """Return the complete nested JSON representation."""

        return {
            "schema_version": self.schema_version,
            "scene_id": self.scene_id,
            "topology": self.topology,
            "planner": self.planner,
            "seed": self.seed,
            "completed": self.completed,
            "failure": self.failure,
            "initial_budget_m": self.initial_budget_m,
            "remaining_budget_m": self.remaining_budget_m,
            "total_charged_cost_m": self.total_charged_cost_m,
            "total_empty_distance_m": self.total_empty_distance_m,
            "total_loaded_distance_m": self.total_loaded_distance_m,
            "completed_step_count": self.completed_step_count,
            "decision_count": self.decision_count,
            "failure_step_number": self.failure_step_number,
            "final_robot_position": list(self.final_robot_position),
            "terminal_state_id": self.terminal_state_id,
            "placed_centres": [
                list(center) for center in self.placed_centres
            ],
            "planner_parameters": dict(self.planner_parameters),
            "planner_diagnostics": dict(self.planner_diagnostics),
            "steps": [step.to_dict() for step in self.steps],
        }

    def summary_row(self) -> dict[str, Any]:
        """Return one flat row suitable for a CSV episode table."""

        return {
            "schema_version": self.schema_version,
            "scene_id": self.scene_id,
            "topology": self.topology,
            "planner": self.planner,
            "seed": self.seed,
            "completed": self.completed,
            "failure": self.failure,
            "initial_budget_m": self.initial_budget_m,
            "remaining_budget_m": self.remaining_budget_m,
            "total_charged_cost_m": self.total_charged_cost_m,
            "total_empty_distance_m": self.total_empty_distance_m,
            "total_loaded_distance_m": self.total_loaded_distance_m,
            "completed_step_count": self.completed_step_count,
            "decision_count": self.decision_count,
            "failure_step_number": self.failure_step_number,
            "final_robot_x": self.final_robot_position[0],
            "final_robot_y": self.final_robot_position[1],
            "terminal_state_id": self.terminal_state_id,
            "placed_centres_json": json.dumps(
                self.placed_centres,
                separators=(",", ":"),
            ),
            "planner_parameters_json": json.dumps(
                self.planner_parameters,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "planner_diagnostics_json": json.dumps(
                self.planner_diagnostics,
                sort_keys=True,
                separators=(",", ":"),
            ),
        }


def record_greedy_episode(
    scene: Scene,
    outcome: GreedyEpisodeOutcome,
    *,
    simulator_config: SimulatorConfig | None = None,
) -> EpisodeRecord:
    """Convert a Greedy outcome to the common record schema."""

    config = simulator_config or SimulatorConfig()
    steps = tuple(
        _record_greedy_step(scene, decision, step_number=index)
        for index, decision in enumerate(outcome.decisions, start=1)
        if decision.selected is not None
    )
    return _episode_record(
        scene,
        planner="greedy",
        seed=None,
        completed=outcome.completed,
        failure=_enum_value(outcome.failure),
        initial_state=outcome.initial_state,
        final_state=outcome.final_state,
        decision_count=len(outcome.decisions),
        total_charged_cost_m=outcome.total_charged_cost_m,
        terminal_state_id=outcome.terminal_state_id,
        planner_parameters={
            "loaded_cost_weight": config.loaded_cost_weight,
        },
        planner_diagnostics={},
        steps=steps,
    )


def record_boltzmann_episode(
    scene: Scene,
    outcome: BoltzmannEpisodeOutcome,
    *,
    simulator_config: SimulatorConfig | None = None,
) -> EpisodeRecord:
    """Convert a Boltzmann outcome to the common record schema."""

    config = simulator_config or SimulatorConfig()
    steps = tuple(
        _record_boltzmann_step(scene, decision, step_number=index)
        for index, decision in enumerate(outcome.decisions, start=1)
        if decision.selected is not None
    )
    return _episode_record(
        scene,
        planner="boltzmann",
        seed=outcome.config.seed,
        completed=outcome.completed,
        failure=_enum_value(outcome.failure),
        initial_state=outcome.initial_state,
        final_state=outcome.final_state,
        decision_count=len(outcome.decisions),
        total_charged_cost_m=outcome.total_charged_cost_m,
        terminal_state_id=outcome.terminal_state_id,
        planner_parameters={
            "loaded_cost_weight": config.loaded_cost_weight,
            "temperature": outcome.config.temperature,
            "near_optimal_epsilon_m": (
                outcome.config.near_optimal_epsilon_m
            ),
        },
        planner_diagnostics={},
        steps=steps,
    )


def record_random_feasible_episode(
    scene: Scene,
    outcome: RandomFeasibleEpisodeOutcome,
    *,
    simulator_config: SimulatorConfig | None = None,
) -> EpisodeRecord:
    """Convert a Random Feasible outcome to the common record schema."""

    config = simulator_config or SimulatorConfig()
    steps = tuple(
        _record_random_step(scene, decision, step_number=index)
        for index, decision in enumerate(outcome.decisions, start=1)
        if decision.selected is not None
    )
    return _episode_record(
        scene,
        planner="random_feasible",
        seed=outcome.config.seed,
        completed=outcome.completed,
        failure=_enum_value(outcome.failure),
        initial_state=outcome.initial_state,
        final_state=outcome.final_state,
        decision_count=len(outcome.decisions),
        total_charged_cost_m=outcome.total_charged_cost_m,
        terminal_state_id=outcome.terminal_state_id,
        planner_parameters={
            "loaded_cost_weight": config.loaded_cost_weight,
        },
        planner_diagnostics={},
        steps=steps,
    )


def record_beam_oracle_episode(
    scene: Scene,
    outcome: BeamOracleOutcome,
) -> EpisodeRecord:
    """Convert bounded beam search to the common auditable schema."""

    steps = tuple(
        _step_record(
            scene,
            step_outcome,
            step_number=index,
            proposed_action_count=None,
            simulator_evaluation_count=None,
            near_optimal_pool_size=None,
            selected_probability=None,
            selected_objective_m=None,
            j_min_m=None,
        )
        for index, step_outcome in enumerate(
            outcome.step_outcomes,
            start=1,
        )
    )
    layer_diagnostics = _layer_stats_diagnostics(outcome.layer_stats)
    terminal_candidates = [
        {
            "terminal_state_id": candidate.terminal_state_id,
            "total_charged_cost_m": (
                candidate.total_charged_cost_m
            ),
            "cost_gap_m": candidate.cost_gap_m,
            "placed_centres": [
                list(center)
                for center in sorted(
                    _normalise_point(box.center)
                    for box in candidate.final_state.placed_boxes
                )
            ],
            "final_robot_position": list(
                _normalise_point(
                    candidate.final_state.robot_position
                )
            ),
        }
        for candidate in outcome.terminal_candidates
    ]
    return _episode_record(
        scene,
        planner="robot_cost_beam",
        seed=None,
        completed=outcome.completed,
        failure=_enum_value(outcome.failure),
        initial_state=outcome.initial_state,
        final_state=outcome.final_state,
        decision_count=(
            len(outcome.actions)
            if outcome.completed
            else len(outcome.actions) + 1
        ),
        total_charged_cost_m=(
            outcome.total_charged_cost_m
            if outcome.total_charged_cost_m is not None
            else 0.0
        ),
        terminal_state_id=outcome.terminal_state_id,
        planner_parameters={
            "loaded_cost_weight": (
                outcome.simulator_config.loaded_cost_weight
            ),
            "beam_width": outcome.search_config.beam_width,
            "successors_per_node": (
                outcome.search_config.successors_per_node
            ),
            "max_evaluations_per_node": (
                outcome.search_config.max_evaluations_per_node
            ),
            "candidate_center_count": outcome.candidate_center_count,
            "terminal_cost_epsilon_m": (
                outcome.search_config.terminal_cost_epsilon_m
            ),
        },
        planner_diagnostics={
            "candidate_space_restricted": (
                outcome.candidate_space_restricted
            ),
            "search_truncated": outcome.search_truncated,
            "optimality_proven": outcome.optimality_proven,
            "total_simulator_evaluations": (
                outcome.total_simulator_evaluations
            ),
            "terminal_candidate_count": len(terminal_candidates),
            "terminal_candidates": terminal_candidates,
            "layer_stats": layer_diagnostics,
        },
        steps=steps,
    )


def record_human_aware_episode(
    scene: Scene,
    outcome: HumanAwareOutcome,
) -> EpisodeRecord:
    """Convert bounded human-aware search to the common record schema."""

    steps = tuple(
        _step_record(
            scene,
            step_outcome,
            step_number=index,
            proposed_action_count=None,
            simulator_evaluation_count=None,
            near_optimal_pool_size=None,
            selected_probability=None,
            selected_objective_m=None,
            j_min_m=None,
        )
        for index, step_outcome in enumerate(
            outcome.step_outcomes,
            start=1,
        )
    )
    return _episode_record(
        scene,
        planner="human_aware_beam",
        seed=None,
        completed=outcome.completed,
        failure=_enum_value(outcome.failure),
        initial_state=outcome.initial_state,
        final_state=outcome.final_state,
        decision_count=(
            len(outcome.actions)
            if outcome.completed
            else len(outcome.actions) + 1
        ),
        total_charged_cost_m=(
            outcome.total_charged_cost_m
            if outcome.total_charged_cost_m is not None
            else 0.0
        ),
        terminal_state_id=outcome.terminal_state_id,
        planner_parameters={
            "loaded_cost_weight": (
                outcome.simulator_config.loaded_cost_weight
            ),
            "robot_cost_limit_m": outcome.robot_cost_limit_m,
            "beam_width": outcome.search_config.beam_width,
            "successors_per_node": (
                outcome.search_config.successors_per_node
            ),
            "max_evaluations_per_node": (
                outcome.search_config.max_evaluations_per_node
            ),
            "cheapest_proposal_fraction": (
                outcome.search_config.cheapest_proposal_fraction
            ),
            "cost_anchor_fraction": (
                outcome.search_config.cost_anchor_fraction
            ),
            "candidate_center_count": outcome.candidate_center_count,
        },
        planner_diagnostics={
            "candidate_space_restricted": (
                outcome.candidate_space_restricted
            ),
            "search_truncated": outcome.search_truncated,
            "optimality_proven": outcome.optimality_proven,
            "total_simulator_evaluations": (
                outcome.total_simulator_evaluations
            ),
            "human_evaluation_count": (
                outcome.human_evaluation_count
            ),
            "consequence_score": (
                outcome.consequence_score.to_dict()
                if outcome.consequence_score is not None
                else None
            ),
            "accessibility": (
                outcome.accessibility.to_dict()
                if outcome.accessibility is not None
                else None
            ),
            "externality": (
                outcome.externality.to_dict()
                if outcome.externality is not None
                else None
            ),
            "layer_stats": _layer_stats_diagnostics(
                outcome.layer_stats
            ),
        },
        steps=steps,
    )


def _layer_stats_diagnostics(
    layer_stats: tuple[BeamLayerStats, ...],
) -> list[dict[str, int | bool]]:
    """Return the shared JSON representation of bounded-search layers."""

    rows: list[dict[str, int | bool]] = []
    for layer in layer_stats:
        row: dict[str, int | bool] = {
            "depth": layer.depth,
            "input_node_count": layer.input_node_count,
            "proposed_action_count": layer.proposed_action_count,
            "simulator_evaluation_count": (
                layer.simulator_evaluation_count
            ),
            "successful_successor_count": (
                layer.successful_successor_count
            ),
            "unique_successor_count": layer.unique_successor_count,
            "retained_node_count": layer.retained_node_count,
            "per_node_limit_truncated": (
                layer.per_node_limit_truncated
            ),
            "beam_width_truncated": layer.beam_width_truncated,
            "truncated": layer.truncated,
        }
        if isinstance(layer, HumanAwareLayerStats):
            row["human_priority_retained_count"] = (
                layer.human_priority_retained_count
            )
            row["cost_anchor_retained_count"] = (
                layer.cost_anchor_retained_count
            )
        rows.append(row)
    return rows


def _episode_record(
    scene: Scene,
    *,
    planner: str,
    seed: int | None,
    completed: bool,
    failure: str | None,
    initial_state: EpisodeState,
    final_state: EpisodeState,
    decision_count: int,
    total_charged_cost_m: float,
    terminal_state_id: str | None,
    planner_parameters: dict[str, int | float],
    planner_diagnostics: dict[str, Any],
    steps: tuple[StepRecord, ...],
) -> EpisodeRecord:
    _validate_scene_state(scene, initial_state)
    _validate_scene_state(scene, final_state)
    placed_centres = tuple(
        sorted(
            _normalise_point(box.center)
            for box in final_state.placed_boxes
        )
    )
    return EpisodeRecord(
        schema_version=SCHEMA_VERSION,
        scene_id=scene.scene_id,
        topology=scene.topology,
        planner=planner,
        seed=seed,
        completed=completed,
        failure=failure,
        initial_budget_m=initial_state.remaining_budget_m,
        remaining_budget_m=final_state.remaining_budget_m,
        total_charged_cost_m=total_charged_cost_m,
        total_empty_distance_m=final_state.empty_travel_cost_m,
        total_loaded_distance_m=final_state.loaded_travel_cost_m,
        completed_step_count=final_state.step_index,
        decision_count=decision_count,
        failure_step_number=(
            None if completed else decision_count
        ),
        final_robot_position=_normalise_point(
            final_state.robot_position
        ),
        terminal_state_id=terminal_state_id,
        placed_centres=placed_centres,
        planner_parameters=planner_parameters,
        planner_diagnostics=planner_diagnostics,
        steps=steps,
    )


def _record_greedy_step(
    scene: Scene,
    decision: GreedyDecision,
    *,
    step_number: int,
) -> StepRecord:
    selected = decision.selected
    if selected is None:
        raise ValueError("Cannot record a failed decision as a step.")
    return _step_record(
        scene,
        selected.step_outcome,
        step_number=step_number,
        proposed_action_count=decision.proposed_action_count,
        simulator_evaluation_count=decision.evaluated_action_count,
        near_optimal_pool_size=None,
        selected_probability=1.0,
        selected_objective_m=selected.objective_m,
        j_min_m=selected.objective_m,
    )


def _record_boltzmann_step(
    scene: Scene,
    decision: BoltzmannDecision,
    *,
    step_number: int,
) -> StepRecord:
    selected = decision.selected
    if selected is None:
        raise ValueError("Cannot record a failed decision as a step.")
    selected_index = decision.action_pool.index(selected)
    return _step_record(
        scene,
        selected.step_outcome,
        step_number=step_number,
        proposed_action_count=None,
        simulator_evaluation_count=decision.evaluated_action_count,
        near_optimal_pool_size=len(decision.action_pool),
        selected_probability=decision.probabilities[selected_index],
        selected_objective_m=selected.objective_m,
        j_min_m=decision.j_min_m,
    )


def _record_random_step(
    scene: Scene,
    decision: RandomFeasibleDecision,
    *,
    step_number: int,
) -> StepRecord:
    selected = decision.selected
    if selected is None:
        raise ValueError("Cannot record a failed decision as a step.")
    return _step_record(
        scene,
        selected.step_outcome,
        step_number=step_number,
        proposed_action_count=decision.proposed_action_count,
        simulator_evaluation_count=(
            decision.simulator_evaluation_count
        ),
        near_optimal_pool_size=None,
        selected_probability=None,
        selected_objective_m=None,
        j_min_m=None,
    )


def _step_record(
    scene: Scene,
    outcome: StepOutcome,
    *,
    step_number: int,
    proposed_action_count: int | None,
    simulator_evaluation_count: int | None,
    near_optimal_pool_size: int | None,
    selected_probability: float | None,
    selected_objective_m: float | None,
    j_min_m: float | None,
) -> StepRecord:
    if not outcome.success or outcome.executed_action is None:
        raise ValueError("Step records require successful simulator outcomes.")
    if outcome.next_state is None or outcome.charged_cost_m is None:
        raise ValueError("Successful outcome contains incomplete data.")
    if outcome.empty_distance_m is None or outcome.loaded_distance_m is None:
        raise ValueError("Successful outcome requires both path distances.")
    box_id = outcome.executed_action.box_id
    box_name = _box_name(scene, box_id)
    return StepRecord(
        step_number=step_number,
        box_id=box_id,
        box_name=box_name,
        target_center=_normalise_point(
            outcome.executed_action.target_center
        ),
        empty_distance_m=outcome.empty_distance_m,
        loaded_distance_m=outcome.loaded_distance_m,
        charged_cost_m=outcome.charged_cost_m,
        remaining_budget_m=outcome.next_state.remaining_budget_m,
        robot_position=_normalise_point(
            outcome.next_state.robot_position
        ),
        proposed_action_count=proposed_action_count,
        simulator_evaluation_count=simulator_evaluation_count,
        near_optimal_pool_size=near_optimal_pool_size,
        selected_probability=selected_probability,
        selected_objective_m=selected_objective_m,
        j_min_m=j_min_m,
    )


def _box_name(scene: Scene, box_id: str) -> str:
    for box in scene.initial_boxes:
        if box.box_id == box_id:
            return box.name
    raise KeyError(f"Unknown scene box ID: {box_id!r}.")


def _enum_value(value: Any) -> str | None:
    if value is None:
        return None
    enum_value = getattr(value, "value", None)
    if not isinstance(enum_value, str):
        raise TypeError("Expected a string-valued failure enum.")
    return enum_value


def _validate_scene_state(scene: Scene, state: EpisodeState) -> None:
    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )


def _validate_point(point: Point, field_name: str) -> None:
    if len(point) != 2 or not all(math.isfinite(value) for value in point):
        raise ValueError(f"{field_name} must contain two finite coordinates.")


def _validate_non_negative(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative.")


def _normalise_point(point: Point) -> Point:
    """Round room coordinates for stable human- and machine-readable output."""

    return round(point[0], 6), round(point[1], 6)