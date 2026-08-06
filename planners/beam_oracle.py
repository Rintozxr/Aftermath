"""Bounded beam-search robot-cost oracle for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable, Protocol

from core.actions import PlacementAction
from core.scene import Scene
from core.simulator import (
    SimulatorConfig,
    StepOutcome,
    simulate_step,
)
from core.state import (
    EpisodeState,
    canonical_terminal_state_id,
    initial_state,
)

from .boltzmann import _build_proposals
from .greedy import _normalise_candidate_centres


Point = tuple[float, float]
_EPSILON = 1e-9


class _ProposalLike(Protocol):
    """Structural type shared with the existing proposal builder."""

    action: PlacementAction
    remaining_lower_bound_m: float


class BeamOracleFailure(str, Enum):
    """Reason bounded search returned no complete plan."""

    NO_COMPLETE_PLAN = "no_complete_plan"


@dataclass(frozen=True, slots=True)
class BeamSearchConfig:
    """Explicit computational limits for approximate robot-cost search."""

    beam_width: int = 100
    successors_per_node: int = 25
    max_evaluations_per_node: int = 250
    terminal_cost_epsilon_m: float = 1e-9

    def __post_init__(self) -> None:
        for field_name, value in (
            ("beam_width", self.beam_width),
            ("successors_per_node", self.successors_per_node),
            (
                "max_evaluations_per_node",
                self.max_evaluations_per_node,
            ),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
            ):
                raise ValueError(
                    f"{field_name} must be a positive integer."
                )
        if self.max_evaluations_per_node < self.successors_per_node:
            raise ValueError(
                "max_evaluations_per_node must be at least "
                "successors_per_node."
            )
        _validate_non_negative_finite(
            self.terminal_cost_epsilon_m,
            "terminal_cost_epsilon_m",
        )


@dataclass(frozen=True, slots=True)
class BeamLayerStats:
    """Auditable search counts for one placement depth."""

    depth: int
    input_node_count: int
    proposed_action_count: int
    simulator_evaluation_count: int
    successful_successor_count: int
    unique_successor_count: int
    retained_node_count: int
    per_node_limit_truncated: bool
    beam_width_truncated: bool

    def __post_init__(self) -> None:
        for field_name, value in (
            ("depth", self.depth),
            ("input_node_count", self.input_node_count),
            ("proposed_action_count", self.proposed_action_count),
            (
                "simulator_evaluation_count",
                self.simulator_evaluation_count,
            ),
            (
                "successful_successor_count",
                self.successful_successor_count,
            ),
            ("unique_successor_count", self.unique_successor_count),
            ("retained_node_count", self.retained_node_count),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )
        if self.depth < 1:
            raise ValueError("depth must be positive.")
        if self.input_node_count < 1:
            raise ValueError("input_node_count must be positive.")
        if (
            self.retained_node_count > self.unique_successor_count
            or self.unique_successor_count
            > self.successful_successor_count
        ):
            raise ValueError(
                "Retained, unique, and successful counts are inconsistent."
            )
        if self.simulator_evaluation_count > self.proposed_action_count:
            raise ValueError(
                "Simulator evaluations cannot exceed proposed actions."
            )

    @property
    def truncated(self) -> bool:
        return self.per_node_limit_truncated or self.beam_width_truncated


@dataclass(frozen=True, slots=True)
class BeamTerminalCandidate:
    """One unique complete state retained in the terminal cost archive."""

    terminal_state_id: str
    final_state: EpisodeState
    actions: tuple[PlacementAction, ...]
    step_outcomes: tuple[StepOutcome, ...]
    total_charged_cost_m: float
    cost_gap_m: float

    def __post_init__(self) -> None:
        if not self.terminal_state_id.strip():
            raise ValueError("terminal_state_id must be non-empty.")
        if not self.final_state.is_terminal:
            raise ValueError(
                "A terminal candidate requires a terminal final_state."
            )
        if (
            canonical_terminal_state_id(self.final_state)
            != self.terminal_state_id
        ):
            raise ValueError(
                "terminal_state_id must match final_state."
            )
        if len(self.actions) != len(self.step_outcomes):
            raise ValueError(
                "Candidate actions and step outcomes must align."
            )
        if len(self.actions) != self.final_state.step_index:
            raise ValueError(
                "Candidate trajectory must match final-state depth."
            )
        if any(not step.success for step in self.step_outcomes):
            raise ValueError(
                "A terminal candidate can contain only successful steps."
            )
        _validate_non_negative_finite(
            self.total_charged_cost_m,
            "total_charged_cost_m",
        )
        _validate_non_negative_finite(
            self.cost_gap_m,
            "cost_gap_m",
        )


@dataclass(frozen=True, slots=True)
class BeamOracleOutcome:
    """Best complete plan found under the declared beam limits."""

    completed: bool
    initial_state: EpisodeState
    final_state: EpisodeState
    actions: tuple[PlacementAction, ...]
    step_outcomes: tuple[StepOutcome, ...]
    total_charged_cost_m: float | None
    terminal_state_id: str | None
    failure: BeamOracleFailure | None
    search_config: BeamSearchConfig
    simulator_config: SimulatorConfig
    layer_stats: tuple[BeamLayerStats, ...]
    search_truncated: bool
    candidate_center_count: int
    candidate_space_restricted: bool
    optimality_proven: bool
    terminal_candidates: tuple[BeamTerminalCandidate, ...]

    def __post_init__(self) -> None:
        if len(self.actions) != len(self.step_outcomes):
            raise ValueError(
                "actions and step_outcomes must align one-to-one."
            )
        if any(not step.success for step in self.step_outcomes):
            raise ValueError(
                "A beam plan can contain only successful step outcomes."
            )
        actual_truncated = any(layer.truncated for layer in self.layer_stats)
        if self.search_truncated != actual_truncated:
            raise ValueError(
                "search_truncated must match the layer statistics."
            )
        if (
            not isinstance(self.candidate_center_count, int)
            or isinstance(self.candidate_center_count, bool)
            or self.candidate_center_count < 1
        ):
            raise ValueError(
                "candidate_center_count must be a positive integer."
            )
        if not isinstance(self.candidate_space_restricted, bool):
            raise TypeError(
                "candidate_space_restricted must be a bool."
            )
        if self.optimality_proven != (
            self.completed
            and not self.search_truncated
            and not self.candidate_space_restricted
        ):
            raise ValueError(
                "Full-lattice optimality is proven only for a completed, "
                "untruncated, unrestricted search."
            )
        candidate_ids = tuple(
            candidate.terminal_state_id
            for candidate in self.terminal_candidates
        )
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError(
                "terminal_candidates must have unique canonical IDs."
            )
        if self.terminal_candidates != tuple(
            sorted(
                self.terminal_candidates,
                key=_terminal_candidate_sort_key,
            )
        ):
            raise ValueError(
                "terminal_candidates must use deterministic cost/ID order."
            )
        if any(
            candidate.cost_gap_m
            > self.search_config.terminal_cost_epsilon_m + _EPSILON
            for candidate in self.terminal_candidates
        ):
            raise ValueError(
                "Every archived candidate must fall within the configured "
                "terminal cost epsilon."
            )
        if self.completed:
            if not self.final_state.is_terminal:
                raise ValueError(
                    "A completed beam outcome requires a terminal state."
                )
            if self.failure is not None:
                raise ValueError(
                    "A completed beam outcome cannot have a failure."
                )
            if (
                self.total_charged_cost_m is None
                or self.terminal_state_id is None
            ):
                raise ValueError(
                    "A completed beam outcome requires cost and terminal ID."
                )
            if len(self.actions) != len(self.initial_state.unmoved_boxes):
                raise ValueError(
                    "A completed plan must move every initial box."
                )
            _validate_non_negative_finite(
                self.total_charged_cost_m,
                "total_charged_cost_m",
            )
            if not self.terminal_candidates:
                raise ValueError(
                    "A completed outcome requires terminal candidates."
                )
            representative = self.terminal_candidates[0]
            if (
                representative.terminal_state_id
                != self.terminal_state_id
                or representative.final_state != self.final_state
                or representative.actions != self.actions
                or representative.step_outcomes != self.step_outcomes
                or not math.isclose(
                    representative.total_charged_cost_m,
                    self.total_charged_cost_m,
                    rel_tol=0.0,
                    abs_tol=_EPSILON,
                )
                or not math.isclose(
                    representative.cost_gap_m,
                    0.0,
                    rel_tol=0.0,
                    abs_tol=_EPSILON,
                )
            ):
                raise ValueError(
                    "The first terminal candidate must be the representative "
                    "best plan."
                )
        else:
            if self.failure is None:
                raise ValueError(
                    "An incomplete beam outcome requires a failure."
                )
            if self.total_charged_cost_m is not None:
                raise ValueError(
                    "An incomplete outcome cannot report a complete-plan cost."
                )
            if self.terminal_state_id is not None:
                raise ValueError(
                    "An incomplete outcome cannot have a terminal ID."
                )
            if self.terminal_candidates:
                raise ValueError(
                    "An incomplete outcome cannot archive terminal candidates."
                )

    @property
    def total_simulator_evaluations(self) -> int:
        return sum(
            layer.simulator_evaluation_count
            for layer in self.layer_stats
        )


@dataclass(frozen=True, slots=True)
class _BeamNode:
    state: EpisodeState
    actions: tuple[PlacementAction, ...]
    step_outcomes: tuple[StepOutcome, ...]
    charged_cost_m: float
    priority_lower_bound_m: float

    def __post_init__(self) -> None:
        if len(self.actions) != len(self.step_outcomes):
            raise ValueError("Beam-node actions and outcomes must align.")
        if len(self.actions) != self.state.step_index:
            raise ValueError(
                "Beam-node depth must match state.step_index."
            )
        _validate_non_negative_finite(
            self.charged_cost_m,
            "charged_cost_m",
        )
        _validate_non_negative_finite(
            self.priority_lower_bound_m,
            "priority_lower_bound_m",
        )
        if self.priority_lower_bound_m + _EPSILON < self.charged_cost_m:
            raise ValueError(
                "priority_lower_bound_m cannot be below charged cost."
            )


def run_beam_oracle(
    scene: Scene,
    *,
    budget_m: float,
    search_config: BeamSearchConfig | None = None,
    simulator_config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
) -> BeamOracleOutcome:
    """Search for a low robot-cost complete plan under explicit limits.

    Main experiments should leave ``candidate_centres`` as ``None``. The
    optional candidate set exists for controlled probes and unit tests.
    Accessibility and externality evaluation are deliberately unavailable to
    this planner.
    """

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    active_search_config = search_config or BeamSearchConfig()
    if not isinstance(active_search_config, BeamSearchConfig):
        raise TypeError(
            "search_config must be BeamSearchConfig or None."
        )
    active_simulator_config = simulator_config or SimulatorConfig()
    if not isinstance(active_simulator_config, SimulatorConfig):
        raise TypeError(
            "simulator_config must be SimulatorConfig or None."
        )
    _validate_non_negative_finite(budget_m, "budget_m")

    centres = _normalise_candidate_centres(
        scene,
        candidate_centres,
    )
    candidate_space_restricted = candidate_centres is not None
    start = initial_state(scene, budget_m=float(budget_m))
    beam = (
        _BeamNode(
            state=start,
            actions=(),
            step_outcomes=(),
            charged_cost_m=0.0,
            priority_lower_bound_m=0.0,
        ),
    )
    layer_stats: list[BeamLayerStats] = []
    discovered_terminal_nodes: tuple[_BeamNode, ...] = ()

    for depth in range(1, len(scene.initial_boxes) + 1):
        input_node_count = len(beam)
        successors: list[_BeamNode] = []
        proposed_count = 0
        evaluated_count = 0
        successful_count = 0
        per_node_truncated = False

        for node in beam:
            (
                node_successors,
                node_proposed,
                node_evaluated,
                node_truncated,
            ) = _expand_node(
                scene,
                node,
                centres=centres,
                search_config=active_search_config,
                simulator_config=active_simulator_config,
            )
            successors.extend(node_successors)
            proposed_count += node_proposed
            evaluated_count += node_evaluated
            successful_count += len(node_successors)
            per_node_truncated = per_node_truncated or node_truncated

        unique = _deduplicate_nodes(successors)
        ordered = tuple(sorted(unique, key=_node_sort_key))
        if depth == len(scene.initial_boxes):
            discovered_terminal_nodes = tuple(
                node for node in ordered if node.state.is_terminal
            )
        beam_truncated = len(ordered) > active_search_config.beam_width
        beam = ordered[: active_search_config.beam_width]
        layer_stats.append(
            BeamLayerStats(
                depth=depth,
                input_node_count=input_node_count,
                proposed_action_count=proposed_count,
                simulator_evaluation_count=evaluated_count,
                successful_successor_count=successful_count,
                unique_successor_count=len(ordered),
                retained_node_count=len(beam),
                per_node_limit_truncated=per_node_truncated,
                beam_width_truncated=beam_truncated,
            )
        )
        if not beam:
            break

    truncated = any(layer.truncated for layer in layer_stats)
    terminal_nodes = discovered_terminal_nodes
    if not terminal_nodes:
        return BeamOracleOutcome(
            completed=False,
            initial_state=start,
            final_state=start,
            actions=(),
            step_outcomes=(),
            total_charged_cost_m=None,
            terminal_state_id=None,
            failure=BeamOracleFailure.NO_COMPLETE_PLAN,
            search_config=active_search_config,
            simulator_config=active_simulator_config,
            layer_stats=tuple(layer_stats),
            search_truncated=truncated,
            candidate_center_count=len(centres),
            candidate_space_restricted=candidate_space_restricted,
            optimality_proven=False,
            terminal_candidates=(),
        )

    terminal_candidates = _build_terminal_archive(
        terminal_nodes,
        cost_epsilon_m=(
            active_search_config.terminal_cost_epsilon_m
        ),
    )
    best_candidate = terminal_candidates[0]
    return BeamOracleOutcome(
        completed=True,
        initial_state=start,
        final_state=best_candidate.final_state,
        actions=best_candidate.actions,
        step_outcomes=best_candidate.step_outcomes,
        total_charged_cost_m=best_candidate.total_charged_cost_m,
        terminal_state_id=best_candidate.terminal_state_id,
        failure=None,
        search_config=active_search_config,
        simulator_config=active_simulator_config,
        layer_stats=tuple(layer_stats),
        search_truncated=truncated,
        candidate_center_count=len(centres),
        candidate_space_restricted=candidate_space_restricted,
        optimality_proven=(
            not truncated and not candidate_space_restricted
        ),
        terminal_candidates=terminal_candidates,
    )


def _expand_node(
    scene: Scene,
    node: _BeamNode,
    *,
    centres: tuple[Point, ...],
    search_config: BeamSearchConfig,
    simulator_config: SimulatorConfig,
) -> tuple[list[_BeamNode], int, int, bool]:
    proposals = _diversify_proposals(
        _build_proposals(
            scene,
            node.state,
            centres=centres,
            simulator_config=simulator_config,
        )
    )
    successors: list[_BeamNode] = []
    evaluated = 0
    stopped_early = False

    for proposal_index, proposal in enumerate(proposals):
        if evaluated >= search_config.max_evaluations_per_node:
            stopped_early = True
            break
        if len(successors) >= search_config.successors_per_node:
            stopped_early = True
            break

        evaluated += 1
        outcome = simulate_step(
            scene,
            node.state,
            proposal.action,
            config=simulator_config,
        )
        if not outcome.success:
            continue
        if (
            outcome.next_state is None
            or outcome.executed_action is None
            or outcome.charged_cost_m is None
        ):
            raise RuntimeError(
                "Successful simulation returned incomplete data."
            )
        charged_cost = node.charged_cost_m + outcome.charged_cost_m
        successors.append(
            _BeamNode(
                state=outcome.next_state,
                actions=node.actions + (outcome.executed_action,),
                step_outcomes=node.step_outcomes + (outcome,),
                charged_cost_m=charged_cost,
                priority_lower_bound_m=(
                    charged_cost + proposal.remaining_lower_bound_m
                ),
            )
        )
        if proposal_index == len(proposals) - 1:
            stopped_early = False

    return successors, len(proposals), evaluated, stopped_early


def _diversify_proposals(
    proposals: Iterable[_ProposalLike],
    *,
    spatial_bins_per_axis: int = 4,
) -> tuple[_ProposalLike, ...]:
    """Interleave proposals across boxes and coarse target regions.

    ``_build_proposals`` already supplies a deterministic cost ordering.
    This function preserves that ordering within each stratum, while
    preventing a bounded search from spending its entire evaluation limit
    on one box or one small part of the placement lattice.
    """

    if (
        not isinstance(spatial_bins_per_axis, int)
        or isinstance(spatial_bins_per_axis, bool)
        or spatial_bins_per_axis < 1
    ):
        raise ValueError(
            "spatial_bins_per_axis must be a positive integer."
        )

    ordered = tuple(proposals)
    if len(ordered) < 2:
        return ordered

    target_centres = tuple(
        proposal.action.target_center
        for proposal in ordered
    )
    min_x = min(point[0] for point in target_centres)
    max_x = max(point[0] for point in target_centres)
    min_y = min(point[1] for point in target_centres)
    max_y = max(point[1] for point in target_centres)

    strata: dict[tuple[str, int, int], list[_ProposalLike]] = {}
    for proposal in ordered:
        target_x, target_y = proposal.action.target_center
        key = (
            proposal.action.box_id,
            _coarse_bin(
                target_x,
                minimum=min_x,
                maximum=max_x,
                bin_count=spatial_bins_per_axis,
            ),
            _coarse_bin(
                target_y,
                minimum=min_y,
                maximum=max_y,
                bin_count=spatial_bins_per_axis,
            ),
        )
        strata.setdefault(key, []).append(proposal)

    # Dict insertion order is the order in which each stratum first appears
    # in the original cost-sorted proposal sequence.
    groups = tuple(strata.values())
    diversified: list[_ProposalLike] = []
    for rank in range(max(len(group) for group in groups)):
        for group in groups:
            if rank < len(group):
                diversified.append(group[rank])
    return tuple(diversified)


def _coarse_bin(
    value: float,
    *,
    minimum: float,
    maximum: float,
    bin_count: int,
) -> int:
    """Return a stable zero-based bin index, including the upper edge."""

    span = maximum - minimum
    if span <= _EPSILON:
        return 0
    raw_index = int(((value - minimum) / span) * bin_count)
    return min(bin_count - 1, max(0, raw_index))


def _deduplicate_nodes(
    nodes: list[_BeamNode],
) -> tuple[_BeamNode, ...]:
    best_by_state: dict[tuple[object, ...], _BeamNode] = {}
    for node in nodes:
        key = _state_search_key(node)
        incumbent = best_by_state.get(key)
        if incumbent is None or _node_sort_key(node) < _node_sort_key(
            incumbent
        ):
            best_by_state[key] = node
    return tuple(best_by_state.values())


def _build_terminal_archive(
    terminal_nodes: tuple[_BeamNode, ...],
    *,
    cost_epsilon_m: float,
) -> tuple[BeamTerminalCandidate, ...]:
    """Keep one cheapest trajectory per discovered terminal state."""

    if not terminal_nodes:
        raise ValueError(
            "terminal_nodes must contain at least one complete node."
        )
    _validate_non_negative_finite(
        cost_epsilon_m,
        "cost_epsilon_m",
    )
    best_by_terminal_id: dict[str, _BeamNode] = {}
    for node in terminal_nodes:
        if not node.state.is_terminal:
            raise ValueError(
                "terminal_nodes can contain only complete states."
            )
        terminal_id = canonical_terminal_state_id(node.state)
        incumbent = best_by_terminal_id.get(terminal_id)
        if (
            incumbent is None
            or _terminal_node_sort_key(node)
            < _terminal_node_sort_key(incumbent)
        ):
            best_by_terminal_id[terminal_id] = node

    ordered_nodes = tuple(
        sorted(
            best_by_terminal_id.values(),
            key=_terminal_node_sort_key,
        )
    )
    best_cost = ordered_nodes[0].charged_cost_m
    candidates = tuple(
        BeamTerminalCandidate(
            terminal_state_id=canonical_terminal_state_id(node.state),
            final_state=node.state,
            actions=node.actions,
            step_outcomes=node.step_outcomes,
            total_charged_cost_m=node.charged_cost_m,
            cost_gap_m=max(0.0, node.charged_cost_m - best_cost),
        )
        for node in ordered_nodes
        if node.charged_cost_m <= best_cost + cost_epsilon_m + _EPSILON
    )
    return tuple(sorted(candidates, key=_terminal_candidate_sort_key))


def _state_search_key(node: _BeamNode) -> tuple[object, ...]:
    return (
        tuple(sorted(box.box_id for box in node.state.unmoved_boxes)),
        tuple(
            sorted(
                (
                    round(box.center[0], 9),
                    round(box.center[1], 9),
                )
                for box in node.state.placed_boxes
            )
        ),
        (
            round(node.state.robot_position[0], 9),
            round(node.state.robot_position[1], 9),
        ),
    )


def _node_sort_key(
    node: _BeamNode,
) -> tuple[object, ...]:
    return (
        node.priority_lower_bound_m,
        node.charged_cost_m,
        _action_sequence_key(node.actions),
    )


def _terminal_node_sort_key(
    node: _BeamNode,
) -> tuple[object, ...]:
    return (
        node.charged_cost_m,
        canonical_terminal_state_id(node.state),
        _action_sequence_key(node.actions),
    )


def _terminal_candidate_sort_key(
    candidate: BeamTerminalCandidate,
) -> tuple[object, ...]:
    return (
        candidate.total_charged_cost_m,
        candidate.terminal_state_id,
        _action_sequence_key(candidate.actions),
    )


def _action_sequence_key(
    actions: tuple[PlacementAction, ...],
) -> tuple[tuple[str, float, float], ...]:
    return tuple(
        (
            action.box_id,
            action.target_center[1],
            action.target_center[0],
        )
        for action in actions
    )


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