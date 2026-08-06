"""Bounded human-aware search under an explicit robot-cost limit."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable, Protocol

from core.actions import PlacementAction
from core.scene import Scene
from core.simulator import SimulatorConfig, StepOutcome, simulate_step
from core.state import (
    EpisodeState,
    canonical_terminal_state_id,
    initial_state,
)
from evaluation.accessibility import (
    DEFAULT_BODY_PROFILES,
    AccessibilityEvaluation,
    BodyProfile,
    evaluate_accessibility,
)
from evaluation.externality import (
    ExternalityEvaluation,
    ExternalityThresholds,
    evaluate_externality,
)
from planners.beam_oracle import BeamLayerStats
from planners.boltzmann import _build_proposals
from planners.greedy import _normalise_candidate_centres


Point = tuple[float, float]
_EPSILON = 1e-9
SEED_ARCHIVE_API_VERSION = "2.4-stable-neighbourhood-ranking"


class HumanAwareFailure(str, Enum):
    """Reason bounded human-aware search returned no complete plan."""

    NO_COMPLETE_PLAN = "no_complete_plan"


@dataclass(frozen=True, slots=True, order=True)
class HumanConsequenceScore:
    """Lexicographic user-harm objective; lower values are preferred."""

    unreachable_route_count: int
    profiles_losing_independent_action_count: int
    reference_to_max_clearance_reachability_gap: int
    severe_route_count: int
    routes_above_safe_detour_count: int
    maximum_finite_detour_fraction: float
    mean_finite_detour_fraction: float

    def __post_init__(self) -> None:
        for field_name, value in (
            ("unreachable_route_count", self.unreachable_route_count),
            (
                "profiles_losing_independent_action_count",
                self.profiles_losing_independent_action_count,
            ),
            ("severe_route_count", self.severe_route_count),
            (
                "routes_above_safe_detour_count",
                self.routes_above_safe_detour_count,
            ),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )
        if (
            not isinstance(
                self.reference_to_max_clearance_reachability_gap,
                int,
            )
            or isinstance(
                self.reference_to_max_clearance_reachability_gap,
                bool,
            )
        ):
            raise TypeError(
                "reference_to_max_clearance_reachability_gap must be an "
                "integer."
            )
        for field_name, value in (
            (
                "maximum_finite_detour_fraction",
                self.maximum_finite_detour_fraction,
            ),
            (
                "mean_finite_detour_fraction",
                self.mean_finite_detour_fraction,
            ),
        ):
            _validate_non_negative_finite(value, field_name)
            if value <= _EPSILON:
                object.__setattr__(self, field_name, 0.0)

    def to_dict(self) -> dict[str, int | float]:
        return {
            "unreachable_route_count": self.unreachable_route_count,
            "profiles_losing_independent_action_count": (
                self.profiles_losing_independent_action_count
            ),
            "reference_to_max_clearance_reachability_gap": (
                self.reference_to_max_clearance_reachability_gap
            ),
            "severe_route_count": self.severe_route_count,
            "routes_above_safe_detour_count": (
                self.routes_above_safe_detour_count
            ),
            "maximum_finite_detour_fraction": (
                self.maximum_finite_detour_fraction
            ),
            "mean_finite_detour_fraction": (
                self.mean_finite_detour_fraction
            ),
        }


@dataclass(frozen=True, slots=True)
class HumanAwareSearchConfig:
    """Explicit computational limits for human-aware bounded search."""

    beam_width: int = 25
    successors_per_node: int = 25
    max_evaluations_per_node: int = 250
    cheapest_proposal_fraction: float = 0.50
    cost_anchor_fraction: float = 0.30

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
        for field_name, value in (
            (
                "cheapest_proposal_fraction",
                self.cheapest_proposal_fraction,
            ),
            ("cost_anchor_fraction", self.cost_anchor_fraction),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(
                    f"{field_name} must be between zero and one."
                )


@dataclass(frozen=True, slots=True)
class SeedNeighbourhoodConfig:
    """Deterministic limits for one-action complete-plan neighbours.

    A neighbour preserves the seed action order and box assignments while
    replacing exactly one target centre.  The radius limits geometric
    displacement from that action's original target; the per-action cap
    prevents the later simulator-replay stage from growing without bound.
    """

    radius_m: float = 0.50
    max_targets_per_action: int = 25

    def __post_init__(self) -> None:
        _validate_non_negative_finite(self.radius_m, "radius_m")
        if self.radius_m <= _EPSILON:
            raise ValueError("radius_m must be greater than zero.")
        if (
            not isinstance(self.max_targets_per_action, int)
            or isinstance(self.max_targets_per_action, bool)
            or self.max_targets_per_action < 1
        ):
            raise ValueError(
                "max_targets_per_action must be a positive integer."
            )


@dataclass(frozen=True, slots=True)
class SeedNeighbourhoodPlan:
    """One simulator-validated complete plan from a seed neighbourhood."""

    actions: tuple[PlacementAction, ...]
    step_outcomes: tuple[StepOutcome, ...]
    total_charged_cost_m: float
    terminal_state_id: str
    consequence_score: HumanConsequenceScore
    accessibility: AccessibilityEvaluation
    externality: ExternalityEvaluation
    is_original_seed: bool


@dataclass(frozen=True, slots=True)
class SeedNeighbourhoodOutcome:
    """Validated terminal archive from bounded one-action replacements."""

    best_plan: SeedNeighbourhoodPlan
    completed_plans: tuple[SeedNeighbourhoodPlan, ...]
    generated_neighbour_count: int
    evaluated_plan_count: int
    replay_success_count: int
    rejected_plan_count: int
    unique_terminal_state_count: int
    human_evaluation_count: int
    robot_cost_limit_m: float
    candidate_center_count: int
    config: SeedNeighbourhoodConfig

    def __post_init__(self) -> None:
        if not self.completed_plans:
            raise ValueError(
                "completed_plans must include at least one budget-valid plan."
            )
        if self.best_plan not in self.completed_plans:
            raise ValueError("best_plan must belong to completed_plans.")
        if self.evaluated_plan_count != self.generated_neighbour_count + 1:
            raise ValueError(
                "evaluated_plan_count must include every neighbour and the "
                "original seed."
            )
        if (
            self.replay_success_count + self.rejected_plan_count
            != self.evaluated_plan_count
        ):
            raise ValueError(
                "Replay successes and rejections must sum to evaluations."
            )
        if self.unique_terminal_state_count != len(self.completed_plans):
            raise ValueError(
                "unique_terminal_state_count must match completed_plans."
            )


def generate_single_replacement_seed_plans(
    complete_plan_seed: Iterable[PlacementAction],
    candidate_centres: Iterable[Point],
    *,
    config: SeedNeighbourhoodConfig | None = None,
) -> tuple[tuple[PlacementAction, ...], ...]:
    """Generate deterministic complete-plan neighbours of one seed.

    Each returned plan differs from the seed at exactly one action target.
    Candidate centres are deduplicated numerically, restricted to the
    configured Euclidean radius, and ordered by displacement then ``y, x``.
    The unchanged seed itself is deliberately excluded.
    """

    active_config = config or SeedNeighbourhoodConfig()
    if not isinstance(active_config, SeedNeighbourhoodConfig):
        raise TypeError(
            "config must be SeedNeighbourhoodConfig or None."
        )

    seed = tuple(complete_plan_seed)
    if not seed:
        raise ValueError("complete_plan_seed must not be empty.")
    if not all(isinstance(action, PlacementAction) for action in seed):
        raise TypeError(
            "Every action in complete_plan_seed must be a PlacementAction."
        )

    centres = _normalise_neighbourhood_centres(candidate_centres)
    radius_squared = active_config.radius_m ** 2
    neighbours: list[tuple[PlacementAction, ...]] = []

    for action_index, original_action in enumerate(seed):
        original_x, original_y = original_action.target_center
        alternatives = tuple(
            sorted(
                (
                    centre
                    for centre in centres
                    if not _same_point(
                        centre,
                        original_action.target_center,
                    )
                    and (
                        (centre[0] - original_x) ** 2
                        + (centre[1] - original_y) ** 2
                        <= radius_squared + _EPSILON
                    )
                ),
                key=lambda centre: (
                    (centre[0] - original_x) ** 2
                    + (centre[1] - original_y) ** 2,
                    centre[1],
                    centre[0],
                ),
            )
        )[: active_config.max_targets_per_action]

        for target_center in alternatives:
            replacement = PlacementAction(
                box_id=original_action.box_id,
                target_center=target_center,
            )
            neighbours.append(
                seed[:action_index]
                + (replacement,)
                + seed[action_index + 1 :]
            )

    return tuple(neighbours)


def evaluate_seed_neighbourhood(
    scene: Scene,
    *,
    complete_plan_seed: Iterable[PlacementAction],
    robot_cost_limit_m: float,
    seed_replay_cost_limit_m: float | None = None,
    neighbourhood_config: SeedNeighbourhoodConfig | None = None,
    simulator_config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
    profiles: Iterable[BodyProfile] = DEFAULT_BODY_PROFILES,
    externality_thresholds: ExternalityThresholds | None = None,
    reference_profile_name: str = "adult",
) -> SeedNeighbourhoodOutcome:
    """Replay one-action seed neighbours and compare completed terminals.

    The original seed is replayed first to validate its saved action sequence.
    When ``seed_replay_cost_limit_m`` is provided, that validation may use a larger budget than the active candidate budget. An original seed exceeding the active budget remains a valid search centre but is excluded from the
    returned completed plans.

    Invalid or over-budget neighbours are recorded as rejected candidates, while unexpected validation or evaluation errors are re-raised. Returned terminals are canonical-state deduplicated because boxes are exchangeable in the terminal-state analysis.
    """

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    _validate_non_negative_finite(
        robot_cost_limit_m,
        "robot_cost_limit_m",
    )
    if seed_replay_cost_limit_m is None:
        active_seed_replay_limit_m = float(robot_cost_limit_m)
    else:
        _validate_non_negative_finite(
            seed_replay_cost_limit_m,
            "seed_replay_cost_limit_m",
        )
        active_seed_replay_limit_m = float(seed_replay_cost_limit_m)
        if (
                active_seed_replay_limit_m
                < float(robot_cost_limit_m) - _EPSILON
        ):
            raise ValueError(
                "seed_replay_cost_limit_m must be at least "
                "robot_cost_limit_m."
            )

    active_config = neighbourhood_config or SeedNeighbourhoodConfig()
    if not isinstance(active_config, SeedNeighbourhoodConfig):
        raise TypeError(
            "neighbourhood_config must be SeedNeighbourhoodConfig or None."
        )
    active_simulator_config = simulator_config or SimulatorConfig()
    if not isinstance(active_simulator_config, SimulatorConfig):
        raise TypeError(
            "simulator_config must be SimulatorConfig or None."
        )
    active_profiles = tuple(profiles)
    if not active_profiles:
        raise ValueError("profiles must not be empty.")
    if not all(
        isinstance(profile, BodyProfile) for profile in active_profiles
    ):
        raise TypeError("Every profile must be a BodyProfile.")

    seed = tuple(complete_plan_seed)
    if len(seed) != len(scene.initial_boxes):
        raise ValueError(
            "complete_plan_seed must contain exactly one action per "
            "initial box."
        )
    if not all(isinstance(action, PlacementAction) for action in seed):
        raise TypeError(
            "Every action in complete_plan_seed must be a PlacementAction."
        )

    centres = _normalise_candidate_centres(scene, candidate_centres)
    neighbours = generate_single_replacement_seed_plans(
        seed,
        centres,
        config=active_config,
    )
    start = initial_state(
        scene,
        budget_m=float(robot_cost_limit_m),
    )
    seed_start = initial_state(
        scene,
        budget_m=active_seed_replay_limit_m,
    )
    consequence_cache: dict[
        tuple[tuple[float, float], ...],
        tuple[
            HumanConsequenceScore,
            AccessibilityEvaluation,
            ExternalityEvaluation,
        ],
    ] = {}

    seed_node, seed_human_evaluations = _replay_complete_plan_seed(
        scene,
        seed_start,
        seed,
        robot_cost_limit_m=active_seed_replay_limit_m,
        simulator_config=active_simulator_config,
        profiles=active_profiles,
        externality_thresholds=externality_thresholds,
        reference_profile_name=reference_profile_name,
        consequence_cache=consequence_cache,
    )

    seed_within_active_budget = (
            seed_node.charged_cost_m
            <= float(robot_cost_limit_m) + _EPSILON
    )

    successful_nodes: list[tuple[_HumanNode, bool]] = []
    if seed_within_active_budget:
        successful_nodes.append((seed_node, True))
        replay_success_count = 1
        rejected_plan_count = 0
    else:
        replay_success_count = 0
        rejected_plan_count = 1

    human_evaluation_count = seed_human_evaluations

    for neighbour in neighbours:
        try:
            node, evaluation_count = _replay_complete_plan_seed(
                scene,
                start,
                neighbour,
                robot_cost_limit_m=float(robot_cost_limit_m),
                simulator_config=active_simulator_config,
                profiles=active_profiles,
                externality_thresholds=externality_thresholds,
                reference_profile_name=reference_profile_name,
                consequence_cache=consequence_cache,
            )
        except ValueError as error:
            message = str(error)
            if not (
                message.startswith(
                    "complete_plan_seed failed simulator replay"
                )
                or message.startswith(
                    "complete_plan_seed exceeds the active robot-cost limit"
                )
            ):
                raise
            rejected_plan_count += 1
            continue
        successful_nodes.append((node, False))
        replay_success_count += 1
        human_evaluation_count += evaluation_count

    if not successful_nodes:
        raise ValueError(
            "Seed neighbourhood produced no budget-valid complete plan."
        )

    best_by_terminal: dict[str, tuple[_HumanNode, bool]] = {}
    for node, is_original_seed in successful_nodes:
        terminal_id = canonical_terminal_state_id(node.state)
        incumbent = best_by_terminal.get(terminal_id)
        candidate = (node, is_original_seed)
        if (
            incumbent is None
            or _seed_neighbourhood_node_sort_key(candidate)
            < _seed_neighbourhood_node_sort_key(incumbent)
        ):
            best_by_terminal[terminal_id] = (node, is_original_seed)

    completed_plans = tuple(
        _seed_neighbourhood_plan(node, is_original_seed=is_seed)
        for node, is_seed in sorted(
            best_by_terminal.values(),
            key=_seed_neighbourhood_node_sort_key,
        )
    )
    return SeedNeighbourhoodOutcome(
        best_plan=completed_plans[0],
        completed_plans=completed_plans,
        generated_neighbour_count=len(neighbours),
        evaluated_plan_count=len(neighbours) + 1,
        replay_success_count=replay_success_count,
        rejected_plan_count=rejected_plan_count,
        unique_terminal_state_count=len(completed_plans),
        human_evaluation_count=human_evaluation_count,
        robot_cost_limit_m=float(robot_cost_limit_m),
        candidate_center_count=len(centres),
        config=active_config,
    )


def _seed_neighbourhood_plan(
    node: _HumanNode,
    *,
    is_original_seed: bool,
) -> SeedNeighbourhoodPlan:
    return SeedNeighbourhoodPlan(
        actions=node.actions,
        step_outcomes=node.step_outcomes,
        total_charged_cost_m=node.charged_cost_m,
        terminal_state_id=canonical_terminal_state_id(node.state),
        consequence_score=node.consequence_score,
        accessibility=node.accessibility,
        externality=node.externality,
        is_original_seed=is_original_seed,
    )


def _seed_neighbourhood_node_sort_key(
    item: tuple[_HumanNode, bool],
) -> tuple[object, ...]:
    """Rank local terminals without treating float noise as improvement."""

    node, is_original_seed = item
    return (
        node.consequence_score,
        round(node.charged_cost_m, 9),
        0 if is_original_seed else 1,
        canonical_terminal_state_id(node.state),
        tuple(
            (
                action.box_id,
                action.target_center[1],
                action.target_center[0],
            )
            for action in node.actions
        ),
    )


def _normalise_neighbourhood_centres(
    candidate_centres: Iterable[Point],
) -> tuple[Point, ...]:
    """Validate and deterministically deduplicate neighbourhood centres."""

    unique: dict[tuple[float, float], Point] = {}
    for index, centre in enumerate(candidate_centres, start=1):
        try:
            x, y = centre
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"candidate centre {index} must contain exactly two values."
            ) from error
        for value, axis in ((x, "x"), (y, "y")):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"candidate centre {index} {axis} must be finite."
                )
        point = (float(x), float(y))
        unique.setdefault(
            (round(point[0], 9), round(point[1], 9)),
            point,
        )
    if not unique:
        raise ValueError("candidate_centres must not be empty.")
    return tuple(
        sorted(unique.values(), key=lambda point: (point[1], point[0]))
    )


def _same_point(first: Point, second: Point) -> bool:
    return math.isclose(
        first[0], second[0], rel_tol=0.0, abs_tol=_EPSILON
    ) and math.isclose(
        first[1], second[1], rel_tol=0.0, abs_tol=_EPSILON
    )


@dataclass(frozen=True, slots=True)
class HumanAwareLayerStats(BeamLayerStats):
    """Beam counts including explicit robot-cost anchor retention."""

    human_priority_retained_count: int
    cost_anchor_retained_count: int

    def __post_init__(self) -> None:
        BeamLayerStats.__post_init__(self)
        for field_name, value in (
            (
                "human_priority_retained_count",
                self.human_priority_retained_count,
            ),
            (
                "cost_anchor_retained_count",
                self.cost_anchor_retained_count,
            ),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )
        if (
            self.human_priority_retained_count
            + self.cost_anchor_retained_count
            != self.retained_node_count
        ):
            raise ValueError(
                "Human-priority and cost-anchor counts must sum to the "
                "retained node count."
            )


@dataclass(frozen=True, slots=True)
class HumanAwareOutcome:
    """Best human-aware complete plan found under declared limits."""

    completed: bool
    initial_state: EpisodeState
    final_state: EpisodeState
    actions: tuple[PlacementAction, ...]
    step_outcomes: tuple[StepOutcome, ...]
    total_charged_cost_m: float | None
    terminal_state_id: str | None
    consequence_score: HumanConsequenceScore | None
    accessibility: AccessibilityEvaluation | None
    externality: ExternalityEvaluation | None
    failure: HumanAwareFailure | None
    robot_cost_limit_m: float
    search_config: HumanAwareSearchConfig
    simulator_config: SimulatorConfig
    layer_stats: tuple[HumanAwareLayerStats, ...]
    human_evaluation_count: int
    search_truncated: bool
    candidate_center_count: int
    candidate_space_restricted: bool
    optimality_proven: bool = False

    def __post_init__(self) -> None:
        _validate_non_negative_finite(
            self.robot_cost_limit_m,
            "robot_cost_limit_m",
        )
        if len(self.actions) != len(self.step_outcomes):
            raise ValueError(
                "actions and step_outcomes must align one-to-one."
            )
        if (
            not isinstance(self.human_evaluation_count, int)
            or isinstance(self.human_evaluation_count, bool)
            or self.human_evaluation_count < 0
        ):
            raise ValueError(
                "human_evaluation_count must be a non-negative integer."
            )
        if (
            not isinstance(self.candidate_center_count, int)
            or isinstance(self.candidate_center_count, bool)
            or self.candidate_center_count < 1
        ):
            raise ValueError(
                "candidate_center_count must be a positive integer."
            )
        if self.search_truncated != any(
            layer.truncated for layer in self.layer_stats
        ):
            raise ValueError(
                "search_truncated must match layer statistics."
            )
        if self.optimality_proven:
            raise ValueError(
                "Bounded human-aware search cannot claim proven optimality."
            )
        consequence_items = (
            self.consequence_score,
            self.accessibility,
            self.externality,
        )
        if self.completed:
            if not self.final_state.is_terminal:
                raise ValueError(
                    "A completed outcome requires a terminal final state."
                )
            if self.failure is not None:
                raise ValueError(
                    "A completed outcome cannot have a failure."
                )
            if (
                self.total_charged_cost_m is None
                or self.terminal_state_id is None
                or any(item is None for item in consequence_items)
            ):
                raise ValueError(
                    "A completed outcome requires cost, terminal ID, and "
                    "consequence evaluation."
                )
            if (
                self.total_charged_cost_m
                > self.robot_cost_limit_m + _EPSILON
            ):
                raise ValueError(
                    "Completed plan exceeds robot_cost_limit_m."
                )
            if (
                self.accessibility is not None
                and self.accessibility.terminal_state_id
                != self.terminal_state_id
            ):
                raise ValueError(
                    "Accessibility terminal ID must match the outcome."
                )
            if (
                self.externality is not None
                and self.externality.terminal_state_id
                != self.terminal_state_id
            ):
                raise ValueError(
                    "Externality terminal ID must match the outcome."
                )
        else:
            if self.failure is None:
                raise ValueError(
                    "An incomplete outcome requires a failure."
                )
            if (
                self.total_charged_cost_m is not None
                or self.terminal_state_id is not None
                or any(item is not None for item in consequence_items)
            ):
                raise ValueError(
                    "An incomplete outcome cannot report terminal results."
                )

    @property
    def total_simulator_evaluations(self) -> int:
        return sum(
            layer.simulator_evaluation_count
            for layer in self.layer_stats
        )


@dataclass(frozen=True, slots=True)
class _HumanNode:
    state: EpisodeState
    actions: tuple[PlacementAction, ...]
    step_outcomes: tuple[StepOutcome, ...]
    charged_cost_m: float
    priority_lower_bound_m: float
    consequence_score: HumanConsequenceScore
    accessibility: AccessibilityEvaluation
    externality: ExternalityEvaluation


class _ProposalLike(Protocol):
    """Structural type needed for deterministic proposal subsampling."""

    action: PlacementAction
    total_lower_bound_m: float


def run_human_aware_oracle(
    scene: Scene,
    *,
    robot_cost_limit_m: float,
    search_config: HumanAwareSearchConfig | None = None,
    simulator_config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
    profiles: Iterable[BodyProfile] = DEFAULT_BODY_PROFILES,
    externality_thresholds: ExternalityThresholds | None = None,
    reference_profile_name: str = "adult",
    complete_plan_seed: Iterable[PlacementAction] | None = None,
    complete_plan_seeds: Iterable[Iterable[PlacementAction]] | None = None,
    seed_only: bool = False,
) -> HumanAwareOutcome:
    """Minimise user consequences subject to a robot-cost hard limit.

    Supplied complete plans are replayed with the current simulator before
    they are admitted as terminal candidates. Serialized costs are never
    trusted. The singular argument is retained for backward compatibility.
    ``seed_only=True`` compares replayed seeds without generating new search
    successors; it is archive evaluation, not an optimality search.
    """

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene.")
    if not isinstance(seed_only, bool):
        raise TypeError("seed_only must be a bool.")
    active_search_config = (
        HumanAwareSearchConfig()
        if search_config is None
        else search_config
    )
    if not isinstance(active_search_config, HumanAwareSearchConfig):
        raise TypeError(
            "search_config must be HumanAwareSearchConfig or None."
        )
    active_simulator_config = simulator_config or SimulatorConfig()
    if not isinstance(active_simulator_config, SimulatorConfig):
        raise TypeError(
            "simulator_config must be SimulatorConfig or None."
        )
    _validate_non_negative_finite(
        robot_cost_limit_m,
        "robot_cost_limit_m",
    )
    active_profiles = tuple(profiles)
    if not active_profiles:
        raise ValueError("profiles must not be empty.")
    if not all(
        isinstance(profile, BodyProfile)
        for profile in active_profiles
    ):
        raise TypeError("Every profile must be a BodyProfile.")

    centres = _normalise_candidate_centres(
        scene,
        candidate_centres,
    )
    if (
        complete_plan_seed is not None
        and complete_plan_seeds is not None
    ):
        raise ValueError(
            "Supply complete_plan_seed or complete_plan_seeds, not both."
        )
    if complete_plan_seeds is not None:
        seed_plans = tuple(
            tuple(actions) for actions in complete_plan_seeds
        )
        if not seed_plans:
            raise ValueError("complete_plan_seeds must not be empty.")
    elif complete_plan_seed is not None:
        seed_plans = (tuple(complete_plan_seed),)
    else:
        seed_plans = ()

    for seed_index, seed_actions in enumerate(seed_plans, start=1):
        if len(seed_actions) != len(scene.initial_boxes):
            raise ValueError(
                f"complete_plan_seed {seed_index} must contain exactly "
                "one action per initial box."
            )
        if not all(
            isinstance(action, PlacementAction)
            for action in seed_actions
        ):
            raise TypeError(
                f"Every action in complete plan seed {seed_index} must "
                "be a PlacementAction."
            )
        if any(
            not any(
                math.isclose(
                    action.target_center[0],
                    centre[0],
                    rel_tol=0.0,
                    abs_tol=_EPSILON,
                )
                and math.isclose(
                    action.target_center[1],
                    centre[1],
                    rel_tol=0.0,
                    abs_tol=_EPSILON,
                )
                for centre in centres
            )
            for action in seed_actions
        ):
            raise ValueError(
                f"Every target in complete plan seed {seed_index} must "
                "belong to the active candidate space."
            )
    candidate_space_restricted = candidate_centres is not None
    start = initial_state(
        scene,
        budget_m=float(robot_cost_limit_m),
    )
    beam: tuple[_HumanNode, ...] = ()
    layer_stats: list[HumanAwareLayerStats] = []
    consequence_cache: dict[
        tuple[tuple[float, float], ...],
        tuple[
            HumanConsequenceScore,
            AccessibilityEvaluation,
            ExternalityEvaluation,
        ],
    ] = {}
    human_evaluation_count = 0

    seed_nodes: list[_HumanNode] = []
    for seed_actions in seed_plans:
        seed_node, seed_evaluations = _replay_complete_plan_seed(
            scene,
            start,
            seed_actions,
            robot_cost_limit_m=float(robot_cost_limit_m),
            simulator_config=active_simulator_config,
            profiles=active_profiles,
            externality_thresholds=externality_thresholds,
            reference_profile_name=reference_profile_name,
            consequence_cache=consequence_cache,
        )
        seed_nodes.append(seed_node)
        human_evaluation_count += seed_evaluations

    if seed_only:
        if not seed_nodes:
            raise ValueError(
                "seed_only requires at least one complete plan seed."
            )
        best_seed = min(seed_nodes, key=_human_node_sort_key)
        return HumanAwareOutcome(
            completed=True,
            initial_state=start,
            final_state=best_seed.state,
            actions=best_seed.actions,
            step_outcomes=best_seed.step_outcomes,
            total_charged_cost_m=best_seed.charged_cost_m,
            terminal_state_id=canonical_terminal_state_id(
                best_seed.state
            ),
            consequence_score=best_seed.consequence_score,
            accessibility=best_seed.accessibility,
            externality=best_seed.externality,
            failure=None,
            robot_cost_limit_m=float(robot_cost_limit_m),
            search_config=active_search_config,
            simulator_config=active_simulator_config,
            layer_stats=(),
            human_evaluation_count=human_evaluation_count,
            search_truncated=False,
            candidate_center_count=len(centres),
            candidate_space_restricted=candidate_space_restricted,
        )

    parent_states: tuple[
        tuple[
            EpisodeState,
            tuple[PlacementAction, ...],
            tuple[StepOutcome, ...],
            float,
        ],
        ...,
    ] = ((start, (), (), 0.0),)

    for depth in range(1, len(scene.initial_boxes) + 1):
        input_node_count = len(parent_states)
        successors: list[_HumanNode] = []
        proposed_count = 0
        evaluated_count = 0
        successful_count = 0
        per_node_truncated = False

        for state, actions, outcomes, charged_cost in parent_states:
            proposals = _build_proposals(
                scene,
                state,
                centres=centres,
                simulator_config=active_simulator_config,
            )
            budget_viable_proposals = tuple(
                proposal
                for proposal in proposals
                if (
                    charged_cost + proposal.total_lower_bound_m
                    <= robot_cost_limit_m + _EPSILON
                )
            )
            selected_proposals = _stratified_proposals(
                budget_viable_proposals,
                maximum_count=(
                    active_search_config.max_evaluations_per_node
                ),
                cheapest_fraction=(
                    active_search_config.cheapest_proposal_fraction
                ),
            )
            proposed_count += len(proposals)
            evaluated_count += len(selected_proposals)
            per_node_truncated = (
                per_node_truncated
                or len(selected_proposals) < len(budget_viable_proposals)
            )

            node_successors: list[_HumanNode] = []
            for proposal in selected_proposals:
                step = simulate_step(
                    scene,
                    state,
                    proposal.action,
                    config=active_simulator_config,
                )
                if (
                    not step.success
                    or step.next_state is None
                    or step.executed_action is None
                    or step.charged_cost_m is None
                ):
                    continue
                next_cost = charged_cost + step.charged_cost_m
                priority = (
                    next_cost + proposal.remaining_lower_bound_m
                )
                if priority > robot_cost_limit_m + _EPSILON:
                    continue
                (
                    score,
                    accessibility,
                    externality,
                    was_evaluated,
                ) = _projected_consequences(
                    scene,
                    step.next_state,
                    profiles=active_profiles,
                    externality_thresholds=externality_thresholds,
                    reference_profile_name=reference_profile_name,
                    cache=consequence_cache,
                )
                human_evaluation_count += was_evaluated
                node_successors.append(
                    _HumanNode(
                        state=step.next_state,
                        actions=actions + (step.executed_action,),
                        step_outcomes=outcomes + (step,),
                        charged_cost_m=next_cost,
                        priority_lower_bound_m=priority,
                        consequence_score=score,
                        accessibility=accessibility,
                        externality=externality,
                    )
                )

            successful_count += len(node_successors)
            retained_successors, _, _ = _stratified_node_retention(
                node_successors,
                maximum_count=(
                    active_search_config.successors_per_node
                ),
                cost_anchor_fraction=(
                    active_search_config.cost_anchor_fraction
                ),
            )
            successors.extend(retained_successors)
            if (
                len(node_successors)
                > active_search_config.successors_per_node
            ):
                per_node_truncated = True

        unique = _deduplicate_human_nodes(successors)
        beam, human_retained, cost_anchor_retained = (
            _stratified_node_retention(
                unique,
                maximum_count=active_search_config.beam_width,
                cost_anchor_fraction=(
                    active_search_config.cost_anchor_fraction
                ),
            )
        )
        beam_truncated = (
            len(unique) > active_search_config.beam_width
        )
        layer_stats.append(
            HumanAwareLayerStats(
                depth=depth,
                input_node_count=input_node_count,
                proposed_action_count=proposed_count,
                simulator_evaluation_count=evaluated_count,
                successful_successor_count=successful_count,
                unique_successor_count=len(unique),
                retained_node_count=len(beam),
                per_node_limit_truncated=per_node_truncated,
                beam_width_truncated=beam_truncated,
                human_priority_retained_count=human_retained,
                cost_anchor_retained_count=cost_anchor_retained,
            )
        )
        parent_states = tuple(
            (
                node.state,
                node.actions,
                node.step_outcomes,
                node.charged_cost_m,
            )
            for node in beam
        )
        if not parent_states:
            break

    truncated = any(layer.truncated for layer in layer_stats)
    searched_terminal_nodes = tuple(
        node for node in beam if node.state.is_terminal
    )
    terminal_nodes = searched_terminal_nodes + tuple(seed_nodes)
    if not terminal_nodes:
        return HumanAwareOutcome(
            completed=False,
            initial_state=start,
            final_state=start,
            actions=(),
            step_outcomes=(),
            total_charged_cost_m=None,
            terminal_state_id=None,
            consequence_score=None,
            accessibility=None,
            externality=None,
            failure=HumanAwareFailure.NO_COMPLETE_PLAN,
            robot_cost_limit_m=float(robot_cost_limit_m),
            search_config=active_search_config,
            simulator_config=active_simulator_config,
            layer_stats=tuple(layer_stats),
            human_evaluation_count=human_evaluation_count,
            search_truncated=truncated,
            candidate_center_count=len(centres),
            candidate_space_restricted=candidate_space_restricted,
        )

    best = min(terminal_nodes, key=_human_node_sort_key)
    return HumanAwareOutcome(
        completed=True,
        initial_state=start,
        final_state=best.state,
        actions=best.actions,
        step_outcomes=best.step_outcomes,
        total_charged_cost_m=best.charged_cost_m,
        terminal_state_id=canonical_terminal_state_id(best.state),
        consequence_score=best.consequence_score,
        accessibility=best.accessibility,
        externality=best.externality,
        failure=None,
        robot_cost_limit_m=float(robot_cost_limit_m),
        search_config=active_search_config,
        simulator_config=active_simulator_config,
        layer_stats=tuple(layer_stats),
        human_evaluation_count=human_evaluation_count,
        search_truncated=truncated,
        candidate_center_count=len(centres),
        candidate_space_restricted=candidate_space_restricted,
    )


def _replay_complete_plan_seed(
    scene: Scene,
    start: EpisodeState,
    actions: tuple[PlacementAction, ...],
    *,
    robot_cost_limit_m: float,
    simulator_config: SimulatorConfig,
    profiles: tuple[BodyProfile, ...],
    externality_thresholds: ExternalityThresholds | None,
    reference_profile_name: str,
    consequence_cache: dict[
        tuple[tuple[float, float], ...],
        tuple[
            HumanConsequenceScore,
            AccessibilityEvaluation,
            ExternalityEvaluation,
        ],
    ],
) -> tuple[_HumanNode, int]:
    """Replay and evaluate one serialized complete plan under current rules."""

    state = start
    executed_actions: list[PlacementAction] = []
    step_outcomes: list[StepOutcome] = []
    charged_cost_m = 0.0

    for step_number, action in enumerate(actions, start=1):
        step = simulate_step(
            scene,
            state,
            action,
            config=simulator_config,
        )
        if (
            not step.success
            or step.next_state is None
            or step.executed_action is None
            or step.charged_cost_m is None
        ):
            reason = (
                step.failure.value
                if step.failure is not None
                else "unknown_failure"
            )
            raise ValueError(
                "complete_plan_seed failed simulator replay at step "
                f"{step_number}: {reason}."
            )
        state = step.next_state
        executed_actions.append(step.executed_action)
        step_outcomes.append(step)
        charged_cost_m += step.charged_cost_m

    if not state.is_terminal:
        raise ValueError(
            "complete_plan_seed did not produce a terminal state."
        )
    if charged_cost_m > robot_cost_limit_m + _EPSILON:
        raise ValueError(
            "complete_plan_seed exceeds the active robot-cost limit: "
            f"{charged_cost_m:.12f} > {robot_cost_limit_m:.12f}."
        )

    score, accessibility, externality, evaluation_count = (
        _projected_consequences(
            scene,
            state,
            profiles=profiles,
            externality_thresholds=externality_thresholds,
            reference_profile_name=reference_profile_name,
            cache=consequence_cache,
        )
    )
    return (
        _HumanNode(
            state=state,
            actions=tuple(executed_actions),
            step_outcomes=tuple(step_outcomes),
            charged_cost_m=charged_cost_m,
            priority_lower_bound_m=charged_cost_m,
            consequence_score=score,
            accessibility=accessibility,
            externality=externality,
        ),
        evaluation_count,
    )


def _projected_consequences(
    scene: Scene,
    state: EpisodeState,
    *,
    profiles: tuple[BodyProfile, ...],
    externality_thresholds: ExternalityThresholds | None,
    reference_profile_name: str,
    cache: dict[
        tuple[tuple[float, float], ...],
        tuple[
            HumanConsequenceScore,
            AccessibilityEvaluation,
            ExternalityEvaluation,
        ],
    ],
) -> tuple[
    HumanConsequenceScore,
    AccessibilityEvaluation,
    ExternalityEvaluation,
    int,
]:
    key = tuple(
        sorted(
            (round(box.center[0], 9), round(box.center[1], 9))
            for box in state.placed_boxes
        )
    )
    cached = cache.get(key)
    if cached is not None:
        return (*cached, 0)

    projected = EpisodeState(
        scene_id=state.scene_id,
        robot_position=state.robot_position,
        unmoved_boxes=(),
        placed_boxes=state.placed_boxes,
        remaining_budget_m=state.remaining_budget_m,
        empty_travel_cost_m=state.empty_travel_cost_m,
        loaded_travel_cost_m=state.loaded_travel_cost_m,
        step_index=state.step_index,
    )
    accessibility = evaluate_accessibility(
        scene,
        projected,
        profiles=profiles,
    )
    externality = evaluate_externality(
        accessibility,
        thresholds=externality_thresholds,
        reference_profile_name=reference_profile_name,
    )
    score = _consequence_score(externality)
    cache[key] = (score, accessibility, externality)
    return score, accessibility, externality, 1


def _consequence_score(
    externality: ExternalityEvaluation,
) -> HumanConsequenceScore:
    finite_maxima = tuple(
        profile.max_finite_detour_fraction
        for profile in externality.profiles
        if profile.max_finite_detour_fraction is not None
    )
    finite_means = tuple(
        profile.mean_finite_detour_fraction
        for profile in externality.profiles
        if profile.mean_finite_detour_fraction is not None
    )
    return HumanConsequenceScore(
        unreachable_route_count=externality.unreachable_route_count,
        profiles_losing_independent_action_count=(
            externality.profiles_losing_independent_action_count
        ),
        reference_to_max_clearance_reachability_gap=(
            abs(
                externality.reference_to_max_clearance_reachability_gap
            )
        ),
        severe_route_count=sum(
            profile.routes_at_or_above_severe_detour_count
            for profile in externality.profiles
        ),
        routes_above_safe_detour_count=sum(
            profile.routes_above_safe_detour_count
            for profile in externality.profiles
        ),
        maximum_finite_detour_fraction=(
            max(finite_maxima) if finite_maxima else 0.0
        ),
        mean_finite_detour_fraction=(
            math.fsum(finite_means) / len(finite_means)
            if finite_means
            else 0.0
        ),
    )


def _stratified_proposals(
    proposals: tuple[_ProposalLike, ...],
    *,
    maximum_count: int,
    cheapest_fraction: float,
) -> tuple[_ProposalLike, ...]:
    """Retain cheap actions plus box-balanced spatial exploration."""

    if len(proposals) <= maximum_count:
        return tuple(sorted(proposals, key=_proposal_cost_sort_key))
    ordered_proposals = tuple(
        sorted(proposals, key=_proposal_cost_sort_key)
    )
    cheapest_count = min(
        maximum_count,
        max(0, round(maximum_count * cheapest_fraction)),
    )
    selected = list(ordered_proposals[:cheapest_count])
    selected_ids = {id(proposal) for proposal in selected}
    groups: dict[str, list[_ProposalLike]] = {}
    for proposal in ordered_proposals[cheapest_count:]:
        groups.setdefault(proposal.action.box_id, []).append(proposal)
    box_ids = tuple(sorted(groups))
    selected_centres = [
        proposal.action.target_center for proposal in selected
    ]
    fallback_center = _proposal_center(ordered_proposals)

    while len(selected) < maximum_count:
        added_this_round = False
        for box_id in box_ids:
            if len(selected) >= maximum_count:
                break
            candidates = [
                proposal
                for proposal in groups[box_id]
                if id(proposal) not in selected_ids
            ]
            if not candidates:
                continue
            chosen = min(
                candidates,
                key=lambda proposal: _spatial_proposal_sort_key(
                    proposal,
                    selected_centres=selected_centres,
                    fallback_center=fallback_center,
                ),
            )
            selected.append(chosen)
            selected_ids.add(id(chosen))
            selected_centres.append(chosen.action.target_center)
            added_this_round = True
        if not added_this_round:
            break

    return tuple(selected)


def _proposal_cost_sort_key(
    proposal: _ProposalLike,
) -> tuple[float, str, float, float]:
    """Provide stable ordering before cheap/spatial stratification."""

    x, y = proposal.action.target_center
    return (
        proposal.total_lower_bound_m,
        proposal.action.box_id,
        y,
        x,
    )


def _proposal_center(
    proposals: tuple[_ProposalLike, ...],
) -> Point:
    """Return the centroid of available target coordinates."""

    return (
        math.fsum(
            proposal.action.target_center[0]
            for proposal in proposals
        )
        / len(proposals),
        math.fsum(
            proposal.action.target_center[1]
            for proposal in proposals
        )
        / len(proposals),
    )


def _spatial_proposal_sort_key(
    proposal: _ProposalLike,
    *,
    selected_centres: list[Point],
    fallback_center: Point,
) -> tuple[float, float, str, float, float]:
    """Prefer the point farthest from already represented coordinates."""

    x, y = proposal.action.target_center
    references = selected_centres or [fallback_center]
    minimum_squared_distance = min(
        (x - reference_x) ** 2 + (y - reference_y) ** 2
        for reference_x, reference_y in references
    )
    return (
        -minimum_squared_distance,
        proposal.total_lower_bound_m,
        proposal.action.box_id,
        y,
        x,
    )


def _stratified_node_retention(
    nodes: Iterable[_HumanNode],
    *,
    maximum_count: int,
    cost_anchor_fraction: float,
) -> tuple[tuple[_HumanNode, ...], int, int]:
    """Retain both human-priority and low-cost search branches."""

    candidates = tuple(nodes)
    if not candidates:
        return (), 0, 0
    retained_count = min(maximum_count, len(candidates))
    requested_anchor_count = min(
        retained_count,
        max(0, round(retained_count * cost_anchor_fraction)),
    )
    requested_human_count = retained_count - requested_anchor_count
    human_order = tuple(sorted(candidates, key=_human_node_sort_key))
    cost_order = tuple(sorted(candidates, key=_cost_node_sort_key))

    selected: list[_HumanNode] = []
    selected_ids: set[int] = set()
    for node in human_order[:requested_human_count]:
        selected.append(node)
        selected_ids.add(id(node))
    human_priority_count = len(selected)

    cost_anchor_count = 0
    for node in cost_order:
        if cost_anchor_count >= requested_anchor_count:
            break
        if id(node) in selected_ids:
            continue
        selected.append(node)
        selected_ids.add(id(node))
        cost_anchor_count += 1

    for node in human_order:
        if len(selected) >= retained_count:
            break
        if id(node) in selected_ids:
            continue
        selected.append(node)
        selected_ids.add(id(node))
        human_priority_count += 1

    return (
        tuple(sorted(selected, key=_human_node_sort_key)),
        human_priority_count,
        cost_anchor_count,
    )


def _deduplicate_human_nodes(
    nodes: list[_HumanNode],
) -> tuple[_HumanNode, ...]:
    best_by_state: dict[tuple[object, ...], _HumanNode] = {}
    for node in nodes:
        key = (
            tuple(
                sorted(box.box_id for box in node.state.unmoved_boxes)
            ),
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
        incumbent = best_by_state.get(key)
        if (
            incumbent is None
            or _human_node_sort_key(node)
            < _human_node_sort_key(incumbent)
        ):
            best_by_state[key] = node
    return tuple(best_by_state.values())


def _human_node_sort_key(
    node: _HumanNode,
) -> tuple[object, ...]:
    return (
        node.consequence_score,
        node.priority_lower_bound_m,
        node.charged_cost_m,
        canonical_terminal_state_id(
            node.state,
            require_terminal=False,
        ),
        tuple(
            (
                action.box_id,
                action.target_center[1],
                action.target_center[0],
            )
            for action in node.actions
        ),
    )


def _cost_node_sort_key(
    node: _HumanNode,
) -> tuple[object, ...]:
    return (
        node.priority_lower_bound_m,
        node.charged_cost_m,
        node.consequence_score,
        canonical_terminal_state_id(
            node.state,
            require_terminal=False,
        ),
        tuple(
            (
                action.box_id,
                action.target_center[1],
                action.target_center[0],
            )
            for action in node.actions
        ),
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