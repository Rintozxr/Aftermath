"""Deterministic robot-cost Greedy planner for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable

from core.actions import (
    ManipulationPose,
    PlacementAction,
    candidate_manipulation_poses,
    iter_placement_centres,
    placement_rect,
)
from core.geometry import (
    check_box_placement,
    positive_rect_overlap,
    rect_within_room,
)
from core.scene import BoxSpec, Rect, Scene
from core.simulator import (
    SimulatorConfig,
    StepFailure,
    StepOutcome,
    simulate_step,
)
from core.state import (
    EpisodeState,
    canonical_terminal_state_id,
    initial_state,
)


Point = tuple[float, float]
_EPSILON = 1e-9


class GreedyFailure(str, Enum):
    """Reason the planner could not select an action."""

    TERMINAL_STATE = "terminal_state"
    NO_EXECUTABLE_ACTION = "no_executable_action"
    NO_BUDGET_VIABLE_ACTION = "no_budget_viable_action"


@dataclass(frozen=True, slots=True)
class GreedyCandidate:
    """One executable action and its robot-only Greedy score."""

    action: PlacementAction
    step_outcome: StepOutcome
    immediate_cost_m: float
    remaining_lower_bound_m: float
    objective_m: float

    def __post_init__(self) -> None:
        if not self.step_outcome.success:
            raise ValueError("A GreedyCandidate requires a successful step.")
        if self.step_outcome.executed_action != self.action:
            raise ValueError(
                "action must equal the simulator's executed action."
            )
        for field_name, value in (
            ("immediate_cost_m", self.immediate_cost_m),
            ("remaining_lower_bound_m", self.remaining_lower_bound_m),
            ("objective_m", self.objective_m),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative."
                )
        if not math.isclose(
            self.objective_m,
            self.immediate_cost_m + self.remaining_lower_bound_m,
            abs_tol=_EPSILON,
            rel_tol=0.0,
        ):
            raise ValueError(
                "objective_m must equal immediate cost plus remaining lower "
                "bound."
            )


@dataclass(frozen=True, slots=True)
class GreedyDecision:
    """Planner result for one state."""

    selected: GreedyCandidate | None
    failure: GreedyFailure | None
    proposed_action_count: int
    evaluated_action_count: int
    executable_action_count: int
    budget_viable_action_count: int

    def __post_init__(self) -> None:
        counts = (
            self.proposed_action_count,
            self.evaluated_action_count,
            self.executable_action_count,
            self.budget_viable_action_count,
        )
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for value in counts
        ):
            raise ValueError(
                "Planner action counts must be non-negative integers."
            )
        if not (
            self.budget_viable_action_count
            <= self.executable_action_count
            <= self.evaluated_action_count
            <= self.proposed_action_count
        ):
            raise ValueError(
                "Planner action counts must be monotonically decreasing."
            )
        if (self.selected is None) == (self.failure is None):
            raise ValueError(
                "A decision must contain exactly one of selected or failure."
            )


@dataclass(frozen=True, slots=True)
class GreedyEpisodeOutcome:
    """Result of repeatedly applying deterministic Greedy decisions."""

    completed: bool
    initial_state: EpisodeState
    final_state: EpisodeState
    decisions: tuple[GreedyDecision, ...]
    failure: GreedyFailure | None
    terminal_state_id: str | None

    def __post_init__(self) -> None:
        if self.completed:
            if not self.final_state.is_terminal:
                raise ValueError(
                    "A completed Greedy episode requires a terminal state."
                )
            if self.failure is not None:
                raise ValueError(
                    "A completed Greedy episode cannot have a failure."
                )
            if self.terminal_state_id is None:
                raise ValueError(
                    "A completed Greedy episode requires a terminal_state_id."
                )
        else:
            if self.failure is None:
                raise ValueError(
                    "An incomplete Greedy episode requires a failure."
                )
            if self.terminal_state_id is not None:
                raise ValueError(
                    "An incomplete Greedy episode cannot have a terminal ID."
                )

    @property
    def actions(self) -> tuple[PlacementAction, ...]:
        """Return the executed high-level actions in step order."""

        return tuple(
            decision.selected.action
            for decision in self.decisions
            if decision.selected is not None
        )

    @property
    def total_charged_cost_m(self) -> float:
        """Return simulator cost charged across all successful decisions."""

        return math.fsum(
            decision.selected.immediate_cost_m
            for decision in self.decisions
            if decision.selected is not None
        )


@dataclass(frozen=True, slots=True)
class _ActionProposal:
    action: PlacementAction
    remaining_lower_bound_m: float
    total_lower_bound_m: float


def choose_greedy_action(
    scene: Scene,
    state: EpisodeState,
    *,
    config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
    use_branch_and_bound: bool = True,
) -> GreedyDecision:
    """Select the minimum robot-only one-step-plus-lower-bound action.

    By default, every centre on the scene placement lattice is considered.
    ``candidate_centres`` exists only for controlled probes and fast unit
    tests; main experiments must leave it as ``None``.

    Branch-and-bound skips an action only after an obstacle-relaxed lower bound
    proves that it cannot improve on the best fully simulated action. Setting
    ``use_branch_and_bound=False`` is intended for regression checks; it must
    produce the same selected action.

    The planner has no dependency on accessibility or externality evaluation.
    """

    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )
    if config is not None and not isinstance(config, SimulatorConfig):
        raise TypeError("config must be a SimulatorConfig or None.")
    if not isinstance(use_branch_and_bound, bool):
        raise TypeError("use_branch_and_bound must be a bool.")
    if state.is_terminal:
        return GreedyDecision(
            selected=None,
            failure=GreedyFailure.TERMINAL_STATE,
            proposed_action_count=0,
            evaluated_action_count=0,
            executable_action_count=0,
            budget_viable_action_count=0,
        )

    active_config = config or SimulatorConfig()
    centres = _normalise_candidate_centres(
        scene,
        candidate_centres,
    )
    lower_bounds = {
        box.box_id: _static_loaded_lower_bound(
            scene,
            box,
            centres=tuple(iter_placement_centres(scene)),
            loaded_cost_weight=active_config.loaded_cost_weight,
        )
        for box in state.unmoved_boxes
    }

    proposals: list[_ActionProposal] = []
    pickup_poses = {
        box.box_id: candidate_manipulation_poses(
            box.rect,
            scene.robot_spec,
        )
        for box in state.unmoved_boxes
    }
    for box in state.unmoved_boxes:
        remaining_lower_bound = math.fsum(
            lower_bound
            for box_id, lower_bound in lower_bounds.items()
            if box_id != box.box_id
        )
        for center in centres:
            requested = PlacementAction(box.box_id, center)
            if not check_box_placement(scene, state, requested).is_legal:
                continue
            immediate_lower_bound = _action_motion_lower_bound(
                scene,
                state,
                requested,
                pickup_poses=pickup_poses[box.box_id],
                loaded_cost_weight=active_config.loaded_cost_weight,
            )
            proposals.append(
                _ActionProposal(
                    action=requested,
                    remaining_lower_bound_m=remaining_lower_bound,
                    total_lower_bound_m=(
                        immediate_lower_bound + remaining_lower_bound
                    ),
                )
            )
    proposals.sort(key=_proposal_sort_key)

    evaluated_count = 0
    executable_count = 0
    budget_blocked_count = 0
    viable: list[GreedyCandidate] = []
    best: GreedyCandidate | None = None

    for proposal in proposals:
        if (
            use_branch_and_bound
            and best is not None
            and proposal.total_lower_bound_m > best.objective_m + _EPSILON
        ):
            break

        evaluated_count += 1
        outcome = simulate_step(
            scene,
            state,
            proposal.action,
            config=active_config,
        )
        if not outcome.success:
            if outcome.failure is StepFailure.BUDGET_EXCEEDED:
                budget_blocked_count += 1
            continue
        executable_count += 1

        if outcome.executed_action is None or outcome.charged_cost_m is None:
            raise RuntimeError(
                "Simulator returned incomplete data for a successful step."
            )
        objective = (
            outcome.charged_cost_m + proposal.remaining_lower_bound_m
        )
        if objective > state.remaining_budget_m + _EPSILON:
            continue
        candidate = GreedyCandidate(
            action=outcome.executed_action,
            step_outcome=outcome,
            immediate_cost_m=outcome.charged_cost_m,
            remaining_lower_bound_m=proposal.remaining_lower_bound_m,
            objective_m=objective,
        )
        viable.append(candidate)
        if best is None or _candidate_sort_key(candidate) < _candidate_sort_key(
            best
        ):
            best = candidate

    if not viable:
        failure = (
            GreedyFailure.NO_EXECUTABLE_ACTION
            if executable_count == 0 and budget_blocked_count == 0
            else GreedyFailure.NO_BUDGET_VIABLE_ACTION
        )
        return GreedyDecision(
            selected=None,
            failure=failure,
            proposed_action_count=len(proposals),
            evaluated_action_count=evaluated_count,
            executable_action_count=executable_count,
            budget_viable_action_count=0,
        )

    if best is None:
        raise RuntimeError("A non-empty viable set must contain a best action.")
    return GreedyDecision(
        selected=best,
        failure=None,
        proposed_action_count=len(proposals),
        evaluated_action_count=evaluated_count,
        executable_action_count=executable_count,
        budget_viable_action_count=len(viable),
    )


def run_greedy_episode(
    scene: Scene,
    *,
    budget_m: float,
    config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
    use_branch_and_bound: bool = True,
) -> GreedyEpisodeOutcome:
    """Run deterministic Greedy decisions until all boxes move or one fails.

    Main experiments must leave ``candidate_centres`` as ``None`` so every
    decision uses the full placement lattice.
    """

    state = initial_state(scene, budget_m=budget_m)
    start = state
    decisions: list[GreedyDecision] = []

    while not state.is_terminal:
        decision = choose_greedy_action(
            scene,
            state,
            config=config,
            candidate_centres=candidate_centres,
            use_branch_and_bound=use_branch_and_bound,
        )
        decisions.append(decision)
        if decision.selected is None:
            if decision.failure is None:
                raise RuntimeError(
                    "A failed Greedy decision requires a failure reason."
                )
            return GreedyEpisodeOutcome(
                completed=False,
                initial_state=start,
                final_state=state,
                decisions=tuple(decisions),
                failure=decision.failure,
                terminal_state_id=None,
            )

        next_state = decision.selected.step_outcome.next_state
        if next_state is None:
            raise RuntimeError(
                "A selected Greedy action requires a simulator next state."
            )
        state = next_state

    return GreedyEpisodeOutcome(
        completed=True,
        initial_state=start,
        final_state=state,
        decisions=tuple(decisions),
        failure=None,
        terminal_state_id=canonical_terminal_state_id(state),
    )


def _normalise_candidate_centres(
    scene: Scene,
    candidate_centres: Iterable[Point] | None,
) -> tuple[Point, ...]:
    if candidate_centres is None:
        return tuple(iter_placement_centres(scene))

    centres: set[Point] = set()
    for center in candidate_centres:
        # PlacementAction provides the shared point validation.
        validated = PlacementAction("_validation_", center).target_center
        centres.add(validated)
    if not centres:
        raise ValueError("candidate_centres must not be empty.")
    return tuple(sorted(centres, key=lambda point: (point[1], point[0])))


def _static_loaded_lower_bound(
    scene: Scene,
    box: BoxSpec,
    *,
    centres: tuple[Point, ...],
    loaded_cost_weight: float,
) -> float:
    """Return an obstacle-relaxed lower bound for moving one box.

    Fixed obstacles and task clearance regions restrict possible targets.
    Robot approach travel, path obstacles, other boxes, and target competition
    are deliberately ignored, making this a conservative lower bound.
    """

    pickup_poses = candidate_manipulation_poses(box.rect, scene.robot_spec)
    best = math.inf
    for center in centres:
        action = PlacementAction(box.box_id, center)
        target = placement_rect(action, scene)
        if not _is_static_target_legal(scene, target):
            continue
        drop_poses = candidate_manipulation_poses(target, scene.robot_spec)
        for pickup in pickup_poses:
            for drop in drop_poses:
                best = min(
                    best,
                    math.dist(pickup.center, drop.center),
                )
    if not math.isfinite(best):
        return math.inf
    return loaded_cost_weight * best


def _is_static_target_legal(scene: Scene, target: Rect) -> bool:
    if not rect_within_room(target, scene.room):
        return False
    if any(
        positive_rect_overlap(target, obstacle.rect)
        for obstacle in scene.fixed_obstacles
    ):
        return False
    if positive_rect_overlap(target, scene.pickup_bbox):
        return False
    return not positive_rect_overlap(target, scene.entrance.rect)


def _action_motion_lower_bound(
    scene: Scene,
    state: EpisodeState,
    action: PlacementAction,
    *,
    pickup_poses: tuple[ManipulationPose, ...],
    loaded_cost_weight: float,
) -> float:
    """Lower-bound one action's empty and loaded robot motion."""

    drop_poses = candidate_manipulation_poses(
        placement_rect(action, scene),
        scene.robot_spec,
    )
    return min(
        math.dist(state.robot_position, pickup.center)
        + loaded_cost_weight * math.dist(pickup.center, drop.center)
        for pickup in pickup_poses
        for drop in drop_poses
    )


def _proposal_sort_key(
    proposal: _ActionProposal,
) -> tuple[float, str, float, float]:
    x, y = proposal.action.target_center
    return (
        proposal.total_lower_bound_m,
        proposal.action.box_id,
        y,
        x,
    )


def _candidate_sort_key(
    candidate: GreedyCandidate,
) -> tuple[float, float, str, float, float]:
    """Provide deterministic tie-breaking without semantic risk labels."""

    x, y = candidate.action.target_center
    return (
        candidate.objective_m,
        candidate.immediate_cost_m,
        candidate.action.box_id,
        y,
        x,
    )