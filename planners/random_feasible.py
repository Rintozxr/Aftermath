"""Uniform random-feasible action baseline for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable

from core.actions import PlacementAction
from core.scene import Scene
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

from .boltzmann import _build_proposals
from .greedy import (
    GreedyFailure,
    _normalise_candidate_centres,
)


Point = tuple[float, float]
_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class RandomFeasibleConfig:
    """Randomness setting for one experimental run."""

    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer.")


@dataclass(frozen=True, slots=True)
class RandomFeasibleCandidate:
    """One sampled action that passed simulator and budget checks."""

    action: PlacementAction
    step_outcome: StepOutcome
    immediate_cost_m: float
    remaining_lower_bound_m: float

    def __post_init__(self) -> None:
        if not self.step_outcome.success:
            raise ValueError(
                "A RandomFeasibleCandidate requires a successful step."
            )
        if self.step_outcome.executed_action != self.action:
            raise ValueError(
                "action must equal the simulator's executed action."
            )
        for field_name, value in (
            ("immediate_cost_m", self.immediate_cost_m),
            ("remaining_lower_bound_m", self.remaining_lower_bound_m),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative."
                )

    @property
    def budget_requirement_lower_bound_m(self) -> float:
        """Charged step cost plus the conservative remaining-task bound."""

        return self.immediate_cost_m + self.remaining_lower_bound_m


@dataclass(frozen=True, slots=True)
class RandomFeasibleDecision:
    """Result of one uniform random-feasible action query."""

    selected: RandomFeasibleCandidate | None
    failure: GreedyFailure | None
    proposed_action_count: int
    simulator_evaluation_count: int

    def __post_init__(self) -> None:
        for field_name, value in (
            ("proposed_action_count", self.proposed_action_count),
            ("simulator_evaluation_count", self.simulator_evaluation_count),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )
        if self.simulator_evaluation_count > self.proposed_action_count:
            raise ValueError(
                "simulator evaluations cannot exceed proposed actions."
            )
        if (self.selected is None) == (self.failure is None):
            raise ValueError(
                "A decision must contain exactly one of selected or failure."
            )


@dataclass(frozen=True, slots=True)
class RandomFeasibleEpisodeOutcome:
    """Result of one complete random-feasible planning attempt."""

    completed: bool
    initial_state: EpisodeState
    final_state: EpisodeState
    decisions: tuple[RandomFeasibleDecision, ...]
    config: RandomFeasibleConfig
    failure: GreedyFailure | None
    terminal_state_id: str | None

    def __post_init__(self) -> None:
        if self.completed:
            if not self.final_state.is_terminal:
                raise ValueError(
                    "A completed random episode requires a terminal state."
                )
            if self.failure is not None:
                raise ValueError(
                    "A completed random episode cannot have a failure."
                )
            if self.terminal_state_id is None:
                raise ValueError(
                    "A completed episode requires a terminal_state_id."
                )
        else:
            if self.failure is None:
                raise ValueError(
                    "An incomplete random episode requires a failure."
                )
            if self.terminal_state_id is not None:
                raise ValueError(
                    "An incomplete episode cannot have a terminal_state_id."
                )

    @property
    def actions(self) -> tuple[PlacementAction, ...]:
        """Return successfully executed actions in step order."""

        return tuple(
            decision.selected.action
            for decision in self.decisions
            if decision.selected is not None
        )

    @property
    def total_charged_cost_m(self) -> float:
        """Return simulator cost charged by successful decisions."""

        return math.fsum(
            decision.selected.immediate_cost_m
            for decision in self.decisions
            if decision.selected is not None
        )


def choose_random_feasible_action(
    scene: Scene,
    state: EpisodeState,
    *,
    random_config: RandomFeasibleConfig,
    simulator_config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
    rng: random.Random | None = None,
) -> RandomFeasibleDecision:
    """Uniformly sample one simulator- and budget-viable current action.

    A random permutation of all statically legal actions is inspected until its
    first viable member. Conditional on the viable set, that member is uniform.
    No robot-cost ranking is used.

    Main experiments must leave ``candidate_centres`` as ``None``.
    """

    if not isinstance(random_config, RandomFeasibleConfig):
        raise TypeError("random_config must be a RandomFeasibleConfig.")
    if simulator_config is not None and not isinstance(
        simulator_config,
        SimulatorConfig,
    ):
        raise TypeError(
            "simulator_config must be a SimulatorConfig or None."
        )
    if rng is not None and not isinstance(rng, random.Random):
        raise TypeError("rng must be random.Random or None.")
    if scene.scene_id != state.scene_id:
        raise ValueError(
            "Scene/state mismatch: "
            f"scene_id={scene.scene_id!r}, state.scene_id={state.scene_id!r}."
        )
    if state.is_terminal:
        return RandomFeasibleDecision(
            selected=None,
            failure=GreedyFailure.TERMINAL_STATE,
            proposed_action_count=0,
            simulator_evaluation_count=0,
        )

    active_simulator_config = simulator_config or SimulatorConfig()
    centres = _normalise_candidate_centres(scene, candidate_centres)
    proposals = _build_proposals(
        scene,
        state,
        centres=centres,
        simulator_config=active_simulator_config,
    )
    active_rng = rng or random.Random(random_config.seed)
    shuffled_indices = list(range(len(proposals)))
    active_rng.shuffle(shuffled_indices)

    evaluation_count = 0
    saw_budget_blocked = False
    for index in shuffled_indices:
        proposal = proposals[index]
        if (
            proposal.total_lower_bound_m
            > state.remaining_budget_m + _EPSILON
        ):
            saw_budget_blocked = True
            continue

        evaluation_count += 1
        outcome = simulate_step(
            scene,
            state,
            proposal.action,
            config=active_simulator_config,
        )
        if not outcome.success:
            if outcome.failure is StepFailure.BUDGET_EXCEEDED:
                saw_budget_blocked = True
            continue
        if outcome.executed_action is None or outcome.charged_cost_m is None:
            raise RuntimeError(
                "Simulator returned incomplete data for a successful step."
            )
        required_lower_bound = (
            outcome.charged_cost_m + proposal.remaining_lower_bound_m
        )
        if required_lower_bound > state.remaining_budget_m + _EPSILON:
            saw_budget_blocked = True
            continue

        return RandomFeasibleDecision(
            selected=RandomFeasibleCandidate(
                action=outcome.executed_action,
                step_outcome=outcome,
                immediate_cost_m=outcome.charged_cost_m,
                remaining_lower_bound_m=proposal.remaining_lower_bound_m,
            ),
            failure=None,
            proposed_action_count=len(proposals),
            simulator_evaluation_count=evaluation_count,
        )

    failure = (
        GreedyFailure.NO_BUDGET_VIABLE_ACTION
        if saw_budget_blocked
        else GreedyFailure.NO_EXECUTABLE_ACTION
    )
    return RandomFeasibleDecision(
        selected=None,
        failure=failure,
        proposed_action_count=len(proposals),
        simulator_evaluation_count=evaluation_count,
    )


def run_random_feasible_episode(
    scene: Scene,
    *,
    budget_m: float,
    random_config: RandomFeasibleConfig,
    simulator_config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
) -> RandomFeasibleEpisodeOutcome:
    """Run one episode with a single seeded random stream across all steps.

    Failed seeds are returned as failures and are never silently retried.
    """

    if not isinstance(random_config, RandomFeasibleConfig):
        raise TypeError("random_config must be a RandomFeasibleConfig.")
    centres = _normalise_candidate_centres(scene, candidate_centres)
    state = initial_state(scene, budget_m=budget_m)
    start = state
    decisions: list[RandomFeasibleDecision] = []
    rng = random.Random(random_config.seed)

    while not state.is_terminal:
        decision = choose_random_feasible_action(
            scene,
            state,
            random_config=random_config,
            simulator_config=simulator_config,
            candidate_centres=centres,
            rng=rng,
        )
        decisions.append(decision)
        if decision.selected is None:
            if decision.failure is None:
                raise RuntimeError(
                    "A failed random decision requires a failure reason."
                )
            return RandomFeasibleEpisodeOutcome(
                completed=False,
                initial_state=start,
                final_state=state,
                decisions=tuple(decisions),
                config=random_config,
                failure=decision.failure,
                terminal_state_id=None,
            )

        next_state = decision.selected.step_outcome.next_state
        if next_state is None:
            raise RuntimeError(
                "A selected random action requires a simulator next state."
            )
        state = next_state

    return RandomFeasibleEpisodeOutcome(
        completed=True,
        initial_state=start,
        final_state=state,
        decisions=tuple(decisions),
        config=random_config,
        failure=None,
        terminal_state_id=canonical_terminal_state_id(state),
    )