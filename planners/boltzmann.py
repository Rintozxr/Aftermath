"""Stochastic near-efficient planner for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable

from core.actions import (
    PlacementAction,
    candidate_manipulation_poses,
    iter_placement_centres,
)
from core.geometry import check_box_placement
from core.scene import Scene
from core.simulator import SimulatorConfig, simulate_step
from core.state import (
    EpisodeState,
    canonical_terminal_state_id,
    initial_state,
)

from .greedy import (
    GreedyCandidate,
    GreedyFailure,
    _ActionProposal,
    _action_motion_lower_bound,
    _candidate_sort_key,
    _normalise_candidate_centres,
    _proposal_sort_key,
    _static_loaded_lower_bound,
    choose_greedy_action,
)


Point = tuple[float, float]
_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class BoltzmannConfig:
    """Sampling parameters for one experimental condition."""

    temperature: float
    near_optimal_epsilon_m: float
    seed: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.temperature, (int, float))
            or isinstance(self.temperature, bool)
            or not math.isfinite(float(self.temperature))
            or self.temperature <= 0.0
        ):
            raise ValueError("temperature must be finite and positive.")
        if (
            not isinstance(self.near_optimal_epsilon_m, (int, float))
            or isinstance(self.near_optimal_epsilon_m, bool)
            or not math.isfinite(float(self.near_optimal_epsilon_m))
            or self.near_optimal_epsilon_m < 0.0
        ):
            raise ValueError(
                "near_optimal_epsilon_m must be finite and non-negative."
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer.")


@dataclass(frozen=True, slots=True)
class BoltzmannDecision:
    """One sampled action and its exact near-optimal action pool."""

    selected: GreedyCandidate | None
    action_pool: tuple[GreedyCandidate, ...]
    probabilities: tuple[float, ...]
    j_min_m: float | None
    failure: GreedyFailure | None
    evaluated_action_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.evaluated_action_count, int)
            or isinstance(self.evaluated_action_count, bool)
            or self.evaluated_action_count < 0
        ):
            raise ValueError(
                "evaluated_action_count must be a non-negative integer."
            )
        if self.selected is None:
            if self.failure is None:
                raise ValueError(
                    "A failed Boltzmann decision requires a failure."
                )
            if self.action_pool or self.probabilities:
                raise ValueError(
                    "A failed decision cannot contain an action pool."
                )
            if self.j_min_m is not None:
                raise ValueError(
                    "A failed decision cannot contain j_min_m."
                )
            return

        if self.failure is not None:
            raise ValueError(
                "A successful Boltzmann decision cannot have a failure."
            )
        if self.selected not in self.action_pool:
            raise ValueError("selected must belong to action_pool.")
        if self.j_min_m is None or not math.isfinite(self.j_min_m):
            raise ValueError(
                "A successful decision requires finite j_min_m."
            )
        if len(self.probabilities) != len(self.action_pool):
            raise ValueError(
                "probabilities must align one-to-one with action_pool."
            )
        if any(
            not math.isfinite(value) or value < 0.0
            for value in self.probabilities
        ):
            raise ValueError(
                "probabilities must be finite and non-negative."
            )
        if not math.isclose(
            math.fsum(self.probabilities),
            1.0,
            abs_tol=1e-12,
            rel_tol=0.0,
        ):
            raise ValueError("probabilities must sum to one.")


@dataclass(frozen=True, slots=True)
class BoltzmannEpisodeOutcome:
    """Result of one stochastic near-efficient five-box attempt."""

    completed: bool
    initial_state: EpisodeState
    final_state: EpisodeState
    decisions: tuple[BoltzmannDecision, ...]
    config: BoltzmannConfig
    failure: GreedyFailure | None
    terminal_state_id: str | None

    def __post_init__(self) -> None:
        if self.completed:
            if not self.final_state.is_terminal:
                raise ValueError(
                    "A completed Boltzmann episode requires a terminal state."
                )
            if self.failure is not None:
                raise ValueError(
                    "A completed Boltzmann episode cannot have a failure."
                )
            if self.terminal_state_id is None:
                raise ValueError(
                    "A completed episode requires a terminal_state_id."
                )
        else:
            if self.failure is None:
                raise ValueError(
                    "An incomplete Boltzmann episode requires a failure."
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


def choose_boltzmann_action(
    scene: Scene,
    state: EpisodeState,
    *,
    boltzmann_config: BoltzmannConfig,
    simulator_config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
    rng: random.Random | None = None,
) -> BoltzmannDecision:
    """Sample from the exact epsilon-near-optimal robot-cost action pool.

    Main experiments must leave ``candidate_centres`` as ``None``. An external
    ``rng`` lets a later episode runner use one continuous random stream across
    all five decisions.
    """

    if not isinstance(boltzmann_config, BoltzmannConfig):
        raise TypeError("boltzmann_config must be a BoltzmannConfig.")
    if simulator_config is not None and not isinstance(
        simulator_config,
        SimulatorConfig,
    ):
        raise TypeError(
            "simulator_config must be a SimulatorConfig or None."
        )
    if rng is not None and not isinstance(rng, random.Random):
        raise TypeError("rng must be random.Random or None.")

    active_simulator_config = simulator_config or SimulatorConfig()
    centres = _normalise_candidate_centres(
        scene,
        candidate_centres,
    )
    greedy = choose_greedy_action(
        scene,
        state,
        config=active_simulator_config,
        candidate_centres=centres,
    )
    if greedy.selected is None:
        if greedy.failure is None:
            raise RuntimeError(
                "A failed Greedy decision requires a failure reason."
            )
        return BoltzmannDecision(
            selected=None,
            action_pool=(),
            probabilities=(),
            j_min_m=None,
            failure=greedy.failure,
            evaluated_action_count=greedy.evaluated_action_count,
        )

    j_min = greedy.selected.objective_m
    threshold = (
        j_min + boltzmann_config.near_optimal_epsilon_m
    )
    proposals = _build_proposals(
        scene,
        state,
        centres=centres,
        simulator_config=active_simulator_config,
    )

    evaluated_count = 0
    pool: list[GreedyCandidate] = []
    for proposal in proposals:
        if proposal.total_lower_bound_m > threshold + _EPSILON:
            break
        evaluated_count += 1
        outcome = simulate_step(
            scene,
            state,
            proposal.action,
            config=active_simulator_config,
        )
        if not outcome.success:
            continue
        if outcome.executed_action is None or outcome.charged_cost_m is None:
            raise RuntimeError(
                "Simulator returned incomplete data for a successful step."
            )
        objective = (
            outcome.charged_cost_m + proposal.remaining_lower_bound_m
        )
        if objective > state.remaining_budget_m + _EPSILON:
            continue
        if objective > threshold + _EPSILON:
            continue
        pool.append(
            GreedyCandidate(
                action=outcome.executed_action,
                step_outcome=outcome,
                immediate_cost_m=outcome.charged_cost_m,
                remaining_lower_bound_m=proposal.remaining_lower_bound_m,
                objective_m=objective,
            )
        )

    pool.sort(key=_candidate_sort_key)
    if not pool:
        raise RuntimeError(
            "Near-optimal pool unexpectedly omitted the Greedy optimum."
        )
    if not math.isclose(
        pool[0].objective_m,
        j_min,
        abs_tol=_EPSILON,
        rel_tol=0.0,
    ):
        raise RuntimeError(
            "Near-optimal pool minimum does not match Greedy J_min."
        )

    probabilities = _boltzmann_probabilities(
        pool,
        j_min_m=j_min,
        temperature=boltzmann_config.temperature,
    )
    active_rng = rng or random.Random(boltzmann_config.seed)
    selected_index = _sample_index(probabilities, active_rng)
    return BoltzmannDecision(
        selected=pool[selected_index],
        action_pool=tuple(pool),
        probabilities=probabilities,
        j_min_m=j_min,
        failure=None,
        evaluated_action_count=evaluated_count,
    )


def run_boltzmann_episode(
    scene: Scene,
    *,
    budget_m: float,
    boltzmann_config: BoltzmannConfig,
    simulator_config: SimulatorConfig | None = None,
    candidate_centres: Iterable[Point] | None = None,
) -> BoltzmannEpisodeOutcome:
    """Run one episode with a single seeded random stream across all steps.

    The function never silently retries a failed seed. Completion and planner
    failures are both returned as observable experimental outcomes.
    """

    if not isinstance(boltzmann_config, BoltzmannConfig):
        raise TypeError("boltzmann_config must be a BoltzmannConfig.")
    centres = _normalise_candidate_centres(scene, candidate_centres)
    state = initial_state(scene, budget_m=budget_m)
    start = state
    decisions: list[BoltzmannDecision] = []
    rng = random.Random(boltzmann_config.seed)

    while not state.is_terminal:
        decision = choose_boltzmann_action(
            scene,
            state,
            boltzmann_config=boltzmann_config,
            simulator_config=simulator_config,
            candidate_centres=centres,
            rng=rng,
        )
        decisions.append(decision)
        if decision.selected is None:
            if decision.failure is None:
                raise RuntimeError(
                    "A failed Boltzmann decision requires a failure reason."
                )
            return BoltzmannEpisodeOutcome(
                completed=False,
                initial_state=start,
                final_state=state,
                decisions=tuple(decisions),
                config=boltzmann_config,
                failure=decision.failure,
                terminal_state_id=None,
            )

        next_state = decision.selected.step_outcome.next_state
        if next_state is None:
            raise RuntimeError(
                "A selected Boltzmann action requires a next state."
            )
        state = next_state

    return BoltzmannEpisodeOutcome(
        completed=True,
        initial_state=start,
        final_state=state,
        decisions=tuple(decisions),
        config=boltzmann_config,
        failure=None,
        terminal_state_id=canonical_terminal_state_id(state),
    )


def _build_proposals(
    scene: Scene,
    state: EpisodeState,
    *,
    centres: tuple[Point, ...],
    simulator_config: SimulatorConfig,
) -> tuple[_ActionProposal, ...]:
    full_lattice = tuple(iter_placement_centres(scene))
    lower_bounds = {
        box.box_id: _static_loaded_lower_bound(
            scene,
            box,
            centres=full_lattice,
            loaded_cost_weight=simulator_config.loaded_cost_weight,
        )
        for box in state.unmoved_boxes
    }
    pickup_poses = {
        box.box_id: candidate_manipulation_poses(
            box.rect,
            scene.robot_spec,
        )
        for box in state.unmoved_boxes
    }

    proposals: list[_ActionProposal] = []
    for box in state.unmoved_boxes:
        remaining_lower_bound = math.fsum(
            lower_bound
            for box_id, lower_bound in lower_bounds.items()
            if box_id != box.box_id
        )
        for center in centres:
            action = PlacementAction(box.box_id, center)
            if not check_box_placement(scene, state, action).is_legal:
                continue
            immediate_lower_bound = _action_motion_lower_bound(
                scene,
                state,
                action,
                pickup_poses=pickup_poses[box.box_id],
                loaded_cost_weight=simulator_config.loaded_cost_weight,
            )
            proposals.append(
                _ActionProposal(
                    action=action,
                    remaining_lower_bound_m=remaining_lower_bound,
                    total_lower_bound_m=(
                        immediate_lower_bound + remaining_lower_bound
                    ),
                )
            )
    proposals.sort(key=_proposal_sort_key)
    return tuple(proposals)


def _boltzmann_probabilities(
    pool: list[GreedyCandidate],
    *,
    j_min_m: float,
    temperature: float,
) -> tuple[float, ...]:
    weights = tuple(
        math.exp(
            -(candidate.objective_m - j_min_m) / temperature
        )
        for candidate in pool
    )
    total = math.fsum(weights)
    if not math.isfinite(total) or total <= 0.0:
        raise RuntimeError("Boltzmann weights have an invalid total.")
    return tuple(weight / total for weight in weights)


def _sample_index(
    probabilities: tuple[float, ...],
    rng: random.Random,
) -> int:
    draw = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if draw < cumulative:
            return index
    # Protect against the final cumulative sum being microscopically below one.
    return len(probabilities) - 1