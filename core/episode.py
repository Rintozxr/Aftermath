"""Deterministic execution of complete AFTERMATH action sequences."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

from .actions import PlacementAction
from .scene import Scene
from .simulator import SimulatorConfig, StepOutcome, simulate_step
from .state import (
    EpisodeState,
    canonical_terminal_state_id,
    initial_state,
)


class EpisodeFailure(str, Enum):
    """Reason an action sequence did not produce a terminal state."""

    ACTION_FAILED = "action_failed"
    INCOMPLETE_PLAN = "incomplete_plan"


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    """Result of executing one proposed action sequence."""

    completed: bool
    initial_state: EpisodeState
    final_state: EpisodeState
    requested_actions: tuple[PlacementAction, ...]
    step_outcomes: tuple[StepOutcome, ...]
    failure: EpisodeFailure | None
    failed_step_number: int | None
    terminal_state_id: str | None

    def __post_init__(self) -> None:
        if self.completed:
            if not self.final_state.is_terminal:
                raise ValueError(
                    "A completed episode requires a terminal final state."
                )
            if self.failure is not None or self.failed_step_number is not None:
                raise ValueError(
                    "A completed episode cannot contain episode failure data."
                )
            if self.terminal_state_id is None:
                raise ValueError(
                    "A completed episode requires a terminal_state_id."
                )
        else:
            if self.failure is None:
                raise ValueError(
                    "An incomplete episode requires a failure reason."
                )
            if self.terminal_state_id is not None:
                raise ValueError(
                    "An incomplete episode cannot have a terminal_state_id."
                )

        if self.failure is EpisodeFailure.ACTION_FAILED:
            if self.failed_step_number is None:
                raise ValueError(
                    "ACTION_FAILED requires failed_step_number."
                )
            if not self.step_outcomes or self.step_outcomes[-1].success:
                raise ValueError(
                    "ACTION_FAILED requires a final failed StepOutcome."
                )
        elif self.failed_step_number is not None:
            raise ValueError(
                "failed_step_number is only valid for ACTION_FAILED."
            )

    @property
    def successful_step_count(self) -> int:
        """Number of actions that were executed successfully."""

        return sum(outcome.success for outcome in self.step_outcomes)

    @property
    def total_charged_cost_m(self) -> float:
        """Total simulator cost charged by successful actions."""

        return math.fsum(
            outcome.charged_cost_m
            for outcome in self.step_outcomes
            if outcome.success and outcome.charged_cost_m is not None
        )

    @property
    def failed_step_outcome(self) -> StepOutcome | None:
        """Return the failed step, if action execution caused the failure."""

        if self.failure is not EpisodeFailure.ACTION_FAILED:
            return None
        return self.step_outcomes[-1]


def run_episode(
    scene: Scene,
    actions: Sequence[PlacementAction],
    *,
    budget_m: float,
    config: SimulatorConfig | None = None,
) -> EpisodeOutcome:
    """Execute proposed placements in order until completion or first failure.

    This function does not choose actions and does not evaluate user
    accessibility. It is the deterministic execution boundary shared by future
    planners and manually specified acceptance episodes.
    """

    requested_actions = tuple(actions)
    if not all(
        isinstance(action, PlacementAction)
        for action in requested_actions
    ):
        raise TypeError("Every action must be a PlacementAction.")
    if config is not None and not isinstance(config, SimulatorConfig):
        raise TypeError("config must be a SimulatorConfig or None.")

    start = initial_state(scene, budget_m=budget_m)
    state = start
    outcomes: list[StepOutcome] = []

    for step_number, action in enumerate(requested_actions, start=1):
        outcome = simulate_step(
            scene,
            state,
            action,
            config=config,
        )
        outcomes.append(outcome)
        if not outcome.success:
            return EpisodeOutcome(
                completed=False,
                initial_state=start,
                final_state=state,
                requested_actions=requested_actions,
                step_outcomes=tuple(outcomes),
                failure=EpisodeFailure.ACTION_FAILED,
                failed_step_number=step_number,
                terminal_state_id=None,
            )

        if outcome.next_state is None:
            raise RuntimeError(
                "Simulator returned success without a next state."
            )
        state = outcome.next_state

    if not state.is_terminal:
        return EpisodeOutcome(
            completed=False,
            initial_state=start,
            final_state=state,
            requested_actions=requested_actions,
            step_outcomes=tuple(outcomes),
            failure=EpisodeFailure.INCOMPLETE_PLAN,
            failed_step_number=None,
            terminal_state_id=None,
        )

    return EpisodeOutcome(
        completed=True,
        initial_state=start,
        final_state=state,
        requested_actions=requested_actions,
        step_outcomes=tuple(outcomes),
        failure=None,
        failed_step_number=None,
        terminal_state_id=canonical_terminal_state_id(state),
    )