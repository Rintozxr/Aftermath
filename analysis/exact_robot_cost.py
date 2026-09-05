"""Exact robot-cost search within the frozen AFTERMATH abstraction.

This module does not modify Core.  It enumerates the full frozen placement
lattice, calls the frozen simulator for every non-pruned transition, and uses
only mathematically valid lower-bound and duplicate-state pruning.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
import time
from typing import Callable, Generic, Hashable, Iterable, Mapping, Sequence, TypeVar

import numpy as np

from analysis.exact_batch_simulator import simulate_steps_batch
from core.actions import (
    ManipulationPose,
    PlacementAction,
    candidate_manipulation_poses,
    iter_placement_centres,
    placement_rect,
)
from core.geometry import positive_rect_overlap
from core.pathfinding import build_path_grid, shortest_path
from core.scene import Rect, Scene
from core.simulator import SimulatorConfig, StepOutcome
from core.state import EpisodeState, canonical_terminal_state_id, initial_state
from planners.greedy import _is_static_target_legal


_EPSILON = 1e-9
EXACT_AUDIT_IMPLEMENTATION_VERSION = "pickup_mapped_cross_topology_incumbent_v8"
StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class GraphEdge(Generic[StateT]):
    target: StateT
    cost: float


@dataclass(frozen=True, slots=True)
class FiniteGraphResult(Generic[StateT]):
    optimal_cost: float | None
    optimal_goals: tuple[StateT, ...]
    states_generated: int
    unique_states_visited: int
    states_expanded: int
    goal_states_encountered: int


def solve_finite_graph_exactly(
    start: StateT,
    *,
    key: Callable[[StateT], Hashable],
    is_goal: Callable[[StateT], bool],
    expand: Callable[[StateT], Iterable[GraphEdge[StateT]]],
    heuristic: Callable[[StateT], float] | None = None,
    goal_key: Callable[[StateT], Hashable] | None = None,
    epsilon: float = _EPSILON,
) -> FiniteGraphResult[StateT]:
    """Exact A*/UCS for small finite graphs, including all co-optimal goals."""

    active_h = heuristic or (lambda _: 0.0)
    active_goal_key = goal_key or key
    counter = 0
    frontier: list[tuple[float, float, int, StateT]] = []
    start_h = float(active_h(start))
    if not math.isfinite(start_h) or start_h < 0.0:
        raise ValueError("heuristic values must be finite and non-negative.")
    heapq.heappush(frontier, (start_h, 0.0, counter, start))
    best_g: dict[Hashable, float] = {key(start): 0.0}
    goals: dict[Hashable, StateT] = {}
    optimal_cost: float | None = None
    generated = 0
    expanded = 0
    encountered = 0

    while frontier:
        f_score, g_score, _, state = heapq.heappop(frontier)
        if optimal_cost is not None and f_score > optimal_cost + epsilon:
            break
        state_key = key(state)
        if g_score > best_g.get(state_key, math.inf):
            continue
        if is_goal(state):
            encountered += 1
            if optimal_cost is None or g_score < optimal_cost - epsilon:
                optimal_cost = g_score
                goals = {}
            if abs(g_score - optimal_cost) <= epsilon:
                goals.setdefault(active_goal_key(state), state)
            continue

        expanded += 1
        for edge in expand(state):
            if not math.isfinite(edge.cost) or edge.cost < 0.0:
                raise ValueError("Exact graph search requires non-negative costs.")
            generated += 1
            new_g = g_score + edge.cost
            target_key = key(edge.target)
            if new_g >= best_g.get(target_key, math.inf):
                continue
            h_score = float(active_h(edge.target))
            if not math.isfinite(h_score) or h_score < 0.0:
                raise ValueError("heuristic values must be finite and non-negative.")
            best_g[target_key] = new_g
            counter += 1
            heapq.heappush(
                frontier,
                (new_g + h_score, new_g, counter, edge.target),
            )

    ordered_goals = tuple(sorted(goals.values(), key=lambda item: repr(active_goal_key(item))))
    return FiniteGraphResult(
        optimal_cost=optimal_cost,
        optimal_goals=ordered_goals,
        states_generated=generated,
        unique_states_visited=len(best_g),
        states_expanded=expanded,
        goal_states_encountered=encountered,
    )


@dataclass(frozen=True, slots=True)
class ExactSearchLimits:
    max_runtime_seconds: float | None = None
    max_states_expanded: int | None = None

    def __post_init__(self) -> None:
        if self.max_runtime_seconds is not None and (
            not math.isfinite(self.max_runtime_seconds)
            or self.max_runtime_seconds <= 0.0
        ):
            raise ValueError("max_runtime_seconds must be positive and finite.")
        if self.max_states_expanded is not None and self.max_states_expanded < 1:
            raise ValueError("max_states_expanded must be positive.")


@dataclass(slots=True)
class SearchNode:
    state: EpisodeState
    g_cost_m: float
    parent: SearchNode | None
    action: PlacementAction | None
    step_outcome: StepOutcome | None


@dataclass(frozen=True, slots=True)
class ExactRobotCostOutcome:
    scene_id: str
    current_reference_cost_m: float
    current_reference_terminal_state_id: str
    best_known_upper_bound_m: float
    certified_lower_bound_m: float
    exact_optimal_cost_m: float | None
    optimality_proven: bool
    optimal_nodes: tuple[SearchNode, ...]
    states_generated: int
    unique_states_visited: int
    states_expanded: int
    goal_states_encountered: int
    simulator_evaluations: int
    actions_considered: int
    actions_lower_bound_pruned: int
    batch_unloaded_grid_builds: int
    batch_loaded_grid_builds: int
    batch_loaded_distance_maps: int
    batch_loaded_path_queries: int
    peak_frontier_size: int
    runtime_seconds: float
    timing_seconds: Mapping[str, float]
    solver: str
    termination_reason: str
    layer_stats: tuple[Mapping[str, int], ...]

    @property
    def optimal_terminal_state_count(self) -> int:
        return len(self.optimal_nodes) if self.optimality_proven else 0


def canonical_search_state_key(state: EpisodeState) -> tuple[object, ...]:
    """Markov search key matching frozen transition semantics.

    Unmoved IDs retain their fixed initial-location identity.  Placed boxes are
    exchangeable because frozen future legality, motion, cost, and terminal
    semantics inspect only their identical rectangles.  Robot position is
    retained because it changes the next empty-motion cost.  Cumulative cost,
    remaining budget, step/order metadata are omitted because the cheapest
    arrival to the same dynamic configuration strictly dominates later ones.
    """

    return (
        tuple(sorted(box.box_id for box in state.unmoved_boxes)),
        tuple(
            sorted(
                (round(box.center[0], 9), round(box.center[1], 9))
                for box in state.placed_boxes
            )
        ),
        (
            round(state.robot_position[0], 9),
            round(state.robot_position[1], 9),
        ),
    )


@dataclass(frozen=True, slots=True)
class _TargetLowerBound:
    center: tuple[float, float]
    rect: Rect
    drop_centers: tuple[tuple[float, float], ...]
    drop_indices: tuple[int, ...]
    loaded_by_pickup_pose_m: tuple[float, ...]


class ExactRobotCostSolver:
    """Full-lattice exact A* with a verified feasible incumbent bound."""

    def __init__(
        self,
        scene: Scene,
        *,
        reference_cost_m: float,
        reference_terminal_state_id: str,
        reference_final_state: EpisodeState,
        reference_actions: Sequence[PlacementAction],
        reference_outcomes: Sequence[StepOutcome],
        incumbent_cost_m: float | None = None,
        incumbent_terminal_state_id: str | None = None,
        incumbent_final_state: EpisodeState | None = None,
        incumbent_actions: Sequence[PlacementAction] | None = None,
        incumbent_outcomes: Sequence[StepOutcome] | None = None,
        simulator_config: SimulatorConfig | None = None,
        epsilon: float = _EPSILON,
        limits: ExactSearchLimits | None = None,
    ) -> None:
        if not reference_final_state.is_terminal:
            raise ValueError("The reference upper bound must be a terminal state.")
        if canonical_terminal_state_id(reference_final_state) != reference_terminal_state_id:
            raise ValueError("Reference terminal ID does not match its state.")
        if not math.isfinite(reference_cost_m) or reference_cost_m < 0.0:
            raise ValueError("reference_cost_m must be finite and non-negative.")
        self.scene = scene
        self.reference_cost_m = float(reference_cost_m)
        self.reference_terminal_state_id = reference_terminal_state_id
        self.reference_actions = tuple(reference_actions)
        self.reference_outcomes = tuple(reference_outcomes)
        self.simulator_config = simulator_config or SimulatorConfig()
        self.epsilon = float(epsilon)
        self.limits = limits or ExactSearchLimits()
        self.centres = tuple(iter_placement_centres(scene))
        self._pickup_poses = {
            box.box_id: candidate_manipulation_poses(box.rect, scene.robot_spec)
            for box in scene.initial_boxes
        }
        self._target_bounds = self._precompute_target_bounds()
        self._target_drop_indices = {
            box_id: np.asarray(
                [target.drop_indices for target in targets],
                dtype=np.int64,
            )
            for box_id, targets in self._target_bounds.items()
        }
        weight = self.simulator_config.loaded_cost_weight
        self._target_loaded_costs = {
            box_id: np.asarray(
                [
                    [
                        [
                            weight * math.dist(pickup.center, drop)
                            for drop in target.drop_centers
                        ]
                        for target in targets
                    ]
                    for pickup in self._pickup_poses[box_id]
                ],
                dtype=float,
            )
            for box_id, targets in self._target_bounds.items()
        }
        self._box_ids = tuple(sorted(self._pickup_poses))
        self._box_bits = {
            box_id: 1 << index for index, box_id in enumerate(self._box_ids)
        }
        self._relaxed_h_by_mask, self._relaxed_after_pickup = (
            self._precompute_relaxed_sequence_bound()
        )
        self._packing_loaded_lower_bounds = (
            self._precompute_nonoverlap_loaded_bounds()
        )
        (
            self._second_loaded_nonoverlap,
            self._pair_after_pickup,
        ) = self._precompute_two_box_nonoverlap_sequence_bound()
        self.reference_node = self._build_validated_plan_node(
            cost_m=self.reference_cost_m,
            terminal_state_id=self.reference_terminal_state_id,
            final_state=reference_final_state,
            actions=self.reference_actions,
            outcomes=self.reference_outcomes,
        )
        supplied_incumbent = incumbent_cost_m is not None
        if supplied_incumbent != all(
            value is not None
            for value in (
                incumbent_terminal_state_id,
                incumbent_final_state,
                incumbent_actions,
                incumbent_outcomes,
            )
        ):
            raise ValueError("Incumbent plan fields must be supplied together.")
        if supplied_incumbent:
            assert incumbent_cost_m is not None
            assert incumbent_terminal_state_id is not None
            assert incumbent_final_state is not None
            assert incumbent_actions is not None
            assert incumbent_outcomes is not None
            if incumbent_cost_m > self.reference_cost_m + self.epsilon:
                raise ValueError("Additional incumbent must not exceed reference cost.")
            self.initial_upper_bound_cost_m = float(incumbent_cost_m)
            self.initial_upper_bound_terminal_state_id = (
                incumbent_terminal_state_id
            )
            self.initial_upper_bound_node = self._build_validated_plan_node(
                cost_m=incumbent_cost_m,
                terminal_state_id=incumbent_terminal_state_id,
                final_state=incumbent_final_state,
                actions=incumbent_actions,
                outcomes=incumbent_outcomes,
            )
        else:
            self.initial_upper_bound_cost_m = self.reference_cost_m
            self.initial_upper_bound_terminal_state_id = (
                self.reference_terminal_state_id
            )
            self.initial_upper_bound_node = self.reference_node

    def _build_validated_plan_node(
        self,
        *,
        cost_m: float,
        terminal_state_id: str,
        final_state: EpisodeState,
        actions: Sequence[PlacementAction],
        outcomes: Sequence[StepOutcome],
    ) -> SearchNode:
        if not final_state.is_terminal:
            raise ValueError("Validated plan incumbent must be terminal.")
        if canonical_terminal_state_id(final_state) != terminal_state_id:
            raise ValueError("Validated plan terminal ID does not match state.")
        if len(actions) != len(outcomes) or not actions:
            raise ValueError("Validated plan actions/outcomes are incomplete.")
        root_state = initial_state(self.scene, budget_m=float(cost_m) + self.epsilon)
        node = SearchNode(root_state, 0.0, None, None, None)
        cumulative = 0.0
        for action, outcome in zip(actions, outcomes, strict=True):
            if outcome.next_state is None or outcome.charged_cost_m is None:
                raise ValueError("Validated plan contains an unsuccessful step.")
            cumulative += float(outcome.charged_cost_m)
            node = SearchNode(
                state=outcome.next_state,
                g_cost_m=cumulative,
                parent=node,
                action=action,
                step_outcome=outcome,
            )
        if not math.isclose(cumulative, cost_m, rel_tol=0.0, abs_tol=self.epsilon):
            raise ValueError("Validated plan step costs do not match total cost.")
        return node

    def _precompute_target_bounds(self) -> dict[str, tuple[_TargetLowerBound, ...]]:
        result: dict[str, tuple[_TargetLowerBound, ...]] = {}
        weight = self.simulator_config.loaded_cost_weight
        canonical_drop_centers: list[tuple[float, float]] = []
        for box in self.scene.initial_boxes:
            pickup_poses = self._pickup_poses[box.box_id]
            targets: list[_TargetLowerBound] = []
            for center in self.centres:
                action = PlacementAction(box.box_id, center)
                target_rect = placement_rect(action, self.scene)
                if not _is_static_target_legal(self.scene, target_rect):
                    continue
                drop_poses = candidate_manipulation_poses(
                    target_rect,
                    self.scene.robot_spec,
                )
                drop_centers = tuple(pose.center for pose in drop_poses)
                if not result:
                    first_index = len(canonical_drop_centers)
                    canonical_drop_centers.extend(drop_centers)
                    drop_indices = tuple(
                        range(first_index, first_index + len(drop_centers))
                    )
                else:
                    target_index = len(targets)
                    drop_indices = tuple(
                        range(target_index * 4, target_index * 4 + 4)
                    )
                    expected = tuple(
                        canonical_drop_centers[index] for index in drop_indices
                    )
                    if drop_centers != expected:
                        raise RuntimeError(
                            "Static target/drop geometry unexpectedly depends on box ID."
                        )
                loaded_by_pickup = tuple(
                    weight
                    * min(
                        math.dist(pickup.center, drop)
                        for drop in drop_centers
                    )
                    for pickup in pickup_poses
                )
                targets.append(
                    _TargetLowerBound(
                        center=center,
                        rect=target_rect,
                        drop_centers=drop_centers,
                        drop_indices=drop_indices,
                        loaded_by_pickup_pose_m=loaded_by_pickup,
                    )
                )
            if not targets:
                raise ValueError(f"No statically legal target for box {box.box_id}.")
            result[box.box_id] = tuple(targets)
        self._drop_points = np.asarray(canonical_drop_centers, dtype=float)
        return result

    @staticmethod
    def _dynamic_target_is_legal(
        state: EpisodeState,
        box_id: str,
        target: _TargetLowerBound,
    ) -> bool:
        """Check only state-dependent conflicts for a static-legal target.

        ``_precompute_target_bounds`` admits a target only after the frozen
        static checks have established lattice membership, room containment,
        and non-overlap with fixed obstacles, pickup clearance, and entrance
        clearance.  During search, only the other unmoved boxes and previously
        placed boxes can change.  The batch simulator still performs the full
        authoritative frozen check before accepting a transition.
        """

        target_rect = target.rect
        for box in state.unmoved_boxes:
            if box.box_id != box_id and positive_rect_overlap(
                target_rect,
                box.rect,
            ):
                return False
        return not any(
            positive_rect_overlap(target_rect, box.rect)
            for box in state.placed_boxes
        )

    def _precompute_relaxed_sequence_bound(
        self,
    ) -> tuple[dict[int, np.ndarray], dict[tuple[str, int, int], float]]:
        """Solve a finite obstacle/occupancy-relaxed remaining-task problem.

        The relaxation keeps every pickup pose, every static-legal lattice
        target, every loaded leg, and every empty leg between actions.  It
        removes fixed/dynamic path obstacles and permits target reuse, so its
        optimum cannot exceed the frozen simulator's remaining cost.
        """

        weight = self.simulator_config.loaded_cost_weight
        pickup_points = {
            (box_id, pose_index): np.asarray(pose.center, dtype=float)
            for box_id, poses in self._pickup_poses.items()
            for pose_index, pose in enumerate(poses)
        }
        drop_to_pickup = {
            key: np.linalg.norm(self._drop_points - point, axis=1)
            for key, point in pickup_points.items()
        }
        h_by_mask: dict[int, np.ndarray] = {}
        after: dict[tuple[str, int, int], float] = {}
        full_mask = (1 << len(self._box_ids)) - 1
        masks = sorted(range(full_mask + 1), key=lambda value: value.bit_count())
        for mask in masks:
            if mask == 0:
                h_at_drop = np.zeros(len(self._drop_points), dtype=float)
            else:
                choices: list[np.ndarray] = []
                for next_box_id in self._box_ids:
                    bit = self._box_bits[next_box_id]
                    if not mask & bit:
                        continue
                    rest = mask ^ bit
                    for pose_index in range(len(self._pickup_poses[next_box_id])):
                        choices.append(
                            drop_to_pickup[(next_box_id, pose_index)]
                            + after[(next_box_id, pose_index, rest)]
                        )
                h_at_drop = np.minimum.reduce(choices)
            h_by_mask[mask] = h_at_drop
            for current_box_id in self._box_ids:
                if mask & self._box_bits[current_box_id]:
                    continue
                for pose_index in range(len(self._pickup_poses[current_box_id])):
                    loaded = weight * drop_to_pickup[(current_box_id, pose_index)]
                    after[(current_box_id, pose_index, mask)] = float(
                        np.min(loaded + h_at_drop)
                    )
        return h_by_mask, after

    def _mask(self, box_ids: Iterable[str]) -> int:
        mask = 0
        for box_id in box_ids:
            mask |= self._box_bits[box_id]
        return mask

    def _precompute_nonoverlap_loaded_bounds(self) -> dict[int, float]:
        """Exact loaded-distance relaxation with non-overlapping targets.

        This solves a tiny assignment/packing problem for every remaining-box
        subset.  It ignores all empty motion and all path obstacles, so the
        result remains a lower bound on the true remaining robot cost.
        """

        first_box_id = self._box_ids[0]
        targets = self._target_bounds[first_box_id]
        target_rects = tuple(
            placement_rect(PlacementAction(first_box_id, target.center), self.scene)
            for target in targets
        )
        costs = {
            box_id: tuple(
                min(target.loaded_by_pickup_pose_m)
                for target in self._target_bounds[box_id]
            )
            for box_id in self._box_ids
        }
        orders = {
            box_id: tuple(
                sorted(
                    range(len(targets)),
                    key=lambda index: (costs[box_id][index], index),
                )
            )
            for box_id in self._box_ids
        }
        global_minimum = {
            box_id: min(costs[box_id]) for box_id in self._box_ids
        }

        def overlaps(target_index: int, occupied: Sequence[int]) -> bool:
            return any(
                positive_rect_overlap(
                    target_rects[target_index],
                    target_rects[other_index],
                )
                for other_index in occupied
            )

        def solve_subset(box_ids: tuple[str, ...]) -> float:
            incumbent = math.inf
            for order in itertools.permutations(box_ids):
                occupied: list[int] = []
                total = 0.0
                feasible = True
                for box_id in order:
                    chosen = next(
                        (
                            index
                            for index in orders[box_id]
                            if not overlaps(index, occupied)
                        ),
                        None,
                    )
                    if chosen is None:
                        feasible = False
                        break
                    occupied.append(chosen)
                    total += costs[box_id][chosen]
                if feasible:
                    incumbent = min(incumbent, total)
            if not math.isfinite(incumbent):
                return math.inf

            def search(
                remaining: tuple[str, ...],
                occupied: tuple[int, ...],
                partial_cost: float,
            ) -> None:
                nonlocal incumbent
                admissible_minima: dict[str, float] = {}
                for box_id in remaining:
                    admissible_minima[box_id] = next(
                        (
                            costs[box_id][index]
                            for index in orders[box_id]
                            if not overlaps(index, occupied)
                        ),
                        math.inf,
                    )
                if partial_cost + math.fsum(admissible_minima.values()) >= incumbent:
                    return
                box_id = max(remaining, key=lambda item: admissible_minima[item])
                rest = tuple(item for item in remaining if item != box_id)
                rest_global_bound = math.fsum(
                    global_minimum[item] for item in rest
                )
                for target_index in orders[box_id]:
                    target_cost = costs[box_id][target_index]
                    if partial_cost + target_cost + rest_global_bound >= incumbent:
                        break
                    if overlaps(target_index, occupied):
                        continue
                    new_cost = partial_cost + target_cost
                    if not rest:
                        incumbent = min(incumbent, new_cost)
                    else:
                        search(rest, (*occupied, target_index), new_cost)

            search(box_ids, (), 0.0)
            return incumbent

        result = {0: 0.0}
        full_mask = (1 << len(self._box_ids)) - 1
        for mask in range(1, full_mask + 1):
            active_ids = tuple(
                box_id
                for box_id in self._box_ids
                if mask & self._box_bits[box_id]
            )
            result[mask] = solve_subset(active_ids)
        return result

    def _precompute_two_box_nonoverlap_sequence_bound(
        self,
    ) -> tuple[
        dict[tuple[str, int], np.ndarray],
        dict[tuple[str, int, str], float],
    ]:
        """Exact two-box optimum in a geometry-relaxed subproblem.

        This relaxation retains both action orders, all pickup/drop poses, all
        static-legal lattice targets, loaded and intervening empty Euclidean
        motion, and the requirement that the two target box footprints do not
        overlap.  It removes fixed obstacles, already placed boxes, path
        detours, and target interactions with anything except the other one of
        these two boxes.  Consequently its optimum is no greater than the
        frozen simulator's remaining cost whenever exactly two boxes remain.
        """

        first_box_id = self._box_ids[0]
        targets = self._target_bounds[first_box_id]
        target_rects = tuple(
            placement_rect(
                PlacementAction(first_box_id, target.center),
                self.scene,
            )
            for target in targets
        )

        nonoverlap_loaded: dict[tuple[str, int], np.ndarray] = {}
        for second_box_id in self._box_ids:
            second_targets = self._target_bounds[second_box_id]
            for second_pose_index in range(
                len(self._pickup_poses[second_box_id])
            ):
                costs = np.asarray(
                    [
                        target.loaded_by_pickup_pose_m[second_pose_index]
                        for target in second_targets
                    ],
                    dtype=float,
                )
                order = np.argsort(costs, kind="stable")
                minima = np.empty(len(targets), dtype=float)
                for occupied_index, occupied_rect in enumerate(target_rects):
                    chosen_cost = math.inf
                    for candidate_index_raw in order:
                        candidate_index = int(candidate_index_raw)
                        if not positive_rect_overlap(
                            occupied_rect,
                            target_rects[candidate_index],
                        ):
                            chosen_cost = float(costs[candidate_index])
                            break
                    minima[occupied_index] = chosen_cost
                nonoverlap_loaded[
                    (second_box_id, second_pose_index)
                ] = minima

        weight = self.simulator_config.loaded_cost_weight
        pair_after_pickup: dict[tuple[str, int, str], float] = {}
        for first_box_id in self._box_ids:
            first_targets = self._target_bounds[first_box_id]
            for second_box_id in self._box_ids:
                if second_box_id == first_box_id:
                    continue
                second_pickups = self._pickup_poses[second_box_id]
                for first_pose_index, first_pickup in enumerate(
                    self._pickup_poses[first_box_id]
                ):
                    best = math.inf
                    for target_index, first_target in enumerate(first_targets):
                        for first_drop in first_target.drop_centers:
                            first_loaded = weight * math.dist(
                                first_pickup.center,
                                first_drop,
                            )
                            continuation = min(
                                math.dist(first_drop, second_pickup.center)
                                + float(
                                    nonoverlap_loaded[
                                        (second_box_id, second_pose_index)
                                    ][target_index]
                                )
                                for second_pose_index, second_pickup in enumerate(
                                    second_pickups
                                )
                            )
                            best = min(best, first_loaded + continuation)
                    pair_after_pickup[
                        (first_box_id, first_pose_index, second_box_id)
                    ] = best
        return nonoverlap_loaded, pair_after_pickup

    def _two_box_sequence_bound(self, state: EpisodeState) -> float:
        """Return the exact relaxed two-box bound, or zero if inapplicable."""

        if len(state.unmoved_boxes) != 2:
            return 0.0
        first, second = (
            box.box_id for box in state.unmoved_boxes
        )
        choices: list[float] = []
        for first_box_id, second_box_id in (
            (first, second),
            (second, first),
        ):
            for pose_index, pickup in enumerate(
                self._pickup_poses[first_box_id]
            ):
                choices.append(
                    math.dist(state.robot_position, pickup.center)
                    + self._pair_after_pickup[
                        (first_box_id, pose_index, second_box_id)
                    ]
                )
        return min(choices)

    def heuristic(self, state: EpisodeState) -> float:
        if not state.unmoved_boxes:
            return 0.0
        mask = self._mask(box.box_id for box in state.unmoved_boxes)
        choices: list[float] = []
        for box in state.unmoved_boxes:
            rest = mask ^ self._box_bits[box.box_id]
            for pose_index, pickup in enumerate(self._pickup_poses[box.box_id]):
                choices.append(
                    math.dist(state.robot_position, pickup.center)
                    + self._relaxed_after_pickup[(box.box_id, pose_index, rest)]
                )
        sequence_bound = min(choices)
        packing_bound = self._packing_loaded_lower_bounds[mask]
        pair_bound = self._two_box_sequence_bound(state)
        return max(sequence_bound, packing_bound, pair_bound)

    def heuristic_components(self, state: EpisodeState) -> Mapping[str, float]:
        """Expose auditable lower-bound components for validation reports."""

        if not state.unmoved_boxes:
            return {
                "relaxed_sequence_m": 0.0,
                "nonoverlap_loaded_packing_m": 0.0,
                "two_box_nonoverlap_sequence_m": 0.0,
                "combined_m": 0.0,
            }
        mask = self._mask(box.box_id for box in state.unmoved_boxes)
        choices: list[float] = []
        for box in state.unmoved_boxes:
            rest = mask ^ self._box_bits[box.box_id]
            for pose_index, pickup in enumerate(self._pickup_poses[box.box_id]):
                choices.append(
                    math.dist(state.robot_position, pickup.center)
                    + self._relaxed_after_pickup[(box.box_id, pose_index, rest)]
                )
        sequence_bound = min(choices)
        packing_bound = self._packing_loaded_lower_bounds[mask]
        pair_bound = self._two_box_sequence_bound(state)
        return {
            "relaxed_sequence_m": sequence_bound,
            "nonoverlap_loaded_packing_m": packing_bound,
            "two_box_nonoverlap_sequence_m": pair_bound,
            "combined_m": max(sequence_bound, packing_bound, pair_bound),
        }

    def _action_lower_bound(
        self,
        state: EpisodeState,
        box_id: str,
        target: _TargetLowerBound,
        pickup_costs_m: Sequence[float],
        two_box_bound_m: float | None = None,
    ) -> float:
        pickup_poses = self._pickup_poses[box_id]
        remaining_mask = self._mask(
            box.box_id for box in state.unmoved_boxes if box.box_id != box_id
        )
        continuation = self._relaxed_h_by_mask[remaining_mask]
        weight = self.simulator_config.loaded_cost_weight
        sequence_bound = min(
            empty_cost
            + weight * math.dist(pickup.center, drop)
            + float(continuation[drop_index])
            for pickup, empty_cost in zip(
                pickup_poses, pickup_costs_m, strict=True
            )
            if math.isfinite(empty_cost)
            for drop, drop_index in zip(
                target.drop_centers, target.drop_indices, strict=True
            )
        ) if any(math.isfinite(value) for value in pickup_costs_m) else math.inf

        return (
            sequence_bound
            if two_box_bound_m is None
            else max(sequence_bound, two_box_bound_m)
        )

    def _action_lower_bounds(
        self,
        state: EpisodeState,
        box_id: str,
        pickup_costs_m: Sequence[float],
        two_box_bounds_m: np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorise the scalar action bound over every target for one box."""

        target_count = len(self._target_bounds[box_id])
        finite_pose_indices = tuple(
            index
            for index, value in enumerate(pickup_costs_m)
            if math.isfinite(value)
        )
        if not finite_pose_indices:
            return np.full(target_count, math.inf, dtype=float)

        remaining_mask = self._mask(
            box.box_id for box in state.unmoved_boxes if box.box_id != box_id
        )
        continuation = self._relaxed_h_by_mask[remaining_mask][
            self._target_drop_indices[box_id]
        ]
        choices = np.asarray(
            [float(pickup_costs_m[index]) for index in finite_pose_indices],
            dtype=float,
        )[:, np.newaxis, np.newaxis]
        choices = (
            choices
            + self._target_loaded_costs[box_id][finite_pose_indices, :, :]
            + continuation[np.newaxis, :, :]
        )
        sequence_bounds = np.min(choices, axis=(0, 2))
        if sequence_bounds.shape != (target_count,):
            raise RuntimeError("Unexpected vectorised action-bound shape.")
        if two_box_bounds_m is not None:
            sequence_bounds = np.maximum(sequence_bounds, two_box_bounds_m)
        return sequence_bounds

    def _two_box_action_bounds(
        self,
        state: EpisodeState,
        first_box_id: str,
        pickup_costs_m: Sequence[float],
    ) -> np.ndarray | None:
        """Vectorise the exact relaxed pair bound for every first target.

        The returned vector has one entry per static-legal target for
        ``first_box_id``.  This is algebraically identical to independently
        enumerating all first/second pickup poses and first drop poses for each
        target, but avoids millions of repeated Python-level scalar loops.
        """

        if len(state.unmoved_boxes) != 2:
            return None
        second_box_id = next(
            box.box_id
            for box in state.unmoved_boxes
            if box.box_id != first_box_id
        )
        first_targets = self._target_bounds[first_box_id]
        drop_points = np.asarray(
            [target.drop_centers for target in first_targets],
            dtype=float,
        )
        target_count, drop_count, _ = drop_points.shape
        weight = self.simulator_config.loaded_cost_weight
        continuation_by_second_pose: list[np.ndarray] = []
        for second_pose_index, second_pickup in enumerate(
            self._pickup_poses[second_box_id]
        ):
            pickup_point = np.asarray(second_pickup.center, dtype=float)
            empty = np.linalg.norm(drop_points - pickup_point, axis=2)
            loaded = self._second_loaded_nonoverlap[
                (second_box_id, second_pose_index)
            ][:, np.newaxis]
            continuation_by_second_pose.append(empty + loaded)
        continuation = np.minimum.reduce(continuation_by_second_pose)
        if continuation.shape != (target_count, drop_count):
            raise RuntimeError("Unexpected vectorised pair-bound shape.")

        choices: list[np.ndarray] = []
        for first_pose_index, (first_pickup, empty_cost) in enumerate(
            zip(
                self._pickup_poses[first_box_id],
                pickup_costs_m,
                strict=True,
            )
        ):
            if not math.isfinite(empty_cost):
                continue
            pickup_point = np.asarray(first_pickup.center, dtype=float)
            first_loaded = weight * np.linalg.norm(
                drop_points - pickup_point,
                axis=2,
            )
            choices.append(
                float(empty_cost)
                + np.min(first_loaded + continuation, axis=1)
            )
        if not choices:
            return np.full(target_count, math.inf, dtype=float)
        return np.minimum.reduce(choices)

    def _exact_empty_pickup_costs(
        self,
        state: EpisodeState,
    ) -> dict[str, tuple[float, ...]]:
        """Reuse one frozen unloaded grid for all pickup-pose lower bounds."""

        grid = build_path_grid(
            self.scene,
            state,
            collision_radius=self.scene.robot_spec.unloaded_collision_radius,
        )
        result: dict[str, tuple[float, ...]] = {}
        for box in state.unmoved_boxes:
            values: list[float] = []
            for pickup in self._pickup_poses[box.box_id]:
                path = shortest_path(grid, state.robot_position, pickup.center)
                values.append(
                    float(path.length_m)
                    if path.reachable and path.length_m is not None
                    else math.inf
                )
            result[box.box_id] = tuple(values)
        return result

    def solve(self) -> ExactRobotCostOutcome:
        started = time.perf_counter()
        budget = self.initial_upper_bound_cost_m + self.epsilon
        start_state = initial_state(self.scene, budget_m=budget)
        start_node = SearchNode(start_state, 0.0, None, None, None)
        counter = 0
        frontier: list[tuple[float, float, int, SearchNode]] = [
            (self.heuristic(start_state), 0.0, counter, start_node)
        ]
        best_g: dict[tuple[object, ...], float] = {
            canonical_search_state_key(start_state): 0.0
        }
        best_goal_cost = self.initial_upper_bound_cost_m
        goals: dict[str, SearchNode] = {
            self.initial_upper_bound_terminal_state_id: (
                self.initial_upper_bound_node
            )
        }
        if abs(self.reference_cost_m - best_goal_cost) <= self.epsilon:
            goals.setdefault(
                self.reference_terminal_state_id,
                self.reference_node,
            )
        generated = 0
        expanded = 0
        # The replay-validated authoritative reference is already one observed
        # terminal goal and supplies the initial feasible upper bound.
        encountered = len(goals)
        simulator_evaluations = 0
        actions_considered = 0
        lower_bound_pruned = 0
        batch_unloaded_grid_builds = 0
        batch_loaded_grid_builds = 0
        batch_loaded_distance_maps = 0
        batch_loaded_path_queries = 0
        layer_stats: dict[int, dict[str, int]] = {}
        peak_frontier = 1
        timing = {
            "pickup_path": 0.0,
            "two_box_action_bound": 0.0,
            "placement_filter": 0.0,
            "action_lower_bound": 0.0,
            "batch_simulation": 0.0,
            "successor_processing": 0.0,
        }
        termination_reason = "frontier_exhausted"
        optimality_proven = False

        while frontier:
            elapsed = time.perf_counter() - started
            if (
                self.limits.max_runtime_seconds is not None
                and elapsed >= self.limits.max_runtime_seconds
            ):
                termination_reason = "runtime_limit"
                break
            if (
                self.limits.max_states_expanded is not None
                and expanded >= self.limits.max_states_expanded
            ):
                termination_reason = "expanded_state_limit"
                break

            f_score, g_score, _, node = heapq.heappop(frontier)
            if f_score > best_goal_cost + self.epsilon:
                termination_reason = "frontier_lower_bound_exceeds_optimum"
                optimality_proven = True
                break
            state_key = canonical_search_state_key(node.state)
            if g_score > best_g.get(state_key, math.inf):
                continue
            if node.state.is_terminal:
                encountered += 1
                terminal_id = canonical_terminal_state_id(node.state)
                if g_score < best_goal_cost - self.epsilon:
                    best_goal_cost = g_score
                    goals = {}
                if abs(g_score - best_goal_cost) <= self.epsilon:
                    incumbent = goals.get(terminal_id)
                    if (
                        incumbent is None
                        or g_score < incumbent.g_cost_m
                        or (
                            abs(g_score - incumbent.g_cost_m) <= self.epsilon
                            and incumbent.parent is None
                            and node.parent is not None
                        )
                    ):
                        goals[terminal_id] = node
                continue

            expanded += 1
            depth = node.state.step_index
            layer = layer_stats.setdefault(
                depth,
                {
                    "depth": depth,
                    "states_expanded": 0,
                    "actions_considered": 0,
                    "actions_lower_bound_pruned": 0,
                    "simulator_evaluations": 0,
                    "successful_successors": 0,
                    "successors_enqueued": 0,
                    "max_actions_considered_per_state": 0,
                },
            )
            layer["states_expanded"] += 1
            state_actions_considered = 0
            remaining_ids = tuple(box.box_id for box in node.state.unmoved_boxes)
            phase_started = time.perf_counter()
            pickup_costs_by_box = self._exact_empty_pickup_costs(node.state)
            timing["pickup_path"] += time.perf_counter() - phase_started
            phase_started = time.perf_counter()
            pair_action_bounds = {
                box_id: self._two_box_action_bounds(
                    node.state,
                    box_id,
                    pickup_costs_by_box[box_id],
                )
                for box_id in remaining_ids
            }
            timing["two_box_action_bound"] += (
                time.perf_counter() - phase_started
            )
            phase_started = time.perf_counter()
            action_bounds_by_box = {
                box_id: self._action_lower_bounds(
                    node.state,
                    box_id,
                    pickup_costs_by_box[box_id],
                    pair_action_bounds[box_id],
                )
                for box_id in remaining_ids
            }
            timing["action_lower_bound"] += (
                time.perf_counter() - phase_started
            )
            candidate_actions: list[PlacementAction] = []
            for box_id in remaining_ids:
                pickup_costs = pickup_costs_by_box[box_id]
                if not any(math.isfinite(value) for value in pickup_costs):
                    continue
                phase_started = time.perf_counter()
                for target_index, target in enumerate(
                    self._target_bounds[box_id]
                ):
                    actions_considered += 1
                    state_actions_considered += 1
                    layer["actions_considered"] += 1
                    action = PlacementAction(box_id, target.center)
                    placement_is_legal = self._dynamic_target_is_legal(
                        node.state,
                        box_id,
                        target,
                    )
                    if not placement_is_legal:
                        continue
                    action_lb = float(action_bounds_by_box[box_id][target_index])
                    if (
                        g_score + action_lb
                        > best_goal_cost + self.epsilon
                    ):
                        lower_bound_pruned += 1
                        layer["actions_lower_bound_pruned"] += 1
                        continue
                    candidate_actions.append(action)
                timing["placement_filter"] += (
                    time.perf_counter() - phase_started
                )
            if candidate_actions:
                phase_started = time.perf_counter()
                batch = simulate_steps_batch(
                    self.scene,
                    node.state,
                    candidate_actions,
                    config=self.simulator_config,
                )
                timing["batch_simulation"] += (
                    time.perf_counter() - phase_started
                )
                simulator_evaluations += len(candidate_actions)
                layer["simulator_evaluations"] += len(candidate_actions)
                batch_unloaded_grid_builds += (
                    batch.diagnostics.unloaded_grid_build_count
                )
                batch_loaded_grid_builds += (
                    batch.diagnostics.loaded_grid_build_count
                )
                batch_loaded_distance_maps += (
                    batch.diagnostics.loaded_distance_map_count
                )
                batch_loaded_path_queries += (
                    batch.diagnostics.loaded_path_query_count
                )
                phase_started = time.perf_counter()
                for outcome in batch.outcomes:
                    if not outcome.success:
                        continue
                    if outcome.next_state is None or outcome.executed_action is None:
                        raise RuntimeError("Successful simulation returned no state/action.")
                    if outcome.charged_cost_m is None or outcome.charged_cost_m < 0.0:
                        raise RuntimeError("Frozen simulator returned an invalid edge cost.")
                    generated += 1
                    layer["successful_successors"] += 1
                    new_g = g_score + outcome.charged_cost_m
                    child = SearchNode(
                        outcome.next_state,
                        new_g,
                        node,
                        outcome.executed_action,
                        outcome,
                    )
                    child_key = canonical_search_state_key(child.state)
                    if new_g >= best_g.get(child_key, math.inf):
                        continue
                    child_f = new_g + self.heuristic(child.state)
                    if child_f > best_goal_cost + self.epsilon:
                        lower_bound_pruned += 1
                        continue
                    best_g[child_key] = new_g
                    counter += 1
                    heapq.heappush(frontier, (child_f, new_g, counter, child))
                    layer["successors_enqueued"] += 1
                    peak_frontier = max(peak_frontier, len(frontier))
                timing["successor_processing"] += (
                    time.perf_counter() - phase_started
                )
            layer["max_actions_considered_per_state"] = max(
                layer["max_actions_considered_per_state"],
                state_actions_considered,
            )
        else:
            optimality_proven = True
            termination_reason = "frontier_exhausted"

        runtime = time.perf_counter() - started
        measured = math.fsum(timing.values())
        timing["search_overhead"] = max(0.0, runtime - measured)
        queue_lower_bound = frontier[0][0] if frontier else best_goal_cost
        if optimality_proven:
            exact_cost: float | None = best_goal_cost
            certified_lower_bound = best_goal_cost
            optimal_nodes = tuple(
                sorted(goals.values(), key=lambda item: canonical_terminal_state_id(item.state))
            )
        else:
            exact_cost = None
            certified_lower_bound = min(queue_lower_bound, best_goal_cost)
            optimal_nodes = ()
        return ExactRobotCostOutcome(
            scene_id=self.scene.scene_id,
            current_reference_cost_m=self.reference_cost_m,
            current_reference_terminal_state_id=self.reference_terminal_state_id,
            best_known_upper_bound_m=best_goal_cost,
            certified_lower_bound_m=certified_lower_bound,
            exact_optimal_cost_m=exact_cost,
            optimality_proven=optimality_proven,
            optimal_nodes=optimal_nodes,
            states_generated=generated,
            unique_states_visited=len(best_g),
            states_expanded=expanded,
            goal_states_encountered=encountered,
            simulator_evaluations=simulator_evaluations,
            actions_considered=actions_considered,
            actions_lower_bound_pruned=lower_bound_pruned,
            batch_unloaded_grid_builds=batch_unloaded_grid_builds,
            batch_loaded_grid_builds=batch_loaded_grid_builds,
            batch_loaded_distance_maps=batch_loaded_distance_maps,
            batch_loaded_path_queries=batch_loaded_path_queries,
            peak_frontier_size=peak_frontier,
            runtime_seconds=runtime,
            timing_seconds=dict(timing),
            solver="exact_astar_full_lattice",
            termination_reason=termination_reason,
            layer_stats=tuple(layer_stats[depth] for depth in sorted(layer_stats)),
        )


def reconstruct_actions(node: SearchNode) -> tuple[PlacementAction, ...]:
    actions: list[PlacementAction] = []
    current: SearchNode | None = node
    while current is not None and current.parent is not None:
        if current.action is None:
            raise RuntimeError("Search node parent edge has no action.")
        actions.append(current.action)
        current = current.parent
    actions.reverse()
    return tuple(actions)


def reconstruct_step_outcomes(node: SearchNode) -> tuple[StepOutcome, ...]:
    """Return the authoritative simulator outcomes along one search path."""

    outcomes: list[StepOutcome] = []
    current: SearchNode | None = node
    while current is not None and current.parent is not None:
        if current.step_outcome is None:
            raise RuntimeError("Search node parent edge has no step outcome.")
        outcomes.append(current.step_outcome)
        current = current.parent
    outcomes.reverse()
    return tuple(outcomes)
