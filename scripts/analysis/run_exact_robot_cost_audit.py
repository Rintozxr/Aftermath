"""Run an analysis-only exact robot-cost audit for one AFTERMATH scene.

This script writes only beneath ``outputs/analysis`` by default.  It replays
and validates the authoritative reference before using it as a feasible upper
bound for full-lattice exact A*.
"""

from __future__ import annotations

import argparse
import csv
from itertools import permutations
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.exact_robot_cost import (  # noqa: E402
    ExactRobotCostOutcome,
    ExactRobotCostSolver,
    ExactSearchLimits,
    reconstruct_actions,
    reconstruct_step_outcomes,
)
from core.actions import (  # noqa: E402
    PlacementAction,
    candidate_manipulation_poses,
)
from core.episode import EpisodeOutcome, run_episode  # noqa: E402
from core.scene import Scene, load_scene  # noqa: E402
from core.simulator import SimulatorConfig  # noqa: E402
from core.state import canonical_terminal_state_id  # noqa: E402
from evaluation.accessibility import evaluate_accessibility  # noqa: E402
from evaluation.externality import evaluate_externality  # noqa: E402
from planners.human_aware_oracle import _consequence_score  # noqa: E402


EPSILON = 1e-9
AUDIT_CSV_NAME = "exact_robot_cost_audit.csv"
OPTIMAL_STATES_CSV_NAME = "exact_robot_cost_optimal_states.csv"
DETAIL_JSON_NAME = "exact_robot_cost_audit.json"
VALIDITY_JSON_NAME = "exact_solver_validity.json"
EXACT_REFERENCE_JSON_NAME = "exact_robot_cost_reference.json"
EXACT_PLAN_EXPORT_VERSION = "exact_plan_set_export_v3"
ADDITIONAL_INCUMBENT_MAPPING_VERSION = "cross_scene_permutation_v14"
ADDITIONAL_INCUMBENT_SCAN_VERSION = "multi_archive_scan_v15"
SCORE_FIELDS = (
    "unreachable_route_count",
    "profiles_losing_independent_action_count",
    "reference_to_max_clearance_reachability_gap",
    "severe_route_count",
    "routes_above_safe_detour_count",
    "maximum_finite_detour_fraction",
    "mean_finite_detour_fraction",
)


AUDIT_FIELDS = (
    "scene_id",
    "current_reference_cost_m",
    "exact_optimal_cost_m",
    "absolute_cost_difference_m",
    "relative_cost_difference",
    "reference_matches_exact",
    "optimality_proven",
    "optimal_terminal_state_count",
    "optimal_externality_category_count",
    "optimal_externality_categories",
    "current_reference_in_optimal_set",
    "states_generated",
    "unique_states_visited",
    "states_expanded",
    "goal_states_encountered",
    "simulator_evaluations",
    "actions_considered",
    "actions_lower_bound_pruned",
    "batch_unloaded_grid_builds",
    "batch_loaded_grid_builds",
    "batch_loaded_distance_maps",
    "batch_loaded_path_queries",
    "peak_frontier_size",
    "runtime_seconds",
    "timing_pickup_path_seconds",
    "timing_two_box_action_bound_seconds",
    "timing_placement_filter_seconds",
    "timing_action_lower_bound_seconds",
    "timing_batch_simulation_seconds",
    "timing_successor_processing_seconds",
    "timing_search_overhead_seconds",
    "certified_lower_bound_m",
    "best_known_upper_bound_m",
    "certified_absolute_gap_m",
    "solver",
    "termination_reason",
)


OPTIMAL_STATE_FIELDS = (
    "scene_id",
    "terminal_state_id",
    "exact_robot_cost_m",
    "is_current_reference_terminal_state",
    "externality_category",
    "unreachable_route_count",
    "profiles_losing_independent_action_count",
    "reference_to_max_clearance_reachability_gap",
    "severe_route_count",
    "routes_above_safe_detour_count",
    "maximum_finite_detour_fraction",
    "mean_finite_detour_fraction",
    "terminal_box_coordinates_json",
)


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} not found: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{label} is invalid JSON at line {error.lineno}, "
            f"column {error.colno}: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} root must be an object: {path}")
    return payload


def _required_mapping(payload: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    value = payload.get(field)
    if not isinstance(value, Mapping):
        raise ValueError(f"Field {field!r} must be an object.")
    return value


def replay_authoritative_reference(
    scene: Scene,
    reference_payload: Mapping[str, Any],
    *,
    simulator_config: SimulatorConfig,
    epsilon: float = EPSILON,
) -> tuple[float, str, tuple[PlacementAction, ...], EpisodeOutcome]:
    """Replay every archived step and validate the authoritative upper bound."""

    if reference_payload.get("scene_id") != scene.scene_id:
        raise ValueError("Robot-cost reference scene_id does not match scene.")
    reference_cost = float(reference_payload["best_observed_cost_m"])
    archived_weight = float(reference_payload["loaded_cost_weight"])
    if not math.isclose(
        archived_weight,
        simulator_config.loaded_cost_weight,
        rel_tol=0.0,
        abs_tol=epsilon,
    ):
        raise ValueError("Robot-cost reference loaded_cost_weight mismatch.")

    best_plan = _required_mapping(reference_payload, "best_plan")
    episode = _required_mapping(best_plan, "episode_record")
    if episode.get("completed") is not True:
        raise ValueError("Authoritative reference episode is incomplete.")
    archived_steps = episode.get("steps")
    if not isinstance(archived_steps, list) or not archived_steps:
        raise ValueError("Authoritative reference has no episode steps.")

    actions = tuple(
        PlacementAction(
            box_id=str(step["box_id"]),
            target_center=(
                float(step["target_center"][0]),
                float(step["target_center"][1]),
            ),
        )
        for step in archived_steps
    )
    replay = run_episode(
        scene,
        actions,
        budget_m=reference_cost + epsilon,
        config=simulator_config,
    )
    if not replay.completed:
        raise ValueError("Authoritative reference does not replay successfully.")
    terminal_id = str(best_plan["terminal_state_id"])
    if replay.terminal_state_id != terminal_id:
        raise ValueError("Replayed terminal ID does not match authoritative reference.")
    if not math.isclose(
        replay.total_charged_cost_m,
        reference_cost,
        rel_tol=0.0,
        abs_tol=epsilon,
    ):
        raise ValueError("Replayed total cost does not match authoritative reference.")
    if len(replay.step_outcomes) != len(archived_steps):
        raise ValueError("Replayed step count does not match authoritative reference.")
    for index, (actual, archived) in enumerate(
        zip(replay.step_outcomes, archived_steps, strict=True),
        start=1,
    ):
        archived_cost = float(archived["charged_cost_m"])
        if actual.charged_cost_m is None or not math.isclose(
            actual.charged_cost_m,
            archived_cost,
            rel_tol=0.0,
            abs_tol=epsilon,
        ):
            raise ValueError(f"Replayed step {index} cost mismatch.")
    return reference_cost, terminal_id, actions, replay


def replay_additional_incumbent(
    scene: Scene,
    incumbent_payload: Mapping[str, Any],
    *,
    maximum_cost_m: float,
    simulator_config: SimulatorConfig,
    epsilon: float = EPSILON,
    return_mapping_method: bool = False,
) -> tuple:
    """Replay a plan from another scene as a target-scene incumbent only."""

    archived_weight = float(incumbent_payload["loaded_cost_weight"])
    if not math.isclose(
        archived_weight,
        simulator_config.loaded_cost_weight,
        rel_tol=0.0,
        abs_tol=epsilon,
    ):
        raise ValueError("Additional incumbent loaded_cost_weight mismatch.")
    best_plan = _required_mapping(incumbent_payload, "best_plan")
    episode = _required_mapping(best_plan, "episode_record")
    archived_steps = episode.get("steps")
    if not isinstance(archived_steps, list) or not archived_steps:
        raise ValueError("Additional incumbent has no episode steps.")
    target_box_ids = {box.box_id for box in scene.initial_boxes}
    mapped_box_ids: list[str | None] = []
    used_pickup_pose_mapping = False
    requires_permutation_fallback = False
    for index, step in enumerate(archived_steps, start=1):
        source_box_id = str(step["box_id"])
        if source_box_id in target_box_ids:
            mapped_box_ids.append(source_box_id)
            continue
        pickup_payload = step.get("pickup_pose")
        if not isinstance(pickup_payload, Mapping):
            mapped_box_ids.append(None)
            requires_permutation_fallback = True
            continue
        pickup_center = pickup_payload.get("center")
        pickup_side = pickup_payload.get("side")
        if (
            not isinstance(pickup_center, Sequence)
            or isinstance(pickup_center, (str, bytes))
            or len(pickup_center) != 2
            or not isinstance(pickup_side, str)
        ):
            raise ValueError(
                f"Additional incumbent step {index} has invalid pickup geometry."
            )
        archived_center = (float(pickup_center[0]), float(pickup_center[1]))
        matches = [
            box.box_id
            for box in scene.initial_boxes
            if any(
                pose.side.value == pickup_side
                and math.isclose(
                    pose.center[0],
                    archived_center[0],
                    rel_tol=0.0,
                    abs_tol=epsilon,
                )
                and math.isclose(
                    pose.center[1],
                    archived_center[1],
                    rel_tol=0.0,
                    abs_tol=epsilon,
                )
                for pose in candidate_manipulation_poses(
                    box.rect,
                    scene.robot_spec,
                )
            )
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Additional incumbent step {index} pickup pose does not "
                "identify exactly one target box."
            )
        mapped_box_ids.append(matches[0])
        used_pickup_pose_mapping = True

    fixed_box_ids = [box_id for box_id in mapped_box_ids if box_id is not None]
    if (
        len(archived_steps) != len(scene.initial_boxes)
        or len(set(fixed_box_ids)) != len(fixed_box_ids)
        or not set(fixed_box_ids).issubset(target_box_ids)
    ):
        raise ValueError(
            "Additional incumbent boxes do not map one-to-one onto the "
            "target scene."
        )
    unresolved_indices = [
        index for index, box_id in enumerate(mapped_box_ids) if box_id is None
    ]
    remaining_box_ids = sorted(target_box_ids - set(fixed_box_ids))
    if len(unresolved_indices) != len(remaining_box_ids):
        raise ValueError(
            "Additional incumbent boxes do not map one-to-one onto the "
            "target scene."
        )

    candidate_mappings: list[tuple[tuple[str, ...], str]] = []
    if requires_permutation_fallback:
        for assignment in permutations(remaining_box_ids):
            complete = list(mapped_box_ids)
            for index, box_id in zip(unresolved_indices, assignment, strict=True):
                complete[index] = box_id
            candidate_mappings.append(
                (
                    tuple(str(box_id) for box_id in complete),
                    "exhaustive_target_box_permutation",
                )
            )
    else:
        natural_mapping = tuple(str(box_id) for box_id in mapped_box_ids)
        natural_method = (
            "pickup_pose" if used_pickup_pose_mapping else "matching_box_id"
        )
        candidate_mappings.append((natural_mapping, natural_method))
        if str(incumbent_payload.get("scene_id")) != str(scene.scene_id):
            seen = {natural_mapping}
            for assignment in permutations(sorted(target_box_ids)):
                if assignment in seen:
                    continue
                seen.add(assignment)
                candidate_mappings.append(
                    (assignment, "exhaustive_target_box_permutation")
                )

    best = None
    for candidate_box_ids, candidate_mapping_method in candidate_mappings:
        actions = tuple(
            PlacementAction(
                box_id=mapped_box_id,
                target_center=(
                    float(step["target_center"][0]),
                    float(step["target_center"][1]),
                ),
            )
            for mapped_box_id, step in zip(
                candidate_box_ids,
                archived_steps,
                strict=True,
            )
        )
        replay = run_episode(
            scene,
            actions,
            budget_m=maximum_cost_m + epsilon,
            config=simulator_config,
        )
        if not replay.completed or replay.terminal_state_id is None:
            continue
        actual_cost = float(replay.total_charged_cost_m)
        candidate = (
            actual_cost,
            candidate_box_ids,
            actions,
            replay,
            candidate_mapping_method,
        )
        if best is None or candidate[:2] < best[:2]:
            best = candidate

    if best is None:
        raise ValueError(
            "Additional incumbent does not replay successfully in target scene."
        )
    actual_cost, _candidate_box_ids, actions, replay, mapping_method = best
    if actual_cost > maximum_cost_m + epsilon:
        raise ValueError("Additional incumbent exceeds authoritative reference cost.")
    result = (actual_cost, str(replay.terminal_state_id), actions, replay)
    if return_mapping_method:
        return (*result, mapping_method)
    return result


def _evaluate_optimal_states(
    scene: Scene,
    outcome: ExactRobotCostOutcome,
) -> list[dict[str, Any]]:
    if not outcome.optimality_proven or outcome.exact_optimal_cost_m is None:
        return []
    rows: list[dict[str, Any]] = []
    for node in outcome.optimal_nodes:
        terminal_id = canonical_terminal_state_id(node.state)
        accessibility = evaluate_accessibility(scene, node.state)
        externality = evaluate_externality(accessibility)
        score = _consequence_score(externality)
        coordinates = sorted(
            [box.center[0], box.center[1]] for box in node.state.placed_boxes
        )
        rows.append(
            {
                "scene_id": scene.scene_id,
                "terminal_state_id": terminal_id,
                "exact_robot_cost_m": outcome.exact_optimal_cost_m,
                "is_current_reference_terminal_state": (
                    terminal_id == outcome.current_reference_terminal_state_id
                ),
                "externality_category": externality.category.value,
                **score.to_dict(),
                "terminal_box_coordinates_json": json.dumps(
                    coordinates,
                    separators=(",", ":"),
                ),
            }
        )
    return rows


def _audit_row(
    outcome: ExactRobotCostOutcome,
    optimal_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    exact = outcome.exact_optimal_cost_m
    if exact is None:
        absolute_difference: float | str = ""
        relative_difference: float | str = ""
        matches: bool | str = ""
    else:
        absolute_difference = outcome.current_reference_cost_m - exact
        relative_difference = absolute_difference / exact if exact > 0.0 else 0.0
        matches = math.isclose(
            outcome.current_reference_cost_m,
            exact,
            rel_tol=0.0,
            abs_tol=EPSILON,
        )
    categories = sorted({str(row["externality_category"]) for row in optimal_rows})
    current_in_set = any(
        bool(row["is_current_reference_terminal_state"])
        for row in optimal_rows
    )
    return {
        "scene_id": outcome.scene_id,
        "current_reference_cost_m": outcome.current_reference_cost_m,
        "exact_optimal_cost_m": "" if exact is None else exact,
        "absolute_cost_difference_m": absolute_difference,
        "relative_cost_difference": relative_difference,
        "reference_matches_exact": matches,
        "optimality_proven": outcome.optimality_proven,
        "optimal_terminal_state_count": outcome.optimal_terminal_state_count,
        "optimal_externality_category_count": len(categories),
        "optimal_externality_categories": ";".join(categories),
        "current_reference_in_optimal_set": (
            current_in_set if outcome.optimality_proven else ""
        ),
        "states_generated": outcome.states_generated,
        "unique_states_visited": outcome.unique_states_visited,
        "states_expanded": outcome.states_expanded,
        "goal_states_encountered": outcome.goal_states_encountered,
        "simulator_evaluations": outcome.simulator_evaluations,
        "actions_considered": outcome.actions_considered,
        "actions_lower_bound_pruned": outcome.actions_lower_bound_pruned,
        "batch_unloaded_grid_builds": outcome.batch_unloaded_grid_builds,
        "batch_loaded_grid_builds": outcome.batch_loaded_grid_builds,
        "batch_loaded_distance_maps": outcome.batch_loaded_distance_maps,
        "batch_loaded_path_queries": outcome.batch_loaded_path_queries,
        "peak_frontier_size": outcome.peak_frontier_size,
        "runtime_seconds": outcome.runtime_seconds,
        "timing_pickup_path_seconds": outcome.timing_seconds["pickup_path"],
        "timing_two_box_action_bound_seconds": outcome.timing_seconds[
            "two_box_action_bound"
        ],
        "timing_placement_filter_seconds": outcome.timing_seconds[
            "placement_filter"
        ],
        "timing_action_lower_bound_seconds": outcome.timing_seconds[
            "action_lower_bound"
        ],
        "timing_batch_simulation_seconds": outcome.timing_seconds[
            "batch_simulation"
        ],
        "timing_successor_processing_seconds": outcome.timing_seconds[
            "successor_processing"
        ],
        "timing_search_overhead_seconds": outcome.timing_seconds[
            "search_overhead"
        ],
        "certified_lower_bound_m": outcome.certified_lower_bound_m,
        "best_known_upper_bound_m": outcome.best_known_upper_bound_m,
        "certified_absolute_gap_m": (
            outcome.best_known_upper_bound_m - outcome.certified_lower_bound_m
        ),
        "solver": outcome.solver,
        "termination_reason": outcome.termination_reason,
    }


def _point_payload(point: tuple[float, float]) -> list[float]:
    return [float(point[0]), float(point[1])]


def _path_payload(path: Any) -> dict[str, Any]:
    if path is None or not path.reachable or path.length_m is None:
        raise ValueError("Exact optimal plan contains an invalid path.")
    return {
        "reachable": True,
        "length_m": float(path.length_m),
        "points": [_point_payload(point) for point in path.points],
    }


def _build_exact_reference_payload(
    scene: Scene,
    outcome: ExactRobotCostOutcome,
    *,
    simulator_config: SimulatorConfig,
) -> dict[str, Any] | None:
    """Replay and serialise one plan from a certificate-backed optimum set."""

    if not outcome.optimality_proven or outcome.exact_optimal_cost_m is None:
        return None
    if not outcome.optimal_nodes:
        return None

    replayable_nodes = tuple(
        node
        for node in outcome.optimal_nodes
        if len(reconstruct_actions(node)) == len(scene.initial_boxes)
        and len(reconstruct_step_outcomes(node)) == len(scene.initial_boxes)
    )
    if not replayable_nodes:
        raise RuntimeError(
            "Exact optimum was proven but no optimal node has a complete "
            "action/outcome chain."
        )
    plans = tuple(
        _serialise_exact_plan(
            scene,
            node,
            exact_cost_m=outcome.exact_optimal_cost_m,
            simulator_config=simulator_config,
        )
        for node in replayable_nodes
    )
    primary = min(
        plans,
        key=lambda plan: (
            tuple(plan["consequence_score"][field] for field in SCORE_FIELDS),
            plan["terminal_state_id"],
        ),
    )
    return {
        "schema_version": "1.1",
        "export_version": EXACT_PLAN_EXPORT_VERSION,
        "reference_type": "exact_robot_cost_certificate",
        "scene_id": scene.scene_id,
        "topology": scene.topology,
        "best_observed_cost_m": float(outcome.exact_optimal_cost_m),
        "exact_optimal_cost_m": float(outcome.exact_optimal_cost_m),
        "loaded_cost_weight": simulator_config.loaded_cost_weight,
        "optimality_proven": True,
        "optimal_terminal_state_count": len(outcome.optimal_nodes),
        "solver": outcome.solver,
        "termination_reason": outcome.termination_reason,
        "proof_statistics": {
            "states_generated": outcome.states_generated,
            "unique_states_visited": outcome.unique_states_visited,
            "states_expanded": outcome.states_expanded,
            "goal_states_encountered": outcome.goal_states_encountered,
            "certified_lower_bound_m": outcome.certified_lower_bound_m,
            "best_known_upper_bound_m": outcome.best_known_upper_bound_m,
        },
        "independent_frozen_replay_validated": True,
        "best_plan": primary,
        "optimal_plans": list(plans),
    }


def _serialise_exact_plan(
    scene: Scene,
    node: Any,
    *,
    exact_cost_m: float,
    simulator_config: SimulatorConfig,
) -> dict[str, Any]:
    """Independently replay and serialise one exact optimal plan."""

    actions = reconstruct_actions(node)
    archived_outcomes = reconstruct_step_outcomes(node)
    if len(actions) != len(scene.initial_boxes):
        raise RuntimeError("Exact optimal path does not move every box exactly once.")
    if len(archived_outcomes) != len(actions):
        raise RuntimeError("Exact optimal actions/outcomes have different lengths.")

    replay = run_episode(
        scene,
        actions,
        budget_m=exact_cost_m + EPSILON,
        config=simulator_config,
    )
    if not replay.completed or replay.terminal_state_id is None:
        raise RuntimeError("Exact optimal plan failed independent frozen replay.")
    terminal_id = canonical_terminal_state_id(node.state)
    if replay.terminal_state_id != terminal_id:
        raise RuntimeError("Exact optimal replay terminal ID mismatch.")
    if not math.isclose(
        replay.total_charged_cost_m,
        exact_cost_m,
        rel_tol=0.0,
        abs_tol=EPSILON,
    ):
        raise RuntimeError("Exact optimal replay total cost mismatch.")

    steps: list[dict[str, Any]] = []
    cumulative_cost = 0.0
    for index, (archived, actual) in enumerate(
        zip(archived_outcomes, replay.step_outcomes, strict=True),
        start=1,
    ):
        required = (
            archived.executed_action,
            archived.next_state,
            archived.pickup_pose,
            archived.drop_pose,
            archived.empty_path,
            archived.loaded_path,
            archived.charged_cost_m,
            actual.executed_action,
            actual.next_state,
            actual.pickup_pose,
            actual.drop_pose,
            actual.empty_path,
            actual.loaded_path,
            actual.charged_cost_m,
        )
        if not archived.success or not actual.success or any(
            value is None for value in required
        ):
            raise RuntimeError(f"Exact optimal step {index} is incomplete.")
        if archived.executed_action != actual.executed_action:
            raise RuntimeError(f"Exact optimal step {index} action mismatch.")
        if archived.pickup_pose != actual.pickup_pose:
            raise RuntimeError(f"Exact optimal step {index} pickup pose mismatch.")
        if archived.drop_pose != actual.drop_pose:
            raise RuntimeError(f"Exact optimal step {index} drop pose mismatch.")
        if not math.isclose(
            float(archived.charged_cost_m),
            float(actual.charged_cost_m),
            rel_tol=0.0,
            abs_tol=EPSILON,
        ):
            raise RuntimeError(f"Exact optimal step {index} cost mismatch.")
        cumulative_cost += float(actual.charged_cost_m)
        executed = actual.executed_action
        source_box = next(
            box for box in scene.initial_boxes if box.box_id == executed.box_id
        )
        pickup = actual.pickup_pose
        drop = actual.drop_pose
        next_state = actual.next_state
        steps.append(
            {
                "step_number": index,
                "box_id": executed.box_id,
                "source_box_center": _point_payload(source_box.rect.centre),
                "source_box_rect": [
                    float(value) for value in source_box.rect.as_tuple()
                ],
                "target_center": _point_payload(executed.target_center),
                "requested_target_center": _point_payload(
                    actual.requested_action.target_center
                ),
                "pickup_pose": {
                    "center": _point_payload(pickup.center),
                    "side": pickup.side.value,
                },
                "drop_pose": {
                    "center": _point_payload(drop.center),
                    "side": drop.side.value,
                },
                "empty_path": _path_payload(actual.empty_path),
                "loaded_path": _path_payload(actual.loaded_path),
                "empty_distance_m": float(actual.empty_distance_m),
                "loaded_distance_m": float(actual.loaded_distance_m),
                "charged_cost_m": float(actual.charged_cost_m),
                "cumulative_charged_cost_m": cumulative_cost,
                "remaining_budget_m": float(next_state.remaining_budget_m),
                "robot_position": _point_payload(next_state.robot_position),
            }
        )

    coordinates = sorted(
        _point_payload(box.center) for box in replay.final_state.placed_boxes
    )
    accessibility = evaluate_accessibility(scene, replay.final_state)
    externality = evaluate_externality(accessibility)
    score = _consequence_score(externality)
    return {
        "terminal_state_id": terminal_id,
        "terminal_box_coordinates": coordinates,
        "externality_category": externality.category.value,
        "consequence_score": score.to_dict(),
        "episode_record": {
            "scene_id": scene.scene_id,
            "topology": scene.topology,
            "planner": "exact_astar_full_lattice",
            "completed": True,
            "initial_budget_m": float(exact_cost_m + EPSILON),
            "remaining_budget_m": float(replay.final_state.remaining_budget_m),
            "total_charged_cost_m": float(replay.total_charged_cost_m),
            "total_empty_distance_m": math.fsum(
                float(step.empty_distance_m) for step in replay.step_outcomes
            ),
            "total_loaded_distance_m": math.fsum(
                float(step.loaded_distance_m) for step in replay.step_outcomes
            ),
            "completed_step_count": len(steps),
            "final_robot_position": _point_payload(
                replay.final_state.robot_position
            ),
            "terminal_state_id": terminal_id,
            "placed_centres": coordinates,
            "steps": steps,
        },
    }


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _validity_payload(scene: Scene) -> dict[str, Any]:
    return {
        "scene_id": scene.scene_id,
        "scope": "frozen AFTERMATH benchmark state/action space",
        "state_is_markov": True,
        "markov_state_fields": [
            "robot_position",
            "unmoved_box_identity_set",
            "placed_box_rectangles",
        ],
        "state_space_is_finite": True,
        "finite_state_reason": (
            "Five boxes, finite frozen placement lattice, four finite "
            "manipulation poses per rectangle, finite path grid."
        ),
        "edge_costs_non_negative": True,
        "edge_costs_additive": True,
        "goal_condition": "frozen EpisodeState.is_terminal: no unmoved boxes",
        "solver": "exact A* over full frozen placement lattice",
        "optimality_argument": (
            "Non-negative additive simulator edge costs; exact duplicate "
            "detection; no beam/top-k/evaluation truncation; only an "
            "obstacle-relaxed admissible remaining-loaded-motion lower bound "
            "and a replay-validated feasible incumbent upper bound."
        ),
        "cooptimal_termination": (
            "Continue until the smallest open f-score is greater than C* "
            "within absolute tolerance 1e-9."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("reference_json", type=Path)
    parser.add_argument(
        "--scanner-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "scanner.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "analysis" / "exact_robot_cost_audit",
    )
    parser.add_argument("--max-runtime-seconds", type=float)
    parser.add_argument("--max-states-expanded", type=int)
    parser.add_argument(
        "--additional-incumbent-reference",
        type=Path,
        action="append",
        help=(
            "Optional exact/reference JSON whose plans are independently "
            "replayed in the target scene before use as an initial upper "
            "bound. Repeat this option to provide multiple archives."
        ),
    )
    parser.add_argument(
        "--scan-additional-observed-plans",
        action="store_true",
        help=(
            "Scan best_plan plus every observed_plans entry from each "
            "additional reference, deduplicate ordered target sequences, "
            "and retain the cheapest successful frozen replay."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scene = load_scene(args.scene_json, config_path=args.scanner_config)
    reference = _load_json_object(args.reference_json, "Robot-cost reference")
    simulator_config = SimulatorConfig(
        loaded_cost_weight=float(reference["loaded_cost_weight"])
    )
    reference_cost, terminal_id, actions, replay = replay_authoritative_reference(
        scene,
        reference,
        simulator_config=simulator_config,
    )
    print(
        "Reference replay validated: "
        f"scene={scene.scene_id}, steps={len(actions)}, "
        f"cost={reference_cost:.15f}, terminal_id_match=True"
    )

    additional_incumbent = None
    incumbent_selection = None
    additional_paths = args.additional_incumbent_reference or []
    if additional_paths:
        seen_target_sequences: set[tuple[tuple[float, float], ...]] = set()
        plans_examined = 0
        unique_sequences = 0
        successful_replays = 0
        rejected_replays = 0
        last_error: ValueError | None = None
        for source_path in additional_paths:
            source_payload = _load_json_object(
                source_path,
                "Additional incumbent reference",
            )
            plan_entries: list[tuple[str, int | None, Mapping[str, Any]]] = [
                ("best_plan", None, _required_mapping(source_payload, "best_plan"))
            ]
            if args.scan_additional_observed_plans:
                observed = source_payload.get("observed_plans", [])
                if not isinstance(observed, list):
                    raise ValueError(
                        f"observed_plans must be a list: {source_path}"
                    )
                for archive_index, plan in enumerate(observed):
                    if isinstance(plan, Mapping):
                        plan_entries.append(
                            ("observed_plans", archive_index, plan)
                        )

            for source_role, archive_index, plan in plan_entries:
                plans_examined += 1
                episode = _required_mapping(plan, "episode_record")
                steps = episode.get("steps")
                if not isinstance(steps, list) or not steps:
                    rejected_replays += 1
                    continue
                target_sequence = tuple(
                    (
                        float(step["target_center"][0]),
                        float(step["target_center"][1]),
                    )
                    for step in steps
                )
                if target_sequence in seen_target_sequences:
                    continue
                seen_target_sequences.add(target_sequence)
                unique_sequences += 1
                if (
                    args.scan_additional_observed_plans
                    and unique_sequences % 10 == 0
                ):
                    print(
                        "Additional incumbent archive scan progress: "
                        f"unique_target_sequences={unique_sequences}, "
                        f"successful_replays={successful_replays}, "
                        f"rejected_replays={rejected_replays}"
                    )
                candidate_payload = dict(source_payload)
                candidate_payload["best_plan"] = plan
                try:
                    candidate = replay_additional_incumbent(
                        scene,
                        candidate_payload,
                        maximum_cost_m=reference_cost,
                        simulator_config=simulator_config,
                        return_mapping_method=True,
                    )
                except ValueError as error:
                    last_error = error
                    rejected_replays += 1
                    if not args.scan_additional_observed_plans:
                        raise
                    continue
                successful_replays += 1
                selection = {
                    "source_path": str(source_path),
                    "source_scene_id": source_payload.get("scene_id"),
                    "source_role": source_role,
                    "archive_index": archive_index,
                }
                if (
                    additional_incumbent is None
                    or (candidate[0], candidate[1])
                    < (additional_incumbent[0], additional_incumbent[1])
                ):
                    additional_incumbent = candidate
                    incumbent_selection = selection

        if args.scan_additional_observed_plans:
            print(
                "Additional incumbent archive scan completed: "
                f"source_files={len(additional_paths)}, "
                f"plans_examined={plans_examined}, "
                f"unique_target_sequences={unique_sequences}, "
                f"successful_replays={successful_replays}, "
                f"rejected_replays={rejected_replays}"
            )
        if additional_incumbent is None and not args.scan_additional_observed_plans:
            if last_error is not None:
                raise last_error
            raise ValueError("No additional incumbent plan was available.")

    if additional_incumbent is not None:
        (
            incumbent_cost,
            incumbent_terminal_id,
            incumbent_actions,
            incumbent_replay,
            incumbent_mapping_method,
        ) = additional_incumbent
        print(
            "Additional incumbent replay validated: "
            f"source_scene={incumbent_selection['source_scene_id']}, "
            f"target_scene={scene.scene_id}, steps={len(incumbent_actions)}, "
            f"cost={incumbent_cost:.15f}, "
            f"improvement_m={reference_cost - incumbent_cost:.15f}, "
            f"mapping_method={incumbent_mapping_method}, "
            f"source_role={incumbent_selection['source_role']}, "
            f"archive_index={incumbent_selection['archive_index']}"
        )

    solver = ExactRobotCostSolver(
        scene,
        reference_cost_m=reference_cost,
        reference_terminal_state_id=terminal_id,
        reference_final_state=replay.final_state,
        reference_actions=actions,
        reference_outcomes=replay.step_outcomes,
        incumbent_cost_m=(
            additional_incumbent[0] if additional_incumbent is not None else None
        ),
        incumbent_terminal_state_id=(
            additional_incumbent[1] if additional_incumbent is not None else None
        ),
        incumbent_final_state=(
            additional_incumbent[3].final_state
            if additional_incumbent is not None
            else None
        ),
        incumbent_actions=(
            additional_incumbent[2] if additional_incumbent is not None else None
        ),
        incumbent_outcomes=(
            additional_incumbent[3].step_outcomes
            if additional_incumbent is not None
            else None
        ),
        simulator_config=simulator_config,
        limits=ExactSearchLimits(
            max_runtime_seconds=args.max_runtime_seconds,
            max_states_expanded=args.max_states_expanded,
        ),
    )
    initial_heuristic_components = solver.heuristic_components(
        replay.initial_state
    )
    print(
        "Exact search starting: "
        f"candidate_centres={len(solver.centres)}, solver=exact A*"
    )
    print(
        "Initial admissible bounds: "
        + json.dumps(initial_heuristic_components, ensure_ascii=False)
    )
    outcome = solver.solve()
    optimal_rows = _evaluate_optimal_states(scene, outcome)
    audit_row = _audit_row(outcome, optimal_rows)
    exact_reference = _build_exact_reference_payload(
        scene,
        outcome,
        simulator_config=simulator_config,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / AUDIT_CSV_NAME, AUDIT_FIELDS, [audit_row])
    _write_csv(
        args.output / OPTIMAL_STATES_CSV_NAME,
        OPTIMAL_STATE_FIELDS,
        optimal_rows,
    )
    detail = {
        "validity": _validity_payload(scene),
        "initial_heuristic_components": initial_heuristic_components,
        "additional_incumbent": (
            {
                **incumbent_selection,
                "target_scene_id": scene.scene_id,
                "frozen_replay_validated": True,
                "target_scene_cost_m": additional_incumbent[0],
                "target_terminal_state_id": additional_incumbent[1],
                "mapping_method": additional_incumbent[4],
                "mapping_version": ADDITIONAL_INCUMBENT_MAPPING_VERSION,
                "scan_version": (
                    ADDITIONAL_INCUMBENT_SCAN_VERSION
                    if args.scan_additional_observed_plans
                    else None
                ),
                "improvement_over_current_reference_m": (
                    reference_cost - additional_incumbent[0]
                ),
            }
            if additional_incumbent is not None
            else None
        ),
        "audit": audit_row,
        "search_layer_stats": list(outcome.layer_stats),
        "optimal_states": optimal_rows,
    }
    (args.output / DETAIL_JSON_NAME).write_text(
        json.dumps(detail, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (args.output / VALIDITY_JSON_NAME).write_text(
        json.dumps(_validity_payload(scene), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if exact_reference is not None:
        (args.output / EXACT_REFERENCE_JSON_NAME).write_text(
            json.dumps(exact_reference, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(audit_row, indent=2, ensure_ascii=False))
    print("Layer stats:")
    print(json.dumps(outcome.layer_stats, indent=2, ensure_ascii=False))
    if exact_reference is not None:
        print(
            "Exact reference replay validated and written: "
            f"{args.output / EXACT_REFERENCE_JSON_NAME}"
        )
    print(f"Outputs: {args.output}")
    if outcome.optimality_proven and audit_row["reference_matches_exact"] is False:
        print("DISCREPANCY: exact optimum is below the current reference; stop here.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
