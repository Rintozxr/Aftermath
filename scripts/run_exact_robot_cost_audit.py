"""Run an analysis-only exact robot-cost audit for one AFTERMATH scene.

This script writes only beneath ``outputs/analysis`` by default.  It replays
and validates the authoritative reference before using it as a feasible upper
bound for full-lattice exact A*.
"""

from __future__ import annotations

import argparse
import csv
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
from core.actions import PlacementAction  # noqa: E402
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
EXACT_PLAN_EXPORT_VERSION = "exact_plan_set_export_v2"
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
        pickup = actual.pickup_pose
        drop = actual.drop_pose
        next_state = actual.next_state
        steps.append(
            {
                "step_number": index,
                "box_id": executed.box_id,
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

    solver = ExactRobotCostSolver(
        scene,
        reference_cost_m=reference_cost,
        reference_terminal_state_id=terminal_id,
        reference_final_state=replay.final_state,
        reference_actions=actions,
        reference_outcomes=replay.step_outcomes,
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
