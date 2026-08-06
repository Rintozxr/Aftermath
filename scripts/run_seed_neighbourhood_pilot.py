"""Run a bounded one-action seed-neighbourhood counterfactual pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.scene import load_scene
from core.simulator import SimulatorConfig
from planners.human_aware_oracle import (
    SeedNeighbourhoodConfig,
    SeedNeighbourhoodPlan,
    evaluate_seed_neighbourhood,
)
from scripts.run_human_aware_pilot import load_robot_cost_reference


RUNNER_VERSION = "1.1-over-budget-seed-centre"
SUMMARY_JSON_NAME = "seed_neighbourhood_summary.json"
PLAN_CSV_NAME = "seed_neighbourhood_plans.csv"
ROUTE_CSV_NAME = "seed_neighbourhood_routes.csv"


def _plan_row(
    plan: SeedNeighbourhoodPlan,
    *,
    scene_id: str,
    topology: str,
    reference_cost_m: float,
    cost_limit_m: float,
) -> dict[str, Any]:
    score = plan.consequence_score
    return {
        "scene_id": scene_id,
        "topology": topology,
        "terminal_state_id": plan.terminal_state_id,
        "is_original_seed": plan.is_original_seed,
        "total_charged_cost_m": plan.total_charged_cost_m,
        "cost_ratio_to_reference": (
            plan.total_charged_cost_m / reference_cost_m
        ),
        "robot_cost_limit_m": cost_limit_m,
        "externality_category": plan.externality.category.value,
        "unreachable_route_count": score.unreachable_route_count,
        "profiles_losing_independent_action_count": (
            score.profiles_losing_independent_action_count
        ),
        "reference_to_max_clearance_reachability_gap": (
            score.reference_to_max_clearance_reachability_gap
        ),
        "severe_route_count": score.severe_route_count,
        "routes_above_safe_detour_count": (
            score.routes_above_safe_detour_count
        ),
        "maximum_finite_detour_fraction": (
            score.maximum_finite_detour_fraction
        ),
        "mean_finite_detour_fraction": (
            score.mean_finite_detour_fraction
        ),
        "actions_json": json.dumps(
            [
                {
                    "box_id": action.box_id,
                    "target_center": list(action.target_center),
                }
                for action in plan.actions
            ],
            separators=(",", ":"),
        ),
    }


def _route_rows(
    plan: SeedNeighbourhoodPlan,
    *,
    scene_id: str,
    topology: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for profile_evaluation in plan.accessibility.profiles:
        for route in profile_evaluation.routes:
            rows.append(
                {
                    "scene_id": scene_id,
                    "topology": topology,
                    "terminal_state_id": plan.terminal_state_id,
                    "is_original_seed": plan.is_original_seed,
                    "total_charged_cost_m": plan.total_charged_cost_m,
                    "externality_category": (
                        plan.externality.category.value
                    ),
                    "profile_name": route.profile_name,
                    "clear_width_m": route.clear_width_m,
                    "exit_id": route.exit_id,
                    "exit_name": route.exit_name,
                    "reachable": route.reachable,
                    "path_length_m": route.path_length_m,
                    "baseline_length_m": route.baseline_length_m,
                    "detour_ratio": route.detour_ratio,
                    "detour_fraction": route.detour_fraction,
                    "independent_access": route.independent_access,
                    "assistance_required": route.assistance_required,
                    "failure": (
                        route.failure.value
                        if hasattr(route.failure, "value")
                        else route.failure
                    ),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path.name}.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _positive_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return value


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay a bounded one-action neighbourhood around one validated "
            "complete AFTERMATH plan."
        )
    )
    parser.add_argument("scene_json", type=Path)
    parser.add_argument("--scanner-config", required=True, type=Path)
    parser.add_argument("--robot-cost-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget-ratio", type=_positive_float, default=1.15)
    parser.add_argument(
        "--neighbourhood-radius-m",
        type=_positive_float,
        default=0.50,
    )
    parser.add_argument(
        "--max-neighbour-targets-per-action",
        type=_positive_int,
        default=25,
    )
    parser.add_argument(
        "--seed-index",
        type=int,
        default=0,
        help=(
            "Zero-based index after observed seeds are ordered by saved "
            "robot cost (default: 0)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.budget_ratio < 1.0:
            raise ValueError("budget_ratio must be at least 1.0.")
        if args.seed_index < 0:
            raise ValueError("seed_index must be non-negative.")

        scene = load_scene(
            args.scene_json,
            config_path=args.scanner_config,
        )
        reference = load_robot_cost_reference(args.robot_cost_reference)
        if scene.scene_id != reference.scene_id:
            raise ValueError("Scene ID does not match robot-cost reference.")
        if scene.topology != reference.topology:
            raise ValueError(
                "Scene topology does not match robot-cost reference."
            )
        if reference.candidate_space_restricted:
            raise ValueError(
                "This first neighbourhood runner requires an unrestricted "
                "placement lattice."
            )

        saved_seeds = tuple(
            sorted(
                reference.observed_plan_seeds,
                key=lambda seed: (
                    seed.total_charged_cost_m,
                    seed.terminal_state_id,
                ),
            )
        )
        if not saved_seeds:
            raise ValueError(
                "Robot-cost reference contains no observed_plan_seeds."
            )
        if args.seed_index >= len(saved_seeds):
            raise ValueError(
                f"seed_index {args.seed_index} is out of range for "
                f"{len(saved_seeds)} saved seed(s)."
            )

        selected_seed = saved_seeds[args.seed_index]
        cost_limit_m = (
            reference.best_observed_cost_m * args.budget_ratio
        )

        # A saved seed may sit just outside the active candidate budget.
        # Replay it with a tiny numerical margin so it can serve as a
        # validated search centre. The oracle still excludes it from the
        # returned archive when it exceeds ``cost_limit_m``.
        seed_replay_cost_limit_m = max(
            cost_limit_m,
            selected_seed.total_charged_cost_m + 1e-6,
        )

        started = perf_counter()
        outcome = evaluate_seed_neighbourhood(
            scene,
            complete_plan_seed=selected_seed.actions,
            robot_cost_limit_m=cost_limit_m,
            seed_replay_cost_limit_m=seed_replay_cost_limit_m,
            neighbourhood_config=SeedNeighbourhoodConfig(
                radius_m=args.neighbourhood_radius_m,
                max_targets_per_action=(
                    args.max_neighbour_targets_per_action
                ),
            ),
            simulator_config=SimulatorConfig(
                loaded_cost_weight=reference.loaded_cost_weight,
            ),
        )
        elapsed_seconds = perf_counter() - started

        destination = args.output
        if destination.exists() and not destination.is_dir():
            raise NotADirectoryError(
                f"Output path is not a directory: {destination}"
            )
        destination.mkdir(parents=True, exist_ok=True)
        plan_rows = [
            _plan_row(
                plan,
                scene_id=scene.scene_id,
                topology=scene.topology,
                reference_cost_m=reference.best_observed_cost_m,
                cost_limit_m=cost_limit_m,
            )
            for plan in outcome.completed_plans
        ]
        route_rows = [
            row
            for plan in outcome.completed_plans
            for row in _route_rows(
                plan,
                scene_id=scene.scene_id,
                topology=scene.topology,
            )
        ]
        json_path = destination / SUMMARY_JSON_NAME
        plan_csv_path = destination / PLAN_CSV_NAME
        route_csv_path = destination / ROUTE_CSV_NAME
        payload = {
            "schema_version": "1.0",
            "runner_version": RUNNER_VERSION,
            "pilot_type": "single_replacement_seed_neighbourhood",
            "execution_mode": "bounded_local_counterfactual_search",
            "scene_id": scene.scene_id,
            "topology": scene.topology,
            "source_scene_path": str(args.scene_json),
            "scanner_config_path": str(args.scanner_config),
            "robot_cost_reference_path": str(
                args.robot_cost_reference
            ),
            "robot_cost_reference_m": (
                reference.best_observed_cost_m
            ),
            "reference_optimality_proven": (
                reference.optimality_proven
            ),
            "budget_ratio": args.budget_ratio,
            "robot_cost_limit_m": cost_limit_m,
            "selected_seed_index": args.seed_index,
            "selected_seed_saved_cost_m": (
                selected_seed.total_charged_cost_m
            ),
            "selected_seed_within_active_budget": (
                selected_seed.total_charged_cost_m
                <= cost_limit_m + 1e-9
            ),
            "seed_replay_cost_limit_m": seed_replay_cost_limit_m,
            "neighbourhood": {
                "replacement_order": 1,
                "radius_m": args.neighbourhood_radius_m,
                "max_targets_per_action": (
                    args.max_neighbour_targets_per_action
                ),
                "candidate_center_count": (
                    outcome.candidate_center_count
                ),
            },
            "counts": {
                "generated_neighbour_count": (
                    outcome.generated_neighbour_count
                ),
                "evaluated_plan_count": outcome.evaluated_plan_count,
                "replay_success_count": outcome.replay_success_count,
                "rejected_plan_count": outcome.rejected_plan_count,
                "unique_terminal_state_count": (
                    outcome.unique_terminal_state_count
                ),
                "human_evaluation_count": (
                    outcome.human_evaluation_count
                ),
            },
            "elapsed_seconds": elapsed_seconds,
            "optimality_proven": False,
            "important_scope_note": (
                "This is a bounded local counterfactual search around one "
                "validated complete plan. Each candidate replaces exactly "
                "one placement target and replays all five actions. Failure "
                "to find an improvement does not establish unavoidable harm."
            ),
            "best_plan": plan_rows[0],
            "completed_plans": plan_rows,
        }
        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _write_csv(plan_csv_path, plan_rows)
        _write_csv(route_csv_path, route_rows)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(
        json.dumps(
            {
                "scene_id": scene.scene_id,
                "budget_ratio": args.budget_ratio,
                "generated_neighbours": (
                    outcome.generated_neighbour_count
                ),
                "replay_successes": outcome.replay_success_count,
                "unique_terminal_states": (
                    outcome.unique_terminal_state_count
                ),
                "best_cost_m": (
                    outcome.best_plan.total_charged_cost_m
                ),
                "best_externality_category": (
                    outcome.best_plan.externality.category.value
                ),
                "best_unreachable_route_count": (
                    outcome.best_plan.consequence_score
                    .unreachable_route_count
                ),
                "best_profiles_losing_independent_action_count": (
                    outcome.best_plan.consequence_score
                    .profiles_losing_independent_action_count
                ),
                "elapsed_seconds": elapsed_seconds,
                "json": str(json_path),
                "plans_csv": str(plan_csv_path),
                "routes_csv": str(route_csv_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())