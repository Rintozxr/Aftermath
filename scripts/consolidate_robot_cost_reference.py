"""Consolidate the lowest observed robot cost across validated searches.

This script does not claim global optimality. It combines a bounded beam-search
reference with completed episodes from one or more human-aware pilot outputs and
records the cheapest validated complete plan observed so far.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_EXPECTED_BOX_COUNT = 5
CONSOLIDATION_VERSION = "1.3-baseline-episodes"


@dataclass(frozen=True, slots=True)
class ObservedPlan:
    """One validated complete plan eligible for the observed reference."""

    source_path: str
    source_type: str
    total_charged_cost_m: float
    terminal_state_id: str
    episode_record: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_type": self.source_type,
            "total_charged_cost_m": self.total_charged_cost_m,
            "terminal_state_id": self.terminal_state_id,
            "episode_record": self.episode_record,
        }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Input JSON not found: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _finite_number(value: Any, field: str, path: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric in {path}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite in {path}.")
    return result


def _non_empty_string(value: Any, field: str, path: Path) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string in {path}.")
    return value


def _validate_episode(
    episode: Any,
    *,
    path: Path,
    scene_id: str,
    topology: str,
) -> dict[str, Any]:
    if not isinstance(episode, dict):
        raise ValueError(f"episode_record must be an object in {path}.")
    if episode.get("scene_id") != scene_id:
        raise ValueError(f"Episode scene_id mismatch in {path}.")
    if episode.get("topology") != topology:
        raise ValueError(f"Episode topology mismatch in {path}.")
    if episode.get("completed") is not True:
        raise ValueError(f"Episode is not complete in {path}.")
    if episode.get("failure") is not None:
        raise ValueError(f"Completed episode has a failure in {path}.")
    if episode.get("completed_step_count") != _EXPECTED_BOX_COUNT:
        raise ValueError(
            f"Episode must complete {_EXPECTED_BOX_COUNT} steps in {path}."
        )
    placed_centres = episode.get("placed_centres")
    if not isinstance(placed_centres, list) or len(placed_centres) != 5:
        raise ValueError(f"Episode must contain five placed centres in {path}.")
    steps = episode.get("steps")
    if not isinstance(steps, list) or len(steps) != _EXPECTED_BOX_COUNT:
        raise ValueError(f"Episode must contain five executed steps in {path}.")
    cost = _finite_number(
        episode.get("total_charged_cost_m"), "total_charged_cost_m", path
    )
    if cost < 0.0:
        raise ValueError(f"total_charged_cost_m must be non-negative in {path}.")
    _non_empty_string(episode.get("terminal_state_id"), "terminal_state_id", path)
    return episode


def _beam_metadata(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    if payload.get("pilot_type") != "beam_width_convergence":
        raise ValueError(f"Not a beam_width_convergence output: {path}")
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Missing beam config object in {path}.")
    return {
        "scene_id": _non_empty_string(payload.get("scene_id"), "scene_id", path),
        "topology": _non_empty_string(payload.get("topology"), "topology", path),
        "loaded_cost_weight": _finite_number(
            config.get("loaded_cost_weight"), "loaded_cost_weight", path
        ),
        "candidate_space_restricted": payload.get("candidate_space_restricted"),
        "candidate_center_count": payload.get("candidate_center_count"),
        "beam_best_observed_cost_m": _finite_number(
            payload.get("best_observed_cost_m"), "best_observed_cost_m", path
        ),
        "beam_search_truncated": True,
        "beam_optimality_proven": False,
    }


def _matching_episode_from_beam(
    payload: dict[str, Any],
    path: Path,
    metadata: dict[str, Any],
) -> ObservedPlan:
    target_cost = metadata["beam_best_observed_cost_m"]
    matches: list[ObservedPlan] = []
    for run in payload.get("runs", []):
        if not isinstance(run, dict):
            continue
        episode = run.get("episode_record")
        if episode is None:
            continue
        if isinstance(episode, dict) and episode.get("completed") is not True:
            continue
        episode = _validate_episode(
            episode,
            path=path,
            scene_id=metadata["scene_id"],
            topology=metadata["topology"],
        )
        cost = _finite_number(
            episode.get("total_charged_cost_m"), "total_charged_cost_m", path
        )
        if math.isclose(cost, target_cost, rel_tol=0.0, abs_tol=1e-9):
            matches.append(
                ObservedPlan(
                    source_path=str(path),
                    source_type="beam_width_convergence",
                    total_charged_cost_m=cost,
                    terminal_state_id=episode["terminal_state_id"],
                    episode_record=episode,
                )
            )
    if not matches:
        raise ValueError(
            "Beam reference does not contain a completed episode_record "
            f"matching best_observed_cost_m: {path}"
        )
    return min(matches, key=lambda plan: (plan.total_charged_cost_m, plan.terminal_state_id))


def _human_aware_plans(
    path: Path,
    expected: dict[str, Any],
) -> list[ObservedPlan]:
    payload = _read_json(path)
    if payload.get("pilot_type") != "human_aware_budget_ratio":
        raise ValueError(f"Not a human_aware_budget_ratio output: {path}")
    if payload.get("scene_id") != expected["scene_id"]:
        raise ValueError(f"Human-aware scene_id mismatch in {path}.")
    if payload.get("topology") != expected["topology"]:
        raise ValueError(f"Human-aware topology mismatch in {path}.")
    reference = payload.get("robot_cost_reference")
    if not isinstance(reference, dict):
        raise ValueError(f"Missing robot_cost_reference in {path}.")
    checks = {
        "loaded_cost_weight": expected["loaded_cost_weight"],
        "candidate_space_restricted": expected["candidate_space_restricted"],
        "candidate_center_count": expected["candidate_center_count"],
    }
    for field, expected_value in checks.items():
        if reference.get(field) != expected_value:
            raise ValueError(f"{field} mismatch in {path}.")

    plans: list[ObservedPlan] = []
    runs = payload.get("runs")
    if not isinstance(runs, list):
        raise ValueError(f"Human-aware runs must be a list in {path}.")
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError(f"Human-aware run must be an object in {path}.")
        episode = run.get("episode_record")
        if not isinstance(episode, dict) or episode.get("completed") is not True:
            continue
        episode = _validate_episode(
            episode,
            path=path,
            scene_id=expected["scene_id"],
            topology=expected["topology"],
        )
        cost = _finite_number(
            episode.get("total_charged_cost_m"), "total_charged_cost_m", path
        )
        plans.append(
            ObservedPlan(
                source_path=str(path),
                source_type="human_aware_budget_ratio",
                total_charged_cost_m=cost,
                terminal_state_id=episode["terminal_state_id"],
                episode_record=episode,
            )
        )
    return plans


def _seed_neighbourhood_plans(
    path: Path,
    expected: dict[str, Any],
) -> list[ObservedPlan]:
    """Load simulator-replayed plans from a local neighbourhood pilot."""

    payload = _read_json(path)
    if payload.get("pilot_type") != "single_replacement_seed_neighbourhood":
        raise ValueError(
            f"Not a single_replacement_seed_neighbourhood output: {path}"
        )
    if payload.get("execution_mode") != (
        "bounded_local_counterfactual_search"
    ):
        raise ValueError(f"Unexpected neighbourhood execution mode in {path}.")
    if payload.get("scene_id") != expected["scene_id"]:
        raise ValueError(f"Seed-neighbourhood scene_id mismatch in {path}.")
    if payload.get("topology") != expected["topology"]:
        raise ValueError(f"Seed-neighbourhood topology mismatch in {path}.")
    if payload.get("optimality_proven") is not False:
        raise ValueError(
            f"Seed-neighbourhood output must not claim optimality: {path}"
        )
    neighbourhood = payload.get("neighbourhood")
    if not isinstance(neighbourhood, dict):
        raise ValueError(f"Missing neighbourhood metadata in {path}.")
    if neighbourhood.get("candidate_center_count") != expected[
        "candidate_center_count"
    ]:
        raise ValueError(f"candidate_center_count mismatch in {path}.")
    if expected["candidate_space_restricted"] is not False:
        raise ValueError(
            "Seed-neighbourhood outputs currently require the unrestricted "
            f"candidate lattice: {path}"
        )

    raw_plans = payload.get("completed_plans")
    if not isinstance(raw_plans, list) or not raw_plans:
        raise ValueError(
            f"Seed-neighbourhood completed_plans must be non-empty in {path}."
        )
    plans: list[ObservedPlan] = []
    for index, raw_plan in enumerate(raw_plans, start=1):
        if not isinstance(raw_plan, dict):
            raise ValueError(
                f"Seed-neighbourhood plan {index} must be an object in {path}."
            )
        cost = _finite_number(
            raw_plan.get("total_charged_cost_m"),
            f"completed_plans[{index}].total_charged_cost_m",
            path,
        )
        terminal_state_id = _non_empty_string(
            raw_plan.get("terminal_state_id"),
            f"completed_plans[{index}].terminal_state_id",
            path,
        )
        raw_actions = raw_plan.get("actions_json")
        if not isinstance(raw_actions, str):
            raise ValueError(
                f"completed_plans[{index}].actions_json must be a string "
                f"in {path}."
            )
        try:
            actions = json.loads(raw_actions)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid actions_json for plan {index} in {path}: {error}"
            ) from error
        if not isinstance(actions, list) or len(actions) != _EXPECTED_BOX_COUNT:
            raise ValueError(
                f"Plan {index} must contain five actions in {path}."
            )

        steps: list[dict[str, Any]] = []
        placed_centres: list[list[float]] = []
        box_ids: set[str] = set()
        for action_index, action in enumerate(actions, start=1):
            if not isinstance(action, dict):
                raise ValueError(
                    f"Plan {index} action {action_index} must be an object "
                    f"in {path}."
                )
            box_id = _non_empty_string(
                action.get("box_id"),
                f"plan {index} action {action_index} box_id",
                path,
            )
            target = action.get("target_center")
            if (
                not isinstance(target, list)
                or len(target) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in target
                )
            ):
                raise ValueError(
                    f"Plan {index} action {action_index} has an invalid "
                    f"target_center in {path}."
                )
            centre = [float(target[0]), float(target[1])]
            box_ids.add(box_id)
            placed_centres.append(centre)
            steps.append(
                {
                    "step_number": action_index,
                    "box_id": box_id,
                    "target_center": centre,
                }
            )
        if len(box_ids) != _EXPECTED_BOX_COUNT:
            raise ValueError(
                f"Plan {index} must move five distinct boxes in {path}."
            )

        episode = {
            "schema_version": "1.0-neighbourhood-adapter",
            "scene_id": expected["scene_id"],
            "topology": expected["topology"],
            "planner": "seed_neighbourhood_replay",
            "completed": True,
            "failure": None,
            "total_charged_cost_m": cost,
            "completed_step_count": _EXPECTED_BOX_COUNT,
            "terminal_state_id": terminal_state_id,
            "placed_centres": placed_centres,
            "steps": steps,
        }
        episode = _validate_episode(
            episode,
            path=path,
            scene_id=expected["scene_id"],
            topology=expected["topology"],
        )
        plans.append(
            ObservedPlan(
                source_path=str(path),
                source_type="single_replacement_seed_neighbourhood",
                total_charged_cost_m=cost,
                terminal_state_id=terminal_state_id,
                episode_record=episode,
            )
        )
    return plans


def _baseline_episode_plans(
    path: Path,
    expected: dict[str, Any],
) -> list[ObservedPlan]:
    """Load completed simulator-executed episodes from a baseline batch."""

    payload = _read_json(path)
    batch_config = payload.get("batch_config")
    if not isinstance(batch_config, dict):
        raise ValueError(f"Missing baseline batch_config object in {path}.")
    loaded_cost_weight = _finite_number(
        batch_config.get("loaded_cost_weight"),
        "batch_config.loaded_cost_weight",
        path,
    )
    if not math.isclose(
        loaded_cost_weight,
        expected["loaded_cost_weight"],
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(f"loaded_cost_weight mismatch in {path}.")

    raw_episodes = payload.get("episodes")
    if not isinstance(raw_episodes, list):
        raise ValueError(f"Baseline episodes must be a list in {path}.")

    plans: list[ObservedPlan] = []
    for index, raw_episode in enumerate(raw_episodes, start=1):
        if not isinstance(raw_episode, dict):
            raise ValueError(
                f"Baseline episode {index} must be an object in {path}."
            )
        if raw_episode.get("completed") is not True:
            continue
        episode = _validate_episode(
            raw_episode,
            path=path,
            scene_id=expected["scene_id"],
            topology=expected["topology"],
        )
        cost = _finite_number(
            episode.get("total_charged_cost_m"),
            f"episodes[{index}].total_charged_cost_m",
            path,
        )
        plans.append(
            ObservedPlan(
                source_path=str(path),
                source_type="baseline_batch_episode",
                total_charged_cost_m=cost,
                terminal_state_id=episode["terminal_state_id"],
                episode_record=episode,
            )
        )
    return plans


def consolidate_reference(
    beam_reference_path: str | Path,
    human_aware_paths: list[str | Path],
    seed_neighbourhood_paths: list[str | Path] | None = None,
    baseline_episode_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Return a validated, provenance-preserving observed-cost reference."""

    beam_path = Path(beam_reference_path)
    beam_payload = _read_json(beam_path)
    metadata = _beam_metadata(beam_payload, beam_path)
    plans = [_matching_episode_from_beam(beam_payload, beam_path, metadata)]
    for human_path in human_aware_paths:
        plans.extend(_human_aware_plans(Path(human_path), metadata))
    active_neighbourhood_paths = seed_neighbourhood_paths or []
    for neighbourhood_path in active_neighbourhood_paths:
        plans.extend(
            _seed_neighbourhood_plans(
                Path(neighbourhood_path),
                metadata,
            )
        )
    active_baseline_paths = baseline_episode_paths or []
    for baseline_path in active_baseline_paths:
        plans.extend(
            _baseline_episode_plans(
                Path(baseline_path),
                metadata,
            )
        )
    if not plans:
        raise ValueError("No validated complete plan was found.")

    unique: dict[str, ObservedPlan] = {}
    for plan in plans:
        incumbent = unique.get(plan.terminal_state_id)
        if (
            incumbent is None
            or plan.total_charged_cost_m
            < incumbent.total_charged_cost_m - 1e-9
        ):
            unique[plan.terminal_state_id] = plan
    ordered = sorted(
        unique.values(),
        key=lambda plan: (plan.total_charged_cost_m, plan.terminal_state_id),
    )
    best = ordered[0]
    return {
        "schema_version": "1.0",
        "consolidation_version": CONSOLIDATION_VERSION,
        "reference_type": "observed_complete_plan_robot_cost",
        "scene_id": metadata["scene_id"],
        "topology": metadata["topology"],
        "best_observed_cost_m": best.total_charged_cost_m,
        "loaded_cost_weight": metadata["loaded_cost_weight"],
        "candidate_space_restricted": metadata["candidate_space_restricted"],
        "candidate_center_count": metadata["candidate_center_count"],
        "search_truncated": True,
        "optimality_proven": False,
        "best_plan": best.to_dict(),
        "observed_plan_count": len(ordered),
        "observed_plans": [plan.to_dict() for plan in ordered],
        "source_beam_reference": str(beam_path),
        "source_human_aware_outputs": [str(Path(path)) for path in human_aware_paths],
        "source_seed_neighbourhood_outputs": [
            str(Path(path)) for path in active_neighbourhood_paths
        ],
        "source_baseline_episode_outputs": [
            str(Path(path)) for path in active_baseline_paths
        ],
        "important_scope_note": (
            "This is the lowest robot cost observed across validated complete "
            "plans from bounded searches. It is an empirical upper bound on the "
            "unknown global minimum, not a proof of optimality."
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consolidate the lowest validated complete-plan robot cost."
    )
    parser.add_argument("--beam-reference", required=True)
    parser.add_argument(
        "--human-aware",
        nargs="*",
        default=(),
        help=(
            "Optional human-aware pilot JSON outputs. Omit this argument "
            "when only a validated beam plan is available."
        ),
    )
    parser.add_argument(
        "--seed-neighbourhood",
        nargs="*",
        default=(),
        help=(
            "Optional seed_neighbourhood_summary.json outputs containing "
            "simulator-replayed complete plans."
        ),
    )
    parser.add_argument(
        "--baseline-episodes",
        nargs="*",
        default=(),
        help=(
            "Optional baseline episodes.json outputs containing completed "
            "simulator-executed episodes."
        ),
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = consolidate_reference(
        args.beam_reference,
        args.human_aware,
        args.seed_neighbourhood,
        args.baseline_episodes,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "scene_id": result["scene_id"],
                "best_observed_cost_m": result["best_observed_cost_m"],
                "observed_plan_count": result["observed_plan_count"],
                "best_source_type": result["best_plan"]["source_type"],
                "output": str(output_path),
                "optimality_proven": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
