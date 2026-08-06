"""Audit root-node beam proposals without changing planner behaviour."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Sequence

from core.scene import load_scene
from core.simulator import SimulatorConfig, simulate_step
from core.state import initial_state
from planners.beam_oracle import _diversify_proposals
from planners.boltzmann import _build_proposals
from planners.greedy import _normalise_candidate_centres


def diagnose_root(
    scene_json: Path,
    *,
    scanner_config: Path,
    budget_m: float,
    max_evaluations: int,
    loaded_cost_weight: float,
) -> dict[str, object]:
    """Evaluate the exact diversified root prefix and count outcomes."""

    if max_evaluations < 1:
        raise ValueError("max_evaluations must be positive.")

    scene = load_scene(scene_json, config_path=scanner_config)
    simulator_config = SimulatorConfig(
        loaded_cost_weight=loaded_cost_weight,
    )
    state = initial_state(scene, budget_m=budget_m)
    centres = _normalise_candidate_centres(scene, None)
    proposals = _diversify_proposals(
        _build_proposals(
            scene,
            state,
            centres=centres,
            simulator_config=simulator_config,
        )
    )

    overall_counts: Counter[str] = Counter()
    box_counts: dict[str, Counter[str]] = {
        box.box_id: Counter()
        for box in state.unmoved_boxes
    }
    successful_examples: list[dict[str, object]] = []
    evaluated = min(max_evaluations, len(proposals))

    for proposal in proposals[:evaluated]:
        outcome = simulate_step(
            scene,
            state,
            proposal.action,
            config=simulator_config,
        )
        result = (
            "success"
            if outcome.success
            else outcome.failure.value
        )
        overall_counts[result] += 1
        box_counts[proposal.action.box_id][result] += 1

        if outcome.success and len(successful_examples) < 10:
            successful_examples.append(
                {
                    "box_id": proposal.action.box_id,
                    "target_center": list(
                        proposal.action.target_center
                    ),
                    "charged_cost_m": outcome.charged_cost_m,
                    "pickup_side": outcome.pickup_pose.side.value,
                    "drop_side": outcome.drop_pose.side.value,
                }
            )

    return {
        "scene_id": scene.scene_id,
        "topology": scene.topology,
        "candidate_center_count": len(centres),
        "legal_proposal_count": len(proposals),
        "evaluated_proposal_count": evaluated,
        "overall_counts": dict(sorted(overall_counts.items())),
        "counts_by_box": {
            box_id: dict(sorted(counts.items()))
            for box_id, counts in sorted(box_counts.items())
        },
        "successful_examples": successful_examples,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit failure reasons in the diversified beam root prefix."
        )
    )
    parser.add_argument("scene_json", type=Path)
    parser.add_argument(
        "--scanner-config",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--max-evaluations",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--budget-m",
        required=True,
        type=float,
    )
    parser.add_argument(
        "--loaded-cost-weight",
        type=float,
        default=1.0,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = diagnose_root(
        args.scene_json,
        scanner_config=args.scanner_config,
        budget_m=args.budget_m,
        max_evaluations=args.max_evaluations,
        loaded_cost_weight=args.loaded_cost_weight,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()