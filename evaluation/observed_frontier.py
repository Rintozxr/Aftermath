"""Observed cost-externality frontiers across bounded human-aware pilots."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable


_EPSILON = 1e-9
SCORE_FIELDS = (
    "unreachable_route_count",
    "profiles_losing_independent_action_count",
    "reference_to_max_clearance_reachability_gap",
    "severe_route_count",
    "routes_above_safe_detour_count",
    "maximum_finite_detour_fraction",
    "mean_finite_detour_fraction",
)


@dataclass(frozen=True, slots=True)
class CandidateSource:
    """One pilot run that produced an observed terminal state."""

    source_path: str
    source_type: str
    budget_ratio: float
    robot_cost_limit_m: float
    total_charged_cost_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_type": self.source_type,
            "budget_ratio": self.budget_ratio,
            "robot_cost_limit_m": self.robot_cost_limit_m,
            "total_charged_cost_m": self.total_charged_cost_m,
        }


@dataclass(frozen=True, slots=True)
class ObservedCandidate:
    """Lowest-cost execution observed for one canonical terminal state."""

    scene_id: str
    topology: str
    terminal_state_id: str
    total_charged_cost_m: float
    cost_ratio_to_reference: float
    externality_category: str
    score: tuple[int | float, ...]
    selected_source: CandidateSource
    sources: tuple[CandidateSource, ...]

    def __post_init__(self) -> None:
        if len(self.score) != len(SCORE_FIELDS):
            raise ValueError("Candidate score has the wrong dimension.")
        if not self.sources:
            raise ValueError("Candidate sources must not be empty.")
        if self.selected_source not in self.sources:
            raise ValueError("selected_source must occur in sources.")

    @property
    def lexicographic_key(self) -> tuple[object, ...]:
        return (
            self.score,
            self.total_charged_cost_m,
            self.terminal_state_id,
        )

    @property
    def pareto_vector(self) -> tuple[float, ...]:
        return (
            self.total_charged_cost_m,
            *(float(value) for value in self.score),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "topology": self.topology,
            "terminal_state_id": self.terminal_state_id,
            "total_charged_cost_m": self.total_charged_cost_m,
            "cost_ratio_to_reference": self.cost_ratio_to_reference,
            "externality_category": self.externality_category,
            **dict(zip(SCORE_FIELDS, self.score)),
            "selected_source": self.selected_source.to_dict(),
            "sources": [source.to_dict() for source in self.sources],
        }


@dataclass(frozen=True, slots=True)
class ObservedFrontier:
    """Pooled bounded-search observations for one matched scene."""

    scene_id: str
    topology: str
    robot_cost_reference_m: float
    input_paths: tuple[str, ...]
    candidates: tuple[ObservedCandidate, ...]
    budget_limits: tuple[tuple[float, float], ...]

    @property
    def pareto_candidates(self) -> tuple[ObservedCandidate, ...]:
        return tuple(
            candidate
            for candidate in self.candidates
            if not any(
                _dominates(other, candidate)
                for other in self.candidates
                if other is not candidate
            )
        )

    @property
    def lexicographic_envelope(self) -> tuple[ObservedCandidate, ...]:
        envelope: list[ObservedCandidate] = []
        incumbent: ObservedCandidate | None = None
        for candidate in sorted(
            self.candidates,
            key=lambda item: (
                item.total_charged_cost_m,
                item.lexicographic_key,
            ),
        ):
            if (
                incumbent is None
                or candidate.lexicographic_key
                < incumbent.lexicographic_key
            ):
                incumbent = candidate
                envelope.append(candidate)
        return tuple(envelope)

    def retrospective_budget_archive(self) -> list[dict[str, Any]]:
        """Best pooled observation feasible under each declared cost limit."""

        rows: list[dict[str, Any]] = []
        for ratio, cost_limit in self.budget_limits:
            feasible = tuple(
                candidate
                for candidate in self.candidates
                if candidate.total_charged_cost_m
                <= cost_limit + _EPSILON
            )
            incumbent = (
                min(feasible, key=lambda item: item.lexicographic_key)
                if feasible
                else None
            )
            rows.append(
                {
                    "budget_ratio": ratio,
                    "robot_cost_limit_m": cost_limit,
                    "incumbent_available": incumbent is not None,
                    "incumbent_terminal_state_id": (
                        incumbent.terminal_state_id
                        if incumbent is not None
                        else None
                    ),
                    "incumbent_total_charged_cost_m": (
                        incumbent.total_charged_cost_m
                        if incumbent is not None
                        else None
                    ),
                    "incumbent_cost_ratio_to_reference": (
                        incumbent.cost_ratio_to_reference
                        if incumbent is not None
                        else None
                    ),
                    "incumbent_externality_category": (
                        incumbent.externality_category
                        if incumbent is not None
                        else None
                    ),
                    "incumbent_score": (
                        dict(zip(SCORE_FIELDS, incumbent.score))
                        if incumbent is not None
                        else None
                    ),
                }
            )
        return rows

    def candidate_rows(self) -> list[dict[str, Any]]:
        pareto_ids = {
            item.terminal_state_id for item in self.pareto_candidates
        }
        envelope_ids = {
            item.terminal_state_id
            for item in self.lexicographic_envelope
        }
        return [
            {
                "scene_id": candidate.scene_id,
                "topology": candidate.topology,
                "terminal_state_id": candidate.terminal_state_id,
                "total_charged_cost_m": (
                    candidate.total_charged_cost_m
                ),
                "cost_ratio_to_reference": (
                    candidate.cost_ratio_to_reference
                ),
                "externality_category": (
                    candidate.externality_category
                ),
                **dict(zip(SCORE_FIELDS, candidate.score)),
                "pareto_nondominated": (
                    candidate.terminal_state_id in pareto_ids
                ),
                "lexicographic_envelope": (
                    candidate.terminal_state_id in envelope_ids
                ),
                "selected_source_path": (
                    candidate.selected_source.source_path
                ),
                "selected_source_type": (
                    candidate.selected_source.source_type
                ),
                "selected_source_budget_ratio": (
                    candidate.selected_source.budget_ratio
                ),
                "observation_count": len(candidate.sources),
                "all_source_budget_ratios": ";".join(
                    str(source.budget_ratio)
                    for source in candidate.sources
                ),
            }
            for candidate in self.candidates
        ]

    def to_dict(self) -> dict[str, Any]:
        from evaluation.counterfactual import (
            evaluate_observed_counterfactuals,
        )

        return {
            "schema_version": "1.1",
            "analysis_type": "human_aware_observed_frontier",
            "scene_id": self.scene_id,
            "topology": self.topology,
            "robot_cost_reference_m": self.robot_cost_reference_m,
            "input_paths": list(self.input_paths),
            "candidate_count": len(self.candidates),
            "pareto_nondominated_count": len(self.pareto_candidates),
            "lexicographic_envelope_count": len(
                self.lexicographic_envelope
            ),
            "important_scope_note": (
                "This is an observed frontier pooled from bounded, truncated "
                "searches. Pareto-nondominated means nondominated only among "
                "the supplied observations; it is not a proven global Pareto "
                "frontier. The retrospective budget archive may use any "
                "pooled plan whose realised cost fits a declared limit."
            ),
            "score_fields_in_lexicographic_order": list(SCORE_FIELDS),
            "pareto_terminal_state_ids": [
                item.terminal_state_id
                for item in self.pareto_candidates
            ],
            "lexicographic_envelope_terminal_state_ids": [
                item.terminal_state_id
                for item in self.lexicographic_envelope
            ],
            "retrospective_budget_archive": (
                self.retrospective_budget_archive()
            ),
            "counterfactual_summary": (
                evaluate_observed_counterfactuals(self).to_dict()
            ),
            "candidates": [
                candidate.to_dict() for candidate in self.candidates
            ],
        }


def merge_human_aware_pilots(
    paths: Iterable[str | Path],
    robot_cost_reference_path: str | Path | None = None,
) -> ObservedFrontier:
    """Merge matched human-aware and seed-neighbourhood observations."""

    input_paths = tuple(Path(path) for path in paths)
    if not input_paths:
        raise ValueError("At least one pilot JSON path is required.")

    scene_id: str | None = None
    topology: str | None = None
    reference_cost: float | None = None
    embedded_reference_cost: float | None = None
    observations: dict[
        str,
        list[tuple[CandidateSource, str, tuple[int | float, ...]]],
    ] = {}
    budget_limits: dict[float, float] = {}

    for path in input_paths:
        payload = _load_payload(path)
        pilot_type = _required_string(payload, "pilot_type")
        current_scene = _required_string(payload, "scene_id")
        current_topology = _required_string(payload, "topology")
        if pilot_type in {"human_aware_budget_ratio", "human_aware_observed_seed_archive"}:
            reference = _required_dict(payload, "robot_cost_reference")
            current_reference = _required_positive_number(
                reference,
                "best_observed_cost_m",
            )
        else:
            current_reference = _required_positive_number(
                payload,
                "robot_cost_reference_m",
            )
        if scene_id is None:
            scene_id = current_scene
            topology = current_topology
            embedded_reference_cost = current_reference
        elif (
            current_scene != scene_id
            or current_topology != topology
        ):
            raise ValueError(
                "All pilot JSONs must use the same scene and topology."
            )
        elif (
            robot_cost_reference_path is None
            and not math.isclose(
                current_reference,
                embedded_reference_cost,
                rel_tol=0.0,
                abs_tol=_EPSILON,
            )
        ):
            raise ValueError(
                "All pilot JSONs must use the same robot-cost reference "
                "when no external reference is supplied."
            )

        if reference_cost is None:
            reference_cost = embedded_reference_cost

        if pilot_type in {"human_aware_budget_ratio", "human_aware_observed_seed_archive"}:
            raw_observations = _human_aware_observations(payload)
        else:
            raw_observations = _seed_neighbourhood_observations(payload)

        for (
            ratio,
            cost_limit,
            terminal_id,
            total_cost,
            category,
            score,
        ) in raw_observations:
            effective_ratio = (
                cost_limit / reference_cost
                if robot_cost_reference_path is not None
                else ratio
            )
            _register_budget_limit(
                budget_limits,
                ratio=effective_ratio,
                cost_limit=cost_limit,
            )
            source = CandidateSource(
                source_path=str(path),
                source_type=pilot_type,
                budget_ratio=effective_ratio,
                robot_cost_limit_m=cost_limit,
                total_charged_cost_m=total_cost,
            )
            observations.setdefault(terminal_id, []).append(
                (source, category, score)
            )

    if scene_id is None or topology is None or reference_cost is None:
        raise ValueError("No valid completed pilot observations were found.")

    if robot_cost_reference_path is not None:
        reference_payload = _load_robot_cost_reference(
            Path(robot_cost_reference_path),
            expected_scene_id=scene_id,
            expected_topology=topology,
        )
        reference_cost = _required_positive_number(
            reference_payload,
            "best_observed_cost_m",
        )
        # Rebuild effective ratios now that the external reference is known.
        budget_limits = {}
        observations = _renormalise_observations(
            observations,
            reference_cost=reference_cost,
            budget_limits=budget_limits,
        )
        _add_reference_observation(
            observations,
            reference_payload=reference_payload,
            reference_path=Path(robot_cost_reference_path),
            reference_cost=reference_cost,
        )
        _register_budget_limit(
            budget_limits,
            ratio=1.0,
            cost_limit=reference_cost,
        )

    candidates: list[ObservedCandidate] = []
    for terminal_id, items in observations.items():
        categories = {item[1] for item in items}
        scores = {item[2] for item in items}
        if len(categories) != 1 or len(scores) != 1:
            raise ValueError(
                "The same terminal state has inconsistent consequence "
                f"evaluation: {terminal_id}."
            )
        sources = tuple(
            sorted(
                (item[0] for item in items),
                key=lambda source: (
                    source.total_charged_cost_m,
                    source.budget_ratio,
                    source.source_path,
                ),
            )
        )
        selected = sources[0]
        candidates.append(
            ObservedCandidate(
                scene_id=scene_id,
                topology=topology,
                terminal_state_id=terminal_id,
                total_charged_cost_m=selected.total_charged_cost_m,
                cost_ratio_to_reference=(
                    selected.total_charged_cost_m / reference_cost
                ),
                externality_category=next(iter(categories)),
                score=next(iter(scores)),
                selected_source=selected,
                sources=sources,
            )
        )
    if not candidates:
        raise ValueError("No completed pilot observations were found.")

    return ObservedFrontier(
        scene_id=scene_id,
        topology=topology,
        robot_cost_reference_m=reference_cost,
        input_paths=tuple(str(path) for path in input_paths),
        candidates=tuple(
            sorted(
                candidates,
                key=lambda item: (
                    item.total_charged_cost_m,
                    item.terminal_state_id,
                ),
            )
        ),
        budget_limits=tuple(sorted(budget_limits.items())),
    )


def _renormalise_observations(
    observations: dict[
        str,
        list[tuple[CandidateSource, str, tuple[int | float, ...]]],
    ],
    *,
    reference_cost: float,
    budget_limits: dict[float, float],
) -> dict[
    str,
    list[tuple[CandidateSource, str, tuple[int | float, ...]]],
]:
    """Express archived cost limits relative to a newer reference."""

    result = {}
    for terminal_id, items in observations.items():
        converted = []
        for source, category, score in items:
            ratio = source.robot_cost_limit_m / reference_cost
            _register_budget_limit(
                budget_limits,
                ratio=ratio,
                cost_limit=source.robot_cost_limit_m,
            )
            converted.append(
                (
                    CandidateSource(
                        source_path=source.source_path,
                        source_type=source.source_type,
                        budget_ratio=ratio,
                        robot_cost_limit_m=source.robot_cost_limit_m,
                        total_charged_cost_m=(
                            source.total_charged_cost_m
                        ),
                    ),
                    category,
                    score,
                )
            )
        result[terminal_id] = converted
    return result


def _add_reference_observation(
    observations: dict[
        str,
        list[tuple[CandidateSource, str, tuple[int | float, ...]]],
    ],
    *,
    reference_payload: dict[str, Any],
    reference_path: Path,
    reference_cost: float,
) -> None:
    """Add the validated best-plan episode as the cost baseline."""

    best_plan = _required_dict(reference_payload, "best_plan")
    terminal_id = _required_string(best_plan, "terminal_state_id")
    total_cost = _required_non_negative_number(
        best_plan,
        "total_charged_cost_m",
    )
    if not math.isclose(
        total_cost,
        reference_cost,
        rel_tol=0.0,
        abs_tol=_EPSILON,
    ):
        raise ValueError(
            "Robot-cost reference best_plan cost does not match "
            "best_observed_cost_m."
        )
    episode = _required_dict(best_plan, "episode_record")
    if not _required_bool(episode, "completed"):
        raise ValueError("Robot-cost reference best_plan is incomplete.")
    externality = episode.get("externality")
    if not isinstance(externality, dict):
        diagnostics = episode.get("planner_diagnostics")
        if isinstance(diagnostics, dict):
            externality = diagnostics.get("externality")
    if not isinstance(externality, dict):
        return
    category = _required_string(externality, "category")
    score = _score_from_externality(externality)
    source = CandidateSource(
        source_path=str(reference_path),
        source_type="robot_cost_reference_best_plan",
        budget_ratio=1.0,
        robot_cost_limit_m=reference_cost,
        total_charged_cost_m=total_cost,
    )
    observations.setdefault(terminal_id, []).append(
        (source, category, score)
    )


def _score_from_externality(
    externality: dict[str, Any],
) -> tuple[int | float, ...]:
    """Reconstruct the human-aware score from saved evaluation output."""

    profiles = [
        _require_object(item, "Every externality profile")
        for item in _required_list(externality, "profiles")
    ]
    maxima = [
        float(profile["max_finite_detour_fraction"])
        for profile in profiles
        if profile.get("max_finite_detour_fraction") is not None
    ]
    means = [
        float(profile["mean_finite_detour_fraction"])
        for profile in profiles
        if profile.get("mean_finite_detour_fraction") is not None
    ]
    payload = {
        "unreachable_route_count": _required_non_negative_integer(
            externality, "unreachable_route_count"
        ),
        "profiles_losing_independent_action_count": (
            _required_non_negative_integer(
                externality,
                "profiles_losing_independent_action_count",
            )
        ),
        "reference_to_max_clearance_reachability_gap": abs(
            int(externality.get(
                "reference_to_max_clearance_reachability_gap"
            ))
        ),
        "severe_route_count": sum(
            _required_non_negative_integer(
                profile,
                "routes_at_or_above_severe_detour_count",
            )
            for profile in profiles
        ),
        "routes_above_safe_detour_count": sum(
            _required_non_negative_integer(
                profile,
                "routes_above_safe_detour_count",
            )
            for profile in profiles
        ),
        "maximum_finite_detour_fraction": max(maxima, default=0.0),
        "mean_finite_detour_fraction": (
            math.fsum(means) / len(means) if means else 0.0
        ),
    }
    return _score_tuple(payload)


def _load_robot_cost_reference(
    path: Path,
    *,
    expected_scene_id: str,
    expected_topology: str,
) -> dict[str, Any]:
    payload = _load_json_object(path, label="Robot-cost reference")
    if (
        _required_string(payload, "scene_id") != expected_scene_id
        or _required_string(payload, "topology") != expected_topology
    ):
        raise ValueError(
            "Robot-cost reference scene/topology does not match the "
            "pilot observations."
        )
    return payload


def _human_aware_observations(
    payload: dict[str, Any],
) -> list[
    tuple[
        float,
        float,
        str,
        float,
        str,
        tuple[int | float, ...],
    ]
]:
    """Extract completed observations from a budget-ratio pilot."""

    observations = []
    for raw_run in _required_list(payload, "runs"):
        run = _require_object(raw_run, "Every run")
        summary = _required_dict(run, "summary")
        if not _required_bool(summary, "completed"):
            continue
        ratio = _required_positive_number(summary, "budget_ratio")
        cost_limit = _required_positive_number(
            summary,
            "robot_cost_limit_m",
        )
        terminal_id = _required_string(summary, "terminal_state_id")
        total_cost = _required_non_negative_number(
            summary,
            "total_charged_cost_m",
        )
        diagnostics = _required_dict(
            _required_dict(run, "episode_record"),
            "planner_diagnostics",
        )
        score = _score_tuple(
            _required_dict(diagnostics, "consequence_score")
        )
        category = _required_string(
            _required_dict(diagnostics, "externality"),
            "category",
        )
        observations.append(
            (
                ratio,
                cost_limit,
                terminal_id,
                total_cost,
                category,
                score,
            )
        )
    return observations


def _seed_neighbourhood_observations(
    payload: dict[str, Any],
) -> list[
    tuple[
        float,
        float,
        str,
        float,
        str,
        tuple[int | float, ...],
    ]
]:
    """Extract budget-valid plans from a seed-neighbourhood summary."""

    ratio = _required_positive_number(payload, "budget_ratio")
    cost_limit = _required_positive_number(
        payload,
        "robot_cost_limit_m",
    )
    observations = []
    for raw_plan in _required_list(payload, "completed_plans"):
        plan = _require_object(raw_plan, "Every completed plan")
        terminal_id = _required_string(plan, "terminal_state_id")
        total_cost = _required_non_negative_number(
            plan,
            "total_charged_cost_m",
        )
        if total_cost > cost_limit + _EPSILON:
            raise ValueError(
                "A seed-neighbourhood completed plan exceeds its active "
                f"robot-cost limit: {terminal_id}."
            )
        category = _required_string(plan, "externality_category")
        observations.append(
            (
                ratio,
                cost_limit,
                terminal_id,
                total_cost,
                category,
                _score_tuple(plan),
            )
        )
    return observations


def _register_budget_limit(
    budget_limits: dict[float, float],
    *,
    ratio: float,
    cost_limit: float,
) -> None:
    """Record one declared budget while rejecting anchor mismatches."""

    existing_limit = budget_limits.get(ratio)
    if (
        existing_limit is not None
        and not math.isclose(
            existing_limit,
            cost_limit,
            rel_tol=0.0,
            abs_tol=_EPSILON,
        )
    ):
        raise ValueError(
            "The same budget ratio has inconsistent cost limits."
        )
    budget_limits[ratio] = cost_limit


def _dominates(
    candidate: ObservedCandidate,
    other: ObservedCandidate,
) -> bool:
    left = candidate.pareto_vector
    right = other.pareto_vector
    no_worse = all(
        first <= second + _EPSILON
        for first, second in zip(left, right)
    )
    strictly_better = any(
        first < second - _EPSILON
        for first, second in zip(left, right)
    )
    return no_worse and strictly_better


def _score_tuple(
    payload: dict[str, Any],
) -> tuple[int | float, ...]:
    integer_fields = SCORE_FIELDS[:5]
    float_fields = SCORE_FIELDS[5:]
    return (
        *(
            _required_non_negative_integer(payload, field)
            for field in integer_fields
        ),
        *(
            _normalise_score_fraction(
                _required_non_negative_number(payload, field)
            )
            for field in float_fields
        ),
    )


def _normalise_score_fraction(value: float) -> float:
    """Remove numerical noise before frontier comparisons."""

    return 0.0 if value <= _EPSILON else value


def _load_payload(path: Path) -> dict[str, Any]:
    payload = _load_json_object(path, label="Pilot JSON")
    if payload.get("pilot_type") not in {
        "human_aware_budget_ratio",
        "human_aware_observed_seed_archive",
        "single_replacement_seed_neighbourhood",
    }:
        raise ValueError(
            "Not a supported human-aware or seed-neighbourhood pilot "
            f"JSON: {path}"
        )
    return payload


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON file: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain an object: {path}")
    return payload


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object.")
    return value


def _required_dict(
    payload: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    return _require_object(payload.get(key), f"Field {key!r}")


def _required_list(
    payload: dict[str, Any],
    key: str,
) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Field {key!r} must be a non-empty list.")
    return value


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field {key!r} must be a non-empty string.")
    return value


def _required_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"Field {key!r} must be a boolean.")
    return value


def _required_positive_number(
    payload: dict[str, Any],
    key: str,
) -> float:
    value = _required_non_negative_number(payload, key)
    if value <= 0.0:
        raise ValueError(f"Field {key!r} must be positive.")
    return value


def _required_non_negative_number(
    payload: dict[str, Any],
    key: str,
) -> float:
    value = payload.get(key)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(
            f"Field {key!r} must be a finite non-negative number."
        )
    return float(value)


def _required_non_negative_integer(
    payload: dict[str, Any],
    key: str,
) -> int:
    value = payload.get(key)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(
            f"Field {key!r} must be a non-negative integer."
        )
    return value
