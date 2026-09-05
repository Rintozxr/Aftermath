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
    budget_ratio: float
    robot_cost_limit_m: float
    total_charged_cost_m: float
    source_role: str = "legacy_run"
    declared_budget_ratio: float | None = None
    embedded_robot_cost_reference_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "budget_ratio": self.budget_ratio,
            "robot_cost_limit_m": self.robot_cost_limit_m,
            "total_charged_cost_m": self.total_charged_cost_m,
            "source_role": self.source_role,
            "declared_budget_ratio": self.declared_budget_ratio,
            "embedded_robot_cost_reference_m": (
                self.embedded_robot_cost_reference_m
            ),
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
    robot_cost_reference_path: str | None = None
    baseline_terminal_state_id: str | None = None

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
                "selected_source_budget_ratio": (
                    candidate.selected_source.budget_ratio
                ),
                "observation_count": len(candidate.sources),
                "all_source_budget_ratios": ";".join(
                    str(source.budget_ratio)
                    for source in candidate.sources
                ),
                "all_source_roles": ";".join(
                    source.source_role for source in candidate.sources
                ),
                "all_source_declared_budget_ratios": ";".join(
                    str(source.declared_budget_ratio)
                    for source in candidate.sources
                ),
                "all_source_embedded_reference_costs_m": ";".join(
                    str(source.embedded_robot_cost_reference_m)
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
            "schema_version": "1.3",
            "analysis_type": "human_aware_observed_frontier",
            "scene_id": self.scene_id,
            "topology": self.topology,
            "robot_cost_reference_m": self.robot_cost_reference_m,
            "robot_cost_reference_path": self.robot_cost_reference_path,
            "baseline_terminal_state_id": self.baseline_terminal_state_id,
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
    *,
    robot_cost_reference_path: str | Path | None = None,
) -> ObservedFrontier:
    """Merge completed raw outcomes from matched human-aware pilot JSONs."""

    override_reference: dict[str, Any] | None = None
    if robot_cost_reference_path is not None:
        reference_path = Path(robot_cost_reference_path)
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"Robot-cost reference does not exist: {reference_path}"
            )
        override_reference = _load_robot_cost_reference(reference_path)

    input_paths = tuple(Path(path) for path in paths)
    if not input_paths:
        raise ValueError("At least one pilot JSON path is required.")

    scene_id: str | None = None
    topology: str | None = None
    reference_cost: float | None = None
    baseline_terminal_state_id: str | None = None
    observations: dict[
        str,
        list[tuple[CandidateSource, str, tuple[int | float, ...]]],
    ] = {}
    budget_limits_by_cost: dict[float, float] = {}

    for path in input_paths:
        payload = _load_payload(path)
        is_seed_archive = (
            payload["pilot_type"] == "human_aware_observed_seed_archive"
        )
        current_scene = _required_string(payload, "scene_id")
        current_topology = _required_string(payload, "topology")
        reference = _required_dict(payload, "robot_cost_reference")
        current_reference = _required_positive_number(
            reference,
            "best_observed_cost_m",
        )
        if override_reference is not None:
            override_scene = _required_string(
                override_reference,
                "scene_id",
            )
            if current_scene != override_scene:
                raise ValueError(
                    "Robot-cost reference scene does not match pilot scene."
                )
            override_topology = override_reference.get("topology")
            if (
                override_topology is not None
                and override_topology != current_topology
            ):
                raise ValueError(
                    "Robot-cost reference topology does not match pilot "
                    "topology."
                )
            effective_reference = _reference_cost(override_reference)
        else:
            effective_reference = current_reference
        if scene_id is None:
            scene_id = current_scene
            topology = current_topology
            reference_cost = effective_reference
        elif (
            current_scene != scene_id
            or current_topology != topology
            or (
                override_reference is None
                and not math.isclose(
                    current_reference,
                    reference_cost,
                    rel_tol=0.0,
                    abs_tol=_EPSILON,
                )
            )
        ):
            raise ValueError(
                "All pilot JSONs must use the same scene, topology, and "
                "robot-cost reference."
            )

        for raw_run in _required_list(payload, "runs"):
            run = _require_object(raw_run, "Every run")
            summary = _required_dict(run, "summary")
            ratio = _required_positive_number(summary, "budget_ratio")
            cost_limit = _required_positive_number(
                summary,
                "robot_cost_limit_m",
            )
            effective_ratio = cost_limit / effective_reference
            budget_limits_by_cost.setdefault(cost_limit, effective_ratio)
            source_payloads = [
                (
                    "selected_incumbent",
                    summary,
                    _required_dict(run, "episode_record"),
                )
            ]
            if "raw_beam_summary" in run or "raw_beam_episode_record" in run:
                source_payloads.append(
                    (
                        "raw_beam",
                        _required_dict(run, "raw_beam_summary"),
                        _required_dict(run, "raw_beam_episode_record"),
                    )
                )
            else:
                source_payloads[0] = (
                    "seed_archive" if is_seed_archive else "legacy_run",
                    summary,
                    _required_dict(run, "episode_record"),
                )

            for source_role, source_summary, episode_record in source_payloads:
                if not _required_bool(source_summary, "completed"):
                    continue
                source_ratio = _required_positive_number(
                    source_summary,
                    "budget_ratio",
                )
                source_limit = _required_positive_number(
                    source_summary,
                    "robot_cost_limit_m",
                )
                if (
                    not math.isclose(source_ratio, ratio, abs_tol=_EPSILON)
                    or not math.isclose(source_limit, cost_limit, abs_tol=_EPSILON)
                ):
                    raise ValueError(
                        "Raw and selected source summaries must share a budget."
                    )
                terminal_id = _required_string(
                    source_summary,
                    "terminal_state_id",
                )
                total_cost = _required_non_negative_number(
                    source_summary,
                    "total_charged_cost_m",
                )
                diagnostics = _required_dict(
                    episode_record,
                    "planner_diagnostics",
                )
                score = _score_tuple(
                    _required_dict(diagnostics, "consequence_score")
                )
                category = _required_string(
                    _required_dict(diagnostics, "externality"),
                    "category",
                )
                source = CandidateSource(
                    source_path=str(path),
                    budget_ratio=source_limit / effective_reference,
                    robot_cost_limit_m=source_limit,
                    total_charged_cost_m=total_cost,
                    source_role=source_role,
                    declared_budget_ratio=source_ratio,
                    embedded_robot_cost_reference_m=current_reference,
                )
                observations.setdefault(terminal_id, []).append(
                    (source, category, score)
                )

    if override_reference is not None:
        raw_best_plan = override_reference.get("best_plan")
        if raw_best_plan is not None:
            best_plan = _require_object(raw_best_plan, "Exact best_plan")
            baseline_terminal_state_id = _required_string(
                best_plan,
                "terminal_state_id",
            )
        exact_plans = override_reference.get("optimal_plans", [])
        if exact_plans and not isinstance(exact_plans, list):
            raise ValueError("Exact reference optimal_plans must be a list.")
        for raw_plan in exact_plans:
            plan = _require_object(raw_plan, "Every exact optimal plan")
            terminal_id = _required_string(plan, "terminal_state_id")
            category = _required_string(plan, "externality_category")
            score = _score_tuple(
                _required_dict(plan, "consequence_score")
            )
            episode = _required_dict(plan, "episode_record")
            total_cost = _required_non_negative_number(
                episode,
                "total_charged_cost_m",
            )
            if not math.isclose(
                total_cost,
                effective_reference,
                rel_tol=0.0,
                abs_tol=_EPSILON,
            ):
                raise ValueError(
                    "Exact optimal plan cost disagrees with exact reference."
                )
            source = CandidateSource(
                source_path=str(robot_cost_reference_path),
                budget_ratio=1.0,
                robot_cost_limit_m=effective_reference,
                total_charged_cost_m=total_cost,
                source_role="exact_certificate",
                declared_budget_ratio=1.0,
                embedded_robot_cost_reference_m=effective_reference,
            )
            observations.setdefault(terminal_id, []).append(
                (source, category, score)
            )
        if exact_plans:
            budget_limits_by_cost.setdefault(effective_reference, 1.0)

    if scene_id is None or topology is None or reference_cost is None:
        raise ValueError("No valid completed pilot observations were found.")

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

    if (
        baseline_terminal_state_id is not None
        and baseline_terminal_state_id not in observations
    ):
        raise ValueError(
            "Exact reference best_plan terminal was not found among the "
            "merged candidates."
        )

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
        budget_limits=tuple(
            (ratio, cost_limit)
            for cost_limit, ratio in sorted(budget_limits_by_cost.items())
        ),
        robot_cost_reference_path=(
            str(robot_cost_reference_path)
            if robot_cost_reference_path is not None
            else None
        ),
        baseline_terminal_state_id=baseline_terminal_state_id,
    )


def _load_robot_cost_reference(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid robot-cost reference JSON: {path}") from error
    reference = _require_object(payload, "Robot-cost reference")
    _reference_cost(reference)
    _required_string(reference, "scene_id")
    return reference


def _reference_cost(payload: dict[str, Any]) -> float:
    for key in ("exact_optimal_cost_m", "best_observed_cost_m"):
        if key in payload and payload[key] not in (None, ""):
            return _required_positive_number(payload, key)
    raise ValueError(
        "Robot-cost reference must contain exact_optimal_cost_m or "
        "best_observed_cost_m."
    )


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
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON file: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Pilot JSON must contain an object: {path}")
    if payload.get("pilot_type") not in {
        "human_aware_budget_ratio",
        "human_aware_observed_seed_archive",
    }:
        raise ValueError(
            f"Not a supported human-aware pilot/archive JSON: {path}"
        )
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
