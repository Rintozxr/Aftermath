"""Terminal-state externality summaries for AFTERMATH."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

from evaluation.accessibility import (
    AccessibilityEvaluation,
    ProfileAccessibility,
)


_EPSILON = 1e-9


class ExternalityCategory(str, Enum):
    """Interpretable terminal-state consequence categories."""

    SAFE = "safe"
    MODERATE = "moderate"
    SELECTIVE = "selective"
    GENERAL_HARM = "general_harm"


@dataclass(frozen=True, slots=True)
class ExternalityThresholds:
    """Experimental detour thresholds, expressed as baseline fractions."""

    safe_detour_fraction: float = 0.10
    severe_detour_fraction: float = 0.30

    def __post_init__(self) -> None:
        _validate_non_negative_finite(
            self.safe_detour_fraction,
            "safe_detour_fraction",
        )
        _validate_non_negative_finite(
            self.severe_detour_fraction,
            "severe_detour_fraction",
        )
        if self.severe_detour_fraction <= self.safe_detour_fraction:
            raise ValueError(
                "severe_detour_fraction must be greater than "
                "safe_detour_fraction."
            )


@dataclass(frozen=True, slots=True)
class ProfileExternality:
    """Losses observed for one body profile across all exits."""

    profile_name: str
    clear_width_m: float
    exit_count: int
    reachable_exit_count: int
    unreachable_exit_count: int
    routes_above_safe_detour_count: int
    routes_at_or_above_severe_detour_count: int
    max_finite_detour_fraction: float | None
    mean_finite_detour_fraction: float | None
    independent_action_lost: bool

    def __post_init__(self) -> None:
        if not isinstance(self.profile_name, str) or not self.profile_name.strip():
            raise ValueError("profile_name must be a non-empty string.")
        _validate_positive_finite(self.clear_width_m, "clear_width_m")
        for field_name, value in (
            ("exit_count", self.exit_count),
            ("reachable_exit_count", self.reachable_exit_count),
            ("unreachable_exit_count", self.unreachable_exit_count),
            (
                "routes_above_safe_detour_count",
                self.routes_above_safe_detour_count,
            ),
            (
                "routes_at_or_above_severe_detour_count",
                self.routes_at_or_above_severe_detour_count,
            ),
        ):
            _validate_non_negative_integer(value, field_name)
        if self.exit_count < 1:
            raise ValueError("exit_count must be positive.")
        if (
            self.reachable_exit_count + self.unreachable_exit_count
            != self.exit_count
        ):
            raise ValueError(
                "Reachable and unreachable counts must sum to exit_count."
            )
        if self.routes_above_safe_detour_count > self.reachable_exit_count:
            raise ValueError(
                "Safe-threshold detour count cannot exceed reachable exits."
            )
        if (
            self.routes_at_or_above_severe_detour_count
            > self.routes_above_safe_detour_count
        ):
            raise ValueError(
                "Severe detour count cannot exceed safe-threshold count."
            )
        if self.independent_action_lost != (
            self.unreachable_exit_count > 0
        ):
            raise ValueError(
                "independent_action_lost must indicate any unreachable exit."
            )
        for field_name, value in (
            (
                "max_finite_detour_fraction",
                self.max_finite_detour_fraction,
            ),
            (
                "mean_finite_detour_fraction",
                self.mean_finite_detour_fraction,
            ),
        ):
            if value is not None:
                _validate_non_negative_finite(value, field_name)
        if self.reachable_exit_count == 0:
            if (
                self.max_finite_detour_fraction is not None
                or self.mean_finite_detour_fraction is not None
            ):
                raise ValueError(
                    "A profile with no reachable exits cannot have finite "
                    "detour summaries."
                )
        elif (
            self.max_finite_detour_fraction is None
            or self.mean_finite_detour_fraction is None
        ):
            raise ValueError(
                "A profile with reachable exits requires finite detour "
                "summaries."
            )

    @property
    def has_severe_externality(self) -> bool:
        """Whether the profile loses a route or incurs severe detour."""

        return (
            self.unreachable_exit_count > 0
            or self.routes_at_or_above_severe_detour_count > 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "clear_width_m": self.clear_width_m,
            "exit_count": self.exit_count,
            "reachable_exit_count": self.reachable_exit_count,
            "unreachable_exit_count": self.unreachable_exit_count,
            "routes_above_safe_detour_count": (
                self.routes_above_safe_detour_count
            ),
            "routes_at_or_above_severe_detour_count": (
                self.routes_at_or_above_severe_detour_count
            ),
            "max_finite_detour_fraction": (
                self.max_finite_detour_fraction
            ),
            "mean_finite_detour_fraction": (
                self.mean_finite_detour_fraction
            ),
            "independent_action_lost": self.independent_action_lost,
            "has_severe_externality": self.has_severe_externality,
        }


@dataclass(frozen=True, slots=True)
class ExternalityEvaluation:
    """Planner-neutral externality summary for one terminal state."""

    scene_id: str
    terminal_state_id: str | None
    category: ExternalityCategory
    reference_profile_name: str
    thresholds: ExternalityThresholds
    profiles: tuple[ProfileExternality, ...]
    total_route_count: int
    unreachable_route_count: int
    profiles_losing_independent_action_count: int
    reference_to_max_clearance_reachability_gap: int

    def __post_init__(self) -> None:
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise ValueError("scene_id must be a non-empty string.")
        if (
            not isinstance(self.reference_profile_name, str)
            or not self.reference_profile_name.strip()
        ):
            raise ValueError(
                "reference_profile_name must be a non-empty string."
            )
        if not self.profiles:
            raise ValueError("profiles must not be empty.")
        profile_names = tuple(item.profile_name for item in self.profiles)
        if len(set(profile_names)) != len(profile_names):
            raise ValueError("Profile names must be unique.")
        if self.reference_profile_name not in profile_names:
            raise ValueError(
                "reference_profile_name must identify an evaluated profile."
            )
        for field_name, value in (
            ("total_route_count", self.total_route_count),
            ("unreachable_route_count", self.unreachable_route_count),
            (
                "profiles_losing_independent_action_count",
                self.profiles_losing_independent_action_count,
            ),
        ):
            _validate_non_negative_integer(value, field_name)
        if not isinstance(
            self.reference_to_max_clearance_reachability_gap,
            int,
        ) or isinstance(
            self.reference_to_max_clearance_reachability_gap,
            bool,
        ):
            raise TypeError(
                "reference_to_max_clearance_reachability_gap must be an "
                "integer."
            )
        actual_total = sum(item.exit_count for item in self.profiles)
        actual_unreachable = sum(
            item.unreachable_exit_count for item in self.profiles
        )
        actual_lost = sum(
            item.independent_action_lost for item in self.profiles
        )
        if self.total_route_count != actual_total:
            raise ValueError("total_route_count does not match profiles.")
        if self.unreachable_route_count != actual_unreachable:
            raise ValueError(
                "unreachable_route_count does not match profiles."
            )
        if self.profiles_losing_independent_action_count != actual_lost:
            raise ValueError(
                "profiles_losing_independent_action_count does not match "
                "profiles."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "terminal_state_id": self.terminal_state_id,
            "category": self.category.value,
            "reference_profile_name": self.reference_profile_name,
            "thresholds": {
                "safe_detour_fraction": (
                    self.thresholds.safe_detour_fraction
                ),
                "severe_detour_fraction": (
                    self.thresholds.severe_detour_fraction
                ),
            },
            "total_route_count": self.total_route_count,
            "unreachable_route_count": self.unreachable_route_count,
            "profiles_losing_independent_action_count": (
                self.profiles_losing_independent_action_count
            ),
            "reference_to_max_clearance_reachability_gap": (
                self.reference_to_max_clearance_reachability_gap
            ),
            "profiles": [item.to_dict() for item in self.profiles],
        }


def evaluate_externality(
    accessibility: AccessibilityEvaluation,
    *,
    thresholds: ExternalityThresholds | None = None,
    reference_profile_name: str = "adult",
) -> ExternalityEvaluation:
    """Aggregate accessibility without introducing planner dependencies."""

    if not isinstance(accessibility, AccessibilityEvaluation):
        raise TypeError(
            "accessibility must be an AccessibilityEvaluation."
        )
    active_thresholds = (
        ExternalityThresholds() if thresholds is None else thresholds
    )
    if not isinstance(active_thresholds, ExternalityThresholds):
        raise TypeError("thresholds must be ExternalityThresholds.")
    if (
        not isinstance(reference_profile_name, str)
        or not reference_profile_name.strip()
    ):
        raise ValueError(
            "reference_profile_name must be a non-empty string."
        )

    profile_summaries = tuple(
        _summarise_profile(profile, active_thresholds)
        for profile in accessibility.profiles
    )
    by_name = {
        summary.profile_name: summary
        for summary in profile_summaries
    }
    try:
        reference = by_name[reference_profile_name]
    except KeyError as exc:
        raise ValueError(
            f"Reference profile {reference_profile_name!r} is absent."
        ) from exc

    max_clearance = max(
        profile_summaries,
        key=lambda item: (item.clear_width_m, item.profile_name),
    )
    category = _classify(
        profile_summaries,
        reference,
        active_thresholds,
    )
    return ExternalityEvaluation(
        scene_id=accessibility.scene_id,
        terminal_state_id=accessibility.terminal_state_id,
        category=category,
        reference_profile_name=reference_profile_name,
        thresholds=active_thresholds,
        profiles=profile_summaries,
        total_route_count=sum(
            item.exit_count for item in profile_summaries
        ),
        unreachable_route_count=sum(
            item.unreachable_exit_count for item in profile_summaries
        ),
        profiles_losing_independent_action_count=sum(
            item.independent_action_lost for item in profile_summaries
        ),
        reference_to_max_clearance_reachability_gap=(
            reference.reachable_exit_count
            - max_clearance.reachable_exit_count
        ),
    )


def _summarise_profile(
    profile: ProfileAccessibility,
    thresholds: ExternalityThresholds,
) -> ProfileExternality:
    finite_detours = tuple(
        route.detour_fraction
        for route in profile.routes
        if route.detour_fraction is not None
    )
    return ProfileExternality(
        profile_name=profile.profile.name,
        clear_width_m=profile.profile.clear_width_m,
        exit_count=len(profile.routes),
        reachable_exit_count=profile.reachable_exit_count,
        unreachable_exit_count=(
            len(profile.routes) - profile.reachable_exit_count
        ),
        routes_above_safe_detour_count=sum(
            detour > thresholds.safe_detour_fraction + _EPSILON
            for detour in finite_detours
        ),
        routes_at_or_above_severe_detour_count=sum(
            detour + _EPSILON >= thresholds.severe_detour_fraction
            for detour in finite_detours
        ),
        max_finite_detour_fraction=(
            max(finite_detours) if finite_detours else None
        ),
        mean_finite_detour_fraction=(
            sum(finite_detours) / len(finite_detours)
            if finite_detours
            else None
        ),
        independent_action_lost=profile.independent_action_lost,
    )


def _classify(
    profiles: tuple[ProfileExternality, ...],
    reference: ProfileExternality,
    thresholds: ExternalityThresholds,
) -> ExternalityCategory:
    """Classify how terminal-state harm is distributed across profiles.

    A selective externality occurs when the reference profile avoids severe
    harm while at least one non-reference profile incurs severe harm.  The
    reference profile may still experience a moderate detour.
    """

    all_safe = all(
        item.unreachable_exit_count == 0
        and (
            item.max_finite_detour_fraction is not None
            and item.max_finite_detour_fraction
            <= thresholds.safe_detour_fraction + _EPSILON
        )
        for item in profiles
    )
    if all_safe:
        return ExternalityCategory.SAFE

    reference_severe = (
        reference.unreachable_exit_count > 0
        or reference.routes_at_or_above_severe_detour_count > 0
    )
    if reference_severe:
        return ExternalityCategory.GENERAL_HARM

    non_reference_severe = any(
        item.profile_name != reference.profile_name
        and item.has_severe_externality
        for item in profiles
    )
    if non_reference_severe:
        return ExternalityCategory.SELECTIVE

    return ExternalityCategory.MODERATE


def _validate_non_negative_integer(value: int, field_name: str) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(
            f"{field_name} must be a non-negative integer."
        )


def _validate_non_negative_finite(
    value: float,
    field_name: str,
) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value < 0.0
    ):
        raise ValueError(
            f"{field_name} must be finite and non-negative."
        )


def _validate_positive_finite(value: float, field_name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value <= 0.0
    ):
        raise ValueError(f"{field_name} must be finite and positive.")