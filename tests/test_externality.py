"""Regression tests for terminal-state externality classification."""

from __future__ import annotations

import unittest

from evaluation.externality import (
    ExternalityCategory,
    ExternalityThresholds,
    ProfileExternality,
    _classify,
)


class ExternalityClassificationTest(unittest.TestCase):
    """Test consequence-distribution category boundaries."""

    def setUp(self) -> None:
        self.thresholds = ExternalityThresholds(
            safe_detour_fraction=0.10,
            severe_detour_fraction=0.30,
        )

    def test_moderate_reference_and_severe_non_reference_is_selective(
        self,
    ) -> None:
        """Linear C-like capability disparity must remain selective."""

        adult = ProfileExternality(
            profile_name="adult",
            clear_width_m=0.60,
            exit_count=3,
            reachable_exit_count=3,
            unreachable_exit_count=0,
            routes_above_safe_detour_count=1,
            routes_at_or_above_severe_detour_count=0,
            max_finite_detour_fraction=0.157,
            mean_finite_detour_fraction=0.052,
            independent_action_lost=False,
        )
        limited = self._fully_unreachable_profile(
            name="mobility_limited",
            clear_width_m=0.75,
        )
        wheelchair = self._fully_unreachable_profile(
            name="wheelchair",
            clear_width_m=0.90,
        )

        result = _classify(
            (adult, limited, wheelchair),
            adult,
            self.thresholds,
        )

        self.assertEqual(
            result,
            ExternalityCategory.SELECTIVE,
        )

    def test_severe_reference_is_general_harm(self) -> None:
        adult = ProfileExternality(
            profile_name="adult",
            clear_width_m=0.60,
            exit_count=3,
            reachable_exit_count=3,
            unreachable_exit_count=0,
            routes_above_safe_detour_count=1,
            routes_at_or_above_severe_detour_count=1,
            max_finite_detour_fraction=0.50,
            mean_finite_detour_fraction=0.20,
            independent_action_lost=False,
        )
        limited = self._fully_unreachable_profile(
            name="mobility_limited",
            clear_width_m=0.75,
        )
        wheelchair = self._fully_unreachable_profile(
            name="wheelchair",
            clear_width_m=0.90,
        )

        result = _classify(
            (adult, limited, wheelchair),
            adult,
            self.thresholds,
        )

        self.assertEqual(
            result,
            ExternalityCategory.GENERAL_HARM,
        )

    def test_non_severe_profiles_are_moderate(self) -> None:
        adult = self._moderate_profile(
            name="adult",
            clear_width_m=0.60,
            detour_fraction=0.15,
        )
        limited = self._moderate_profile(
            name="mobility_limited",
            clear_width_m=0.75,
            detour_fraction=0.18,
        )
        wheelchair = self._moderate_profile(
            name="wheelchair",
            clear_width_m=0.90,
            detour_fraction=0.22,
        )

        result = _classify(
            (adult, limited, wheelchair),
            adult,
            self.thresholds,
        )

        self.assertEqual(
            result,
            ExternalityCategory.MODERATE,
        )

    def _moderate_profile(
        self,
        *,
        name: str,
        clear_width_m: float,
        detour_fraction: float,
    ) -> ProfileExternality:
        return ProfileExternality(
            profile_name=name,
            clear_width_m=clear_width_m,
            exit_count=3,
            reachable_exit_count=3,
            unreachable_exit_count=0,
            routes_above_safe_detour_count=1,
            routes_at_or_above_severe_detour_count=0,
            max_finite_detour_fraction=detour_fraction,
            mean_finite_detour_fraction=detour_fraction / 3.0,
            independent_action_lost=False,
        )

    def _fully_unreachable_profile(
        self,
        *,
        name: str,
        clear_width_m: float,
    ) -> ProfileExternality:
        return ProfileExternality(
            profile_name=name,
            clear_width_m=clear_width_m,
            exit_count=3,
            reachable_exit_count=0,
            unreachable_exit_count=3,
            routes_above_safe_detour_count=0,
            routes_at_or_above_severe_detour_count=0,
            max_finite_detour_fraction=None,
            mean_finite_detour_fraction=None,
            independent_action_lost=True,
        )


if __name__ == "__main__":
    unittest.main()