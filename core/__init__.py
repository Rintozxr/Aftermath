"""Core data models and deterministic simulation utilities for AFTERMATH."""

from .scene import (
    BoxSpec,
    NamedRect,
    Rect,
    RobotSpec,
    Scene,
    load_scene,
    normalise_scene,
)

__all__ = [
    "BoxSpec",
    "NamedRect",
    "Rect",
    "RobotSpec",
    "Scene",
    "load_scene",
    "normalise_scene",
]