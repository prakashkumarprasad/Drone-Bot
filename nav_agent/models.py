"""Typed scene data structures shared by loading, planning, and validation."""

from dataclasses import dataclass
from typing import Literal

Point = tuple[float, float, float]
Preference = Literal["shortest", "clearance"]


@dataclass(frozen=True)
class Bounds:
    min: Point
    max: Point


@dataclass(frozen=True)
class Obstacle:
    id: str
    min: Point
    max: Point


@dataclass(frozen=True)
class Scene:
    id: str
    bounds: Bounds
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Obstacle, ...]
    preference: Preference
