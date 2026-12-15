"""Deterministic 3D geometry and full-segment route validation.

The key routine is :func:`segment_to_aabb_min_distance`. A segment is
``p(t) = start + t * (end - start)`` for ``0 <= t <= 1``. On each axis the
distance from the coordinate to the box interval ``[lo, hi]`` is zero while the
coordinate is inside the interval and linear outside it. Squaring and summing
the three axis terms therefore gives a piecewise-quadratic function of ``t``.
The parameters where an axis crosses a box face split ``[0, 1]`` into pieces on
which every axis keeps a fixed inside/below/above state, so each piece is an
ordinary convex quadratic. Taking the best clamped vertex over all pieces gives
the exact minimum distance: no endpoint-only check and no coarse sampling.

Bounds and altitude are checked at waypoints only. That is exact because the
allowed region is a convex box and every coordinate varies linearly along a
segment, so a segment with both endpoints inside stays inside.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .models import Point, Scene

CLEARANCE_TOLERANCE = 1e-6
MIN_WAYPOINTS = 2
MAX_WAYPOINTS = 30

CHECK_WAYPOINT_COUNT = "waypoint_count"
CHECK_ENDPOINTS = "endpoints"
CHECK_BOUNDS = "bounds"
CHECK_ALTITUDE = "altitude"
CHECK_OBSTACLE_CLEARANCE = "obstacle_clearance"
CHECK_DISTANCE = "distance"


class GeometryError(ValueError):
    """Raised when a point, box, or route contains invalid numeric input."""


@dataclass(frozen=True)
class RouteValidation:
    """Structured result of validating one complete route."""

    valid: bool
    length_m: float
    min_clearance_m: float
    checks: dict[str, bool]
    failed_checks: tuple[str, ...]


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeometryError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise GeometryError(f"{name} must be a finite number")
    return number


def _as_point(value: Sequence[float], name: str) -> Point:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise GeometryError(f"{name} must be a sequence of exactly 3 numbers")
    if len(value) != 3:
        raise GeometryError(f"{name} must contain exactly 3 numbers")
    return (
        _finite(value[0], f"{name}[0]"),
        _finite(value[1], f"{name}[1]"),
        _finite(value[2], f"{name}[2]"),
    )


def _as_box(box_min: Sequence[float], box_max: Sequence[float]) -> tuple[Point, Point]:
    low = _as_point(box_min, "box_min")
    high = _as_point(box_max, "box_max")
    for axis in range(3):
        if low[axis] > high[axis]:
            raise GeometryError(f"box_min[{axis}] must be <= box_max[{axis}]")
    return low, high


def _distance(first: Point, second: Point) -> float:
    dx = first[0] - second[0]
    dy = first[1] - second[1]
    dz = first[2] - second[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def euclidean_distance(
    first: Sequence[float], second: Sequence[float]
) -> float:
    """Euclidean distance between two 3D points."""

    return _distance(
        _as_point(first, "first"),
        _as_point(second, "second"),
    )


def segment_length(start: Sequence[float], end: Sequence[float]) -> float:
    """Length of the straight segment between two 3D points."""

    return euclidean_distance(start, end)


def route_length(waypoints: Sequence[Sequence[float]]) -> float:
    """Total length of the polyline through the waypoints."""

    points = tuple(_as_point(point, f"waypoints[{index}]") for index, point in enumerate(waypoints))
    total = 0.0
    for first, second in zip(points, points[1:]):
        total += _distance(first, second)
    return total


def _point_to_aabb_distance(point: Point, box_min: Point, box_max: Point) -> float:
    squared = 0.0
    for axis in range(3):
        coordinate = point[axis]
        if coordinate < box_min[axis]:
            gap = box_min[axis] - coordinate
        elif coordinate > box_max[axis]:
            gap = coordinate - box_max[axis]
        else:
            gap = 0.0
        squared += gap * gap
    return math.sqrt(squared)


def point_to_aabb_distance(
    point: Sequence[float],
    box_min: Sequence[float],
    box_max: Sequence[float],
) -> float:
    """Shortest distance from a point to an axis-aligned box (0 inside)."""

    return _point_to_aabb_distance(
        _as_point(point, "point"),
        *_as_box(box_min, box_max),
    )


def _segment_to_aabb_min_distance(
    start: Point, end: Point, box_min: Point, box_max: Point
) -> float:
    delta = (
        end[0] - start[0],
        end[1] - start[1],
        end[2] - start[2],
    )

    parameters = [0.0, 1.0]
    for axis in range(3):
        if delta[axis] == 0.0:
            continue
        for face in (box_min[axis], box_max[axis]):
            crossing = (face - start[axis]) / delta[axis]
            if 0.0 < crossing < 1.0:
                parameters.append(crossing)
    parameters = sorted(set(parameters))

    best_squared = math.inf
    for lower, upper in zip(parameters, parameters[1:]):
        midpoint = 0.5 * (lower + upper)

        quadratic = linear = constant = 0.0
        for axis in range(3):
            coordinate = start[axis] + midpoint * delta[axis]
            if coordinate < box_min[axis]:
                offset = start[axis] - box_min[axis]
            elif coordinate > box_max[axis]:
                offset = start[axis] - box_max[axis]
            else:
                continue
            slope = delta[axis]
            quadratic += slope * slope
            linear += 2.0 * offset * slope
            constant += offset * offset

        if quadratic == 0.0:
            value = constant
        else:
            vertex = -linear / (2.0 * quadratic)
            vertex = min(max(vertex, lower), upper)
            value = quadratic * vertex * vertex + linear * vertex + constant

        if value < best_squared:
            best_squared = value

    return math.sqrt(max(best_squared, 0.0))


def segment_to_aabb_min_distance(
    start: Sequence[float],
    end: Sequence[float],
    box_min: Sequence[float],
    box_max: Sequence[float],
) -> float:
    """Exact minimum distance between a full segment and an AABB.

    This is the smallest distance from any point on ``start``-to-``end`` to the
    box, computed with the piecewise-quadratic method described above.
    """

    return _segment_to_aabb_min_distance(
        _as_point(start, "start"),
        _as_point(end, "end"),
        *_as_box(box_min, box_max),
    )


def _segment_intersects_aabb_interior(
    start: Point, end: Point, box_min: Point, box_max: Point
) -> bool:
    """Whether any point of the segment lies strictly inside the box."""

    lower = 0.0
    upper = 1.0
    for axis in range(3):
        origin = start[axis]
        delta = end[axis] - origin
        if delta == 0.0:
            if not (box_min[axis] < origin < box_max[axis]):
                return False
            continue
        first = (box_min[axis] - origin) / delta
        second = (box_max[axis] - origin) / delta
        axis_lower = min(first, second)
        axis_upper = max(first, second)
        if axis_lower > lower:
            lower = axis_lower
        if axis_upper < upper:
            upper = axis_upper
        if lower >= upper:
            return False
    return lower < upper


def segment_intersects_aabb_interior(
    start: Sequence[float],
    end: Sequence[float],
    box_min: Sequence[float],
    box_max: Sequence[float],
) -> bool:
    """Whether a segment enters the open interior of an axis-aligned box."""

    return _segment_intersects_aabb_interior(
        _as_point(start, "start"),
        _as_point(end, "end"),
        *_as_box(box_min, box_max),
    )


def validate_route(
    waypoints: Sequence[Sequence[float]],
    scene: Scene,
) -> RouteValidation:
    """Validate one complete route against every scene constraint.

    The returned metrics are full-precision floats. Rounding happens only when
    a result is serialized.
    """

    points = tuple(
        _as_point(point, f"waypoints[{index}]")
        for index, point in enumerate(waypoints)
    )
    start = _as_point(scene.start, "scene.start")
    goal = _as_point(scene.goal, "scene.goal")
    bounds_min, bounds_max = _as_box(scene.bounds.min, scene.bounds.max)
    max_altitude = _finite(scene.max_altitude, "scene.max_altitude")
    max_distance = _finite(scene.max_distance, "scene.max_distance")
    clearance = _finite(scene.clearance, "scene.clearance")
    boxes = tuple(_as_box(obstacle.min, obstacle.max) for obstacle in scene.obstacles)

    count = len(points)
    length = 0.0
    for first, second in zip(points, points[1:]):
        length += _distance(first, second)

    min_clearance = math.inf
    interior_penetration = False
    for first, second in zip(points, points[1:]):
        for box_min, box_max in boxes:
            distance = _segment_to_aabb_min_distance(first, second, box_min, box_max)
            if distance < min_clearance:
                min_clearance = distance
            if _segment_intersects_aabb_interior(first, second, box_min, box_max):
                interior_penetration = True

    checks = {
        CHECK_WAYPOINT_COUNT: MIN_WAYPOINTS <= count <= MAX_WAYPOINTS,
        CHECK_ENDPOINTS: count >= 1 and points[0] == start and points[-1] == goal,
        CHECK_BOUNDS: all(
            bounds_min[axis] <= point[axis] <= bounds_max[axis]
            for point in points
            for axis in range(3)
        ),
        CHECK_ALTITUDE: all(point[2] <= max_altitude for point in points),
        CHECK_OBSTACLE_CLEARANCE: (
            min_clearance + CLEARANCE_TOLERANCE >= clearance
            and not interior_penetration
        ),
        CHECK_DISTANCE: length <= max_distance + CLEARANCE_TOLERANCE,
    }
    failed = tuple(name for name, passed in checks.items() if not passed)
    return RouteValidation(
        valid=not failed,
        length_m=length,
        min_clearance_m=min_clearance,
        checks=checks,
        failed_checks=failed,
    )
