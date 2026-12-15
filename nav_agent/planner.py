"""Deterministic, scene-driven route candidate generation.

The planner builds a small visibility graph:

* nodes: start, goal, obstacle face/corner offsets, and bounds-derived
  horizontal detour points;
* edges: added only when :func:`nav_agent.geometry.validate_route` confirms the
  complete segment is valid for the real scene.

The graph is searched with a bounded best-first enumeration of simple paths.
Complete paths are simplified (collinear intermediate nodes removed), validated
again, deduplicated by waypoint signature, and filtered with the assignment's
0.02 m sampling / 1.5 m separation distinctness rule.

The expanded AABB is used only to propose candidate nodes. The exact
segment-to-AABB validator is always the authority on whether an edge is legal.

Only two kinds of infeasibility are ever claimed here: an invalid start/goal,
and a single axis-aligned obstacle that, after clearance inflation, spans the
whole allowed cross-section and separates start from goal. The straight-line
distance lower bound is also a mathematical proof. Anything else that the
bounded search cannot solve is reported as search exhaustion, never as
infeasible.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, replace
from typing import Iterable, Literal, Sequence

from .geometry import (
    CLEARANCE_TOLERANCE,
    MAX_WAYPOINTS,
    euclidean_distance,
    point_to_aabb_distance,
    segment_intersects_aabb_interior,
    segment_to_aabb_min_distance,
    validate_route,
)
from .models import Obstacle, Point, Scene

Strategy = Literal["horizontal_first", "vertical_first", "alternate_paths"]
STRATEGIES: tuple[Strategy, ...] = (
    "horizontal_first",
    "vertical_first",
    "alternate_paths",
)

PROOF_START_OR_GOAL_INVALID = "START_OR_GOAL_INVALID"
PROOF_DISTANCE_LIMIT = "DISTANCE_LIMIT"
PROOF_WALL_SEPARATES_START_GOAL = "WALL_SEPARATES_START_GOAL"

SAMPLE_INTERVAL_M = 0.02
DISTINCT_MIN_DISTANCE_M = 1.5
STRONG_DISTINCT_MIN_DISTANCE_M = 2.5
SAFETY_MARGIN_M = 0.1

MAX_GRAPH_NODES = 200
MAX_SEARCH_EXPANSIONS = 60_000
MAX_COMPLETE_PATHS = 500


@dataclass(frozen=True)
class InfeasibilityProof:
    """A defensible reason why no route can exist."""

    code: str
    detail: str
    obstacle_id: str | None = None


@dataclass(frozen=True)
class RouteCandidate:
    """One validated route with full-precision metrics."""

    waypoints: tuple[Point, ...]
    length_m: float
    min_clearance_m: float

    @property
    def signature(self) -> tuple[Point, ...]:
        return self.waypoints


@dataclass(frozen=True)
class PlanStats:
    """Bounded-work counters for audit and diagnostics."""

    nodes: int = 0
    edges: int = 0
    expansions: int = 0
    complete_paths: int = 0
    truncated: bool = False


@dataclass(frozen=True)
class PlanResult:
    """Planner output: valid routes, a proof, or honest search exhaustion."""

    routes: tuple[RouteCandidate, ...]
    proof: InfeasibilityProof | None
    search_exhausted: bool
    stats: PlanStats


def sample_route(
    waypoints: Sequence[Sequence[float]],
    interval: float = SAMPLE_INTERVAL_M,
) -> tuple[Point, ...]:
    """Sample a route every ``interval`` metres, including both endpoints."""

    if interval <= 0.0:
        raise ValueError("interval must be positive")

    points = tuple(_point(point) for point in waypoints)
    if not points:
        return ()
    if len(points) == 1:
        return (points[0],)

    segment_lengths = [
        euclidean_distance(first, second)
        for first, second in zip(points, points[1:])
    ]
    total = sum(segment_lengths)
    if total == 0.0:
        return (points[0], points[-1])

    distances = [0.0]
    distance = interval
    while distance < total - 1e-9:
        distances.append(distance)
        distance += interval
    distances.append(total)

    samples: list[Point] = []
    segment_index = 0
    segment_start_distance = 0.0
    for distance in distances:
        while (
            segment_index < len(segment_lengths) - 1
            and distance > segment_start_distance + segment_lengths[segment_index]
        ):
            segment_start_distance += segment_lengths[segment_index]
            segment_index += 1

        length = segment_lengths[segment_index]
        if length == 0.0:
            samples.append(points[segment_index])
            continue
        fraction = (distance - segment_start_distance) / length
        fraction = min(max(fraction, 0.0), 1.0)
        samples.append(
            _interpolate(
                points[segment_index],
                points[segment_index + 1],
                fraction,
            )
        )
    return tuple(samples)


def routes_are_distinct(
    first: Sequence[Sequence[float]],
    second: Sequence[Sequence[float]],
    interval: float = SAMPLE_INTERVAL_M,
    min_distance: float = DISTINCT_MIN_DISTANCE_M,
) -> bool:
    """Apply the assignment's two-direction sampled distinctness rule."""

    return _routes_are_distinct_with(first, second, interval, min_distance)


def _routes_are_distinct_with(
    first: Sequence[Sequence[float]],
    second: Sequence[Sequence[float]],
    interval: float,
    min_distance: float,
) -> bool:
    first_samples = sample_route(first, interval)
    second_samples = sample_route(second, interval)
    return _has_far_sample(
        first_samples, second_samples, min_distance
    ) or _has_far_sample(second_samples, first_samples, min_distance)


def prove_infeasibility(scene: Scene) -> InfeasibilityProof | None:
    """Return a mathematical infeasibility proof, or ``None`` if unknown."""

    if not _point_is_valid(scene.start, scene):
        return InfeasibilityProof(
            PROOF_START_OR_GOAL_INVALID,
            "start is outside the allowed bounds/altitude or violates obstacle clearance",
        )
    if not _point_is_valid(scene.goal, scene):
        return InfeasibilityProof(
            PROOF_START_OR_GOAL_INVALID,
            "goal is outside the allowed bounds/altitude or violates obstacle clearance",
        )

    direct_distance = euclidean_distance(scene.start, scene.goal)
    if direct_distance > scene.max_distance + CLEARANCE_TOLERANCE:
        return InfeasibilityProof(
            PROOF_DISTANCE_LIMIT,
            (
                "straight-line start-to-goal distance "
                f"{direct_distance:.6f} m exceeds max_distance "
                f"{scene.max_distance:.6f} m"
            ),
        )

    return _prove_wall_separation(scene)


def plan_routes(
    scene: Scene,
    *,
    strategy: Strategy = "alternate_paths",
    max_routes: int = 3,
    existing_routes: Iterable[RouteCandidate | Sequence[Sequence[float]]] = (),
    excluded_signatures: Iterable[Sequence[Sequence[float]]] = (),
) -> PlanResult:
    """Plan up to ``max_routes`` valid, pairwise-distinct routes.

    ``strategy`` only changes which candidate detour nodes are offered to the
    same deterministic validator/search. ``existing_routes`` and
    ``excluded_signatures`` let a retry avoid returning candidates that were
    already produced by earlier attempts.
    """

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    if max_routes < 0:
        raise ValueError("max_routes must be non-negative")

    proof = prove_infeasibility(scene)
    if proof is not None:
        return PlanResult(
            routes=(),
            proof=proof,
            search_exhausted=False,
            stats=PlanStats(),
        )

    if max_routes == 0:
        return PlanResult((), None, False, PlanStats())

    if scene.start == scene.goal:
        validation = validate_route((scene.start, scene.goal), scene)
        if validation.valid:
            candidate = RouteCandidate(
                waypoints=(scene.start, scene.goal),
                length_m=validation.length_m,
                min_clearance_m=validation.min_clearance_m,
            )
            return PlanResult(
                routes=(candidate,),
                proof=None,
                search_exhausted=False,
                stats=PlanStats(nodes=2),
            )
        return PlanResult((), None, True, PlanStats(nodes=2))

    nodes, node_truncated = _build_nodes(scene, strategy)
    adjacency, edge_count = _build_adjacency(nodes, scene)

    excluded = {
        _signature(signature)
        for signature in excluded_signatures
    }
    existing = tuple(
        route if isinstance(route, RouteCandidate) else _candidate_from_waypoints(route, scene)
        for route in existing_routes
    )
    existing = tuple(route for route in existing if route is not None)
    excluded.update(route.signature for route in existing)

    routes, expansions, complete_paths, search_truncated = _search_routes(
        nodes,
        adjacency,
        scene,
        max_routes=max_routes,
        existing=existing,
        excluded=excluded,
    )
    stats = PlanStats(
        nodes=len(nodes),
        edges=edge_count,
        expansions=expansions,
        complete_paths=complete_paths,
        truncated=node_truncated or search_truncated,
    )
    return PlanResult(
        routes=tuple(routes),
        proof=None,
        search_exhausted=not routes,
        stats=stats,
    )


def _point(value: Sequence[float]) -> Point:
    return (float(value[0]), float(value[1]), float(value[2]))


def _interpolate(start: Point, end: Point, fraction: float) -> Point:
    return (
        start[0] + fraction * (end[0] - start[0]),
        start[1] + fraction * (end[1] - start[1]),
        start[2] + fraction * (end[2] - start[2]),
    )


def _has_far_sample(
    source: Sequence[Point],
    target: Sequence[Point],
    min_distance: float,
) -> bool:
    threshold_squared = min_distance * min_distance
    for point in source:
        for other in target:
            dx = point[0] - other[0]
            dy = point[1] - other[1]
            dz = point[2] - other[2]
            if dx * dx + dy * dy + dz * dz < threshold_squared:
                break
        else:
            return True
    return False


def _signature(waypoints: Sequence[Sequence[float]]) -> tuple[Point, ...]:
    return tuple(_point(point) for point in waypoints)


def _candidate_from_waypoints(
    waypoints: Sequence[Sequence[float]],
    scene: Scene,
) -> RouteCandidate | None:
    simplified = _simplify_waypoints(_signature(waypoints))
    validation = validate_route(simplified, scene)
    if not validation.valid:
        return None
    return RouteCandidate(
        waypoints=simplified,
        length_m=validation.length_m,
        min_clearance_m=validation.min_clearance_m,
    )


def _simplify_waypoints(waypoints: tuple[Point, ...]) -> tuple[Point, ...]:
    """Remove duplicate and exactly collinear intermediate waypoints."""

    cleaned: list[Point] = []
    for point in waypoints:
        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)
    if len(cleaned) <= 2:
        return tuple(cleaned)

    result: list[Point] = [cleaned[0]]
    for index in range(1, len(cleaned) - 1):
        previous = result[-1]
        current = cleaned[index]
        following = cleaned[index + 1]
        direct = euclidean_distance(previous, following)
        detour = euclidean_distance(previous, current) + euclidean_distance(current, following)
        if detour - direct <= 1e-9 * max(1.0, direct):
            continue
        result.append(current)
    result.append(cleaned[-1])
    return tuple(result)


def _allowed_region(scene: Scene) -> tuple[Point, Point]:
    low = scene.bounds.min
    high = (
        scene.bounds.max[0],
        scene.bounds.max[1],
        min(scene.bounds.max[2], scene.max_altitude),
    )
    return low, high


def _point_is_valid(point: Point, scene: Scene) -> bool:
    low, high = _allowed_region(scene)
    for axis in range(3):
        if not low[axis] <= point[axis] <= high[axis]:
            return False

    for obstacle in scene.obstacles:
        if segment_intersects_aabb_interior(
            point, point, obstacle.min, obstacle.max
        ):
            return False
        distance = point_to_aabb_distance(point, obstacle.min, obstacle.max)
        if distance + CLEARANCE_TOLERANCE < scene.clearance:
            return False
    return True


def _prove_wall_separation(scene: Scene) -> InfeasibilityProof | None:
    low, high = _allowed_region(scene)
    if any(low[axis] > high[axis] for axis in range(3)):
        return None

    effective_clearance = scene.clearance - CLEARANCE_TOLERANCE
    for obstacle in scene.obstacles:
        for axis in range(3):
            others = [other for other in range(3) if other != axis]
            if not _cross_section_blocked(
                obstacle,
                axis,
                others,
                low,
                high,
                effective_clearance,
            ):
                continue

            start = scene.start[axis]
            goal = scene.goal[axis]
            if start <= obstacle.min[axis] and goal >= obstacle.max[axis]:
                return InfeasibilityProof(
                    PROOF_WALL_SEPARATES_START_GOAL,
                    (
                        f"obstacle {obstacle.id!r} spans the allowed cross-section "
                        f"after clearance inflation and separates start from goal "
                        f"along axis {axis}"
                    ),
                    obstacle.id,
                )
            if goal <= obstacle.min[axis] and start >= obstacle.max[axis]:
                return InfeasibilityProof(
                    PROOF_WALL_SEPARATES_START_GOAL,
                    (
                        f"obstacle {obstacle.id!r} spans the allowed cross-section "
                        f"after clearance inflation and separates goal from start "
                        f"along axis {axis}"
                    ),
                    obstacle.id,
                )
    return None


def _cross_section_blocked(
    obstacle: Obstacle,
    axis: int,
    others: Sequence[int],
    low: Point,
    high: Point,
    effective_clearance: float,
) -> bool:
    if effective_clearance > 0.0:
        # Distance to a convex rectangle is convex, so its maximum over the
        # allowed cross-section rectangle occurs at a corner. Every allowed
        # point must be strictly closer than the effective clearance.
        for first in (low[others[0]], high[others[0]]):
            for second in (low[others[1]], high[others[1]]):
                distance = _point_to_rectangle_distance(
                    first,
                    second,
                    obstacle.min[others[0]],
                    obstacle.max[others[0]],
                    obstacle.min[others[1]],
                    obstacle.max[others[1]],
                )
                if distance >= effective_clearance:
                    return False
        return True

    # At zero clearance (or a clearance fully covered by tolerance) only the
    # obstacle interior is forbidden, so it must strictly contain the allowed
    # cross-section on both other axes and have thickness on the separating
    # axis. Boundary contact remains a valid corridor.
    if obstacle.min[axis] >= obstacle.max[axis]:
        return False
    return all(
        obstacle.min[other] < low[other]
        and obstacle.max[other] > high[other]
        for other in others
    )


def _point_to_rectangle_distance(
    first: float,
    second: float,
    min_first: float,
    max_first: float,
    min_second: float,
    max_second: float,
) -> float:
    if first < min_first:
        gap_first = min_first - first
    elif first > max_first:
        gap_first = first - max_first
    else:
        gap_first = 0.0

    if second < min_second:
        gap_second = min_second - second
    elif second > max_second:
        gap_second = second - max_second
    else:
        gap_second = 0.0

    return math.hypot(gap_first, gap_second)


def _expanded_box(obstacle: Obstacle, offset: float) -> tuple[Point, Point]:
    return (
        tuple(obstacle.min[axis] - offset for axis in range(3)),
        tuple(obstacle.max[axis] + offset for axis in range(3)),
    )


def _obstacle_detour_points(scene: Scene, obstacle: Obstacle) -> list[Point]:
    offset = scene.clearance + SAFETY_MARGIN_M
    expanded_min, expanded_max = _expanded_box(obstacle, offset)
    center = tuple(
        (obstacle.min[axis] + obstacle.max[axis]) / 2.0 for axis in range(3)
    )
    z_levels = sorted(
        {
            expanded_min[2],
            expanded_max[2],
            scene.start[2],
            scene.goal[2],
        }
    )
    x_levels = (expanded_min[0], expanded_max[0])
    y_levels = (expanded_min[1], expanded_max[1])

    points: list[Point] = []
    for x in x_levels:
        for y in y_levels:
            for z in z_levels:
                points.append((x, y, z))
    for x in x_levels:
        for z in z_levels:
            points.append((x, center[1], z))
    for y in y_levels:
        for z in z_levels:
            points.append((center[0], y, z))
    for z in (expanded_min[2], expanded_max[2]):
        points.append((center[0], center[1], z))
    min_tight, max_tight = _tight_faces(scene, obstacle, offset)
    return _exact_clearance_variants(
        points, obstacle, scene.clearance, min_tight, max_tight
    )


def _tight_faces(
    scene: Scene,
    obstacle: Obstacle,
    offset: float,
) -> tuple[set[int], set[int]]:
    """Faces whose safe offset crosses another obstacle or an allowed bound."""

    low, high = _allowed_region(scene)
    min_tight: set[int] = set()
    max_tight: set[int] = set()
    for axis in range(3):
        for other in scene.obstacles:
            if other is obstacle:
                continue
            if (
                other.max[axis] <= obstacle.min[axis]
                and obstacle.min[axis] - other.max[axis] < 2.0 * offset
            ):
                min_tight.add(axis)
            if (
                other.min[axis] >= obstacle.max[axis]
                and other.min[axis] - obstacle.max[axis] < 2.0 * offset
            ):
                max_tight.add(axis)
        if (
            obstacle.min[axis] - offset < low[axis]
            and obstacle.min[axis] - scene.clearance >= low[axis] - CLEARANCE_TOLERANCE
        ):
            min_tight.add(axis)
        if (
            obstacle.max[axis] + offset > high[axis]
            and obstacle.max[axis] + scene.clearance <= high[axis] + CLEARANCE_TOLERANCE
        ):
            max_tight.add(axis)
    return min_tight, max_tight


def _exact_clearance_variants(
    points: Iterable[Point],
    obstacle: Obstacle,
    clearance: float,
    min_tight: set[int],
    max_tight: set[int],
) -> list[Point]:
    """Add exact-clearance snaps on the given tight faces."""

    safe_min, safe_max = _expanded_box(obstacle, clearance + SAFETY_MARGIN_M)
    exact_min, exact_max = _expanded_box(obstacle, clearance)
    variants: list[Point] = []
    for point in points:
        variants.append(point)
        for axis in range(3):
            if axis in min_tight and abs(point[axis] - safe_min[axis]) <= 1e-12:
                value = exact_min[axis]
            elif axis in max_tight and abs(point[axis] - safe_max[axis]) <= 1e-12:
                value = exact_max[axis]
            else:
                continue
            variants.append(
                tuple(
                    value if index == axis else point[index]
                    for index in range(3)
                )
            )
    return variants


def _bounds_detour_points(scene: Scene, obstacle: Obstacle) -> list[Point]:
    low, high = _allowed_region(scene)
    expanded_min, expanded_max = _expanded_box(
        obstacle, scene.clearance + SAFETY_MARGIN_M
    )
    z_levels = sorted({scene.start[2], scene.goal[2]})

    points: list[Point] = []
    for z in z_levels:
        for x in (low[0], high[0]):
            for y in (expanded_min[1], expanded_max[1]):
                points.append((x, y, z))
        for y in (low[1], high[1]):
            for x in (expanded_min[0], expanded_max[0]):
                points.append((x, y, z))
        for x in (low[0], high[0]):
            for y in (low[1], high[1]):
                points.append((x, y, z))
    return points


def _is_horizontal(point: Point, scene: Scene) -> bool:
    return (
        abs(point[2] - scene.start[2]) <= 1e-9
        or abs(point[2] - scene.goal[2]) <= 1e-9
    )


def _build_nodes(scene: Scene, strategy: Strategy) -> tuple[list[Point], bool]:
    unique: dict[Point, None] = {}
    for point in (scene.start, scene.goal):
        unique[_point(point)] = None

    for obstacle in scene.obstacles:
        candidates = _obstacle_detour_points(scene, obstacle)
        candidates.extend(_bounds_detour_points(scene, obstacle))
        for point in candidates:
            point = _point(point)
            if point not in unique and _point_is_valid(point, scene):
                unique[point] = None

    points = list(unique)
    if strategy == "horizontal_first":
        points = [
            point
            for point in points
            if point in (scene.start, scene.goal) or _is_horizontal(point, scene)
        ]
    elif strategy == "vertical_first":
        points = [
            point
            for point in points
            if point in (scene.start, scene.goal) or not _is_horizontal(point, scene)
        ]

    truncated = len(points) > MAX_GRAPH_NODES
    if truncated:
        points = points[:MAX_GRAPH_NODES]
    return points, truncated


def _segment_is_valid(scene: Scene, first: Point, second: Point) -> bool:
    length = euclidean_distance(first, second)
    if length > scene.max_distance + CLEARANCE_TOLERANCE:
        return False
    edge_scene = replace(scene, start=first, goal=second)
    return validate_route((first, second), edge_scene).valid


def _build_adjacency(
    nodes: Sequence[Point],
    scene: Scene,
) -> tuple[list[list[tuple[int, float]]], int]:
    adjacency: list[list[tuple[int, float]]] = [[] for _ in nodes]
    edge_count = 0
    for first_index in range(len(nodes)):
        for second_index in range(first_index + 1, len(nodes)):
            first = nodes[first_index]
            second = nodes[second_index]
            if not _segment_is_valid(scene, first, second):
                continue
            weight = euclidean_distance(first, second)
            adjacency[first_index].append((second_index, weight))
            adjacency[second_index].append((first_index, weight))
            edge_count += 1

    for neighbours in adjacency:
        neighbours.sort(key=lambda item: item[0])
    return adjacency, edge_count


def _search_routes(
    nodes: Sequence[Point],
    adjacency: Sequence[Sequence[tuple[int, float]]],
    scene: Scene,
    *,
    max_routes: int,
    existing: Sequence[RouteCandidate],
    excluded: set[tuple[Point, ...]],
) -> tuple[list[RouteCandidate], int, int, bool]:
    if len(nodes) < 2:
        return [], 0, 0, False

    start_index = 0
    goal_index = 1
    goal_point = nodes[goal_index]
    heap: list[tuple[tuple[float, float], float, tuple[int, ...], float]] = [
        (
            (0.0, euclidean_distance(nodes[start_index], goal_point)),
            0.0,
            (start_index,),
            math.inf,
        )
    ]
    expansions = 0
    complete_paths = 0
    seen_signatures: set[tuple[Point, ...]] = set()
    edge_clearances: dict[tuple[int, int], float] = {}
    candidates: list[RouteCandidate] = []
    truncated = False

    while heap:
        if expansions >= MAX_SEARCH_EXPANSIONS or complete_paths >= MAX_COMPLETE_PATHS:
            truncated = True
            break

        _, length, path, path_clearance = heapq.heappop(heap)
        if length > scene.max_distance + CLEARANCE_TOLERANCE:
            break

        expansions += 1
        current = path[-1]

        if current == goal_index:
            complete_paths += 1
            waypoints = _simplify_waypoints(tuple(nodes[index] for index in path))
            if waypoints in excluded or waypoints in seen_signatures:
                continue
            seen_signatures.add(waypoints)
            if len(waypoints) > MAX_WAYPOINTS:
                continue
            candidates.append(
                RouteCandidate(
                    waypoints=waypoints,
                    length_m=length,
                    min_clearance_m=path_clearance,
                )
            )
            continue

        if len(path) >= MAX_WAYPOINTS:
            continue

        for neighbour, weight in adjacency[current]:
            if neighbour in path:
                continue
            new_length = length + weight
            if new_length > scene.max_distance + CLEARANCE_TOLERANCE:
                continue
            remaining = euclidean_distance(nodes[neighbour], goal_point)
            if new_length + remaining > scene.max_distance + CLEARANCE_TOLERANCE:
                continue
            edge_clearance = _edge_clearance(
                (min(current, neighbour), max(current, neighbour)),
                nodes,
                scene,
                edge_clearances,
            )
            new_clearance = min(path_clearance, edge_clearance)
            astar = new_length + remaining
            if scene.preference == "clearance":
                priority = (-round(new_clearance * 2.0) / 2.0, astar)
            else:
                priority = (astar, 0.0)
            heapq.heappush(
                heap,
                (priority, new_length, path + (neighbour,), new_clearance),
            )

    ranked = _rank_candidates(candidates, scene.preference)
    selected = _select_distinct_new_routes(ranked, max_routes, existing)
    valid_selected: list[RouteCandidate] = []
    for candidate in selected:
        validation = validate_route(candidate.waypoints, scene)
        if not validation.valid:
            continue
        valid_selected.append(
            RouteCandidate(
                waypoints=candidate.waypoints,
                length_m=validation.length_m,
                min_clearance_m=validation.min_clearance_m,
            )
        )
    return valid_selected, expansions, complete_paths, truncated


def _edge_clearance(
    key: tuple[int, int],
    nodes: Sequence[Point],
    scene: Scene,
    cache: dict[tuple[int, int], float],
) -> float:
    if key not in cache:
        if not scene.obstacles:
            cache[key] = math.inf
        else:
            first = nodes[key[0]]
            second = nodes[key[1]]
            cache[key] = min(
                segment_to_aabb_min_distance(
                    first, second, obstacle.min, obstacle.max
                )
                for obstacle in scene.obstacles
            )
    return cache[key]


def _rank_candidates(
    candidates: Sequence[RouteCandidate],
    preference: str,
) -> list[RouteCandidate]:
    if not candidates:
        return []
    from .results import rank_routes

    return rank_routes(candidates, preference)


def _select_distinct_new_routes(
    ranked: Sequence[RouteCandidate],
    max_routes: int,
    existing: Sequence[RouteCandidate],
) -> list[RouteCandidate]:
    for min_distance in (STRONG_DISTINCT_MIN_DISTANCE_M, DISTINCT_MIN_DISTANCE_M):
        selected = list(existing)
        found: list[RouteCandidate] = []
        for candidate in ranked:
            if len(found) >= max_routes:
                break
            if all(
                _routes_are_distinct_with(
                    candidate.waypoints,
                    other.waypoints,
                    SAMPLE_INTERVAL_M,
                    min_distance,
                )
                for other in selected
            ):
                found.append(candidate)
                selected.append(candidate)
        if len(found) >= max_routes:
            return found
    return found
