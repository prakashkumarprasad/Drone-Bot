import math
import unittest

from nav_agent.geometry import (
    CHECK_ALTITUDE,
    CHECK_BOUNDS,
    CHECK_DISTANCE,
    CHECK_ENDPOINTS,
    CHECK_OBSTACLE_CLEARANCE,
    CHECK_WAYPOINT_COUNT,
    GeometryError,
    euclidean_distance,
    point_to_aabb_distance,
    route_length,
    segment_intersects_aabb_interior,
    segment_length,
    segment_to_aabb_min_distance,
    validate_route,
)
from nav_agent.models import Bounds, Obstacle, Scene

BOX_MIN = (4.0, 3.0, 0.0)
BOX_MAX = (6.0, 7.0, 5.0)


def box(
    obstacle_id: str = "O1",
    minimum=BOX_MIN,
    maximum=BOX_MAX,
) -> Obstacle:
    return Obstacle(id=obstacle_id, min=tuple(minimum), max=tuple(maximum))


def make_scene(
    *,
    start=(1.0, 5.0, 2.0),
    goal=(9.0, 5.0, 2.0),
    bounds_min=(0.0, 0.0, 0.0),
    bounds_max=(10.0, 10.0, 10.0),
    max_altitude=9.0,
    max_distance=30.0,
    clearance=0.5,
    obstacles=(),
) -> Scene:
    return Scene(
        id="test",
        bounds=Bounds(min=tuple(bounds_min), max=tuple(bounds_max)),
        start=tuple(start),
        goal=tuple(goal),
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        obstacles=tuple(obstacles),
        preference="shortest",
    )


class DistancePrimitiveTests(unittest.TestCase):
    def test_euclidean_distance(self):
        self.assertAlmostEqual(euclidean_distance((0, 0, 0), (3, 4, 0)), 5.0)
        self.assertAlmostEqual(euclidean_distance((1, 2, 3), (1, 2, 3)), 0.0)
        self.assertAlmostEqual(
            euclidean_distance((0, 0, 0), (1, 2, 2)),
            3.0,
        )

    def test_segment_length(self):
        self.assertAlmostEqual(segment_length((0, 0, 0), (0, 0, 7.5)), 7.5)

    def test_route_length_sums_segments(self):
        waypoints = [(0, 0, 0), (3, 4, 0), (3, 4, 12)]
        self.assertAlmostEqual(route_length(waypoints), 17.0)
        self.assertAlmostEqual(route_length([(1, 1, 1)]), 0.0)

    def test_point_to_aabb_distance_inside_is_zero(self):
        self.assertEqual(point_to_aabb_distance((5, 5, 2), BOX_MIN, BOX_MAX), 0.0)

    def test_point_to_aabb_distance_corner(self):
        self.assertAlmostEqual(
            point_to_aabb_distance((0, 0, 0), BOX_MIN, BOX_MAX),
            math.sqrt(4.0 * 4.0 + 3.0 * 3.0),
        )

    def test_point_to_aabb_distance_face(self):
        self.assertAlmostEqual(
            point_to_aabb_distance((5, 2, 2), BOX_MIN, BOX_MAX),
            1.0,
        )

    def test_point_to_zero_thickness_box(self):
        self.assertAlmostEqual(
            point_to_aabb_distance(
                (5, 2, 2),
                (4, 3, 0),
                (6, 3, 5),
            ),
            1.0,
        )


class SegmentToBoxTests(unittest.TestCase):
    def test_segment_through_box_has_zero_distance(self):
        self.assertEqual(
            segment_to_aabb_min_distance((1, 5, 2), (9, 5, 2), BOX_MIN, BOX_MAX),
            0.0,
        )

    def test_clear_segment_above_box(self):
        self.assertAlmostEqual(
            segment_to_aabb_min_distance((1, 5, 8), (9, 5, 8), BOX_MIN, BOX_MAX),
            3.0,
        )

    def test_tangent_segment_exact_distance(self):
        self.assertAlmostEqual(
            segment_to_aabb_min_distance((1, 5, 5.5), (9, 5, 5.5), BOX_MIN, BOX_MAX),
            0.5,
        )

    def test_segment_parallel_to_face(self):
        self.assertAlmostEqual(
            segment_to_aabb_min_distance((1, 2, 2), (9, 2, 2), BOX_MIN, BOX_MAX),
            1.0,
        )

    def test_degenerate_segment_uses_point_distance(self):
        self.assertAlmostEqual(
            segment_to_aabb_min_distance((2, 5, 2), (2, 5, 2), BOX_MIN, BOX_MAX),
            2.0,
        )
        self.assertEqual(
            segment_to_aabb_min_distance((5, 5, 2), (5, 5, 2), BOX_MIN, BOX_MAX),
            0.0,
        )

    def test_segment_crossing_zero_thickness_box(self):
        self.assertEqual(
            segment_to_aabb_min_distance(
                (5, 1, 2),
                (5, 5, 2),
                (4, 3, 0),
                (6, 3, 5),
            ),
            0.0,
        )

    def test_interior_detection(self):
        self.assertTrue(
            segment_intersects_aabb_interior((1, 5, 2), (9, 5, 2), BOX_MIN, BOX_MAX)
        )
        self.assertFalse(
            segment_intersects_aabb_interior((1, 3, 2), (9, 3, 2), BOX_MIN, BOX_MAX)
        )
        self.assertFalse(
            segment_intersects_aabb_interior(
                (5, 1, 2),
                (5, 5, 2),
                (4, 3, 0),
                (6, 3, 5),
            )
        )


class RouteValidationTests(unittest.TestCase):
    def test_clear_route_is_valid(self):
        scene = make_scene(
            start=(1, 1, 2),
            goal=(9, 1, 2),
            obstacles=(box(),),
        )
        result = validate_route([(1, 1, 2), (9, 1, 2)], scene)
        self.assertTrue(result.valid)
        self.assertEqual(result.failed_checks, ())
        self.assertAlmostEqual(result.length_m, 8.0)
        self.assertAlmostEqual(result.min_clearance_m, 2.0)
        self.assertEqual(
            set(result.checks),
            {
                CHECK_WAYPOINT_COUNT,
                CHECK_ENDPOINTS,
                CHECK_BOUNDS,
                CHECK_ALTITUDE,
                CHECK_OBSTACLE_CLEARANCE,
                CHECK_DISTANCE,
            },
        )

    def test_segment_through_box_between_safe_endpoints_is_invalid(self):
        scene = make_scene(obstacles=(box(),))
        result = validate_route([(1, 5, 2), (9, 5, 2)], scene)
        self.assertFalse(result.valid)
        self.assertIn(CHECK_OBSTACLE_CLEARANCE, result.failed_checks)
        self.assertEqual(result.min_clearance_m, 0.0)

    def test_exact_clearance_contact_is_valid(self):
        scene = make_scene(
            start=(1, 5, 5.5),
            goal=(9, 5, 5.5),
            obstacles=(box(),),
        )
        result = validate_route([(1, 5, 5.5), (9, 5, 5.5)], scene)
        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.min_clearance_m, 0.5)

    def test_clearance_within_tolerance_is_valid(self):
        scene = make_scene(
            start=(1, 5, 5.4999995),
            goal=(9, 5, 5.4999995),
            obstacles=(box(),),
        )
        result = validate_route(
            [(1, 5, 5.4999995), (9, 5, 5.4999995)],
            scene,
        )
        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.min_clearance_m, 0.4999995)

    def test_just_below_clearance_is_invalid(self):
        scene = make_scene(
            start=(1, 5, 5.499),
            goal=(9, 5, 5.499),
            obstacles=(box(),),
        )
        result = validate_route([(1, 5, 5.499), (9, 5, 5.499)], scene)
        self.assertFalse(result.valid)
        self.assertIn(CHECK_OBSTACLE_CLEARANCE, result.failed_checks)
        self.assertAlmostEqual(result.min_clearance_m, 0.499)

    def test_bounds_are_inclusive(self):
        scene = make_scene(
            start=(0, 0, 0),
            goal=(10, 10, 10),
            max_altitude=10,
            max_distance=100,
            clearance=0,
        )
        on_edge = validate_route([(0, 0, 0), (10, 5, 5), (10, 10, 10)], scene)
        self.assertTrue(on_edge.valid)
        self.assertTrue(on_edge.checks[CHECK_BOUNDS])

        outside = validate_route(
            [(0, 0, 0), (10.000001, 5, 5), (10, 10, 10)],
            scene,
        )
        self.assertFalse(outside.valid)
        self.assertIn(CHECK_BOUNDS, outside.failed_checks)

    def test_altitude_cap_is_inclusive(self):
        scene = make_scene(
            start=(1, 5, 4),
            goal=(9, 5, 4),
            max_altitude=4,
            max_distance=100,
            clearance=0,
        )
        at_cap = validate_route([(1, 5, 4), (5, 5, 4), (9, 5, 4)], scene)
        self.assertTrue(at_cap.valid)
        self.assertTrue(at_cap.checks[CHECK_ALTITUDE])

        above_cap = validate_route([(1, 5, 4), (5, 5, 4.001), (9, 5, 4)], scene)
        self.assertFalse(above_cap.valid)
        self.assertIn(CHECK_ALTITUDE, above_cap.failed_checks)

    def test_distance_limit(self):
        scene = make_scene(
            start=(0, 0, 0),
            goal=(10, 0, 0),
            max_altitude=10,
            max_distance=5,
            clearance=0,
        )
        result = validate_route([(0, 0, 0), (10, 0, 0)], scene)
        self.assertFalse(result.valid)
        self.assertIn(CHECK_DISTANCE, result.failed_checks)
        self.assertAlmostEqual(result.length_m, 10.0)

    def test_route_endpoints_must_match_scene(self):
        scene = make_scene(
            start=(0, 0, 0),
            goal=(1, 0, 0),
            max_distance=100,
            clearance=0,
        )
        wrong_start = validate_route([(0.1, 0, 0), (1, 0, 0)], scene)
        self.assertIn(CHECK_ENDPOINTS, wrong_start.failed_checks)

        wrong_goal = validate_route([(0, 0, 0), (0.9, 0, 0)], scene)
        self.assertIn(CHECK_ENDPOINTS, wrong_goal.failed_checks)

    def test_waypoint_count_limits(self):
        scene = make_scene(
            start=(0, 0, 0),
            goal=(1, 0, 0),
            max_distance=100,
            clearance=0,
        )
        single = validate_route([(0, 0, 0)], scene)
        self.assertIn(CHECK_WAYPOINT_COUNT, single.failed_checks)

        many = [(index / 30.0, 0, 0) for index in range(31)]
        too_many = validate_route(many, scene)
        self.assertIn(CHECK_WAYPOINT_COUNT, too_many.failed_checks)
        self.assertEqual(too_many.failed_checks, (CHECK_WAYPOINT_COUNT,))

    def test_zero_thickness_box(self):
        plane = box(minimum=(4, 3, 0), maximum=(6, 3, 5))
        touch_scene = make_scene(
            start=(5, 1, 2),
            goal=(5, 5, 2),
            clearance=0,
            max_distance=100,
            obstacles=(plane,),
        )
        touching = validate_route([(5, 1, 2), (5, 5, 2)], touch_scene)
        self.assertTrue(touching.valid)
        self.assertEqual(touching.min_clearance_m, 0.0)

        clearance_scene = make_scene(
            start=(5, 1, 2),
            goal=(5, 5, 2),
            clearance=0.5,
            max_distance=100,
            obstacles=(plane,),
        )
        too_close = validate_route([(5, 1, 2), (5, 5, 2)], clearance_scene)
        self.assertFalse(too_close.valid)
        self.assertIn(CHECK_OBSTACLE_CLEARANCE, too_close.failed_checks)

    def test_multiple_overlapping_obstacles_use_smallest_distance(self):
        scene = make_scene(
            start=(1, 2.5, 2),
            goal=(9, 2.5, 2),
            max_distance=100,
            clearance=0.5,
            obstacles=(
                box(),
                box("O2", (5, 2.8, 0), (6.5, 6, 5)),
            ),
        )
        result = validate_route([(1, 2.5, 2), (9, 2.5, 2)], scene)
        self.assertAlmostEqual(result.min_clearance_m, 0.3)
        self.assertFalse(result.valid)
        self.assertIn(CHECK_OBSTACLE_CLEARANCE, result.failed_checks)

    def test_zero_clearance_boundary_touch_is_valid(self):
        scene = make_scene(
            start=(1, 3, 2),
            goal=(9, 3, 2),
            clearance=0,
            max_distance=100,
            obstacles=(box(),),
        )
        result = validate_route([(1, 3, 2), (9, 3, 2)], scene)
        self.assertTrue(result.valid)
        self.assertEqual(result.min_clearance_m, 0.0)

    def test_zero_clearance_interior_penetration_is_invalid(self):
        scene = make_scene(
            start=(1, 5, 2),
            goal=(9, 5, 2),
            clearance=0,
            max_distance=100,
            obstacles=(box(),),
        )
        result = validate_route([(1, 5, 2), (9, 5, 2)], scene)
        self.assertFalse(result.valid)
        self.assertIn(CHECK_OBSTACLE_CLEARANCE, result.failed_checks)
        self.assertEqual(result.min_clearance_m, 0.0)

    def test_empty_obstacles_report_infinite_clearance(self):
        scene = make_scene(clearance=0.5)
        result = validate_route([(1, 5, 2), (9, 5, 2)], scene)
        self.assertTrue(result.valid)
        self.assertTrue(math.isinf(result.min_clearance_m))


class InputValidationTests(unittest.TestCase):
    def test_rejects_non_finite_coordinates(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(GeometryError):
                    euclidean_distance((0, 0, 0), (bad, 0, 0))
                with self.assertRaises(GeometryError):
                    point_to_aabb_distance((bad, 0, 0), BOX_MIN, BOX_MAX)

    def test_rejects_booleans_as_coordinates(self):
        with self.assertRaises(GeometryError):
            euclidean_distance((True, 0, 0), (0, 0, 0))
        with self.assertRaises(GeometryError):
            point_to_aabb_distance((0, 0, 0), (False, 0, 0), BOX_MAX)
        with self.assertRaises(GeometryError):
            segment_to_aabb_min_distance((0, 0, 0), (1, 1, 1), BOX_MIN, (1, True, 1))

    def test_rejects_wrong_point_length(self):
        with self.assertRaises(GeometryError):
            euclidean_distance((0, 0), (0, 0, 0))
        with self.assertRaises(GeometryError):
            route_length([(0, 0, 0), (1, 1)])

    def test_rejects_inverted_box(self):
        with self.assertRaises(GeometryError):
            point_to_aabb_distance((0, 0, 0), (2, 0, 0), (1, 1, 1))

    def test_validate_route_rejects_bad_coordinates(self):
        scene = make_scene(clearance=0)
        with self.assertRaises(GeometryError):
            validate_route([(0, 0, 0), (1, 1, True)], scene)
        with self.assertRaises(GeometryError):
            validate_route([(0, 0, 0), (float("inf"), 0, 0)], scene)


if __name__ == "__main__":
    unittest.main()
