import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from nav_agent.geometry import validate_route
from nav_agent.planner import (
    DISTINCT_MIN_DISTANCE_M,
    PROOF_DISTANCE_LIMIT,
    PROOF_START_OR_GOAL_INVALID,
    PROOF_WALL_SEPARATES_START_GOAL,
    STRATEGIES,
    plan_routes,
    prove_infeasibility,
    routes_are_distinct,
    sample_route,
)
from nav_agent.scene_io import load_scene, parse_scene

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "datasets"


def make_scene(**overrides):
    data = {
        "id": "generic",
        "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
        "start": [1, 1, 1],
        "goal": [9, 1, 1],
        "max_altitude": 6,
        "max_distance": 40,
        "clearance": 0.5,
        "obstacles": [
            {"id": "O1", "min": [4, 0, 0], "max": [6, 2, 4]},
        ],
        "preference": "shortest",
    }
    data.update(overrides)
    return parse_scene(data)


class PublicCasePlannerTests(unittest.TestCase):
    def test_case_a_produces_three_valid_distinct_routes(self):
        scene = load_scene(DATASETS / "case_a.json")
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)

        self.assertIsNone(result.proof)
        self.assertFalse(result.search_exhausted)
        self.assertEqual(len(result.routes), 3)
        self.assertLessEqual(result.stats.nodes, 200)

        for candidate in result.routes:
            validation = validate_route(candidate.waypoints, scene)
            self.assertTrue(validation.valid, validation.failed_checks)
            self.assertAlmostEqual(candidate.length_m, validation.length_m, places=9)
            self.assertAlmostEqual(
                candidate.min_clearance_m, validation.min_clearance_m, places=9
            )
            self.assertEqual(candidate.waypoints[0], scene.start)
            self.assertEqual(candidate.waypoints[-1], scene.goal)
            self.assertGreaterEqual(len(candidate.waypoints), 2)
            self.assertLessEqual(len(candidate.waypoints), 30)

        for first_index, first in enumerate(result.routes):
            for second in result.routes[first_index + 1 :]:
                self.assertNotEqual(first.signature, second.signature)
                self.assertTrue(
                    routes_are_distinct(first.waypoints, second.waypoints),
                    (first.waypoints, second.waypoints),
                )

        self.assertTrue(
            any(
                any(point[2] > 5.0 for point in candidate.waypoints)
                for candidate in result.routes
            ),
            "expected at least one route to detour above the obstacle",
        )

    def test_case_b_finds_route_under_altitude_four(self):
        scene = load_scene(DATASETS / "case_b.json")
        self.assertEqual(scene.max_altitude, 4.0)

        result = plan_routes(scene, strategy="horizontal_first", max_routes=3)

        self.assertIsNone(result.proof)
        self.assertFalse(result.search_exhausted)
        self.assertGreaterEqual(len(result.routes), 1)
        for candidate in result.routes:
            validation = validate_route(candidate.waypoints, scene)
            self.assertTrue(validation.valid, validation.failed_checks)
            self.assertTrue(all(point[2] <= 4.0 for point in candidate.waypoints))
            self.assertLessEqual(len(candidate.waypoints), 30)

    def test_case_b_also_has_route_from_alternate_paths(self):
        scene = load_scene(DATASETS / "case_b.json")
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)
        self.assertGreaterEqual(len(result.routes), 1)
        for candidate in result.routes:
            self.assertTrue(validate_route(candidate.waypoints, scene).valid)

    def test_case_c_wall_is_proven_separated(self):
        scene = load_scene(DATASETS / "case_c.json")

        proof = prove_infeasibility(scene)
        self.assertIsNotNone(proof)
        self.assertEqual(proof.code, PROOF_WALL_SEPARATES_START_GOAL)
        self.assertEqual(proof.obstacle_id, "wall")

        result = plan_routes(scene)
        self.assertEqual(result.routes, ())
        self.assertIsNotNone(result.proof)
        self.assertEqual(result.proof.code, PROOF_WALL_SEPARATES_START_GOAL)
        self.assertFalse(result.search_exhausted)


class ExactClearanceRegressionTests(unittest.TestCase):
    def test_case_b_finds_exact_clearance_corridor_route(self):
        scene = load_scene(DATASETS / "case_b.json")
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)

        self.assertFalse(result.search_exhausted)
        expected = (
            (1.0, 5.0, 2.0),
            (3.4, 2.5, 2.0),
            (6.6, 2.5, 2.0),
            (9.0, 5.0, 2.0),
        )
        matches = [
            candidate
            for candidate in result.routes
            if candidate.waypoints == expected
        ]
        self.assertEqual(len(matches), 1)
        candidate = matches[0]
        validation = validate_route(candidate.waypoints, scene)
        self.assertTrue(validation.valid, validation.failed_checks)
        self.assertAlmostEqual(
            candidate.length_m,
            2.0 * math.hypot(2.4, 2.5) + 3.2,
            places=9,
        )
        self.assertAlmostEqual(candidate.min_clearance_m, 0.5, places=9)

    def test_case_b_shortest_returns_three_distinct_valid_routes(self):
        scene = load_scene(DATASETS / "case_b.json")
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)
        expected = (
            (1.0, 5.0, 2.0),
            (3.4, 2.5, 2.0),
            (6.6, 2.5, 2.0),
            (9.0, 5.0, 2.0),
        )

        self.assertEqual(len(result.routes), 3)
        self.assertEqual(result.routes[0].waypoints, expected)
        for candidate in result.routes:
            validation = validate_route(candidate.waypoints, scene)
            self.assertTrue(validation.valid, validation.failed_checks)
        for index, first in enumerate(result.routes):
            for second in result.routes[index + 1 :]:
                self.assertTrue(
                    routes_are_distinct(first.waypoints, second.waypoints)
                )

    def test_case_b_clearance_preference_uses_bounds_corner_route(self):
        scene = replace(
            load_scene(DATASETS / "case_b.json"),
            preference="clearance",
        )
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)

        self.assertGreaterEqual(len(result.routes), 1)
        expected = (
            (1.0, 5.0, 2.0),
            (0.0, 10.0, 2.0),
            (10.0, 10.0, 2.0),
            (9.0, 5.0, 2.0),
        )
        best = result.routes[0]
        self.assertEqual(best.waypoints, expected)
        validation = validate_route(best.waypoints, scene)
        self.assertTrue(validation.valid, validation.failed_checks)
        self.assertAlmostEqual(best.min_clearance_m, 3.0, places=9)
        self.assertAlmostEqual(
            best.length_m,
            2.0 * math.hypot(1.0, 5.0) + 10.0,
            places=9,
        )

    def test_case_b_clearance_preference_returns_three_ranked_routes(self):
        scene = replace(
            load_scene(DATASETS / "case_b.json"),
            preference="clearance",
        )
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)

        self.assertFalse(result.search_exhausted)
        self.assertEqual(len(result.routes), 3)
        clearances = [candidate.min_clearance_m for candidate in result.routes]
        self.assertEqual(clearances, sorted(clearances, reverse=True))
        for candidate in result.routes:
            validation = validate_route(candidate.waypoints, scene)
            self.assertTrue(validation.valid, validation.failed_checks)
        for index, first in enumerate(result.routes):
            for second in result.routes[index + 1 :]:
                self.assertTrue(
                    routes_are_distinct(first.waypoints, second.waypoints)
                )

    def test_case_b_graph_stays_compact(self):
        scene = load_scene(DATASETS / "case_b.json")
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)
        self.assertEqual(len(result.routes), 3)
        self.assertLessEqual(result.stats.nodes, 40)

    def test_case_a_graph_stays_compact(self):
        scene = load_scene(DATASETS / "case_a.json")
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)
        self.assertEqual(len(result.routes), 3)
        self.assertLessEqual(result.stats.nodes, 40)

    def test_generic_two_obstacle_gap_finds_exact_clearance_route(self):
        scene = make_scene(
            bounds={"min": [0, 0, 0], "max": [12, 8, 6]},
            start=[1, 4, 1],
            goal=[11, 4, 1],
            max_altitude=2,
            max_distance=30,
            clearance=0.75,
            obstacles=[
                {"id": "lower", "min": [5, 0, 0], "max": [7, 2, 6]},
                {"id": "upper", "min": [5, 3.5, 0], "max": [7, 8, 6]},
            ],
        )
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)

        self.assertIsNone(result.proof)
        self.assertGreaterEqual(len(result.routes), 1)
        best = result.routes[0]
        validation = validate_route(best.waypoints, scene)
        self.assertTrue(validation.valid, validation.failed_checks)
        self.assertAlmostEqual(best.min_clearance_m, 0.75, places=9)
        self.assertAlmostEqual(
            best.length_m,
            2.0 * math.hypot(3.15, 1.25) + 3.7,
            places=9,
        )
        self.assertTrue(any(abs(point[1] - 2.75) <= 1e-9 for point in best.waypoints))

    def test_generic_obstacle_near_bounds_uses_exact_clearance_offset(self):
        scene = make_scene(
            bounds={"min": [0, 0, 0], "max": [10, 8, 10]},
            start=[1, 5, 2],
            goal=[9, 5, 2],
            max_altitude=4,
            max_distance=30,
            clearance=0.5,
            obstacles=[
                {"id": "tall", "min": [4, 0, 0], "max": [6, 7.5, 10]},
            ],
        )
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)

        self.assertIsNone(result.proof)
        self.assertGreaterEqual(len(result.routes), 1)
        best = result.routes[0]
        validation = validate_route(best.waypoints, scene)
        self.assertTrue(validation.valid, validation.failed_checks)
        self.assertAlmostEqual(best.min_clearance_m, 0.5, places=9)
        self.assertLess(best.length_m, 11.5)
        self.assertTrue(any(abs(point[1] - 8.0) <= 1e-9 for point in best.waypoints))


class GenericScenePlannerTests(unittest.TestCase):
    def test_generic_box_produces_valid_routes(self):
        scene = make_scene(
            start=[2, 4, 1],
            goal=[8, 6, 1],
            max_altitude=7,
            bounds={"min": [0, 0, 0], "max": [9, 9, 7]},
            obstacles=[
                {"id": "box", "min": [4, 2, 0], "max": [6, 6, 4]},
            ],
        )
        result = plan_routes(scene, strategy="alternate_paths", max_routes=3)
        self.assertIsNone(result.proof)
        self.assertGreaterEqual(len(result.routes), 1)
        for candidate in result.routes:
            self.assertTrue(validate_route(candidate.waypoints, scene).valid)

    def test_generic_scene_uses_vertical_detour_when_horizontal_blocked(self):
        scene = make_scene(
            start=[1, 5, 2],
            goal=[9, 5, 2],
            max_altitude=8,
            obstacles=[
                {"id": "tall", "min": [4, 0, 0], "max": [6, 10, 4]},
            ],
        )
        result = plan_routes(scene, strategy="vertical_first", max_routes=1)
        self.assertIsNone(result.proof)
        self.assertGreaterEqual(len(result.routes), 1)
        candidate = result.routes[0]
        self.assertTrue(validate_route(candidate.waypoints, scene).valid)
        self.assertTrue(any(point[2] > 4.0 for point in candidate.waypoints))

    def test_generic_scene_does_not_claim_wall_when_altitude_allows_escape(self):
        scene = make_scene(
            start=[1, 5, 2],
            goal=[9, 5, 2],
            max_altitude=9,
            obstacles=[
                {"id": "partial_wall", "min": [4, 0, 0], "max": [6, 10, 4]},
            ],
        )
        self.assertIsNone(prove_infeasibility(scene))
        result = plan_routes(scene, strategy="vertical_first")
        self.assertGreaterEqual(len(result.routes), 1)

    def test_invalid_start_inside_obstacle_is_proven(self):
        scene = make_scene(start=[5, 1, 2])
        proof = prove_infeasibility(scene)
        self.assertIsNotNone(proof)
        self.assertEqual(proof.code, PROOF_START_OR_GOAL_INVALID)

    def test_goal_outside_bounds_is_proven(self):
        scene = make_scene(goal=[11, 1, 1])
        proof = prove_infeasibility(scene)
        self.assertIsNotNone(proof)
        self.assertEqual(proof.code, PROOF_START_OR_GOAL_INVALID)

    def test_goal_above_altitude_is_proven(self):
        scene = make_scene(goal=[9, 1, 7], max_altitude=6)
        proof = prove_infeasibility(scene)
        self.assertIsNotNone(proof)
        self.assertEqual(proof.code, PROOF_START_OR_GOAL_INVALID)

    def test_direct_distance_over_limit_is_proven(self):
        scene = make_scene(
            start=[1, 1, 1],
            goal=[9, 1, 1],
            max_distance=5,
            obstacles=[
                {"id": "tiny", "min": [4, 4, 0], "max": [5, 5, 1]},
            ],
        )
        proof = prove_infeasibility(scene)
        self.assertIsNotNone(proof)
        self.assertEqual(proof.code, PROOF_DISTANCE_LIMIT)

    def test_two_obstacles_with_subclearance_gap_exhaust_search_without_proof(self):
        scene = make_scene(
            start=[1, 5, 2],
            goal=[9, 5, 2],
            max_altitude=9,
            obstacles=[
                {"id": "lower", "min": [4, 0, 0], "max": [6, 4.9, 10]},
                {"id": "upper", "min": [4, 5.1, 0], "max": [6, 10, 10]},
            ],
        )
        self.assertIsNone(prove_infeasibility(scene))

        result = plan_routes(scene)
        self.assertEqual(result.routes, ())
        self.assertIsNone(result.proof)
        self.assertTrue(result.search_exhausted)

    def test_wall_proof_respects_altitude_cap(self):
        scene = make_scene(
            start=[1, 5, 2],
            goal=[9, 5, 2],
            max_altitude=3,
            obstacles=[
                {"id": "low_wall", "min": [4, 0, 0], "max": [6, 10, 4]},
            ],
        )
        proof = prove_infeasibility(scene)
        self.assertIsNotNone(proof)
        self.assertEqual(proof.code, PROOF_WALL_SEPARATES_START_GOAL)
        self.assertEqual(proof.obstacle_id, "low_wall")

    def test_wall_proof_rejects_rounded_corner_corridor(self):
        scene = make_scene(
            start=[1, 5, 2],
            goal=[9, 5, 2],
            max_altitude=10,
            obstacles=[
                {"id": "almost_wall", "min": [4, 0, 0], "max": [6, 9.6, 9.6]},
            ],
        )
        # Expanded by 0.5 m this box covers the cross-section, but the corner
        # (10, 10) is sqrt(0.4^2 + 0.4^2) > 0.5 m from the true AABB, so a
        # clearance-legal rounded-corner route may exist. Do not claim proof.
        self.assertIsNone(prove_infeasibility(scene))

    def test_zero_clearance_wall_boundary_touch_is_not_falsely_proven(self):
        scene = make_scene(
            start=[1, 5, 2],
            goal=[9, 5, 2],
            max_altitude=10,
            clearance=0.0,
            obstacles=[
                {"id": "flush_wall", "min": [4, 0, 0], "max": [6, 10, 10]},
            ],
        )
        # At zero clearance the obstacle boundary is legal, so a path may hug
        # y=0 or z=10. Only an obstacle that strictly contains the allowed
        # cross-section can be a proof.
        self.assertIsNone(prove_infeasibility(scene))

    def test_empty_obstacle_scene_returns_direct_route(self):
        scene = make_scene(obstacles=[])
        result = plan_routes(scene)
        self.assertIsNotNone(result)
        self.assertEqual(len(result.routes), 1)
        self.assertEqual(result.routes[0].waypoints, (scene.start, scene.goal))


class TemporarySceneFileTests(unittest.TestCase):
    def test_planner_reads_a_temporary_generic_scene_file(self):
        data = {
            "id": "temporary",
            "bounds": {"min": [0, 0, 0], "max": [8, 8, 8]},
            "start": [1, 2, 1],
            "goal": [7, 6, 1],
            "max_altitude": 7,
            "max_distance": 40,
            "clearance": 0.5,
            "obstacles": [
                {"id": "block", "min": [3, 1, 0], "max": [5, 5, 4]},
            ],
            "preference": "shortest",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "temporary_scene.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            scene = load_scene(path)
            result = plan_routes(scene, strategy="alternate_paths", max_routes=3)

        self.assertIsNone(result.proof)
        self.assertGreaterEqual(len(result.routes), 1)
        for candidate in result.routes:
            self.assertTrue(validate_route(candidate.waypoints, scene).valid)


class DistinctnessTests(unittest.TestCase):
    def test_identical_routes_are_not_distinct(self):
        route = [(0, 0, 0), (10, 0, 0)]
        self.assertFalse(routes_are_distinct(route, route))

    def test_parallel_routes_one_metre_apart_are_not_distinct(self):
        first = [(0, 0, 0), (10, 0, 0)]
        second = [(0, 1, 0), (10, 1, 0)]
        self.assertFalse(routes_are_distinct(first, second))

    def test_parallel_routes_two_metres_apart_are_distinct(self):
        first = [(0, 0, 0), (10, 0, 0)]
        second = [(0, 2, 0), (10, 2, 0)]
        self.assertTrue(routes_are_distinct(first, second))
        self.assertTrue(routes_are_distinct(second, first))

    def test_exact_minimum_distance_is_accepted(self):
        first = [(0, 0, 0), (10, 0, 0)]
        second = [(0, DISTINCT_MIN_DISTANCE_M, 0), (10, DISTINCT_MIN_DISTANCE_M, 0)]
        self.assertTrue(routes_are_distinct(first, second))

    def test_one_far_sample_in_either_direction_is_enough(self):
        first = [(0, 0, 0), (10, 0, 0)]
        second = [(9, 2, 0), (10, 2, 0)]
        self.assertTrue(routes_are_distinct(first, second))
        self.assertTrue(routes_are_distinct(second, first))

    def test_sample_route_spacing_and_endpoints(self):
        route = [(0, 0, 0), (1, 0, 0)]
        samples = sample_route(route, interval=0.02)
        self.assertEqual(samples[0], (0.0, 0.0, 0.0))
        self.assertEqual(samples[-1], (1.0, 0.0, 0.0))
        self.assertGreater(len(samples), 40)
        for first, second in zip(samples, samples[1:]):
            self.assertLessEqual(math.dist(first, second), 0.02 + 1e-9)


class StrategyAndRetryTests(unittest.TestCase):
    def test_all_strategies_use_the_same_validator(self):
        scene = load_scene(DATASETS / "case_a.json")
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                result = plan_routes(scene, strategy=strategy, max_routes=2)
                for candidate in result.routes:
                    validation = validate_route(candidate.waypoints, scene)
                    self.assertTrue(validation.valid, validation.failed_checks)

    def test_different_strategies_produce_different_first_candidates(self):
        scene = load_scene(DATASETS / "case_a.json")
        horizontal = plan_routes(scene, strategy="horizontal_first", max_routes=1)
        vertical = plan_routes(scene, strategy="vertical_first", max_routes=1)

        self.assertGreaterEqual(len(horizontal.routes), 1)
        self.assertGreaterEqual(len(vertical.routes), 1)
        self.assertNotEqual(
            horizontal.routes[0].signature,
            vertical.routes[0].signature,
        )

    def test_repeated_attempt_does_not_return_existing_routes(self):
        scene = load_scene(DATASETS / "case_a.json")
        first = plan_routes(scene, strategy="alternate_paths", max_routes=2)
        self.assertEqual(len(first.routes), 2)

        second = plan_routes(
            scene,
            strategy="alternate_paths",
            max_routes=3,
            existing_routes=first.routes,
        )
        first_signatures = {candidate.signature for candidate in first.routes}
        for candidate in second.routes:
            self.assertNotIn(candidate.signature, first_signatures)
            self.assertTrue(validate_route(candidate.waypoints, scene).valid)

    def test_unknown_strategy_is_rejected(self):
        scene = load_scene(DATASETS / "case_a.json")
        with self.assertRaises(ValueError):
            plan_routes(scene, strategy="not_a_strategy")


if __name__ == "__main__":
    unittest.main()
