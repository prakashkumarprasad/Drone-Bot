import json
import tempfile
import unittest
from pathlib import Path

from nav_agent.planner import RouteCandidate
from nav_agent.results import (
    ResultError,
    build_error_result,
    build_result,
    filter_rejected_routes,
    rank_routes,
    scene_id_from_path,
    validate_result,
    write_result,
)
from nav_agent.scene_io import load_scene

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "datasets"


def candidate(waypoints, length, clearance):
    return RouteCandidate(
        waypoints=tuple(tuple(point) for point in waypoints),
        length_m=length,
        min_clearance_m=clearance,
    )


class RankingTests(unittest.TestCase):
    def test_shortest_primary_and_higher_clearance_tie_break(self):
        longer_but_clear = candidate(
            [[1, 5, 2], [0, 5, 2], [9, 5, 2]], 10.0005, 3.0
        )
        shorter_less_clear = candidate(
            [[1, 5, 2], [9, 5, 2]], 10.0, 0.5
        )
        ranked = rank_routes([shorter_less_clear, longer_but_clear], "shortest")
        self.assertIs(ranked[0], longer_but_clear)

    def test_shortest_fewer_waypoints_then_lexicographic(self):
        fewer = candidate([[1, 5, 2], [9, 5, 2]], 10.0, 1.0)
        more = candidate(
            [[1, 5, 2], [5, 5, 2], [9, 5, 2]], 10.0, 1.0
        )
        self.assertIs(rank_routes([more, fewer], "shortest")[0], fewer)

        first = candidate([[1, 0, 2], [9, 0, 2]], 10.0, 1.0)
        second = candidate([[1, 1, 2], [9, 1, 2]], 10.0, 1.0)
        self.assertIs(rank_routes([second, first], "shortest")[0], first)

    def test_clearance_primary_and_shorter_length_tie_break(self):
        safer_slower = candidate([[1, 5, 2], [9, 5, 2]], 12.0, 4.0)
        less_safe_faster = candidate(
            [[1, 5, 2], [0, 5, 2], [9, 5, 2]], 11.0, 3.9995
        )
        ranked = rank_routes([less_safe_faster, safer_slower], "clearance")
        self.assertIs(ranked[0], less_safe_faster)

        same_clearance_faster = candidate([[1, 5, 2], [9, 5, 2]], 11.0, 4.0)
        ranked = rank_routes(
            [safer_slower, same_clearance_faster], "clearance"
        )
        self.assertIs(ranked[0], same_clearance_faster)

    def test_invalid_preference_is_rejected(self):
        with self.assertRaises(ResultError):
            rank_routes([], "fastest")


class ErrorResultTests(unittest.TestCase):
    def test_fallback_error_result_is_schema_valid(self):
        result = build_error_result(
            "A", "Find routes.", "MALFORMED_INPUT", "scene is broken"
        )
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["schema_version"], "1.0")
        self.assertEqual(result["routes"], [])
        self.assertIsNone(result["recommended_route_id"])
        self.assertIsNone(result["constraints_applied"])
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["max_attempts"], 12)

    def test_scene_id_falls_back_for_unreadable_missing_id_and_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            malformed = root / "case_z.json"
            malformed.write_text("{not json", encoding="utf-8")
            missing_id = root / "case_y.json"
            missing_id.write_text(json.dumps({"bounds": {}}), encoding="utf-8")
            no_id = root / "case_w.json"
            no_id.write_text(json.dumps({"id": "  "}), encoding="utf-8")

            self.assertEqual(scene_id_from_path(malformed), "case_z")
            self.assertEqual(scene_id_from_path(missing_id), "case_y")
            self.assertEqual(scene_id_from_path(no_id), "case_w")
            self.assertEqual(
                scene_id_from_path(root / "does_not_exist.json"),
                "does_not_exist",
            )
            self.assertEqual(scene_id_from_path(None), "unknown")

    def test_write_result_creates_missing_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "deeper" / "result.json"
            result = build_error_result(
                "A", "Find routes.", "OTHER", "no route result"
            )
            write_result(target, result)
            self.assertTrue(target.is_file())
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["status"], "error")


class RejectedRouteShapeTests(unittest.TestCase):
    def setUp(self):
        self.scene = load_scene(DATASETS / "case_a.json")

    def test_only_schema_safe_rejected_routes_are_kept(self):
        valid = {
            "waypoints": [[1, 5, 2], [9, 5, 2]],
            "failed_checks": ["obstacle_clearance"],
        }
        malformed = [
            {"waypoints": [[1, 5, 2]], "failed_checks": ["bounds"]},
            {
                "waypoints": [[1, 5, 2] for _ in range(31)],
                "failed_checks": ["bounds"],
            },
            {"waypoints": [[1, 5], [9, 5, 2]], "failed_checks": ["bounds"]},
            {"waypoints": [[True, 5, 2], [9, 5, 2]], "failed_checks": ["bounds"]},
            {
                "waypoints": [[float("nan"), 5, 2], [9, 5, 2]],
                "failed_checks": ["bounds"],
            },
            {"waypoints": [[1, 5, 2], [9, 5, 2]], "failed_checks": ["endpoints"]},
            {"waypoints": [[1, 5, 2], [9, 5, 2]], "failed_checks": []},
            {"waypoints": [[1, 5, 2], [9, 5, 2]], "failed_checks": ["bogus"]},
        ]

        included, omitted = filter_rejected_routes([valid, *malformed])
        self.assertEqual(len(included), 1)
        self.assertEqual(included[0]["failed_checks"], ["obstacle_clearance"])
        self.assertEqual(len(omitted), len(malformed))

    def test_result_omits_unsupported_rejected_diagnostics(self):
        result = build_result(
            scene=self.scene,
            scene_id=self.scene.id,
            request="Find routes.",
            status="partial",
            routes=[candidate([[1, 5, 2], [9, 5, 2]], 8.0, 0.5)],
            attempts=12,
            preference="shortest",
            rejected_diagnostics=[
                {
                    "waypoints": [[1, 5, 2], [9, 5, 2]],
                    "failed_checks": ["obstacle_clearance"],
                },
                {
                    "waypoints": [[1, 5, 2]],
                    "failed_checks": ["bounds"],
                },
            ],
        )
        validate_result(result)
        self.assertEqual(len(result["rejected_routes"]), 1)
        self.assertEqual(
            result["rejected_routes"][0]["failed_checks"],
            ["obstacle_clearance"],
        )


class StatusCountTests(unittest.TestCase):
    def setUp(self):
        self.scene = load_scene(DATASETS / "case_a.json")

    def test_ok_requires_three_routes(self):
        with self.assertRaises(ResultError):
            build_result(
                scene=self.scene,
                scene_id=self.scene.id,
                request="Find routes.",
                status="ok",
                routes=[candidate([[1, 5, 2], [9, 5, 2]], 8.0, 0.5)],
                attempts=1,
                preference="shortest",
            )

    def test_infeasible_requires_proof(self):
        result = build_result(
            scene=self.scene,
            scene_id=self.scene.id,
            request="Find routes.",
            status="infeasible",
            routes=[],
            attempts=1,
            preference="shortest",
            proof={"code": "WALL_SEPARATES_START_GOAL", "detail": "wall blocks the corridor"},
        )
        validate_result(result)
        self.assertEqual(result["shortfall"]["kind"], "proven")
        self.assertEqual(
            result["shortfall"]["code"], "WALL_SEPARATES_START_GOAL"
        )

    def test_empty_obstacles_are_rejected_as_unsupported(self):
        empty_scene = load_scene(DATASETS / "case_a.json")
        from dataclasses import replace

        with self.assertRaises(ResultError):
            build_result(
                scene=replace(empty_scene, obstacles=()),
                scene_id="empty",
                request="Find routes.",
                status="not_found",
                routes=[],
                attempts=12,
                preference="shortest",
            )


if __name__ == "__main__":
    unittest.main()
