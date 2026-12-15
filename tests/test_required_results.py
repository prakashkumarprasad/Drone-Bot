"""Independent checks of the four required public result files.

These tests never trust the serialized validation flags or metrics.  They
rebuild each scene from the supplied dataset plus the result's applied
constraints, rerun the exact full-segment validator, recompute ranking and
distinctness, and revalidate every file against the supplied schema.
"""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from nav_agent.geometry import validate_route
from nav_agent.planner import (
    PROOF_WALL_SEPARATES_START_GOAL,
    RouteCandidate,
    prove_infeasibility,
    routes_are_distinct,
)
from nav_agent.results import rank_routes, validate_result
from nav_agent.scene_io import load_scene

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
DATASETS = PROJECT_ROOT / "datasets"

CASES = {
    "result_A.json": {
        "dataset": "case_a.json",
        "request": "Find three routes and recommend the shortest.",
        "status": "ok",
        "preference": "shortest",
        "attempts": 1,
    },
    "result_B.json": {
        "dataset": "case_b.json",
        "request": "Use case B obstacles and limit altitude to 4 m.",
        "status": "ok",
        "preference": "shortest",
        "attempts": 1,
    },
    "result_B_clearance.json": {
        "dataset": "case_b.json",
        "request": (
            "Now find the route with the greatest clearance among the "
            "feasible routes."
        ),
        "status": "ok",
        "preference": "clearance",
        "attempts": 1,
    },
    "result_C.json": {
        "dataset": "case_c.json",
        "request": "Find three routes and recommend the shortest.",
        "status": "infeasible",
        "preference": "shortest",
        "attempts": 1,
    },
}


def load_result(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))


def applied_scene(result, dataset):
    base = load_scene(DATASETS / dataset)
    constraints = result["constraints_applied"]
    return replace(
        base,
        start=tuple(float(value) for value in constraints["start"]),
        goal=tuple(float(value) for value in constraints["goal"]),
        max_altitude=float(constraints["max_altitude"]),
        max_distance=float(constraints["max_distance"]),
        clearance=float(constraints["clearance"]),
        preference=result["preference"] or base.preference,
    )


class RequiredResultTests(unittest.TestCase):
    def test_all_required_result_files_exist(self):
        for filename in CASES:
            with self.subTest(filename=filename):
                self.assertTrue((RESULTS / filename).is_file(), filename)

    def test_results_validate_against_supplied_schema(self):
        for filename, expected in CASES.items():
            with self.subTest(filename=filename):
                result = load_result(filename)
                validate_result(result)
                self.assertEqual(result["request"], expected["request"])
                self.assertEqual(result["schema_version"], "1.0")
                self.assertEqual(result["max_attempts"], 12)
                self.assertEqual(result["attempts"], expected["attempts"])
                self.assertGreaterEqual(result["attempts"], 1)
                self.assertLessEqual(result["attempts"], 12)

    def test_returned_routes_are_independently_revalidated(self):
        for filename, expected in CASES.items():
            with self.subTest(filename=filename):
                result = load_result(filename)
                if expected["status"] != "ok":
                    continue
                scene = applied_scene(result, expected["dataset"])
                self.assertEqual(result["status"], "ok")
                self.assertEqual(len(result["routes"]), 3)
                self.assertEqual(
                    result["recommended_route_id"], result["routes"][0]["id"]
                )

                rebuilt = []
                for index, route in enumerate(result["routes"], start=1):
                    waypoints = [
                        tuple(float(value) for value in point)
                        for point in route["waypoints"]
                    ]
                    self.assertGreaterEqual(len(waypoints), 2)
                    self.assertLessEqual(len(waypoints), 30)
                    self.assertEqual(waypoints[0], scene.start)
                    self.assertEqual(waypoints[-1], scene.goal)
                    self.assertEqual(route["id"], f"route-{index}")
                    self.assertEqual(route["rank"], index)
                    self.assertEqual(route["validation"]["status"], "valid")
                    self.assertTrue(all(route["validation"]["checks"].values()))

                    validation = validate_route(waypoints, scene)
                    self.assertTrue(validation.valid, validation.failed_checks)
                    self.assertTrue(all(validation.checks.values()))
                    self.assertAlmostEqual(
                        route["length_m"], validation.length_m, delta=0.001
                    )
                    self.assertAlmostEqual(
                        route["min_clearance_m"],
                        validation.min_clearance_m,
                        delta=0.001,
                    )
                    rebuilt.append(
                        RouteCandidate(
                            waypoints=tuple(waypoints),
                            length_m=validation.length_m,
                            min_clearance_m=validation.min_clearance_m,
                        )
                    )

                ranked = rank_routes(rebuilt, expected["preference"])
                self.assertEqual(
                    [route["waypoints"] for route in result["routes"]],
                    [
                        [[float(value) for value in point] for point in route.waypoints]
                        for route in ranked
                    ],
                )

                for first_index, first in enumerate(rebuilt):
                    for second in rebuilt[first_index + 1 :]:
                        self.assertTrue(
                            routes_are_distinct(
                                first.waypoints, second.waypoints
                            )
                        )

    def test_case_c_status_and_proof_are_independently_checked(self):
        result = load_result("result_C.json")
        scene = applied_scene(result, "case_c.json")
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(result["routes"], [])
        self.assertIsNone(result["recommended_route_id"])
        self.assertEqual(result["shortfall"]["kind"], "proven")
        self.assertEqual(
            result["shortfall"]["code"], PROOF_WALL_SEPARATES_START_GOAL
        )
        proof = prove_infeasibility(scene)
        self.assertIsNotNone(proof)
        self.assertEqual(proof.code, result["shortfall"]["code"])
        self.assertEqual(proof.obstacle_id, "wall")

    def test_session_run_preserves_constraints_and_reranks_only_preference(self):
        result_a = load_result("result_A.json")
        result_b = load_result("result_B.json")
        result_clear = load_result("result_B_clearance.json")

        constraints_a = result_a["constraints_applied"]
        constraints_b = result_b["constraints_applied"]
        constraints_clear = result_clear["constraints_applied"]

        self.assertEqual(result_b["scene_id"], "B")
        self.assertEqual(result_clear["scene_id"], "B")
        self.assertEqual(constraints_b["max_altitude"], 4.0)
        self.assertEqual(constraints_b["obstacle_ids"], ["O1", "O2"])
        self.assertEqual(result_b["preference"], "shortest")
        self.assertEqual(result_clear["preference"], "clearance")

        for field in ("start", "goal", "max_distance", "clearance"):
            self.assertEqual(constraints_b[field], constraints_a[field])
            self.assertEqual(constraints_clear[field], constraints_b[field])

        self.assertEqual(
            constraints_clear["obstacle_ids"], constraints_b["obstacle_ids"]
        )
        self.assertEqual(
            constraints_clear["max_altitude"], constraints_b["max_altitude"]
        )
        self.assertNotEqual(
            [route["waypoints"] for route in result_clear["routes"]],
            [route["waypoints"] for route in result_b["routes"]],
        )
        self.assertGreater(
            result_clear["routes"][0]["min_clearance_m"],
            result_b["routes"][0]["min_clearance_m"],
        )


if __name__ == "__main__":
    unittest.main()
