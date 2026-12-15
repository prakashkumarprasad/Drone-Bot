import json
import tempfile
import unittest
from pathlib import Path

from nav_agent.scene_io import SceneError, load_scene

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "datasets"


def valid_scene() -> dict:
    return {
        "id": "test",
        "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
        "start": [1, 5, 2],
        "goal": [9, 5, 2],
        "max_altitude": 9,
        "max_distance": 30,
        "clearance": 0.5,
        "obstacles": [{"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]}],
        "preference": "shortest",
    }


class PublicSceneTests(unittest.TestCase):
    def test_loads_all_public_cases(self):
        expected = {
            "case_a.json": ("A", ["O1"], 9.0),
            "case_b.json": ("B", ["O1", "O2"], 4.0),
            "case_c.json": ("C", ["wall"], 9.0),
        }
        for filename, (scene_id, obstacle_ids, max_altitude) in expected.items():
            with self.subTest(filename=filename):
                scene = load_scene(DATASETS / filename)
                self.assertEqual(scene.id, scene_id)
                self.assertEqual(scene.start, (1.0, 5.0, 2.0))
                self.assertEqual(scene.goal, (9.0, 5.0, 2.0))
                self.assertEqual(scene.bounds.min, (0.0, 0.0, 0.0))
                self.assertEqual(scene.bounds.max, (10.0, 10.0, 10.0))
                self.assertEqual(scene.max_altitude, max_altitude)
                self.assertEqual(scene.max_distance, 30.0)
                self.assertEqual(scene.clearance, 0.5)
                self.assertEqual(scene.preference, "shortest")
                self.assertEqual([o.id for o in scene.obstacles], obstacle_ids)


class SceneValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def write_scene(self, data) -> Path:
        path = self.tmp_path / "scene.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def write_raw(self, text: str) -> Path:
        path = self.tmp_path / "scene.json"
        path.write_text(text, encoding="utf-8")
        return path

    def assert_invalid(self, data, message_part: str) -> None:
        with self.assertRaises(SceneError) as context:
            load_scene(self.write_scene(data))
        self.assertIn(message_part, str(context.exception))

    def test_preference_defaults_to_shortest(self):
        data = valid_scene()
        del data["preference"]
        scene = load_scene(self.write_scene(data))
        self.assertEqual(scene.preference, "shortest")

    def test_rejects_missing_required_field(self):
        data = valid_scene()
        del data["bounds"]
        self.assert_invalid(data, "missing required field(s): bounds")

    def test_rejects_wrong_point_length(self):
        data = valid_scene()
        data["start"] = [1, 5]
        self.assert_invalid(data, "start must be an array of exactly 3 numbers")

    def test_rejects_non_finite_number(self):
        data = valid_scene()
        data["max_distance"] = float("inf")
        self.assert_invalid(data, "max_distance must be a finite number")

    def test_rejects_bool_as_number(self):
        data = valid_scene()
        data["start"] = [1, True, 2]
        self.assert_invalid(data, "start[1] must be a finite number")

    def test_rejects_inverted_bounds(self):
        data = valid_scene()
        data["bounds"]["max"] = [-1, 10, 10]
        self.assert_invalid(data, "bounds.min[0] must be <= bounds.max[0]")

    def test_rejects_inverted_obstacle(self):
        data = valid_scene()
        data["obstacles"][0]["max"] = [6, 2, 5]
        self.assert_invalid(
            data, "obstacles[0].min[1] must be <= obstacles[0].max[1]"
        )

    def test_rejects_duplicate_obstacle_ids(self):
        data = valid_scene()
        data["obstacles"].append({"id": "O1", "min": [0, 0, 0], "max": [1, 1, 1]})
        self.assert_invalid(data, "duplicates obstacle id 'O1'")

    def test_rejects_invalid_preference(self):
        data = valid_scene()
        data["preference"] = "fastest"
        self.assert_invalid(data, "preference must be 'shortest' or 'clearance'")

    def test_rejects_non_positive_max_distance(self):
        data = valid_scene()
        data["max_distance"] = 0
        self.assert_invalid(data, "max_distance must be greater than 0")

    def test_rejects_negative_clearance(self):
        data = valid_scene()
        data["clearance"] = -0.1
        self.assert_invalid(data, "clearance must be greater than or equal to 0")

    def test_rejects_bool_max_altitude(self):
        data = valid_scene()
        data["max_altitude"] = True
        self.assert_invalid(data, "max_altitude must be a finite number")

    def test_rejects_empty_scene_id(self):
        data = valid_scene()
        data["id"] = "   "
        self.assert_invalid(data, "id must be a non-empty string")

    def test_rejects_bounds_not_object(self):
        data = valid_scene()
        data["bounds"] = []
        self.assert_invalid(data, "bounds must be a JSON object")

    def test_rejects_obstacles_not_array(self):
        data = valid_scene()
        data["obstacles"] = {}
        self.assert_invalid(data, "obstacles must be an array")

    def test_rejects_obstacle_not_object(self):
        data = valid_scene()
        data["obstacles"] = ["O1"]
        self.assert_invalid(data, "obstacles[0] must be a JSON object")

    def test_rejects_missing_obstacle_id(self):
        data = valid_scene()
        del data["obstacles"][0]["id"]
        self.assert_invalid(data, "obstacles[0] is missing required field(s): id")

    def test_rejects_top_level_not_object(self):
        self.assert_invalid([], "scene must be a JSON object")

    def test_rejects_invalid_json(self):
        with self.assertRaises(SceneError) as context:
            load_scene(self.write_raw("{not json"))
        self.assertIn("is not valid JSON", str(context.exception))

    def test_rejects_missing_file(self):
        with self.assertRaises(SceneError) as context:
            load_scene(self.tmp_path / "missing.json")
        self.assertIn("cannot read scene file", str(context.exception))

    def test_allows_zero_thickness_obstacle(self):
        data = valid_scene()
        data["obstacles"][0]["max"] = [6, 3, 5]
        scene = load_scene(self.write_scene(data))
        self.assertEqual(scene.obstacles[0].min[1], scene.obstacles[0].max[1])


class SuppliedSchemaTests(unittest.TestCase):
    def test_schema_is_the_supplied_schema(self):
        schema = json.loads(
            (PROJECT_ROOT / "schema" / "result.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual(schema["$id"], "urn:vavetek:nav-agent-result:1.0")
        self.assertEqual(schema["properties"]["schema_version"]["const"], "1.0")
        self.assertEqual(schema["properties"]["max_attempts"]["const"], 12)


if __name__ == "__main__":
    unittest.main()
