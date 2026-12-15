import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain.messages import AIMessage

import run
from nav_agent.agent import (
    build_agent,
    create_initial_state,
    create_sqlite_saver,
    serialize_initial_state,
)
from nav_agent.results import validate_result
from nav_agent.scene_io import load_scene
from nav_agent.session import (
    load_session,
    make_active_run,
    new_session,
    save_session,
    scene_to_constraints,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASE_A = PROJECT_ROOT / "datasets" / "case_a.json"
CASE_B = PROJECT_ROOT / "datasets" / "case_b.json"


class ScriptedModel:
    """Offline stand-in for a LangChain chat model with tool binding."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def tool_call(name, args, call_id):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def success_responses(patch_args=None):
    return [
        tool_call("interpret_request_patch", patch_args or {}, "patch-1"),
        tool_call("plan_routes", {"strategy": "horizontal_first"}, "plan-1"),
        AIMessage(content="done"),
    ]


class CliParserTests(unittest.TestCase):
    def test_parses_required_arguments(self):
        args = run.build_parser().parse_args(
            [
                "--scene",
                "datasets/case_a.json",
                "--request",
                "Find routes.",
                "--out",
                "result.json",
            ]
        )
        self.assertEqual(args.scene, "datasets/case_a.json")
        self.assertEqual(args.request, "Find routes.")
        self.assertEqual(args.out, "result.json")
        self.assertIsNone(args.session)

    def test_parses_optional_session(self):
        args = run.build_parser().parse_args(
            [
                "--scene",
                "datasets/case_a.json",
                "--request",
                "Find routes.",
                "--out",
                "result.json",
                "--session",
                "session.json",
            ]
        )
        self.assertEqual(args.session, "session.json")

    def test_requires_scene_request_and_out(self):
        for missing in ("--scene", "--request", "--out"):
            with self.subTest(missing=missing):
                argv = ["--scene", "s.json", "--request", "r", "--out", "o.json"]
                index = argv.index(missing)
                del argv[index : index + 2]
                with self.assertRaises(SystemExit):
                    with contextlib.redirect_stderr(io.StringIO()):
                        run.build_parser().parse_args(argv)


class CliIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.checkpoint = self.tmp / "checkpoints.sqlite"
        self.logs = self.tmp / "logs"
        self.env = {
            "LLM_PROVIDER": "ollama",
            "LANGGRAPH_CHECKPOINT_DB": str(self.checkpoint),
            "NAV_AGENT_LOG_DIR": str(self.logs),
        }

    def run_cli(self, argv, responses, model=None):
        stub = model or ScriptedModel(responses)
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.dict(os.environ, self.env, clear=False):
            with patch("run.create_chat_model", return_value=stub):
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                    stderr
                ):
                    exit_code = run.main(argv)
        return exit_code, stdout.getvalue(), stderr.getvalue()

    def read_result(self, path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def test_success_writes_schema_valid_result_and_commits_session(self):
        out = self.tmp / "result.json"
        session_path = self.tmp / "session.json"
        argv = [
            "--scene",
            str(CASE_A),
            "--request",
            "Find three routes and recommend the shortest.",
            "--out",
            str(out),
            "--session",
            str(session_path),
        ]

        exit_code, _, stderr = self.run_cli(argv, success_responses())

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["request"], argv[3])
        self.assertEqual(len(result["routes"]), 3)
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["max_attempts"], 12)
        self.assertEqual(result["recommended_route_id"], result["routes"][0]["id"])

        session = load_session(session_path)
        self.assertIsNone(session["active_run"])
        self.assertEqual(len(session["cached_candidate_waypoints"]), 3)
        self.assertEqual(session["constraints"]["preference"], "shortest")

        log_files = list(self.logs.glob("*.jsonl"))
        self.assertEqual(len(log_files), 1)
        events = [
            json.loads(line)
            for line in log_files[0].read_text(encoding="utf-8").splitlines()
        ]
        names = {event["event"] for event in events}
        self.assertIn("run_start", names)
        self.assertIn("tool_call", names)
        self.assertIn("strategy", names)
        self.assertIn("validator_outcome", names)
        self.assertIn("decision", names)

    def test_session_preserves_unchanged_constraints_across_a_b_clearance(self):
        session_path = self.tmp / "session.json"
        result_a = self.tmp / "result_A.json"
        result_b = self.tmp / "result_B.json"
        result_clear = self.tmp / "result_B_clearance.json"

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                "Find three routes and recommend the shortest.",
                "--out",
                str(result_a),
                "--session",
                str(session_path),
            ],
            success_responses(),
        )
        self.assertEqual(exit_code, 0, stderr)
        before = load_session(session_path)["constraints"]

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                "Use case B obstacles and limit altitude to 4 m.",
                "--out",
                str(result_b),
                "--session",
                str(session_path),
            ],
            success_responses({"scene": "Case B", "max_altitude": 4.0}),
        )
        self.assertEqual(exit_code, 0, stderr)
        session_b = load_session(session_path)
        constraints_b = session_b["constraints"]
        self.assertEqual(session_b["scene_id"], "B")
        self.assertEqual(constraints_b["max_altitude"], 4.0)
        self.assertEqual(
            [item["id"] for item in constraints_b["obstacles"]], ["O1", "O2"]
        )
        self.assertEqual(constraints_b["start"], before["start"])
        self.assertEqual(constraints_b["goal"], before["goal"])
        self.assertEqual(constraints_b["bounds"], before["bounds"])
        self.assertEqual(constraints_b["max_distance"], before["max_distance"])
        self.assertEqual(constraints_b["clearance"], before["clearance"])
        self.assertEqual(constraints_b["preference"], "shortest")
        self.assertEqual(self.read_result(result_b)["status"], "ok")

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                "Now find the route with the greatest clearance among the feasible routes.",
                "--out",
                str(result_clear),
                "--session",
                str(session_path),
            ],
            success_responses({"preference": "clearance"}),
        )
        self.assertEqual(exit_code, 0, stderr)
        session_clear = load_session(session_path)
        constraints_clear = session_clear["constraints"]
        self.assertEqual(constraints_clear["preference"], "clearance")
        for field in (
            "start",
            "goal",
            "bounds",
            "max_distance",
            "clearance",
            "obstacles",
            "max_altitude",
        ):
            self.assertEqual(constraints_clear[field], constraints_b[field])
        result = self.read_result(result_clear)
        validate_result(result)
        self.assertEqual(result["preference"], "clearance")
        clearances = [route["min_clearance_m"] for route in result["routes"]]
        self.assertEqual(clearances, sorted(clearances, reverse=True))

    def test_same_command_resumes_when_no_checkpoint_exists(self):
        session_path = self.tmp / "session.json"
        out = self.tmp / "result.json"
        scene = load_scene(CASE_A)
        request = "Find three routes and recommend the shortest."
        thread_id = "resume-no-checkpoint"
        initial_state = create_initial_state(
            scene, request, source_scene_dir=CASE_A.parent
        )

        session = new_session(scene, CASE_A)
        session["active_run"] = make_active_run(
            thread_id=thread_id,
            request=request,
            scene_path=CASE_A,
            output_path=out,
            pending_constraints=scene_to_constraints(scene),
            initial_graph_input=serialize_initial_state(initial_state),
        )
        save_session(session_path, session)

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                request,
                "--out",
                str(out),
                "--session",
                str(session_path),
            ],
            success_responses(),
        )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(load_session(session_path)["active_run"])

    def test_same_command_resumes_from_sqlite_checkpoint(self):
        session_path = self.tmp / "session.json"
        out = self.tmp / "result.json"
        scene = load_scene(CASE_B)
        request = "Find three routes and recommend the shortest."
        thread_id = "resume-with-checkpoint"
        initial_state = create_initial_state(
            scene, request, source_scene_dir=CASE_B.parent
        )

        saver, connection = create_sqlite_saver(self.checkpoint)
        try:
            interrupted = ScriptedModel(
                [
                    tool_call("interpret_request_patch", {}, "patch-1"),
                    tool_call(
                        "plan_routes",
                        {"strategy": "vertical_first"},
                        "plan-1",
                    ),
                    RuntimeError("simulated interruption"),
                ]
            )
            graph = build_agent(interrupted, checkpointer=saver)
            config = {"configurable": {"thread_id": thread_id}}
            with self.assertRaises(RuntimeError):
                graph.invoke(initial_state, config, durability="sync")
            snapshot = graph.get_state(config)
            self.assertTrue(snapshot.next)
            self.assertEqual(snapshot.values["attempts"], 1)
        finally:
            connection.close()

        session = new_session(scene, CASE_B)
        session["active_run"] = make_active_run(
            thread_id=thread_id,
            request=request,
            scene_path=CASE_B,
            output_path=out,
            pending_constraints=scene_to_constraints(scene),
            initial_graph_input=serialize_initial_state(initial_state),
        )
        save_session(session_path, session)

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_B),
                "--request",
                request,
                "--out",
                str(out),
                "--session",
                str(session_path),
            ],
            [
                tool_call(
                    "plan_routes",
                    {"strategy": "horizontal_first"},
                    "plan-2",
                ),
                AIMessage(content="done"),
            ],
        )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["attempts"], 2)
        self.assertIsNone(load_session(session_path)["active_run"])

    def test_same_command_finalizes_from_completed_checkpoint_without_model(self):
        session_path = self.tmp / "session.json"
        out = self.tmp / "result.json"
        scene = load_scene(CASE_A)
        request = "Find three routes and recommend the shortest."
        thread_id = "completed-checkpoint"
        initial_state = create_initial_state(
            scene, request, source_scene_dir=CASE_A.parent
        )

        saver, connection = create_sqlite_saver(self.checkpoint)
        try:
            completed = ScriptedModel(success_responses())
            graph = build_agent(completed, checkpointer=saver)
            config = {"configurable": {"thread_id": thread_id}}
            graph.invoke(initial_state, config, durability="sync")
            snapshot = graph.get_state(config)
            self.assertEqual(snapshot.next, ())
            self.assertTrue(snapshot.values)
        finally:
            connection.close()

        session = new_session(scene, CASE_A)
        session["active_run"] = make_active_run(
            thread_id=thread_id,
            request=request,
            scene_path=CASE_A,
            output_path=out,
            pending_constraints=scene_to_constraints(scene),
            initial_graph_input=serialize_initial_state(initial_state),
        )
        save_session(session_path, session)

        unused_model = ScriptedModel([RuntimeError("model must not be called")])
        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                request,
                "--out",
                str(out),
                "--session",
                str(session_path),
            ],
            [],
            model=unused_model,
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(unused_model.calls, [])
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["routes"]), 3)
        self.assertIsNone(load_session(session_path)["active_run"])

    def test_cached_routes_revive_not_found_into_ok(self):
        from nav_agent.agent import ATTEMPTS_EXHAUSTED, AgentOutcome
        from nav_agent.planner import plan_routes

        scene = load_scene(CASE_A)
        cached = [
            [[float(value) for value in point] for point in route.waypoints]
            for route in plan_routes(scene, strategy="horizontal_first").routes
        ]
        outcome = AgentOutcome(
            status="not_found",
            routes=(),
            attempts=12,
            proof=None,
            error=None,
            stop_reason=ATTEMPTS_EXHAUSTED,
            thread_id="cached-thread",
        )
        log = run.EventLog(self.logs)
        result, cache = run._create_result(
            scene,
            "Find three routes.",
            outcome,
            {"rejected": []},
            cached,
            log,
        )
        validate_result(result)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["routes"]), 3)
        self.assertEqual(len(cache), 3)

    def test_different_request_is_blocked_and_preserves_active_run(self):
        session_path = self.tmp / "session.json"
        active_out = self.tmp / "active_result.json"
        new_out = self.tmp / "new_result.json"
        scene = load_scene(CASE_A)
        active_request = "Find three routes and recommend the shortest."
        initial_state = create_initial_state(
            scene, active_request, source_scene_dir=CASE_A.parent
        )

        session = new_session(scene, CASE_A)
        pending = make_active_run(
            thread_id="active-thread",
            request=active_request,
            scene_path=CASE_A,
            output_path=active_out,
            pending_constraints=scene_to_constraints(scene),
            initial_graph_input=serialize_initial_state(initial_state),
        )
        session["active_run"] = pending
        save_session(session_path, session)

        with patch(
            "run.create_chat_model",
            side_effect=AssertionError("model must not be called while blocked"),
        ):
            with patch.dict(os.environ, self.env, clear=False):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    exit_code = run.main(
                        [
                            "--scene",
                            str(CASE_A),
                            "--request",
                            "Use case B obstacles and limit altitude to 4 m.",
                            "--out",
                            str(new_out),
                            "--session",
                            str(session_path),
                        ]
                    )

        self.assertEqual(exit_code, 0, stderr.getvalue())
        result = self.read_result(new_out)
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "MALFORMED_INPUT")
        self.assertIn("interrupted run", result["error"]["message"])
        self.assertEqual(load_session(session_path)["active_run"], pending)

    def test_missing_output_and_log_directories_are_created(self):
        out = self.tmp / "deep" / "output" / "result.json"
        self.env["NAV_AGENT_LOG_DIR"] = str(self.tmp / "deep" / "logs" / "run")
        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                "Find three routes.",
                "--out",
                str(out),
            ],
            success_responses(),
        )
        self.assertEqual(exit_code, 0, stderr)
        self.assertTrue(out.is_file())
        self.assertTrue(list((self.tmp / "deep" / "logs" / "run").glob("*.jsonl")))

    def test_unwritable_output_returns_non_zero_and_keeps_active_run(self):
        session_path = self.tmp / "session.json"
        out = self.tmp / "cannot_write"
        out.mkdir()

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                "Find three routes.",
                "--out",
                str(out),
                "--session",
                str(session_path),
            ],
            success_responses(),
        )

        self.assertNotEqual(exit_code, 0)
        self.assertIn("cannot write result file", stderr)
        session = load_session(session_path)
        self.assertIsNotNone(session["active_run"])

    def test_model_failure_writes_error_result_and_clears_active_run(self):
        out = self.tmp / "failed_result.json"
        session_path = self.tmp / "session.json"

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(CASE_A),
                "--request",
                "Find three routes.",
                "--out",
                str(out),
                "--session",
                str(session_path),
            ],
            [RuntimeError("provider down")],
        )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "LLM_FAILURE")
        self.assertIn("provider down", result["error"]["message"])
        session = load_session(session_path)
        self.assertIsNone(session["active_run"])
        self.assertEqual(session["scene_id"], "A")

        log_files = list(self.logs.glob("*.jsonl"))
        self.assertEqual(len(log_files), 1)
        events = [
            json.loads(line)
            for line in log_files[0].read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(sum(event["event"] == "run_start" for event in events), 1)
        self.assertEqual(sum(event["event"] == "decision" for event in events), 1)

    def test_result_construction_failure_writes_error_result(self):
        out = self.tmp / "broken_result.json"
        session_path = self.tmp / "session.json"

        stub = ScriptedModel(success_responses())
        with patch("run._create_result", side_effect=RuntimeError("bad result")):
            exit_code, _, stderr = self.run_cli(
                [
                    "--scene",
                    str(CASE_A),
                    "--request",
                    "Find three routes.",
                    "--out",
                    str(out),
                    "--session",
                    str(session_path),
                ],
                [],
                model=stub,
            )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "OTHER")
        self.assertIn("bad result", result["error"]["message"])
        self.assertIsNone(load_session(session_path)["active_run"])

    def test_malformed_scene_json_writes_schema_valid_error_result(self):
        out = self.tmp / "malformed_scene_result.json"
        malformed = self.tmp / "broken_scene.json"
        malformed.write_text("{not json", encoding="utf-8")

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(malformed),
                "--request",
                "Find three routes.",
                "--out",
                str(out),
            ],
            [],
        )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["scene_id"], "broken_scene")
        self.assertEqual(result["error"]["code"], "MALFORMED_INPUT")

    def test_case_c_writes_schema_valid_infeasible_result(self):
        out = self.tmp / "result_C.json"

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(PROJECT_ROOT / "datasets" / "case_c.json"),
                "--request",
                "Find three routes and recommend the shortest.",
                "--out",
                str(out),
            ],
            success_responses(),
        )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["scene_id"], "C")
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(result["routes"], [])
        self.assertIsNone(result["recommended_route_id"])
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["shortfall"]["kind"], "proven")
        self.assertEqual(
            result["shortfall"]["code"], "WALL_SEPARATES_START_GOAL"
        )
        self.assertIn("wall", result["explanation"])

    def test_route_tool_failure_writes_schema_valid_error_result(self):
        out = self.tmp / "tool_failure_result.json"
        responses = [tool_call("interpret_request_patch", {}, "patch-1")]
        for index in range(6):
            responses.append(
                tool_call(
                    "plan_routes",
                    {"strategy": "alternate_paths"},
                    f"plan-{index}",
                )
            )

        with patch(
            "nav_agent.agent.plan_routes_planner",
            side_effect=RuntimeError("simulated route tool failure"),
        ):
            exit_code, _, stderr = self.run_cli(
                [
                    "--scene",
                    str(CASE_A),
                    "--request",
                    "Find three routes.",
                    "--out",
                    str(out),
                ],
                responses,
            )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "TOOL_FAILURE")
        self.assertEqual(result["attempts"], 4)
        self.assertEqual(result["routes"], [])

        log_files = list(self.logs.glob("*.jsonl"))
        events = [
            json.loads(line)
            for line in log_files[0].read_text(encoding="utf-8").splitlines()
        ]
        self.assertGreaterEqual(
            sum(event["event"] == "retry" for event in events), 1
        )
        self.assertGreaterEqual(
            sum(event["event"] == "tool_call" for event in events), 1
        )

    def test_empty_obstacle_scene_writes_schema_valid_error_result(self):
        data = json.loads(CASE_A.read_text(encoding="utf-8"))
        data["id"] = "empty"
        data["obstacles"] = []
        scene_path = self.tmp / "empty_scene.json"
        scene_path.write_text(json.dumps(data), encoding="utf-8")
        out = self.tmp / "empty_result.json"
        unused_model = ScriptedModel([RuntimeError("model must not be called")])

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(scene_path),
                "--request",
                "Find three routes.",
                "--out",
                str(out),
            ],
            [],
            model=unused_model,
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(unused_model.calls, [])
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "OTHER")
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["routes"], [])
        self.assertIsNone(result["constraints_applied"])

    def test_cached_routes_are_revalidated_after_geometry_change(self):
        from dataclasses import replace

        from nav_agent.agent import ATTEMPTS_EXHAUSTED, AgentOutcome
        from nav_agent.geometry import validate_route
        from nav_agent.planner import plan_routes

        scene_a = load_scene(CASE_A)
        scene_b = load_scene(CASE_B)
        cached = [
            [[float(value) for value in point] for point in route.waypoints]
            for route in plan_routes(
                scene_a, strategy="alternate_paths", max_routes=3
            ).routes
        ]
        outcome = AgentOutcome(
            status="not_found",
            routes=(),
            attempts=12,
            proof=None,
            error=None,
            stop_reason=ATTEMPTS_EXHAUSTED,
            thread_id="cache-revalidation-thread",
        )
        log = run.EventLog(self.logs)

        result, cache = run._create_result(
            scene_b,
            "Use case B obstacles and limit altitude to 4 m.",
            outcome,
            {"rejected": []},
            cached,
            log,
        )
        validate_result(result)

        self.assertLess(len(cache), len(cached))
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["attempts"], 12)
        self.assertEqual(result["shortfall"]["kind"], "budget_exhausted")
        for route in result["routes"]:
            self.assertTrue(validate_route(route["waypoints"], scene_b).valid)
            self.assertTrue(all(point[2] <= 4.0 for point in route["waypoints"]))

    def test_preference_only_change_reranks_revalidated_cache(self):
        from dataclasses import replace

        from nav_agent.agent import ATTEMPTS_EXHAUSTED, AgentOutcome

        scene = load_scene(CASE_A)
        short_route = [
            [1.0, 5.0, 2.0],
            [3.4, 7.6, 2.0],
            [6.6, 7.6, 2.0],
            [9.0, 5.0, 2.0],
        ]
        high_clearance_route = [
            [1.0, 5.0, 2.0],
            [3.0, 5.0, 7.0],
            [7.0, 5.0, 7.0],
            [9.0, 5.0, 2.0],
        ]
        cached = [short_route, high_clearance_route]
        outcome = AgentOutcome(
            status="not_found",
            routes=(),
            attempts=12,
            proof=None,
            error=None,
            stop_reason=ATTEMPTS_EXHAUSTED,
            thread_id="preference-rerank-thread",
        )

        shortest_result, _ = run._create_result(
            replace(scene, preference="shortest"),
            "Rerank the feasible routes.",
            outcome,
            {"rejected": []},
            cached,
            run.EventLog(self.logs),
        )
        clearance_result, _ = run._create_result(
            replace(scene, preference="clearance"),
            "Rerank the feasible routes.",
            outcome,
            {"rejected": []},
            cached,
            run.EventLog(self.logs),
        )

        validate_result(shortest_result)
        validate_result(clearance_result)
        self.assertEqual(shortest_result["status"], "partial")
        self.assertEqual(clearance_result["status"], "partial")
        self.assertEqual(
            shortest_result["routes"][0]["waypoints"], short_route
        )
        self.assertEqual(
            clearance_result["routes"][0]["waypoints"], high_clearance_route
        )
        self.assertGreater(
            clearance_result["routes"][0]["min_clearance_m"],
            clearance_result["routes"][1]["min_clearance_m"],
        )

    def test_unreadable_scene_writes_fallback_error_result(self):
        out = self.tmp / "missing_scene_result.json"
        missing = self.tmp / "case_missing.json"

        exit_code, _, stderr = self.run_cli(
            [
                "--scene",
                str(missing),
                "--request",
                "Find three routes.",
                "--out",
                str(out),
            ],
            [],
        )

        self.assertEqual(exit_code, 0, stderr)
        result = self.read_result(out)
        validate_result(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["scene_id"], "case_missing")
        self.assertEqual(result["error"]["code"], "MALFORMED_INPUT")


if __name__ == "__main__":
    unittest.main()
