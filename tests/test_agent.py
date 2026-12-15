import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain.messages import AIMessage, HumanMessage, ToolMessage

from nav_agent.agent import (
    ATTEMPTS_EXHAUSTED,
    INVALID_PATCH,
    MAX_ATTEMPTS,
    MAX_TOOL_RETRIES,
    MODEL_STOPPED,
    TOOL_FAILURE,
    TOOLS,
    TOOLS_BY_NAME,
    PatchError,
    RequestPatch,
    apply_request_patch,
    build_agent,
    create_initial_state,
    create_sqlite_saver,
    finalize_agent_state,
)
from nav_agent.planner import PlanResult, PlanStats
from nav_agent.scene_io import load_scene

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "datasets"


class ScriptedModel:
    """Offline stand-in for a LangChain chat model with tool binding."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(messages)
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


def run_script(scene, request, responses, *, source_dir=DATASETS):
    model = ScriptedModel(responses)
    graph = build_agent(model)
    state = create_initial_state(scene, request, source_scene_dir=source_dir)
    config = {"configurable": {"thread_id": "scripted-thread"}}
    final_state = graph.invoke(state, config)
    return final_state, finalize_agent_state(final_state), model


def tool_payloads(state, name):
    payloads = []
    for message in state["messages"]:
        if isinstance(message, ToolMessage) and message.name == name:
            payloads.append(json.loads(message.content))
    return payloads


class PatchApplicationTests(unittest.TestCase):
    def test_patch_changes_only_explicit_fields(self):
        base = load_scene(DATASETS / "case_a.json")
        patched = apply_request_patch(
            base,
            RequestPatch(max_altitude=4.0),
            source_scene_dir=DATASETS,
        )

        self.assertEqual(patched.max_altitude, 4.0)
        self.assertEqual(patched.id, base.id)
        self.assertEqual(patched.bounds, base.bounds)
        self.assertEqual(patched.start, base.start)
        self.assertEqual(patched.goal, base.goal)
        self.assertEqual(patched.max_distance, base.max_distance)
        self.assertEqual(patched.clearance, base.clearance)
        self.assertEqual(patched.obstacles, base.obstacles)
        self.assertEqual(patched.preference, base.preference)

    def test_case_reference_replaces_only_obstacles_and_scene_id(self):
        base = load_scene(DATASETS / "case_a.json")
        patched = apply_request_patch(
            base,
            RequestPatch(scene="Case B", max_altitude=4.0),
            source_scene_dir=DATASETS,
        )

        self.assertEqual(patched.id, "B")
        self.assertEqual([obstacle.id for obstacle in patched.obstacles], ["O1", "O2"])
        self.assertEqual(patched.max_altitude, 4.0)
        self.assertEqual(patched.max_distance, base.max_distance)
        self.assertEqual(patched.clearance, base.clearance)
        self.assertEqual(patched.preference, base.preference)

        scene_only = apply_request_patch(
            base,
            RequestPatch(scene="case_b"),
            source_scene_dir=DATASETS,
        )
        self.assertEqual(scene_only.id, "B")
        self.assertEqual(scene_only.max_altitude, base.max_altitude)

    def test_preference_only_patch(self):
        base = load_scene(DATASETS / "case_b.json")
        patched = apply_request_patch(
            base,
            RequestPatch(preference="clearance"),
            source_scene_dir=DATASETS,
        )
        self.assertEqual(patched.preference, "clearance")
        self.assertEqual(patched.obstacles, base.obstacles)
        self.assertEqual(patched.max_altitude, base.max_altitude)

    def test_distance_and_clearance_patches_apply(self):
        base = load_scene(DATASETS / "case_a.json")
        patched = apply_request_patch(
            base,
            RequestPatch(max_distance=25.0, clearance=0.75),
            source_scene_dir=DATASETS,
        )
        self.assertEqual(patched.max_distance, 25.0)
        self.assertEqual(patched.clearance, 0.75)
        self.assertEqual(patched.id, base.id)
        self.assertEqual(patched.start, base.start)
        self.assertEqual(patched.goal, base.goal)
        self.assertEqual(patched.bounds, base.bounds)
        self.assertEqual(patched.max_altitude, base.max_altitude)
        self.assertEqual(patched.obstacles, base.obstacles)
        self.assertEqual(patched.preference, base.preference)

    def test_invalid_patch_values_are_rejected(self):
        base = load_scene(DATASETS / "case_a.json")
        invalid_patches = [
            RequestPatch(max_distance=0.0),
            RequestPatch(max_distance=-5.0),
            RequestPatch(clearance=-0.1),
            RequestPatch(max_altitude=float("nan")),
            RequestPatch(max_altitude=True),
            RequestPatch(preference="fastest"),
            RequestPatch(scene="Case Z"),
            RequestPatch(scene="../case_b"),
        ]
        for patch in invalid_patches:
            with self.subTest(patch=patch):
                with self.assertRaises(PatchError):
                    apply_request_patch(base, patch, source_scene_dir=DATASETS)

    def test_invalid_patch_tool_result_is_clean_error_state(self):
        responses = [
            tool_call(
                "interpret_request_patch",
                {"max_distance": 0.0},
                "patch-1",
            ),
            AIMessage(content="should not be needed"),
        ]
        final_state, outcome, _ = run_script(
            load_scene(DATASETS / "case_a.json"),
            "Set the maximum distance to zero.",
            responses,
        )

        self.assertEqual(outcome.status, "error")
        self.assertEqual(final_state["stop_reason"], INVALID_PATCH)
        self.assertEqual(final_state["attempts"], 0)
        self.assertIn("max_distance", final_state["error"])
        payloads = tool_payloads(final_state, "interpret_request_patch")
        self.assertFalse(payloads[0]["ok"])
        self.assertIn("invalid request patch", payloads[0]["error"])


class ToolBoundaryTests(unittest.TestCase):
    def test_tools_are_typed_and_do_not_expose_state(self):
        self.assertEqual(
            {registered.name for registered in TOOLS},
            {"interpret_request_patch", "plan_routes", "validate_route"},
        )
        plan_schema = TOOLS_BY_NAME["plan_routes"].tool_call_schema.model_json_schema()
        self.assertIn("strategy", plan_schema["properties"])
        self.assertNotIn("state", plan_schema["properties"])
        validate_schema = TOOLS_BY_NAME["validate_route"].tool_call_schema.model_json_schema()
        self.assertIn("waypoints", validate_schema["properties"])
        self.assertNotIn("scene", validate_schema["properties"])

    def test_llm_interprets_patch_receives_validator_feedback_and_changes_strategy(self):
        def choose_after_feedback(messages):
            contents = [
                message.content
                for message in messages
                if isinstance(message, ToolMessage)
            ]
            self.assertTrue(
                any('"obstacle_clearance"' in content for content in contents),
                "model should see validator failed_checks before changing strategy",
            )
            self.assertTrue(
                any('"valid": false' in content for content in contents),
                "model should see validator validity and metrics",
            )
            return tool_call(
                "plan_routes",
                {"strategy": "horizontal_first"},
                "plan-2",
            )

        responses = [
            tool_call(
                "interpret_request_patch",
                {"scene": "Case B", "max_altitude": 4.0},
                "patch-1",
            ),
            tool_call(
                "validate_route",
                {"waypoints": [[1.0, 5.0, 2.0], [9.0, 5.0, 2.0]]},
                "validate-1",
            ),
            tool_call(
                "plan_routes",
                {"strategy": "vertical_first"},
                "plan-1",
            ),
            choose_after_feedback,
        ]
        final_state, outcome, model = run_script(
            load_scene(DATASETS / "case_a.json"),
            "Use case B obstacles and limit altitude to 4 m.",
            responses,
        )

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.attempts, 2)
        self.assertEqual(len(outcome.routes), 3)
        self.assertEqual(final_state["scene"]["id"], "B")
        self.assertEqual(final_state["scene"]["max_altitude"], 4.0)
        self.assertEqual(final_state["scene"]["max_distance"], 30.0)

        validator_payload = tool_payloads(final_state, "validate_route")[0]
        self.assertFalse(validator_payload["valid"])
        self.assertIn("obstacle_clearance", validator_payload["failed_checks"])
        self.assertIn("length_m", validator_payload)
        self.assertIn("min_clearance_m", validator_payload)

        planner_payloads = tool_payloads(final_state, "plan_routes")
        self.assertEqual(planner_payloads[0]["strategy"], "vertical_first")
        self.assertEqual(planner_payloads[0]["accepted_total"], 0)
        self.assertTrue(planner_payloads[0]["search_exhausted"])
        self.assertEqual(planner_payloads[1]["strategy"], "horizontal_first")
        self.assertEqual(planner_payloads[1]["accepted_total"], 3)

        self.assertEqual(len(model.calls), 4)
        self.assertFalse(
            any(
                isinstance(message, HumanMessage) and "scene" in message.content
                for message in model.calls[0]
            )
        )

    def test_rejected_candidate_metrics_are_returned_to_model(self):
        invalid_candidate = type(
            "Candidate",
            (),
            {
                "waypoints": ((1.0, 5.0, 2.0), (9.0, 5.0, 2.0)),
                "length_m": 8.0,
                "min_clearance_m": 0.0,
            },
        )()
        invalid_result = PlanResult(
            routes=(invalid_candidate,),
            proof=None,
            search_exhausted=False,
            stats=PlanStats(nodes=2),
        )
        responses = [
            tool_call("interpret_request_patch", {}, "patch-1"),
            tool_call(
                "plan_routes",
                {"strategy": "alternate_paths"},
                "plan-1",
            ),
            AIMessage(content="stopped"),
        ]
        with patch(
            "nav_agent.agent.plan_routes_planner",
            return_value=invalid_result,
        ):
            final_state, _, _ = run_script(
                load_scene(DATASETS / "case_a.json"),
                "Find routes.",
                responses,
            )

        payload = tool_payloads(final_state, "plan_routes")[0]
        self.assertEqual(payload["accepted_total"], 0)
        self.assertEqual(len(payload["rejected"]), 1)
        self.assertIn("obstacle_clearance", payload["rejected"][0]["failed_checks"])
        self.assertIn("length_m", payload["rejected"][0])
        self.assertIn("min_clearance_m", payload["rejected"][0])
        outcome = finalize_agent_state(final_state)
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.stop_reason, MODEL_STOPPED)
        self.assertEqual(outcome.routes, ())
        self.assertEqual(final_state["candidates"], [])


class SafetyLimitTests(unittest.TestCase):
    def test_failed_tool_call_is_retried_at_most_three_times(self):
        responses = [tool_call("interpret_request_patch", {}, "patch-1")]
        for index in range(10):
            responses.append(
                tool_call(
                    "plan_routes",
                    {"strategy": "alternate_paths"},
                    f"plan-{index}",
                )
            )
        with patch(
            "nav_agent.agent.plan_routes_planner",
            side_effect=RuntimeError("simulated planner failure"),
        ) as planner:
            final_state, outcome, _ = run_script(
                load_scene(DATASETS / "case_a.json"),
                "Find routes.",
                responses,
            )

        expected_calls = 1 + MAX_TOOL_RETRIES
        self.assertEqual(planner.call_count, expected_calls)
        self.assertEqual(final_state["attempts"], expected_calls)
        self.assertEqual(final_state["tool_failures"], expected_calls)
        self.assertEqual(final_state["stop_reason"], TOOL_FAILURE)
        self.assertEqual(outcome.status, "error")
        failures = tool_payloads(final_state, "plan_routes")
        self.assertEqual(len(failures), expected_calls)
        self.assertTrue(all("simulated planner failure" in item["error"] for item in failures))

    def test_attempt_budget_stops_at_twelve(self):
        responses = [tool_call("interpret_request_patch", {}, "patch-1")]
        for index in range(20):
            responses.append(
                tool_call(
                    "plan_routes",
                    {"strategy": "alternate_paths"},
                    f"plan-{index}",
                )
            )
        empty_result = PlanResult(
            routes=(),
            proof=None,
            search_exhausted=True,
            stats=PlanStats(),
        )
        with patch(
            "nav_agent.agent.plan_routes_planner",
            return_value=empty_result,
        ) as planner:
            final_state, outcome, _ = run_script(
                load_scene(DATASETS / "case_a.json"),
                "Find routes.",
                responses,
            )

        self.assertEqual(planner.call_count, MAX_ATTEMPTS)
        self.assertEqual(final_state["attempts"], MAX_ATTEMPTS)
        self.assertEqual(final_state["stop_reason"], ATTEMPTS_EXHAUSTED)
        self.assertEqual(outcome.status, "not_found")

    def test_parallel_planner_calls_are_counted_separately(self):
        parallel = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "plan_routes",
                    "args": {"strategy": "horizontal_first"},
                    "id": "plan-a",
                    "type": "tool_call",
                },
                {
                    "name": "plan_routes",
                    "args": {"strategy": "vertical_first"},
                    "id": "plan-b",
                    "type": "tool_call",
                },
            ],
        )
        empty_result = PlanResult(
            routes=(),
            proof=None,
            search_exhausted=True,
            stats=PlanStats(),
        )
        responses = [
            tool_call("interpret_request_patch", {}, "patch-1"),
            parallel,
            AIMessage(content="stopped"),
        ]
        with patch(
            "nav_agent.agent.plan_routes_planner",
            return_value=empty_result,
        ) as planner:
            final_state, outcome, _ = run_script(
                load_scene(DATASETS / "case_a.json"),
                "Find routes.",
                responses,
            )

        self.assertEqual(planner.call_count, 2)
        self.assertEqual(final_state["attempts"], 2)
        self.assertEqual(outcome.stop_reason, MODEL_STOPPED)


class CheckpointerTests(unittest.TestCase):
    def test_same_thread_restores_state_and_resumes_unfinished_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            saver, connection = create_sqlite_saver(Path(tmp) / "checkpoints.sqlite")
            try:
                model = ScriptedModel(
                    [
                        tool_call("interpret_request_patch", {}, "patch-1"),
                        tool_call(
                            "plan_routes",
                            {"strategy": "vertical_first"},
                            "plan-1",
                        ),
                        RuntimeError("simulated model interruption"),
                    ]
                )
                graph = build_agent(model, checkpointer=saver)
                initial_state = create_initial_state(
                    load_scene(DATASETS / "case_b.json"),
                    "Find three routes.",
                    source_scene_dir=DATASETS,
                )
                config = {"configurable": {"thread_id": "resume-thread"}}

                with self.assertRaises(RuntimeError):
                    graph.invoke(initial_state, config, durability="sync")

                interrupted = graph.get_state(config)
                self.assertTrue(interrupted.next)
                self.assertEqual(interrupted.values["attempts"], 1)
                self.assertEqual(interrupted.values["candidates"], [])
                self.assertEqual(
                    len(
                        [
                            message
                            for message in interrupted.values["messages"]
                            if isinstance(message, ToolMessage)
                        ]
                    ),
                    2,
                )

                model.responses.append(
                    tool_call(
                        "plan_routes",
                        {"strategy": "horizontal_first"},
                        "plan-2",
                    )
                )
                final_state = graph.invoke(None, config, durability="sync")
                outcome = finalize_agent_state(final_state, "resume-thread")

                self.assertEqual(outcome.status, "ok")
                self.assertEqual(outcome.attempts, 2)
                self.assertEqual(len(outcome.routes), 3)
                self.assertEqual(graph.get_state(config).next, ())
            finally:
                connection.close()

    def test_new_thread_starts_with_fresh_counters_and_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            saver, connection = create_sqlite_saver(Path(tmp) / "checkpoints.sqlite")
            try:
                model = ScriptedModel(
                    [
                        tool_call("interpret_request_patch", {}, "patch-1"),
                        tool_call(
                            "plan_routes",
                            {"strategy": "vertical_first"},
                            "plan-1",
                        ),
                        tool_call(
                            "plan_routes",
                            {"strategy": "alternate_paths"},
                            "plan-2",
                        ),
                        tool_call("interpret_request_patch", {}, "patch-2"),
                        tool_call(
                            "plan_routes",
                            {"strategy": "horizontal_first"},
                            "plan-3",
                        ),
                    ]
                )
                graph = build_agent(model, checkpointer=saver)

                config_one = {"configurable": {"thread_id": "thread-one"}}
                state_one = create_initial_state(
                    load_scene(DATASETS / "case_b.json"),
                    "first request",
                    source_scene_dir=DATASETS,
                )
                final_one = graph.invoke(state_one, config_one, durability="sync")
                outcome_one = finalize_agent_state(final_one, "thread-one")
                self.assertEqual(outcome_one.status, "ok")
                self.assertEqual(outcome_one.attempts, 2)
                self.assertEqual(len(outcome_one.routes), 3)

                config_two = {"configurable": {"thread_id": "thread-two"}}
                state_two = create_initial_state(
                    load_scene(DATASETS / "case_a.json"),
                    "second request",
                    source_scene_dir=DATASETS,
                )
                final_two = graph.invoke(state_two, config_two, durability="sync")
                outcome_two = finalize_agent_state(final_two, "thread-two")

                self.assertEqual(outcome_two.status, "ok")
                self.assertEqual(outcome_two.attempts, 1)
                self.assertEqual(len(outcome_two.routes), 3)
                self.assertEqual(final_two["attempts"], 1)
                self.assertEqual(len(final_two["candidates"]), 3)
                human_messages = [
                    message.content
                    for message in final_two["messages"]
                    if isinstance(message, HumanMessage)
                ]
                self.assertEqual(human_messages, ["second request"])

                snapshot_one = graph.get_state(config_one)
                self.assertEqual(snapshot_one.values["attempts"], 2)
                self.assertEqual(len(snapshot_one.values["candidates"]), 3)
            finally:
                connection.close()

    def test_state_contains_no_credentials(self):
        state = create_initial_state(
            load_scene(DATASETS / "case_a.json"),
            "Find routes.",
            source_scene_dir=DATASETS,
        )
        serialized = json.dumps(state, default=str)
        for forbidden in ("API_KEY", "api_key", "OPENAI_COMPAT"):
            self.assertNotIn(forbidden, serialized)


if __name__ == "__main__":
    unittest.main()
