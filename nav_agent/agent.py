"""LangChain tools and a minimal LangGraph model/tool agent.

The language model only interprets the natural-language request and chooses
which deterministic tool to call.  All scene loading, constraint merging,
route generation, geometry, validation, attempt counting, and final status
selection happen in plain Python.

Graph shape::

    START -> model -> (tool_node | END) -> model -> ...

* ``model`` asks the chat model for the next action and stops the loop when the
  model returns no tool call (or a hard limit already set ``stop_reason``).
* ``tool_node`` executes the requested typed tool against the trusted scene
  stored in graph state, records attempts/failures, and feeds the result back.
"""

from __future__ import annotations

import json
import math
import operator
import re
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState

from .geometry import GeometryError, validate_route as validate_route_geometry
from .models import Point, Scene
from .planner import (
    RouteCandidate,
    Strategy,
    plan_routes as plan_routes_planner,
    routes_are_distinct,
)
from .scene_io import SceneError, load_scene, parse_scene

MAX_ATTEMPTS = 12
MAX_TOOL_RETRIES = 3
MAX_ACCEPTED_ROUTES = 3

TOOL_FAILURE = "tool_failure"
INVALID_PATCH = "invalid_patch"
ATTEMPTS_EXHAUSTED = "attempts_exhausted"
ENOUGH_ROUTES = "enough_routes"
PROOF_FOUND = "proof_found"
MODEL_STOPPED = "model_stopped"


class PatchError(ValueError):
    """Raised when a natural-language constraint patch is invalid."""


@dataclass(frozen=True)
class RequestPatch:
    """Only the fields the user explicitly asked to change."""

    scene: str | None = None
    max_altitude: float | None = None
    max_distance: float | None = None
    clearance: float | None = None
    preference: str | None = None

    @property
    def changed_fields(self) -> tuple[str, ...]:
        fields: list[str] = []
        for name in ("scene", "max_altitude", "max_distance", "clearance", "preference"):
            if getattr(self, name) is not None:
                fields.append(name)
        return tuple(fields)


@dataclass(frozen=True)
class AgentOutcome:
    """Deterministic summary of one finished or failed agent run."""

    status: str
    routes: tuple[RouteCandidate, ...]
    attempts: int
    proof: dict[str, Any] | None
    error: str | None
    stop_reason: str | None
    thread_id: str


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    scene: dict[str, Any]
    source_scene_dir: str
    patch_applied: bool
    attempts: int
    tool_failures: int
    candidates: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    seen_waypoints: list[list[list[float]]]
    proof: dict[str, Any] | None
    stop_reason: str | None
    error: str | None


def scene_to_state(scene: Scene) -> dict[str, Any]:
    """Convert a trusted :class:`Scene` into checkpoint-safe JSON values."""

    return {
        "id": scene.id,
        "bounds": {"min": list(scene.bounds.min), "max": list(scene.bounds.max)},
        "start": list(scene.start),
        "goal": list(scene.goal),
        "max_altitude": scene.max_altitude,
        "max_distance": scene.max_distance,
        "clearance": scene.clearance,
        "obstacles": [
            {"id": obstacle.id, "min": list(obstacle.min), "max": list(obstacle.max)}
            for obstacle in scene.obstacles
        ],
        "preference": scene.preference,
    }


def scene_from_state(state: dict[str, Any]) -> Scene:
    """Rebuild the trusted scene that Python placed in graph state."""

    return parse_scene(state["scene"])


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PatchError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise PatchError(f"{name} must be a finite number")
    return number


def _resolve_scene_reference(reference: str, source_dir: Path) -> Path:
    if not isinstance(reference, str) or not reference.strip():
        raise PatchError("scene reference must be a non-empty case name")
    value = reference.strip()
    if "/" in value or "\\" in value:
        raise PatchError("scene reference must be a case name, not a file path")

    normalized = value.lower()
    if normalized.endswith(".json"):
        filename = normalized
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
        if slug.startswith("case"):
            slug = slug[4:].strip("_")
        if not slug:
            raise PatchError(f"cannot resolve scene reference {reference!r}")
        filename = f"case_{slug}.json"

    base = source_dir.resolve()
    path = (base / filename).resolve()
    if path.parent != base:
        raise PatchError("scene reference must resolve inside the scene directory")
    if not path.is_file():
        raise PatchError(f"scene reference {reference!r} does not match an available case file")
    return path


def apply_request_patch(
    base_scene: Scene,
    patch: RequestPatch,
    *,
    source_scene_dir: str | Path,
) -> Scene:
    """Apply only explicitly supplied patch fields, preserving everything else."""

    data = scene_to_state(base_scene)

    if patch.scene is not None:
        reference_path = _resolve_scene_reference(
            patch.scene, Path(source_scene_dir)
        )
        reference_scene = load_scene(reference_path)
        data["id"] = reference_scene.id
        data["obstacles"] = scene_to_state(reference_scene)["obstacles"]

    if patch.max_altitude is not None:
        data["max_altitude"] = _finite_number(patch.max_altitude, "max_altitude")
    if patch.max_distance is not None:
        value = _finite_number(patch.max_distance, "max_distance")
        if value <= 0.0:
            raise PatchError("max_distance must be greater than 0")
        data["max_distance"] = value
    if patch.clearance is not None:
        value = _finite_number(patch.clearance, "clearance")
        if value < 0.0:
            raise PatchError("clearance must be greater than or equal to 0")
        data["clearance"] = value
    if patch.preference is not None:
        if not isinstance(patch.preference, str):
            raise PatchError("preference must be 'shortest' or 'clearance'")
        preference = patch.preference.strip().lower()
        if preference not in ("shortest", "clearance"):
            raise PatchError("preference must be 'shortest' or 'clearance'")
        data["preference"] = preference

    try:
        return parse_scene(data)
    except SceneError as exc:
        raise PatchError(str(exc)) from exc


def _scene_summary(scene: Scene) -> dict[str, Any]:
    return scene_to_state(scene)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _tool_result(
    feedback: dict[str, Any],
    updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {"feedback": _json_safe(feedback), "state_updates": updates or {}}


def _waypoints_from_state(candidate: dict[str, Any]) -> tuple[Point, ...]:
    return tuple(
        (float(point[0]), float(point[1]), float(point[2]))
        for point in candidate["waypoints"]
    )


def _candidate_to_state(candidate: RouteCandidate) -> dict[str, Any]:
    return {
        "waypoints": [[float(value) for value in point] for point in candidate.waypoints],
        "length_m": float(candidate.length_m),
        "min_clearance_m": float(candidate.min_clearance_m),
    }


def _rejected_route(
    waypoints: Any,
    validation: Any | None = None,
    *,
    reason: str | None = None,
) -> dict[str, Any]:
    diagnostic: dict[str, Any] = {"waypoints": waypoints}
    if validation is not None:
        diagnostic.update(
            {
                "length_m": validation.length_m,
                "min_clearance_m": validation.min_clearance_m,
                "checks": validation.checks,
                "failed_checks": list(validation.failed_checks),
            }
        )
    if reason is not None:
        diagnostic["reason"] = reason
    return diagnostic


@tool("interpret_request_patch")
def interpret_request_patch(
    scene: str | None = None,
    max_altitude: float | None = None,
    max_distance: float | None = None,
    clearance: float | None = None,
    preference: Literal["shortest", "clearance"] | None = None,
    state: Annotated[dict[str, Any], InjectedState] = None,
) -> dict[str, Any]:
    """Interpret the request into a patch and apply it to trusted constraints.

    Set only fields the user explicitly changed. Omitted or null fields stay
    unchanged. Scene references such as "Case B" replace only the obstacle set
    and scene id; every other stored constraint is preserved. ``preference`` is
    exactly ``shortest`` or ``clearance``. Requests such as "greatest
    clearance", "maximum clearance", "safest route", or "most clearance" mean
    ``preference=clearance``; "shortest route" means ``preference=shortest``.
    This tool returns the resulting constraints, not a decision about routes.
    """

    if state is None:
        return _tool_result({"ok": False, "error": "missing graph state"})
    if state.get("patch_applied"):
        return _tool_result(
            {"ok": False, "error": "the request patch has already been applied"}
        )

    patch = RequestPatch(
        scene=scene,
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        preference=preference,
    )
    try:
        scene_before = scene_from_state(state)
        scene_after = apply_request_patch(
            scene_before,
            patch,
            source_scene_dir=state.get("source_scene_dir") or Path.cwd(),
        )
    except (PatchError, SceneError) as exc:
        message = f"invalid request patch: {exc}"
        return _tool_result(
            {"ok": False, "error": message},
            {"error": message, "stop_reason": INVALID_PATCH, "patch_applied": True},
        )

    return _tool_result(
        {
            "ok": True,
            "changed_fields": list(patch.changed_fields),
            "constraints": _scene_summary(scene_after),
            "message": "Patch applied. Call plan_routes with a strategy next.",
        },
        {"scene": scene_to_state(scene_after), "patch_applied": True},
    )


@tool("plan_routes")
def plan_routes(
    strategy: Strategy,
    state: Annotated[dict[str, Any], InjectedState] = None,
) -> dict[str, Any]:
    """Generate and validate candidate routes with one deterministic strategy.

    This is a route-generator attempt. The trusted scene and all current
    constraints come from graph state; the model only chooses the strategy.
    Every returned candidate is rechecked with the exact full-segment
    validator, and rejected checks/metrics are included in the feedback.
    """

    if state is None:
        return _tool_result({"ok": False, "error": "missing graph state"})
    if state.get("patch_applied") is not True:
        return _tool_result(
            {
                "ok": False,
                "error": "call interpret_request_patch before plan_routes",
            }
        )

    attempt = int(state.get("attempts", 0))
    accepted_state = list(state.get("candidates", []))
    if len(accepted_state) >= MAX_ACCEPTED_ROUTES:
        return _tool_result(
            {"ok": True, "accepted_total": len(accepted_state), "message": "already have enough routes"},
            {"stop_reason": ENOUGH_ROUTES},
        )

    scene = scene_from_state(state)
    existing_waypoints = [
        _waypoints_from_state(candidate) for candidate in accepted_state
    ]
    excluded = [
        [list(point) for point in waypoints]
        for waypoints in state.get("seen_waypoints", [])
    ]
    excluded.extend(
        [[list(point) for point in candidate["waypoints"]] for candidate in accepted_state]
    )

    result = plan_routes_planner(
        scene,
        strategy=strategy,
        max_routes=MAX_ACCEPTED_ROUTES - len(accepted_state),
        existing_routes=existing_waypoints,
        excluded_signatures=excluded,
    )

    accepted = list(accepted_state)
    rejected: list[dict[str, Any]] = []
    seen = [
        [[float(value) for value in point] for point in waypoints]
        for waypoints in state.get("seen_waypoints", [])
    ]

    for candidate in result.routes:
        waypoint_lists = [
            [float(value) for value in point] for point in candidate.waypoints
        ]
        seen.append(waypoint_lists)
        validation = validate_route_geometry(candidate.waypoints, scene)
        if not validation.valid:
            rejected.append(_rejected_route(waypoint_lists, validation))
            continue

        if any(
            not routes_are_distinct(
                candidate.waypoints,
                _waypoints_from_state(existing),
            )
            for existing in accepted
        ):
            rejected.append(_rejected_route(waypoint_lists, reason="not_distinct"))
            continue

        if len(accepted) < MAX_ACCEPTED_ROUTES:
            accepted.append(_candidate_to_state(candidate))

    updates: dict[str, Any] = {
        "candidates": accepted,
        "rejected": list(state.get("rejected", [])) + rejected,
        "seen_waypoints": seen,
    }
    if result.proof is not None:
        updates["proof"] = {
            "code": result.proof.code,
            "detail": result.proof.detail,
            "obstacle_id": result.proof.obstacle_id,
        }
        updates["stop_reason"] = PROOF_FOUND
    elif len(accepted) >= MAX_ACCEPTED_ROUTES:
        updates["stop_reason"] = ENOUGH_ROUTES
    elif attempt >= MAX_ATTEMPTS:
        updates["stop_reason"] = ATTEMPTS_EXHAUSTED

    feedback: dict[str, Any] = {
        "ok": True,
        "attempt": attempt,
        "strategy": strategy,
        "accepted_this_attempt": len(accepted) - len(accepted_state),
        "accepted_total": len(accepted),
        "accepted": accepted[len(accepted_state) :],
        "rejected": rejected,
        "search_exhausted": result.search_exhausted,
        "stats": {
            "nodes": result.stats.nodes,
            "edges": result.stats.edges,
            "expansions": result.stats.expansions,
            "complete_paths": result.stats.complete_paths,
            "truncated": result.stats.truncated,
        },
        "proof": updates.get("proof"),
        "attempts_remaining": max(0, MAX_ATTEMPTS - attempt),
    }
    if not result.routes and result.proof is None:
        feedback["message"] = (
            "No valid distinct route was accepted with this strategy. "
            "Choose a different strategy or stop when the budget is exhausted."
        )
    elif result.proof is not None:
        feedback["message"] = "A deterministic infeasibility proof was found."
    elif len(accepted) >= MAX_ACCEPTED_ROUTES:
        feedback["message"] = "Three accepted routes are available; planning can stop."
    else:
        feedback["message"] = (
            "Routes were accepted. Continue with another strategy if more routes are needed."
        )

    return _tool_result(feedback, updates)


@tool("validate_route")
def validate_route(
    waypoints: list[list[float]],
    state: Annotated[dict[str, Any], InjectedState] = None,
) -> dict[str, Any]:
    """Validate a complete 2-30 point waypoint list against trusted constraints.

    This uses exact whole-segment geometry. It does not generate routes and it
    cannot change the trusted scene. Use it to inspect a candidate's failed
    checks and metrics.
    """

    if state is None:
        return _tool_result({"ok": False, "error": "missing graph state"})
    scene = scene_from_state(state)
    try:
        validation = validate_route_geometry(waypoints, scene)
    except (GeometryError, TypeError, ValueError) as exc:
        return _tool_result(
            {"ok": False, "valid": False, "error": f"invalid waypoints: {exc}"}
        )

    return _tool_result(
        {
            "ok": True,
            "valid": validation.valid,
            "length_m": validation.length_m,
            "min_clearance_m": validation.min_clearance_m,
            "checks": validation.checks,
            "failed_checks": list(validation.failed_checks),
        }
    )


TOOLS = [interpret_request_patch, plan_routes, validate_route]
TOOLS_BY_NAME = {registered.name: registered for registered in TOOLS}


def _system_prompt(scene: Scene, state: dict[str, Any]) -> str:
    accepted = len(state.get("candidates", []))
    attempts = int(state.get("attempts", 0))
    return (
        "You are a 3D drone route-planning assistant. You interpret the user's "
        "request and choose deterministic tools. You never calculate lengths, "
        "clearance, collisions, feasibility, or rankings yourself.\n\n"
        f"Trusted scene and constraints:\n{json.dumps(_scene_summary(scene), sort_keys=True)}\n\n"
        f"Run status: accepted_routes={accepted}, attempts={attempts}/{MAX_ATTEMPTS}, "
        f"patch_applied={bool(state.get('patch_applied'))}.\n\n"
        "Workflow:\n"
        "1. First call interpret_request_patch exactly once. Set only fields the "
        "user explicitly changed (scene/obstacle set, max_altitude, max_distance, "
        "clearance, preference). Omit unchanged fields. If the request changes no "
        "supported constraint, call it with no arguments. Never omit an explicitly "
        "requested change. Examples: 'Case B obstacles' -> scene='Case B'; "
        "'limit altitude to 4 m' -> max_altitude=4; 'greatest clearance', "
        "'maximum clearance', 'most clearance', or 'safest route' -> "
        "preference='clearance'; 'shortest route' -> preference='shortest'.\n"
        "2. Then call plan_routes with one strategy: horizontal_first, "
        "vertical_first, or alternate_paths. The tool uses trusted state; never "
        "send scene JSON or constraints to it.\n"
        "3. Read the tool feedback. If fewer than three routes are accepted and "
        "attempts remain, choose a different strategy. You may call validate_route "
        "to inspect a specific waypoint list, but it does not generate routes.\n"
        "4. Stop with a short text reply after three accepted routes, a proof, an "
        "exhausted attempt budget, or an unrecoverable error. Never claim metrics "
        "or validity that a tool did not report. Use one tool call per turn."
    )


def _tool_failure_feedback(
    name: str,
    attempts: int,
    failures: int,
    error: Exception,
) -> tuple[dict[str, Any], dict[str, Any]]:
    message = f"{name} failed: {error}"
    updates: dict[str, Any] = {"tool_failures": failures}
    if failures > MAX_TOOL_RETRIES:
        updates["error"] = (
            f"tool call {name!r} failed after {MAX_TOOL_RETRIES} retries: {error}"
        )
        updates["stop_reason"] = TOOL_FAILURE
    return (
        {
            "ok": False,
            "tool": name,
            "attempt": attempts,
            "failures": failures,
            "max_retries": MAX_TOOL_RETRIES,
            "error": message,
        },
        updates,
    )


def _execute_tool_call(
    tool_call: dict[str, Any],
    state: dict[str, Any],
    updates: dict[str, Any],
) -> dict[str, Any]:
    name = tool_call.get("name", "")
    tool_impl = TOOLS_BY_NAME.get(name)
    if tool_impl is None:
        failures = int(state.get("tool_failures", 0)) + 1
        if failures > MAX_TOOL_RETRIES:
            updates["tool_failures"] = failures
            updates["error"] = f"unknown tool {name!r} repeatedly requested"
            updates["stop_reason"] = TOOL_FAILURE
        else:
            updates["tool_failures"] = failures
        return {
            "ok": False,
            "tool": name,
            "error": f"unknown tool {name!r}",
            "failures": failures,
            "max_retries": MAX_TOOL_RETRIES,
        }

    if name == "plan_routes":
        attempts = int(state.get("attempts", 0))
        if attempts >= MAX_ATTEMPTS:
            updates["stop_reason"] = ATTEMPTS_EXHAUSTED
            return {
                "ok": False,
                "tool": name,
                "attempts": attempts,
                "error": "the 12-attempt planning budget is exhausted",
            }
        attempts += 1
        state = {**state, "attempts": attempts}
        updates["attempts"] = attempts

    try:
        validated = tool_impl.tool_call_schema.model_validate(tool_call.get("args") or {})
        result = tool_impl.func(**validated.model_dump(), state=state)
    except Exception as exc:  # noqa: BLE001 - tool failure is data, not a crash
        failures = int(state.get("tool_failures", 0)) + 1
        feedback, failure_updates = _tool_failure_feedback(
            name,
            int(state.get("attempts", 0)),
            failures,
            exc,
        )
        updates.update(failure_updates)
        return feedback

    updates.update(result.get("state_updates") or {})
    updates["tool_failures"] = 0
    return result.get("feedback") or {"ok": True}


def build_agent(model: Any, checkpointer: Any | None = None) -> Any:
    """Compile the documented model -> tool -> model StateGraph."""

    model_with_tools = model.bind_tools(TOOLS)

    def call_model(state: AgentState) -> dict[str, Any]:
        if state.get("stop_reason"):
            return {
                "messages": [
                    AIMessage(
                        content=f"Stopped: {state.get('stop_reason')}."
                    )
                ]
            }

        scene = scene_from_state(state)
        response = model_with_tools.invoke(
            [SystemMessage(content=_system_prompt(scene, state))]
            + list(state["messages"])
        )
        return {"messages": [response]}

    def call_tools(state: AgentState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        tool_calls = list(getattr(last_message, "tool_calls", None) or [])
        if not tool_calls:
            return {}

        messages: list[ToolMessage] = []
        updates: dict[str, Any] = {}
        working_state: dict[str, Any] = dict(state)
        for tool_call in tool_calls:
            if updates.get("stop_reason"):
                content = {
                    "ok": False,
                    "error": (
                        "not executed because the run stopped with "
                        f"{updates['stop_reason']}"
                    ),
                }
            else:
                content = _execute_tool_call(tool_call, working_state, updates)
                working_state = {**working_state, **updates}

            messages.append(
                ToolMessage(
                    content=json.dumps(
                        _json_safe(content),
                        allow_nan=False,
                        sort_keys=True,
                    ),
                    tool_call_id=tool_call.get("id", ""),
                    name=tool_call.get("name", ""),
                )
            )
        return {"messages": messages, **updates}

    def should_continue(state: AgentState) -> Literal["tool_node", "__end__"]:
        if state.get("stop_reason"):
            return END
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tool_node"
        return END

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("tool_node", call_tools)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", should_continue, ["tool_node", END])
    builder.add_edge("tool_node", "model")
    return builder.compile(checkpointer=checkpointer)


def create_initial_state(
    scene: Scene,
    request: str,
    *,
    source_scene_dir: str | Path | None = None,
) -> AgentState:
    """Fresh per-run state; every transient counter starts at zero."""

    return {
        "messages": [HumanMessage(content=request)],
        "scene": scene_to_state(scene),
        "source_scene_dir": str(
            Path(source_scene_dir).resolve() if source_scene_dir else Path.cwd()
        ),
        "patch_applied": False,
        "attempts": 0,
        "tool_failures": 0,
        "candidates": [],
        "rejected": [],
        "seen_waypoints": [],
        "proof": None,
        "stop_reason": None,
        "error": None,
    }


def serialize_initial_state(state: dict[str, Any]) -> dict[str, Any]:
    """Convert a fresh graph input into JSON values for ``session.active_run``."""

    data = dict(state)
    messages: list[dict[str, str]] = []
    for message in state.get("messages", []):
        if isinstance(message, HumanMessage):
            messages.append({"type": "human", "content": message.content})
        else:
            raise ValueError("initial graph input may only contain human messages")
    data["messages"] = messages
    return data


def deserialize_initial_state(data: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the graph input saved in ``session.active_run``."""

    if not isinstance(data, dict):
        raise ValueError("serialized initial graph input must be an object")
    serialized_messages = data.get("messages", [])
    if not isinstance(serialized_messages, list):
        raise ValueError("serialized initial messages must be an array")
    messages: list[HumanMessage] = []
    for item in serialized_messages:
        if not isinstance(item, dict) or item.get("type") != "human":
            raise ValueError("serialized initial messages must be human messages")
        content = item.get("content")
        if not isinstance(content, str):
            raise ValueError("serialized human message content must be a string")
        messages.append(HumanMessage(content=content))

    result = dict(data)
    result["messages"] = messages
    return result


def finalize_agent_state(
    state: dict[str, Any],
    thread_id: str = "",
) -> AgentOutcome:
    """Deterministically derive accepted routes and status from graph state."""

    routes = tuple(
        RouteCandidate(
            waypoints=_waypoints_from_state(candidate),
            length_m=float(candidate["length_m"]),
            min_clearance_m=float(candidate["min_clearance_m"]),
        )
        for candidate in state.get("candidates", [])
    )
    proof = state.get("proof")
    error = state.get("error")
    stop_reason = state.get("stop_reason")

    if stop_reason is None:
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        if not getattr(last_message, "tool_calls", None):
            stop_reason = MODEL_STOPPED

    if error or stop_reason in (INVALID_PATCH, TOOL_FAILURE, MODEL_STOPPED):
        status = "error"
    elif proof is not None:
        status = "infeasible"
    elif len(routes) == MAX_ACCEPTED_ROUTES:
        status = "ok"
    elif len(routes) in (1, 2) and stop_reason == ATTEMPTS_EXHAUSTED:
        status = "partial"
    elif not routes and stop_reason == ATTEMPTS_EXHAUSTED:
        status = "not_found"
    else:
        status = "error"

    return AgentOutcome(
        status=status,
        routes=routes,
        attempts=int(state.get("attempts", 0)),
        proof=proof,
        error=error,
        stop_reason=stop_reason,
        thread_id=thread_id,
    )


def new_thread_id() -> str:
    """One unique thread per logical CLI run."""

    return str(uuid.uuid4())


def create_sqlite_saver(
    db_path: str | Path,
) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Create the current documented synchronous SQLite checkpointer."""

    connection = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(connection), connection


