"""Command-line entry point for the VAVETEK navigation agent.

Required command::

    python run.py --scene datasets/case_a.json \
        --request "Find three routes and recommend the shortest." \
        --out result.json [--session session.json]

The CLI owns orchestration only.  It loads the scene or session, records an
atomic pending ``active_run``, invokes the synchronous LangGraph agent, then
lets deterministic code rank validated routes, build a schema-checked result,
write it atomically, and commit the session/cache.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain.messages import ToolMessage

from nav_agent.agent import (
    INVALID_PATCH,
    MAX_ATTEMPTS,
    MODEL_STOPPED,
    TOOL_FAILURE,
    AgentOutcome,
    build_agent,
    create_initial_state,
    create_sqlite_saver,
    deserialize_initial_state,
    finalize_agent_state,
    new_thread_id,
    scene_from_state,
    serialize_initial_state,
)
from nav_agent.config import ConfigError, create_chat_model, load_settings
from nav_agent.geometry import validate_route
from nav_agent.planner import RouteCandidate
from nav_agent.results import (
    ResultError,
    build_error_result,
    build_result,
    filter_rejected_routes,
    scene_id_from_path,
    select_distinct_routes,
    write_result,
)
from nav_agent.scene_io import SceneError, load_scene
from nav_agent.session import (
    SessionError,
    active_run_matches,
    load_session,
    make_active_run,
    new_session,
    save_session,
    scene_from_session,
    scene_to_constraints,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan and validate 3D drone routes for a scene JSON file."
    )
    parser.add_argument("--scene", required=True, help="Path to the scene JSON file.")
    parser.add_argument("--request", required=True, help="Natural-language planning request.")
    parser.add_argument(
        "--out", required=True, help="Path where the result JSON will be written."
    )
    parser.add_argument(
        "--session", default=None, help="Optional session JSON file to reuse."
    )
    return parser


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


class EventLog:
    """Write one JSON line per audit event under ``logs/``."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.path: Path | None = None
        self.records: list[dict[str, Any]] = []

    def begin(self, thread_id: str) -> None:
        if self.path is not None:
            return
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = (thread_id or "run").replace("-", "")[:8]
        self.path = self.directory / f"run_{timestamp}_{suffix}.jsonl"

    def emit(self, event: str, **fields: Any) -> None:
        self.begin(fields.get("thread_id") or "run")
        self.records.append({"event": event, **_json_safe(fields)})

    def write(self) -> None:
        if not self.records:
            return
        self.begin("run")
        assert self.path is not None
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(
                    json.dumps(record, allow_nan=False, sort_keys=True) + "\n"
                )
        self.records.clear()


def _safe_write_log(log: EventLog) -> None:
    try:
        log.write()
    except OSError as exc:
        print(f"warning: could not write log file: {exc}", file=sys.stderr)


def _write_early_result(
    result: dict[str, Any],
    out_path: Path,
    log: EventLog,
    *,
    thread_id: str = "",
    events: Sequence[dict[str, Any]] = (),
) -> int:
    log.begin(thread_id or result.get("scene_id") or "run")
    for event in events:
        payload = dict(event)
        name = payload.pop("event")
        log.emit(name, **payload)
    log.emit(
        "decision",
        status=result.get("status"),
        attempts=result.get("attempts"),
        routes=len(result.get("routes", [])),
        recommended=result.get("recommended_route_id"),
        explanation=result.get("explanation"),
        thread_id=thread_id,
    )
    try:
        write_result(out_path, result)
    except (ResultError, OSError, ValueError) as exc:
        print(f"error: cannot write result file {out_path}: {exc}", file=sys.stderr)
        _safe_write_log(log)
        return 1

    _safe_write_log(log)
    return 0


def _fallback_scene_error(
    scene_path: Path,
    request: str,
    error: Exception,
    out_path: Path,
    log: EventLog,
) -> int:
    result = build_error_result(
        scene_id_from_path(scene_path),
        request,
        "MALFORMED_INPUT",
        str(error),
    )
    return _write_early_result(result, out_path, log)


def _log_state_events(log: EventLog, state: dict[str, Any]) -> None:
    for message in state.get("messages", []):
        tool_calls = list(getattr(message, "tool_calls", None) or [])
        if tool_calls:
            for call in tool_calls:
                log.emit(
                    "tool_call",
                    tool=call.get("name"),
                    args=call.get("args"),
                    call_id=call.get("id"),
                )
            continue

        if not isinstance(message, ToolMessage):
            continue

        name = getattr(message, "name", "") or ""
        try:
            payload = json.loads(message.content)
        except (TypeError, ValueError):
            payload = {"raw": str(message.content)}
        if not isinstance(payload, dict):
            payload = {"raw": payload}

        log.emit("tool_result", tool=name, ok=payload.get("ok"))

        if name == "plan_routes":
            accepted = payload.get("accepted") or []
            rejected = payload.get("rejected") or []
            log.emit(
                "strategy",
                tool=name,
                strategy=payload.get("strategy"),
                attempt=payload.get("attempt"),
                accepted_this_attempt=payload.get("accepted_this_attempt"),
                accepted_total=payload.get("accepted_total"),
            )
            log.emit(
                "candidate_count",
                tool=name,
                accepted=len(accepted),
                rejected=len(rejected),
                total=len(accepted) + len(rejected),
            )
            log.emit(
                "validator_outcome",
                tool=name,
                accepted_total=payload.get("accepted_total"),
                rejected_count=len(rejected),
                search_exhausted=payload.get("search_exhausted"),
                attempts_remaining=payload.get("attempts_remaining"),
            )
            for item in rejected:
                if not isinstance(item, dict):
                    continue
                log.emit(
                    "rejection",
                    tool=name,
                    reason=item.get("failed_checks") or item.get("reason") or "rejected",
                )
        elif name == "validate_route":
            log.emit(
                "validator_outcome",
                tool=name,
                valid=payload.get("valid"),
                failed_checks=payload.get("failed_checks"),
                length_m=payload.get("length_m"),
                min_clearance_m=payload.get("min_clearance_m"),
            )

        if not payload.get("ok", True) and "failures" in payload:
            log.emit(
                "retry",
                tool=name,
                failures=payload.get("failures"),
                error=payload.get("error"),
            )
        elif not payload.get("ok", True) and "error" in payload:
            log.emit("tool_error", tool=name, error=payload.get("error"))


def _revalidated_routes(
    routes: Sequence[RouteCandidate],
    scene: Any,
    log: EventLog,
) -> list[RouteCandidate]:
    validated: list[RouteCandidate] = []
    for candidate in routes:
        validation = validate_route(candidate.waypoints, scene)
        if validation.valid:
            validated.append(
                RouteCandidate(
                    waypoints=candidate.waypoints,
                    length_m=validation.length_m,
                    min_clearance_m=validation.min_clearance_m,
                )
            )
        else:
            log.emit(
                "route_rejected",
                reason=list(validation.failed_checks),
            )
    return validated


def _revalidated_cache(
    cached_waypoints: Sequence[Any],
    scene: Any,
    log: EventLog,
) -> list[RouteCandidate]:
    validated: list[RouteCandidate] = []
    for index, waypoints in enumerate(cached_waypoints):
        try:
            validation = validate_route(waypoints, scene)
        except (TypeError, ValueError) as exc:
            log.emit("cache_rejected", index=index, reason=str(exc))
            continue
        if validation.valid:
            validated.append(
                RouteCandidate(
                    waypoints=tuple(
                        (float(point[0]), float(point[1]), float(point[2]))
                        for point in waypoints
                    ),
                    length_m=validation.length_m,
                    min_clearance_m=validation.min_clearance_m,
                )
            )
        else:
            log.emit(
                "cache_rejected",
                index=index,
                reason=list(validation.failed_checks),
            )
    return validated


def _error_code_for_outcome(outcome: AgentOutcome) -> str:
    if outcome.stop_reason == TOOL_FAILURE:
        return "TOOL_FAILURE"
    if outcome.stop_reason == INVALID_PATCH:
        return "MALFORMED_INPUT"
    if outcome.stop_reason == MODEL_STOPPED:
        return "LLM_FAILURE"
    return "OTHER"


def _default_error_message(outcome: AgentOutcome) -> str:
    if outcome.error:
        return outcome.error
    if outcome.stop_reason == MODEL_STOPPED:
        return "The language model stopped before the planning budget was exhausted."
    if outcome.stop_reason == INVALID_PATCH:
        return "The request could not be interpreted as a supported constraint change."
    return "The agent could not finish planning this request."


def _create_result(
    scene: Any,
    request: str,
    outcome: AgentOutcome,
    final_state: dict[str, Any],
    cached_waypoints: Sequence[Any],
    log: EventLog,
) -> tuple[dict[str, Any], list[list[list[float]]]]:
    """Build the result plus the cache to commit after a successful write."""

    rejected_diagnostics = list(final_state.get("rejected", []))
    _, omitted = filter_rejected_routes(rejected_diagnostics)
    for diagnostic in omitted:
        waypoints = diagnostic.get("waypoints") if isinstance(diagnostic, dict) else None
        log.emit(
            "rejection_omitted",
            reason="diagnostic cannot legally fit rejected_routes",
            waypoint_count=len(waypoints) if isinstance(waypoints, (list, tuple)) else None,
        )

    if outcome.status == "error":
        result = build_result(
            scene=None,
            scene_id=scene.id,
            request=request,
            status="error",
            routes=(),
            attempts=outcome.attempts,
            preference=scene.preference,
            error_code=_error_code_for_outcome(outcome),
            error_message=_default_error_message(outcome),
            rejected_diagnostics=rejected_diagnostics,
        )
        revalidated = _revalidated_cache(cached_waypoints, scene, log)
        return result, _cache_payload(revalidated)

    if outcome.status == "infeasible":
        result = build_result(
            scene=scene,
            scene_id=scene.id,
            request=request,
            status="infeasible",
            routes=(),
            attempts=outcome.attempts,
            preference=scene.preference,
            proof=outcome.proof,
            rejected_diagnostics=rejected_diagnostics,
        )
        return result, []

    if outcome.status == "not_found":
        cached_routes = _revalidated_cache(cached_waypoints, scene, log)
        selected = select_distinct_routes(cached_routes)
        if len(selected) == 3:
            status = "ok"
        elif len(selected) in (1, 2):
            status = "partial"
        else:
            status = "not_found"
        result = build_result(
            scene=scene,
            scene_id=scene.id,
            request=request,
            status=status,
            routes=selected,
            attempts=outcome.attempts,
            preference=scene.preference,
            rejected_diagnostics=rejected_diagnostics,
        )
        return result, _cache_payload(selected)

    new_routes = _revalidated_routes(outcome.routes, scene, log)
    cached_routes = _revalidated_cache(cached_waypoints, scene, log)
    selected = select_distinct_routes([*new_routes, *cached_routes])

    if len(selected) == 3:
        status = "ok"
    elif len(selected) in (1, 2) and outcome.attempts >= MAX_ATTEMPTS:
        status = "partial"
    elif not selected and outcome.attempts >= MAX_ATTEMPTS:
        status = "not_found"
    else:
        result = build_result(
            scene=None,
            scene_id=scene.id,
            request=request,
            status="error",
            routes=(),
            attempts=outcome.attempts,
            preference=scene.preference,
            error_code="OTHER",
            error_message=(
                "The validated route set was inconsistent with the agent outcome; "
                "refusing to report an unproven success or partial result."
            ),
            rejected_diagnostics=rejected_diagnostics,
        )
        return result, _cache_payload(cached_routes)

    result = build_result(
        scene=scene,
        scene_id=scene.id,
        request=request,
        status=status,
        routes=selected,
        attempts=outcome.attempts,
        preference=scene.preference,
        rejected_diagnostics=rejected_diagnostics,
    )
    return result, _cache_payload(selected)


def _cache_payload(routes: Sequence[RouteCandidate]) -> list[list[list[float]]]:
    return [
        [[float(value) for value in point] for point in route.waypoints]
        for route in routes
    ]


def _commit_session(
    session_path: Path,
    session: dict[str, Any],
    scene: Any,
    scene_path: Path,
    cache: Sequence[Sequence[Sequence[float]]],
) -> None:
    session["scene_id"] = scene.id
    session["constraints"] = scene_to_constraints(scene)
    session["source_scene_dir"] = str(scene_path.parent.resolve())
    session["scene_path"] = str(scene_path.resolve())
    session["cached_candidate_waypoints"] = list(cache)
    session["active_run"] = None
    save_session(session_path, session)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    request: str = args.request
    scene_path = Path(args.scene)
    out_path = Path(args.out)
    session_path = Path(args.session) if args.session else None
    log = EventLog(os.environ.get("NAV_AGENT_LOG_DIR", "logs"))

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    session: dict[str, Any] | None = None
    scene: Any = None

    if session_path is not None and session_path.exists():
        try:
            session = load_session(session_path)
            scene = scene_from_session(session)
        except SessionError as exc:
            return _fallback_scene_error(
                scene_path,
                request,
                SessionError(f"cannot use session file: {exc}"),
                out_path,
                log,
            )
    else:
        try:
            scene = load_scene(scene_path)
        except SceneError as exc:
            return _fallback_scene_error(scene_path, request, exc, out_path, log)
        if session_path is not None:
            session = new_session(scene, scene_path)

    if not scene.obstacles:
        result = build_error_result(
            scene.id,
            request,
            "OTHER",
            (
                "The supplied result schema requires a finite min_clearance_m, "
                "which cannot be represented for an empty obstacle set."
            ),
            preference=scene.preference,
        )
        return _write_early_result(result, out_path, log)

    active_run = session.get("active_run") if session is not None else None
    resume = False

    if active_run is not None:
        if not active_run_matches(
            active_run,
            request=request,
            scene_path=scene_path,
            output_path=out_path,
        ):
            result = build_error_result(
                scene.id,
                request,
                "MALFORMED_INPUT",
                (
                    "An interrupted run is still active for request "
                    f"{active_run.get('request')!r}. Rerun that exact command "
                    "before starting a different request."
                ),
                preference=scene.preference,
            )
            return _write_early_result(
                result,
                out_path,
                log,
                thread_id=str(active_run.get("thread_id") or ""),
            )
        resume = True
        run_thread_id = str(active_run.get("thread_id") or "")
        try:
            initial_input = deserialize_initial_state(
                active_run.get("initial_graph_input") or {}
            )
        except (TypeError, ValueError) as exc:
            result = build_error_result(
                scene.id,
                request,
                "MALFORMED_INPUT",
                f"active_run initial graph input is invalid: {exc}",
                preference=scene.preference,
            )
            return _write_early_result(
                result, out_path, log, thread_id=run_thread_id
            )
    else:
        run_thread_id = new_thread_id()
        initial_input = create_initial_state(
            scene,
            request,
            source_scene_dir=scene_path.parent,
        )
        if session is not None:
            assert session_path is not None
            session["active_run"] = make_active_run(
                thread_id=run_thread_id,
                request=request,
                scene_path=scene_path,
                output_path=out_path,
                pending_constraints=scene_to_constraints(scene),
                initial_graph_input=serialize_initial_state(initial_input),
            )
            try:
                save_session(session_path, session)
            except OSError as exc:
                print(f"error: cannot write session file: {exc}", file=sys.stderr)
                return 1

    try:
        model = create_chat_model(settings)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        saver, connection = create_sqlite_saver(settings.checkpoint_db)
    except Exception as exc:  # noqa: BLE001 - report a clean startup failure
        print(f"error: cannot open checkpoint database: {exc}", file=sys.stderr)
        return 1

    log.begin(run_thread_id)
    log.emit(
        "run_start",
        thread_id=run_thread_id,
        request=request,
        scene_id=scene.id,
        scene_path=str(scene_path),
        output_path=str(out_path),
        resume=resume,
        pending_constraints=scene_to_constraints(scene),
    )

    final_state: dict[str, Any] | None = None
    graph: Any = None
    config: dict[str, Any] = {"configurable": {"thread_id": run_thread_id}}
    try:
        graph = build_agent(model, checkpointer=saver)
        if resume:
            snapshot = graph.get_state(config)
            if snapshot.values:
                if snapshot.next:
                    final_state = graph.invoke(None, config, durability="sync")
                else:
                    final_state = snapshot.values
            else:
                final_state = graph.invoke(
                    initial_input, config, durability="sync"
                )
        else:
            final_state = graph.invoke(initial_input, config, durability="sync")
    except KeyboardInterrupt:
        _safe_write_log(log)
        raise
    except Exception as exc:  # noqa: BLE001 - convert provider failures to results
        try:
            snapshot = graph.get_state(config) if graph is not None else None
            final_state = snapshot.values or None if snapshot is not None else None
        except Exception:  # noqa: BLE001 - keep the original failure message
            final_state = None
        error_scene = scene
        if final_state:
            try:
                error_scene = scene_from_state(final_state)
            except Exception:  # noqa: BLE001 - fall back to the trusted base scene
                error_scene = scene
        log.emit("error", error=str(exc), thread_id=run_thread_id)
        _safe_write_log(log)
        result = build_error_result(
            error_scene.id,
            request,
            "LLM_FAILURE",
            f"agent execution failed: {exc}",
            preference=error_scene.preference,
            attempts=int((final_state or {}).get("attempts", 0)),
        )
        exit_code = _write_early_result(
            result, out_path, log, thread_id=run_thread_id
        )
        if exit_code == 0 and session is not None and session_path is not None:
            try:
                cached = _revalidated_cache(
                    session.get("cached_candidate_waypoints", []),
                    error_scene,
                    log,
                )
                _commit_session(
                    session_path,
                    session,
                    error_scene,
                    scene_path,
                    _cache_payload(cached),
                )
                _safe_write_log(log)
            except OSError as save_exc:
                print(
                    "warning: error result was written but the session could not "
                    f"be saved: {save_exc}",
                    file=sys.stderr,
                )
        return exit_code
    finally:
        connection.close()

    assert final_state is not None

    try:
        final_scene = scene_from_state(final_state)
    except Exception:  # noqa: BLE001 - fall back to the trusted base scene
        final_scene = scene

    if not final_scene.obstacles:
        result = build_error_result(
            final_scene.id,
            request,
            "OTHER",
            (
                "The supplied result schema requires a finite min_clearance_m, "
                "which cannot be represented for an empty obstacle set."
            ),
            preference=final_scene.preference,
        )
        result["attempts"] = int(final_state.get("attempts", 0))
        outcome = None
    else:
        try:
            outcome = finalize_agent_state(final_state, run_thread_id)
        except Exception as exc:  # noqa: BLE001 - do not claim success
            result = build_error_result(
                final_scene.id,
                request,
                "OTHER",
                f"could not finalize deterministic agent state: {exc}",
                preference=final_scene.preference,
            )
            outcome = None

    cache: list[list[list[float]]] = []
    if outcome is not None:
        try:
            result, cache = _create_result(
                final_scene,
                request,
                outcome,
                final_state,
                session.get("cached_candidate_waypoints", []) if session else [],
                log,
            )
        except Exception as exc:  # noqa: BLE001 - never claim an invalid success
            log.emit(
                "error",
                error=f"result construction failed: {exc}",
                thread_id=run_thread_id,
            )
            result = build_error_result(
                final_scene.id,
                request,
                "OTHER",
                f"could not build a valid result: {exc}",
                preference=final_scene.preference,
                attempts=int(final_state.get("attempts", 0)),
            )
            cache = []

    _log_state_events(log, final_state)
    log.emit(
        "decision",
        thread_id=run_thread_id,
        status=result.get("status"),
        attempts=result.get("attempts"),
        routes=len(result.get("routes", [])),
        recommended=result.get("recommended_route_id"),
        explanation=result.get("explanation"),
    )

    try:
        write_result(out_path, result)
    except (ResultError, OSError, ValueError) as exc:
        print(f"error: cannot write result file {out_path}: {exc}", file=sys.stderr)
        log.emit("write_failed", error=str(exc), output_path=str(out_path))
        _safe_write_log(log)
        return 1

    if session is not None:
        assert session_path is not None
        try:
            _commit_session(
                session_path, session, final_scene, scene_path, cache
            )
        except OSError as exc:
            print(
                f"warning: result was written but the session could not be saved: {exc}",
                file=sys.stderr,
            )

    _safe_write_log(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
