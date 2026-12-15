"""Persistent session JSON for cross-command constraints and cached routes.

``session.json`` owns application state between CLI calls: the current scene
id, the current constraints, cached candidate waypoints, and a pending
``active_run`` record used to resume an interrupted graph run.  LangGraph's
SQLite checkpointer owns only per-run graph execution state; the two stores do
not duplicate each other's responsibilities.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from .models import Scene
from .scene_io import SceneError, parse_scene

SESSION_SCHEMA_VERSION = 1

ACTIVE_RUN_FIELDS = (
    "thread_id",
    "request",
    "scene_path",
    "output_path",
    "pending_constraints",
    "initial_graph_input",
)


class SessionError(ValueError):
    """Raised when a session file is unreadable or structurally invalid."""


def scene_to_constraints(scene: Scene) -> dict[str, Any]:
    """Return the JSON-safe constraint block stored in a session."""

    return {
        "bounds": {"min": list(scene.bounds.min), "max": list(scene.bounds.max)},
        "start": list(scene.start),
        "goal": list(scene.goal),
        "max_altitude": scene.max_altitude,
        "max_distance": scene.max_distance,
        "clearance": scene.clearance,
        "obstacles": [
            {
                "id": obstacle.id,
                "min": list(obstacle.min),
                "max": list(obstacle.max),
            }
            for obstacle in scene.obstacles
        ],
        "preference": scene.preference,
    }


def scene_from_session(session: dict[str, Any]) -> Scene:
    """Rebuild the trusted scene from a session's saved constraints."""

    if not isinstance(session, dict):
        raise SessionError("session must be a JSON object")
    scene_id = session.get("scene_id")
    constraints = session.get("constraints")
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise SessionError("session is missing a non-empty scene_id")
    if not isinstance(constraints, dict):
        raise SessionError("session is missing a constraints object")

    try:
        return parse_scene({"id": scene_id, **constraints})
    except SceneError as exc:
        raise SessionError(f"session constraints are invalid: {exc}") from exc


def new_session(
    scene: Scene,
    scene_path: str | Path,
    *,
    source_scene_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Initialize a fresh versioned session from a loaded scene."""

    path = Path(scene_path)
    directory = Path(source_scene_dir) if source_scene_dir is not None else path.parent
    return {
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": str(uuid.uuid4()),
        "source_scene_dir": str(Path(directory).resolve()),
        "scene_path": str(path.resolve()),
        "scene_id": scene.id,
        "constraints": scene_to_constraints(scene),
        "cached_candidate_waypoints": [],
        "active_run": None,
    }


def load_session(path: str | Path) -> dict[str, Any]:
    """Read and structurally validate a session file.

    A malformed session is reported as :class:`SessionError`; the caller must
    not silently overwrite the damaged file.
    """

    session_path = Path(path)
    try:
        raw = session_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SessionError(f"cannot read session file {session_path}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SessionError(
            f"session file {session_path} is not valid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise SessionError("session must be a JSON object")
    if data.get("schema_version") != SESSION_SCHEMA_VERSION:
        raise SessionError(
            f"unsupported session schema_version {data.get('schema_version')!r}"
        )
    if not isinstance(data.get("session_id"), str) or not data["session_id"].strip():
        raise SessionError("session is missing a non-empty session_id")

    scene_from_session(data)

    cached = data.get("cached_candidate_waypoints", [])
    if not isinstance(cached, list):
        raise SessionError("cached_candidate_waypoints must be an array")
    data["cached_candidate_waypoints"] = cached

    active_run = data.get("active_run")
    if active_run is not None:
        if not isinstance(active_run, dict):
            raise SessionError("active_run must be an object or null")
        missing = [field for field in ACTIVE_RUN_FIELDS if field not in active_run]
        if missing:
            raise SessionError(
                f"active_run is missing required field(s): {', '.join(missing)}"
            )

    return data


def save_session(path: str | Path, session: dict[str, Any]) -> None:
    """Atomically write a session file."""

    atomic_write_json(path, session)


def make_active_run(
    *,
    thread_id: str,
    request: str,
    scene_path: str | Path,
    output_path: str | Path,
    pending_constraints: dict[str, Any],
    initial_graph_input: dict[str, Any],
) -> dict[str, Any]:
    """Build the pending-run record saved before graph execution."""

    return {
        "thread_id": thread_id,
        "request": request,
        "scene_path": str(Path(scene_path).resolve()),
        "output_path": str(Path(output_path).resolve()),
        "pending_constraints": pending_constraints,
        "initial_graph_input": initial_graph_input,
    }


def active_run_matches(
    active_run: dict[str, Any],
    *,
    request: str,
    scene_path: str | Path,
    output_path: str | Path,
) -> bool:
    """Whether a repeated command is the exact run recorded in active_run."""

    return (
        active_run.get("request") == request
        and active_run.get("scene_path") == str(Path(scene_path).resolve())
        and active_run.get("output_path") == str(Path(output_path).resolve())
    )


def atomic_write_json(path: str | Path, data: Any) -> None:
    """Write JSON through a temporary file in the same directory."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, allow_nan=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
