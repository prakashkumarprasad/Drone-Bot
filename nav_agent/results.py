"""Deterministic ranking, result construction, and schema validation.

The language model never supplies metrics, validity, ranking, statuses, or
result JSON.  This module ranks only validated routes, applies the assignment's
tie-break rules, builds the result object, and validates it against the supplied
``schema/result.schema.json`` before an atomic write.
"""

from __future__ import annotations

import json
import math
from functools import cmp_to_key, lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from jsonschema import Draft202012Validator

from .models import Scene
from .planner import RouteCandidate, routes_are_distinct
from .session import atomic_write_json

MAX_ATTEMPTS = 12
MAX_ROUTES = 3
LENGTH_TIE_M = 0.001
CLEARANCE_TIE_M = 0.001

ALLOWED_REJECTED_CHECKS = (
    "obstacle_clearance",
    "bounds",
    "altitude",
    "distance",
)
SHORTFALL_CODES = {
    "WALL_SEPARATES_START_GOAL",
    "START_OR_GOAL_INVALID",
    "DISTANCE_LIMIT",
    "FEWER_DISTINCT_ROUTES_EXIST",
    "SEARCH_BUDGET_EXHAUSTED",
    "OTHER",
}
ERROR_CODES = {"MALFORMED_INPUT", "TOOL_FAILURE", "LLM_FAILURE", "OTHER"}

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schema" / "result.schema.json"


class ResultError(ValueError):
    """Raised when a result cannot be built or fails schema validation."""


@lru_cache(maxsize=1)
def _result_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_result(result: dict[str, Any]) -> None:
    """Validate a result object with the supplied schema.

    ``allow_nan=False`` is enforced first so non-finite floats cannot slip past
    the JSON schema's ``number`` checks.
    """

    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ResultError(f"result is not JSON-serializable: {exc}") from exc

    errors = sorted(
        _result_validator().iter_errors(result),
        key=lambda error: list(error.path),
    )
    if errors:
        details = "; ".join(
            f"{'/'.join(str(part) for part in error.path) or '<root>'}: "
            f"{error.message}"
            for error in errors
        )
        raise ResultError(f"result failed schema validation: {details}")


def write_result(path: str | Path, result: dict[str, Any]) -> None:
    """Validate then atomically write one result file."""

    validate_result(result)
    atomic_write_json(path, result)


def scene_id_from_path(path: str | Path | None) -> str:
    """Best-effort scene id for malformed/unreadable scene files."""

    if path is None:
        return "unknown"
    scene_path = Path(path)
    try:
        data = json.loads(scene_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        data = None

    if isinstance(data, dict):
        value = data.get("id")
        if isinstance(value, str) and value.strip():
            return value

    name = scene_path.stem.strip()
    return name or "unknown"


def _lexicographic_key(waypoints: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (float(point[0]), float(point[1]), float(point[2]))
        for point in waypoints
    )


def _rank_comparator(preference: str):
    def compare(first: RouteCandidate, second: RouteCandidate) -> int:
        if preference == "clearance":
            if abs(first.min_clearance_m - second.min_clearance_m) > CLEARANCE_TIE_M:
                return -1 if first.min_clearance_m > second.min_clearance_m else 1
            if abs(first.length_m - second.length_m) > LENGTH_TIE_M:
                return -1 if first.length_m < second.length_m else 1
        else:
            if abs(first.length_m - second.length_m) > LENGTH_TIE_M:
                return -1 if first.length_m < second.length_m else 1
            if abs(first.min_clearance_m - second.min_clearance_m) > CLEARANCE_TIE_M:
                return -1 if first.min_clearance_m > second.min_clearance_m else 1

        if len(first.waypoints) != len(second.waypoints):
            return -1 if len(first.waypoints) < len(second.waypoints) else 1

        first_key = _lexicographic_key(first.waypoints)
        second_key = _lexicographic_key(second.waypoints)
        if first_key < second_key:
            return -1
        if first_key > second_key:
            return 1
        return 0

    return compare


def rank_routes(
    routes: Iterable[RouteCandidate],
    preference: str,
) -> list[RouteCandidate]:
    """Rank routes with full-precision values and the assignment tie-breaks."""

    if preference not in ("shortest", "clearance"):
        raise ResultError(f"unsupported preference {preference!r}")
    return sorted(routes, key=cmp_to_key(_rank_comparator(preference)))


def select_distinct_routes(
    candidates: Iterable[RouteCandidate],
) -> list[RouteCandidate]:
    """Deduplicate signatures and keep at most three pairwise-distinct routes."""

    selected: list[RouteCandidate] = []
    seen: set[tuple[tuple[float, float, float], ...]] = set()
    for candidate in candidates:
        signature = _lexicographic_key(candidate.waypoints)
        if signature in seen:
            continue
        seen.add(signature)
        if any(
            not routes_are_distinct(candidate.waypoints, other.waypoints)
            for other in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= MAX_ROUTES:
            break
    return selected


def _round_metric(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ResultError("route metric must be a finite number")
    return round(number, 3)


def _constraints_applied(scene: Scene) -> dict[str, Any]:
    return {
        "start": [float(value) for value in scene.start],
        "goal": [float(value) for value in scene.goal],
        "max_altitude": float(scene.max_altitude),
        "max_distance": float(scene.max_distance),
        "clearance": float(scene.clearance),
        "obstacle_ids": [obstacle.id for obstacle in scene.obstacles],
    }


def _route_json(candidate: RouteCandidate, rank: int) -> dict[str, Any]:
    return {
        "id": f"route-{rank}",
        "rank": rank,
        "waypoints": [
            [float(value) for value in point] for point in candidate.waypoints
        ],
        "length_m": _round_metric(candidate.length_m),
        "min_clearance_m": _round_metric(candidate.min_clearance_m),
        "validation": {
            "status": "valid",
            "checks": {
                "obstacle_clearance": True,
                "bounds": True,
                "altitude": True,
                "distance": True,
            },
        },
    }


def _schema_rejected(diagnostic: Any) -> dict[str, Any] | None:
    """Convert one diagnostic only when it legally fits rejected_routes."""

    if not isinstance(diagnostic, dict):
        return None

    waypoints = diagnostic.get("waypoints")
    if not isinstance(waypoints, (list, tuple)) or not 2 <= len(waypoints) <= 30:
        return None

    points: list[list[float]] = []
    for point in waypoints:
        if isinstance(point, (str, bytes)) or not isinstance(point, (list, tuple)):
            return None
        if len(point) != 3:
            return None
        coordinates: list[float] = []
        for value in point:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            number = float(value)
            if not math.isfinite(number):
                return None
            coordinates.append(number)
        points.append(coordinates)

    failed = diagnostic.get("failed_checks")
    if not isinstance(failed, (list, tuple)):
        return None
    allowed = [
        name
        for name in failed
        if isinstance(name, str) and name in ALLOWED_REJECTED_CHECKS
    ]
    if not allowed:
        return None

    rejected: dict[str, Any] = {
        "waypoints": points,
        "failed_checks": allowed,
    }
    identifier = diagnostic.get("id")
    if isinstance(identifier, str) and identifier.strip():
        rejected["id"] = identifier
    return rejected


def filter_rejected_routes(
    diagnostics: Iterable[Any],
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Split diagnostics into schema-safe rejected routes and log-only items."""

    included: list[dict[str, Any]] = []
    omitted: list[Any] = []
    for diagnostic in diagnostics:
        converted = _schema_rejected(diagnostic)
        if converted is None:
            omitted.append(diagnostic)
        else:
            included.append(converted)
    return included, omitted


def _budget_shortfall(route_count: int) -> dict[str, str]:
    reason = (
        f"Only {route_count} distinct valid route(s) were found within the "
        f"{MAX_ATTEMPTS}-attempt planning budget."
    )
    return {
        "kind": "budget_exhausted",
        "code": "SEARCH_BUDGET_EXHAUSTED",
        "reason": reason,
    }


def _proof_shortfall(proof: dict[str, Any] | None) -> dict[str, str]:
    code = proof.get("code") if isinstance(proof, dict) else None
    if code not in SHORTFALL_CODES:
        code = "OTHER"
    reason = proof.get("detail") if isinstance(proof, dict) else None
    if not isinstance(reason, str) or len(reason.strip()) < 10:
        reason = "A deterministic proof shows that no valid route exists."
    return {"kind": "proven", "code": code, "reason": reason}


def _success_explanation(
    routes: Sequence[RouteCandidate],
    status: str,
) -> str:
    best = routes[0]
    text = (
        f"Recommended route-1 with length {_round_metric(best.length_m):.3f} m "
        f"and minimum clearance {_round_metric(best.min_clearance_m):.3f} m; "
        f"{len(routes)} distinct valid route(s) found."
    )
    if status == "partial":
        text += " The search stopped when the attempt budget was exhausted."
    return text


def build_result(
    *,
    scene: Scene | None,
    scene_id: str,
    request: str,
    status: str,
    routes: Sequence[RouteCandidate],
    attempts: int,
    preference: str | None,
    proof: dict[str, Any] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    rejected_diagnostics: Iterable[Any] = (),
    explanation: str | None = None,
) -> dict[str, Any]:
    """Build one schema-shaped result, enforcing honest status/route counts."""

    rejected_routes, _ = filter_rejected_routes(rejected_diagnostics)

    if status == "error":
        if not error_code or error_code not in ERROR_CODES:
            raise ResultError(f"unsupported error code {error_code!r}")
        message = (error_message or "Unknown error.").strip() or "Unknown error."
        result: dict[str, Any] = {
            "schema_version": "1.0",
            "scene_id": scene_id or "unknown",
            "request": request,
            "status": "error",
            "preference": preference,
            "constraints_applied": None,
            "routes": [],
            "recommended_route_id": None,
            "attempts": max(0, min(int(attempts), MAX_ATTEMPTS)),
            "max_attempts": MAX_ATTEMPTS,
            "error": {"code": error_code, "message": message},
            "explanation": (explanation or message).strip() or message,
        }
        if rejected_routes:
            result["rejected_routes"] = rejected_routes
        return result

    if scene is None:
        raise ResultError("a non-error result requires the applied scene")
    if not scene.obstacles:
        raise ResultError(
            "the result schema cannot represent minimum clearance for an empty "
            "obstacle set"
        )

    ranked = rank_routes(routes, preference or scene.preference)

    if status == "ok" and len(ranked) != 3:
        raise ResultError("status 'ok' requires exactly three routes")
    if status == "partial" and len(ranked) not in (1, 2):
        raise ResultError("status 'partial' requires one or two routes")
    if status in ("infeasible", "not_found") and ranked:
        raise ResultError(f"status {status!r} requires zero routes")
    if status not in ("ok", "partial", "infeasible", "not_found"):
        raise ResultError(f"unsupported status {status!r}")

    route_json = [
        _route_json(candidate, rank)
        for rank, candidate in enumerate(ranked, start=1)
    ]
    recommended = route_json[0]["id"] if route_json else None

    if explanation is None:
        if status in ("ok", "partial"):
            explanation = _success_explanation(ranked, status)
        elif status == "infeasible":
            explanation = _proof_shortfall(proof)["reason"]
        else:
            explanation = _budget_shortfall(0)["reason"]

    result = {
        "schema_version": "1.0",
        "scene_id": scene_id or scene.id or "unknown",
        "request": request,
        "status": status,
        "preference": preference or scene.preference,
        "constraints_applied": _constraints_applied(scene),
        "routes": route_json,
        "recommended_route_id": recommended,
        "attempts": max(0, min(int(attempts), MAX_ATTEMPTS)),
        "max_attempts": MAX_ATTEMPTS,
        "explanation": explanation,
    }

    if status == "infeasible":
        result["shortfall"] = _proof_shortfall(proof)
    elif status in ("partial", "not_found"):
        result["shortfall"] = _budget_shortfall(len(ranked))

    if rejected_routes:
        result["rejected_routes"] = rejected_routes

    return result


def build_error_result(
    scene_id: str,
    request: str,
    code: str,
    message: str,
    *,
    preference: str | None = None,
    attempts: int = 0,
) -> dict[str, Any]:
    """Fallback builder for malformed input or unrecovered failures."""

    return build_result(
        scene=None,
        scene_id=scene_id or "unknown",
        request=request,
        status="error",
        routes=(),
        attempts=attempts,
        preference=preference,
        error_code=code,
        error_message=message,
    )
