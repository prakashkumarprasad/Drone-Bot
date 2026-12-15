"""Load and structurally validate scene JSON files."""

import json
import math
from pathlib import Path
from typing import Any, Mapping, cast

from .models import Bounds, Obstacle, Point, Preference, Scene

REQUIRED_SCENE_FIELDS = (
    "id",
    "bounds",
    "start",
    "goal",
    "max_altitude",
    "max_distance",
    "clearance",
    "obstacles",
)
PREFERENCES: tuple[Preference, ...] = ("shortest", "clearance")


class SceneError(ValueError):
    """Raised when a scene file is missing, unreadable, or structurally invalid."""


def load_scene(path: str | Path) -> Scene:
    scene_path = Path(path)
    try:
        raw_text = scene_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SceneError(f"cannot read scene file {scene_path}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SceneError(f"scene file {scene_path} is not valid JSON: {exc}") from exc

    return parse_scene(data)


def parse_scene(data: Any) -> Scene:
    root = _require_mapping(data, "scene")
    missing = [field for field in REQUIRED_SCENE_FIELDS if field not in root]
    if missing:
        raise SceneError(f"scene is missing required field(s): {', '.join(missing)}")

    return Scene(
        id=_parse_id(root["id"], "id"),
        bounds=_parse_bounds(root["bounds"]),
        start=_parse_point(root["start"], "start"),
        goal=_parse_point(root["goal"], "goal"),
        max_altitude=_parse_number(root["max_altitude"], "max_altitude"),
        max_distance=_parse_number(root["max_distance"], "max_distance", positive=True),
        clearance=_parse_number(root["clearance"], "clearance", non_negative=True),
        obstacles=_parse_obstacles(root["obstacles"]),
        preference=_parse_preference(root.get("preference", "shortest")),
    )


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise SceneError(f"{field} must be a JSON object")
    return value


def _parse_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SceneError(f"{field} must be a non-empty string")
    return value


def _parse_number(
    value: Any,
    field: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise SceneError(f"{field} must be a finite number")
    if positive and number <= 0:
        raise SceneError(f"{field} must be greater than 0")
    if non_negative and number < 0:
        raise SceneError(f"{field} must be greater than or equal to 0")
    return number


def _parse_point(value: Any, field: str) -> Point:
    if not isinstance(value, list) or len(value) != 3:
        raise SceneError(f"{field} must be an array of exactly 3 numbers")
    return (
        _parse_number(value[0], f"{field}[0]"),
        _parse_number(value[1], f"{field}[1]"),
        _parse_number(value[2], f"{field}[2]"),
    )


def _parse_bounds(value: Any) -> Bounds:
    bounds = _require_mapping(value, "bounds")
    missing = [key for key in ("min", "max") if key not in bounds]
    if missing:
        raise SceneError(f"bounds is missing required field(s): {', '.join(missing)}")

    minimum = _parse_point(bounds["min"], "bounds.min")
    maximum = _parse_point(bounds["max"], "bounds.max")
    for axis, (low, high) in enumerate(zip(minimum, maximum)):
        if low > high:
            raise SceneError(f"bounds.min[{axis}] must be <= bounds.max[{axis}]")
    return Bounds(min=minimum, max=maximum)


def _parse_obstacles(value: Any) -> tuple[Obstacle, ...]:
    if not isinstance(value, list):
        raise SceneError("obstacles must be an array")

    obstacles: list[Obstacle] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(value):
        obstacle_data = _require_mapping(item, f"obstacles[{index}]")
        missing = [key for key in ("id", "min", "max") if key not in obstacle_data]
        if missing:
            raise SceneError(
                f"obstacles[{index}] is missing required field(s): {', '.join(missing)}"
            )

        obstacle_id = _parse_id(obstacle_data["id"], f"obstacles[{index}].id")
        if obstacle_id in seen_ids:
            raise SceneError(f"obstacles[{index}].id duplicates obstacle id {obstacle_id!r}")
        seen_ids.add(obstacle_id)

        minimum = _parse_point(obstacle_data["min"], f"obstacles[{index}].min")
        maximum = _parse_point(obstacle_data["max"], f"obstacles[{index}].max")
        for axis, (low, high) in enumerate(zip(minimum, maximum)):
            if low > high:
                raise SceneError(
                    f"obstacles[{index}].min[{axis}] must be <= "
                    f"obstacles[{index}].max[{axis}]"
                )
        obstacles.append(Obstacle(id=obstacle_id, min=minimum, max=maximum))

    return tuple(obstacles)


def _parse_preference(value: Any) -> Preference:
    if not isinstance(value, str) or value not in PREFERENCES:
        raise SceneError("preference must be 'shortest' or 'clearance'")
    return cast(Preference, value)
