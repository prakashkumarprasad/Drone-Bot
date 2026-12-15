# Brain — How This Project Works

A beginner-friendly explanation guide for the VAVETEK Autonomous 3D Navigation
Agent. It describes the code that exists in this repository, not a future plan.

## 1. What the project does

`run.py` accepts a 3D scene JSON file and a natural-language request. An LLM
interprets the request and chooses deterministic tools. Python generates drone
routes, validates every complete straight segment, keeps up to three distinct
valid routes, ranks them, and writes one result JSON that passes
`schema/result.schema.json`.

The LLM does **not** calculate lengths, clearance, collisions, feasibility, or
rankings. Python does all of that.

Supported result statuses:

| Status | Meaning |
|---|---|
| `ok` | Exactly 3 distinct valid routes. |
| `partial` | 1–2 distinct valid routes after the 12-attempt budget is exhausted. |
| `infeasible` | No route, with a deterministic proof. |
| `not_found` | No route after the 12-attempt budget, with no proof. |
| `error` | Malformed input, invalid request patch, tool failure, or unrecovered LLM failure. |

## 2. Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen3:4b
$env:OLLAMA_MODEL = "qwen3:4b"
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
```

Offline tests:

```powershell
python -m unittest discover -s tests -v
```

The test suite uses stub chat models, not Ollama or Groq, and needs no API key.

## 3. Module map

| File | Responsibility |
|---|---|
| `run.py` | CLI orchestration, session/checkpoint lifecycle, logs, result writing, exit codes. |
| `nav_agent/models.py` | Small typed data classes: `Point`, `Bounds`, `Obstacle`, `Scene`. |
| `nav_agent/scene_io.py` | Load and structurally validate scene JSON. |
| `nav_agent/config.py` | Read process environment variables; build `ChatOllama` or `ChatOpenAI`. |
| `nav_agent/geometry.py` | Exact distances, segment-to-AABB clearance, full-route validation. |
| `nav_agent/planner.py` | Deterministic visibility graph, strategies, distinctness, proofs. |
| `nav_agent/agent.py` | Typed LangChain tools, request patch, LangGraph `StateGraph`, SQLite saver. |
| `nav_agent/session.py` | Versioned session JSON, atomic writes, `active_run` record. |
| `nav_agent/results.py` | Ranking, status/result construction, schema validation, atomic output. |
| `schema/result.schema.json` | Supplied result schema, unchanged. |
| `datasets/case_a.json`, `case_b.json`, `case_c.json` | Supplied public scenes. |
| `tests/` | Offline unit, integration, and required-result acceptance tests. |

## 4. End-to-end flow

1. `run.py` parses `--scene`, `--request`, `--out`, and optional `--session`.
2. It loads environment settings. With an existing session, the saved scene and
   constraints are the base; otherwise it loads the scene file.
3. If there is no active run, it creates a fresh `thread_id` and initial graph
   state, saves `active_run` in the session, then invokes the graph.
4. The LangGraph loop alternates between the LLM and deterministic tools.
5. The LLM first calls `interpret_request_patch`. Python applies only the fields
   the user explicitly changed.
6. The LLM then calls `plan_routes` with a strategy. Python builds candidates,
   validates complete segments, revalidates every returned candidate, and sends
   feedback back to the model.
7. The loop stops after 3 accepted routes, a deterministic proof, 12 attempts, a
   repeated tool failure, or a model stop.
8. `run.py` revalidates the final state, revalidates any cached waypoints,
   ranks distinct routes, builds the result, validates it against the schema, and
   writes it atomically.
9. Only after a successful write does it commit the new session constraints and
   cache and clear `active_run`.

## 5. LangGraph state, nodes, and tools

Graph shape:

```text
START -> model -> (tool_node | END) -> model -> ...
```

State fields include `messages`, `scene`, `source_scene_dir`, `patch_applied`,
`attempts`, `tool_failures`, `candidates`, `rejected`, `seen_waypoints`,
`proof`, `stop_reason`, and `error`. A fresh `create_initial_state` resets all
per-run fields, so a new thread cannot inherit old counters or candidates.

### `model` node (`call_model`)

- If Python already set `stop_reason`, it returns a deterministic stop message
  and does not call the model.
- Otherwise it builds a system prompt containing the trusted scene/constraints
  and current counters, then asks the bound chat model for the next action.
- The model can return tool calls or plain text.

### `tool_node` (`call_tools`)

- Executes the model's tool calls against trusted state.
- Before each `plan_routes` call it increments `attempts`, even if the arguments
  are malformed or the planner raises.
- Returns JSON tool results as `ToolMessage`s.
- Counts parallel tool calls separately.
- On tool exceptions, increments the consecutive failure count; after more than
  3 retries it sets `tool_failure` and stops.

### Conditional edge (`should_continue`)

Stops at `END` if `stop_reason` is set or the last message has no tool calls.
Otherwise it goes to `tool_node`.

### Tools the LLM can call

| Tool | What it does |
|---|---|
| `interpret_request_patch` | Optional fields: `scene`, `max_altitude`, `max_distance`, `clearance`, `preference`. Python applies only non-null fields and preserves everything else. |
| `plan_routes` | Takes one strategy: `horizontal_first`, `vertical_first`, or `alternate_paths`. One call is one planning attempt. Returns accepted routes plus rejected candidate checks/metrics. |
| `validate_route` | Validates a supplied 2–30 point waypoint list. It does not generate routes or accept them. |

## 6. What is deterministic vs what the LLM does

Deterministic Python:

- Scene loading and structural validation.
- Applying the request patch to trusted constraints.
- Visibility-graph node generation, edge validation, and path search.
- Every distance, length, clearance, bounds, altitude, and distance check.
- Route simplification, distinctness sampling, deduplication, and ranking.
- Attempt counting, retry limits, status selection, result JSON, schema
  validation, atomic file writes, session persistence, and logs.

The LLM only:

- Extracts explicitly changed request fields into a patch.
- Chooses a planning strategy/tool.
- Reads validator feedback and may choose another strategy.
- Stops with text.

## 7. How segment-to-AABB clearance is calculated

A segment is parameterized as `p(t) = start + t * (end - start)` for
`0 <= t <= 1`.

For one box and one axis, the distance from a coordinate to the box interval
`[min, max]` is zero while the coordinate is inside the interval and linear
outside it. Summing the squares of the three axis gaps gives a piecewise
quadratic function of `t`.

- `segment_to_aabb_min_distance` collects `t = 0`, `t = 1`, and every `t` where
  the segment crosses an obstacle face plane.
- Those split `[0, 1]` into pieces where each axis is consistently inside, below,
  or above the box.
- On each piece the squared distance is an ordinary convex quadratic. The code
  clamps the quadratic vertex to the piece and also covers the endpoints.
- The smallest squared value over all pieces is the exact minimum squared
  distance; the square root is the exact minimum distance.

There is also `segment_intersects_aabb_interior`, which detects whether any part
of the segment lies strictly inside the box. This supports the zero-clearance
rule: touching a boundary is legal, penetrating the interior is not.

Bounds and altitude are checked at waypoints. That is exact because the allowed
region is convex and every coordinate changes linearly along a segment. Obstacle
clearance is the non-convex part, so it uses the full segment calculation.

Validation passes clearance when `minimum_distance + 1e-6 >= required_clearance`.
Bounds and altitude are inclusive. Route length must be
`<= max_distance + 1e-6`.

## 8. How candidate routes are generated

The planner builds a compact visibility graph:

1. Add start and goal.
2. For every obstacle, propose detour points from its expanded corners and face
   centers, plus bounds-derived horizontal edge and corner points. Expansion by
   `clearance + 0.1 m` proposes safe candidates; when that margin would cross
   another obstacle or an allowed bound, the planner also adds exact-clearance
   variants on the tight faces. Expansion is only a way to propose candidates,
   not proof of safety.
3. Keep only points that are inside bounds/altitude and clear of every obstacle.
4. Connect two nodes only when `validate_route` confirms the whole segment is
   legal against the real scene.
5. Search simple paths with a priority queue: `shortest` uses A* ordered by path
   length plus straight-line distance to the goal; `clearance` prioritizes coarse
   clearance buckets and then the same remaining-distance estimate.
6. Stop expanding at the goal, at 30 waypoints, or at the distance limit.
7. Remove duplicate and exactly collinear waypoints. Candidate paths are
   collected within the work bounds rather than accepting the first three found.
8. Rank collected candidates deterministically, deduplicate waypoint signatures,
   and select distinct routes (first trying `2.5 m` separation, then the
   assignment's `1.5 m` rule). Selected routes are revalidated with the exact
   validator.
9. Bound the work: at most 200 nodes, 60,000 expansions, and 500 complete paths.

Strategies only change which candidate nodes are offered:

- `horizontal_first`: same-Z side detours.
- `vertical_first`: non-horizontal (over/under) detours.
- `alternate_paths`: all detour nodes.

They never change the geometry validator.

Infeasibility is claimed only for the implemented proofs: invalid start/goal,
direct start-to-goal distance over `max_distance`, or one clearance-inflated
obstacle that spans the whole allowed cross-section and separates start from
goal. Anything else that the bounded search cannot solve is search exhaustion,
not a proof.

## 9. Distinctness, ranking, statuses, and attempts

### Distinctness

- Sample each route every `0.02 m` along cumulative distance, including both
  endpoints.
- Compare both directions. A pair is distinct when at least one sampled point on
  one route is at least `1.5 m` from every sampled point on the other route.
- Route selection first tries for `2.5 m` separation to avoid near-duplicates,
  then falls back to the assignment's exact `1.5 m` rule.

### Ranking

Use full-precision metrics; round only when writing JSON.

- `shortest`: ascending length. If the length difference is `<= 0.001 m`, compare
  higher clearance, then fewer waypoints, then numeric lexicographic waypoint
  order.
- `clearance`: descending minimum clearance. If the clearance difference is
  `<= 0.001 m`, compare shorter length, then fewer waypoints, then numeric
  lexicographic waypoint order.

Rank 1 is the recommendation. Ranks are contiguous `1..N`.

### Statuses

- `ok`: exactly 3 routes.
- `partial`: 1–2 routes only after the attempt budget is exhausted.
- `infeasible`: 0 routes with a proof; `shortfall.kind = proven`.
- `not_found`: 0 routes after the full attempt budget; `shortfall.kind =
  budget_exhausted`.
- `error`: malformed input, invalid patch, tool failure, or LLM failure. Error
  results have zero routes and null `constraints_applied`.

### Attempts and retries

- One `plan_routes` invocation is one attempt.
- Every invocation counts, including malformed arguments and raised exceptions.
- Maximum 12 attempts per request.
- A failed tool call may be retried at most 3 additional times; the 4th
  consecutive failure stops the run. Retries also consume the 12-attempt budget.
- Rejected route candidates are not tool failures; they consume the attempt and
  produce feedback so the model can choose another strategy.
- Parallel planner calls are counted separately.

## 10. Session updates, unchanged constraints, and cached routes

`session.json` is the application state across CLI calls. It stores:

- `schema_version` and stable `session_id`;
- source scene directory and scene path/id;
- current constraints (bounds, start, goal, max altitude, max distance,
  clearance, obstacles, preference);
- `cached_candidate_waypoints`;
- `active_run` (or `null`).

When an existing session is used, the saved constraints are the base. The
request patch changes only what the user named. For example:

- A → B: `Use case B obstacles and limit altitude to 4 m.` copies only Case B's
  obstacles and scene id and changes altitude. Start, goal, bounds, max distance,
  clearance, and preference stay as they were.
- B → B-clearance: `Now find the route with the greatest clearance among the
  feasible routes.` changes only `preference` to `clearance`.

Before using cached waypoints, the CLI calls the exact validator again against
the merged constraints and recomputes length/clearance. Stale routes are dropped.
A preference-only change starts a new run with the new preference; surviving
cached candidates are revalidated and can fill remaining slots or be re-ranked
when no new routes are returned. The session is committed only after the result
file is successfully written.

## 11. SqliteSaver, thread_id, and run resumption

- `create_sqlite_saver` opens a `sqlite3` connection and wraps it in LangGraph's
  synchronous `SqliteSaver`.
- `build_agent(model, checkpointer=saver)` compiles the graph with it.
- Every invocation uses `{"configurable": {"thread_id": run_thread_id}}`.
- A new logical request gets a new UUID thread.
- The same thread is reused only to resume the exact interrupted command.
- `session.active_run` records the thread id, exact request, resolved paths,
  pending constraints, and serialized initial graph input before invocation.
- On a repeated exact command:
  - checkpoint has unfinished nodes → `graph.invoke(None, config,
    durability="sync")`;
  - no checkpoint → invoke the saved initial input;
  - checkpoint is complete → finalize from its saved state without calling the
    model.
- A different command while `active_run` exists writes a schema-valid
  `MALFORMED_INPUT` error and leaves the pending run untouched.

`session.json` and `checkpoints.sqlite` do not duplicate responsibilities:
the session owns constraints/cache/resume pointers; SQLite owns graph execution
state.

## 12. How to run A, B, B-clearance, and C

Use a fresh session for the three-step sequence. If `results/session.json`
already exists from an earlier sequence, delete it first so A starts from
`case_a.json` rather than the saved B constraints.

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session results/session.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session results/session.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session results/session.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

Expected verified outcomes:

| File | Status | Attempts | Routes | Notes |
|---|---|---:|---:|---|
| `result_A.json` | `ok` | 1 | 3 | shortest preference |
| `result_B.json` | `ok` | 1 | 3 | scene B, altitude 4 m, obstacles O1/O2 |
| `result_B_clearance.json` | `ok` | 1 | 3 | only preference changed |
| `result_C.json` | `infeasible` | 1 | 0 | `WALL_SEPARATES_START_GOAL` |

## 13. 60–90 second spoken walkthrough

> This project is a command-line 3D drone route planner. The user gives a scene
> JSON file and a natural-language request. The language model only interprets
> the request and chooses tools; it never does geometry. The request goes into a
> small LangGraph state machine that alternates between the model and
> deterministic tools. The model first calls `interpret_request_patch`, so only
> explicitly requested fields change on top of the saved session. Then it calls
> `plan_routes` with a strategy. Python builds a bounded visibility graph from
> start, goal, obstacle-offset detour points, tight-face exact-clearance variants,
> and bounds corners, and only adds an edge when the
> exact full-segment validator says it is legal. The validator computes exact
> segment-to-box minimum distance, checks bounds, altitude, clearance, and total
> distance, and returns length and minimum clearance. Returned candidates are
> sampled every two centimetres to enforce the assignment's 1.5-metre
> distinctness rule. Python revalidates everything, ranks the routes, picks an
> honest status, and writes a schema-checked JSON result. A session file keeps
> constraints and cached routes between calls, while a SQLite LangGraph
> checkpointer stores per-run graph state under a unique thread id so an
> interrupted identical command can resume. The whole test suite runs offline
> with stub models.

## 14. Function-by-function map

### `run.py`

| Function | Role |
|---|---|
| `build_parser` | Defines the required CLI arguments. |
| `EventLog` | Buffers and writes JSONL audit events. |
| `_write_early_result` | Writes a schema-valid error result for early failures. |
| `_fallback_scene_error` | Builds `MALFORMED_INPUT` when the scene/session cannot load. |
| `_log_state_events` | Converts graph messages into tool/strategy/validator/retry log events. |
| `_revalidated_routes` | Revalidates planner routes against the final scene. |
| `_revalidated_cache` | Revalidates cached waypoints and logs rejected cache entries. |
| `_create_result` | Selects status/routes, combines new and cached routes, builds result + cache. |
| `_commit_session` | Saves final constraints/cache and clears `active_run`. |
| `main` | Runs the whole CLI lifecycle: load, resume/start, invoke, finalize, write, commit. |

### `nav_agent/config.py`

| Function | Role |
|---|---|
| `load_settings` | Reads provider/model/checkpoint settings from `os.environ`. |
| `create_chat_model` | Lazily builds `ChatOllama` or `ChatOpenAI`; requires a Groq key for the fallback. |

### `nav_agent/scene_io.py`

| Function | Role |
|---|---|
| `load_scene` | Reads a JSON file and delegates to `parse_scene`. |
| `parse_scene` | Validates required fields, finite numbers, bounds/obstacles, preference. |

### `nav_agent/geometry.py`

| Function | Role |
|---|---|
| `euclidean_distance`, `segment_length`, `route_length` | Straight-line and polyline lengths. |
| `point_to_aabb_distance` | Exact point-to-box distance. |
| `segment_to_aabb_min_distance` | Exact whole-segment-to-box minimum distance. |
| `segment_intersects_aabb_interior` | Zero-clearance interior penetration check. |
| `validate_route` | Full route checks, length, global minimum clearance, failed checks. |

### `nav_agent/planner.py`

| Function | Role |
|---|---|
| `sample_route` | Samples a route every 0.02 m, including endpoints. |
| `routes_are_distinct` | Two-direction 1.5 m sampled distinctness rule. |
| `prove_infeasibility` | Limited deterministic proofs. |
| `plan_routes` | Main entry: proof, node/edge build, bounded path search, distinct selection. |
| `_build_nodes`, `_obstacle_detour_points`, `_bounds_detour_points` | Candidate node generation by strategy, including bounds corners. |
| `_tight_faces`, `_exact_clearance_variants` | Add exact-clearance snaps where safe offsets would cross obstacles or allowed bounds. |
| `_build_adjacency`, `_segment_is_valid` | Add edges only after full-segment validation. |
| `_search_routes`, `_edge_clearance` | Preference-aware bounded simple-path search with exact path clearance and candidate collection. |
| `_rank_candidates`, `_select_distinct_new_routes` | Lazy deterministic result ranking and strong-then-exact distinct selection. |
| `_prove_wall_separation`, `_cross_section_blocked` | Conservative wall proof using real clearance geometry. |

### `nav_agent/agent.py`

| Function | Role |
|---|---|
| `apply_request_patch` | Applies only explicit patch fields; resolves named case files. |
| `interpret_request_patch` | LangChain tool wrapper for the patch. |
| `plan_routes` | LangChain tool wrapper; validates candidates and returns feedback. |
| `validate_route` | LangChain tool wrapper for checking a supplied waypoint list. |
| `build_agent` | Compiles `StateGraph` with `call_model`, `call_tools`, `should_continue`. |
| `create_initial_state` | Fresh per-run counters, scene, messages, and empty candidate lists. |
| `serialize_initial_state`, `deserialize_initial_state` | JSON-safe active-run input. |
| `finalize_agent_state` | Deterministically derives routes/status/stop reason. |
| `new_thread_id`, `create_sqlite_saver` | Run identity and synchronous SQLite checkpointing. |

### `nav_agent/session.py`

| Function | Role |
|---|---|
| `scene_to_constraints`, `scene_from_session` | Convert between `Scene` and session JSON. |
| `new_session` | Create a versioned session with a stable id. |
| `load_session` | Read and structurally validate an existing session. |
| `save_session`, `atomic_write_json` | Atomic JSON writes through a same-directory temp file. |
| `make_active_run`, `active_run_matches` | Pending-run record and exact-command check. |

### `nav_agent/results.py`

| Function | Role |
|---|---|
| `rank_routes` | Full-precision ranking with assignment tie-breaks. |
| `select_distinct_routes` | Deduplicate signatures and keep at most three distinct routes. |
| `filter_rejected_routes` | Keep only rejected diagnostics that legally fit the schema. |
| `build_result` | Builds status/route/shortfall/error objects and enforces honest counts. |
| `build_error_result` | Small fallback error-result builder. |
| `validate_result`, `write_result` | Schema validation then atomic write. |

## 15. Assumptions and honest limitations

- Zero clearance means boundary contact is allowed and interior penetration is
  forbidden.
- Empty obstacle sets are unsupported because the schema requires a finite
  `min_clearance_m`; the CLI returns `error`/`OTHER`.
- The planner is bounded and heuristic. It can miss valid paths; it never turns
  search exhaustion into a proof.
- Only the implemented proofs can produce `infeasible`.
- Groq is a manual fallback and was not called live; only its offline
  construction is tested.
- One process may use a given session/checkpoint database at a time.
- There is no UI, application database, vector store, Docker setup, or automatic
  provider failover.
- Logs contain scene/output paths but no API keys.
