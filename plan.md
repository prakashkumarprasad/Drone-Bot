# Autonomous 3D Navigation AI Agent — 2-Day Build Plan

> **Purpose:** A practical, staged implementation plan for the VAVETEK assignment. Give each stage prompt to the coding agent in order. The agent must keep `progress.md` and `brain.md` current so work can resume after context/token exhaustion or a model change.
>
> **Deadline rule:** Deliver a correct, explainable command-line project that satisfies the assignment before spending time on polish. Do not add features that are not required.

---

## 1. What we are building

Build a Python command-line AI agent that accepts a 3D scene JSON file and a natural-language request, asks an LLM to interpret the request and choose deterministic tools, produces candidate drone routes, validates every full line segment mathematically, retries within the required limits, ranks valid routes, and writes one schema-compliant JSON result per request.

The LLM must not calculate route lengths, clearance, collision checks, feasibility, or rankings. Those are deterministic Python responsibilities.

### Non-negotiable assignment requirements

1. Read any valid scene in the provided JSON format. Do not hard-code cases A, B, or C.
2. Inputs: 3D bounds, start/goal, axis-aligned box obstacles, maximum altitude, maximum distance, minimum clearance, and preference (`shortest` by default or `clearance`). All coordinates/distances are metres.
3. A route is straight segments between consecutive waypoints, with start first, goal last, and 2–30 waypoints maximum.
4. Validate the **entire segment**, not just waypoints:
   - Every segment remains inside inclusive scene bounds.
   - Every point satisfies `z <= max_altitude`.
   - Every point is at least `clearance` metres from every obstacle AABB.
   - Total route length is at most `max_distance`.
   - Use `1e-6 m` tolerance; exact clearance contact is valid.
5. Compute route length and minimum route-to-obstacle clearance. Output both to 3 decimal places; accepted metric tolerance is ±0.01 m.
6. Return up to 3 distinct valid routes. Distinctness follows the assignment rule: sample each route every 0.02 m and check in both directions whether some sampled point on one route is at least 1.5 m from every sampled point on the other route. Aim comfortably above 1.5 m.
7. Ranking:
   - `shortest`: ascending length; if the absolute difference in primary length is `<= 0.001 m`, treat it as a tie and compare higher clearance, then fewer waypoints, then lexicographic waypoint order.
   - `clearance`: descending minimum clearance; if the absolute difference in primary clearance is `<= 0.001 m`, treat it as a tie and compare shorter length, then fewer waypoints, then lexicographic waypoint order.
   - Use full-precision numeric values for ranking; lexicographic waypoint order means numeric coordinate-tuple order, not string sorting. Round metrics only when serializing. Rank 1 is the recommendation.
8. At most 12 planning attempts per request. One attempt is one route-generator call followed by validation of its candidates. A failed tool call can be retried no more than 3 times. Report the attempt count.
9. Statuses must be honest:
   - `ok`: 3 distinct valid routes.
   - `partial`: 1–2 distinct valid routes, with `shortfall.kind` `proven` or `budget_exhausted`.
   - `infeasible`: no route and there is a defensible proof; `shortfall.kind` is `proven`.
   - `not_found`: search budget exhausted without proof; `shortfall.kind` is `budget_exhausted`.
   - `error`: malformed input or unrecovered LLM/tool failure, with an error object.
   - Never report an unvalidated candidate as valid. Never label a search timeout as proven infeasibility.
10. CLI contract:

```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json [--session session.json]
```

   - A result file must be written for success, infeasible, not-found, and error results. Exit code is 0 whenever the result file was written.
   - `--session` preserves prior constraints. A new request changes only the fields it names; keep all other fields unchanged.
   - `Case B` resolves to `case_b.json` in the directory containing the `--scene` file.
11. Engineering deliverables: `README.md`, `requirements.txt` (or equivalent), `.env.example`, no API keys in the project, offline tests with a stubbed LLM, and `logs/` containing a sample run with tool calls, retries, and validation outcomes.
12. Tests must cover a successful run, an invalid route, an infeasible scene, malformed input, and a simulated tool failure. They must pass offline.

### Required public runs and output filenames

Use the actual supplied datasets and save these exact outputs:

```text
results/result_A.json
results/result_B.json
results/result_B_clearance.json
results/result_C.json
```

Run A, then B in the **same session**, then change only the preference to clearance in that same session. Run C separately. Case C should be `infeasible` only if the implementation proves the full wall separates start from goal; otherwise it must honestly return `not_found`.

---

## 2. Recommended stack

### Core stack (selected from the requested stack)

| Area | Choice | Reason |
|---|---|---|
| Language | Python 3.11 | Meets the assignment's Python 3.10+ recommendation and is a practical baseline for current LangChain/LangGraph packages. |
| Agent/tool interface | LangChain | Defines typed tools with clear descriptions and connects the chat model to deterministic Python functions. |
| Agent control flow | LangGraph `StateGraph` | Makes the model → tool → model loop and attempt/state handling explicit and easy to explain. |
| Primary LLM | Local Ollama via LangChain `ChatOllama` | Matches your open-source/local-first preference, avoids hosted API charges, and directly satisfies the assignment's Ollama requirement. |
| Fallback LLM | Groq through its OpenAI-compatible API and LangChain `ChatOpenAI` | Provides a manually selectable hosted alternative when local inference is unavailable or unsuitable. It also satisfies the assignment's OpenAI-compatible endpoint requirement (base URL, model, and key from environment variables). |
| Geometry | Python standard library (`math`, `itertools`, `heapq`) | No need for NumPy, SciPy, Shapely, or robotics frameworks. The math stays visible and explainable. |
| CLI / files / logs | Python standard library (`argparse`, `json`, `pathlib`, `logging`) | The assignment specifically requires a one-command CLI and JSON files. |
| Tests | `unittest` | Built into Python; enough for this project's required test cases without another test dependency. |

### Minimal additional packages

Use only the adapters/checkpoint package needed by the confirmed architecture and the schema validator:

| Package | Purpose | Decision |
|---|---|---|
| `langchain-ollama` | `ChatOllama` integration for the primary local model. | Selected |
| `langchain-openai` | `ChatOpenAI` integration for Groq's OpenAI-compatible endpoint. | Selected |
| `langgraph-checkpoint-sqlite` | LangGraph's local `SqliteSaver` checkpointer. | Selected |
| `jsonschema` | Validates each output against the supplied result schema. | Selected |

Use `langchain` and `langgraph` for the requested agent framework. Python's built-in `sqlite3`, `json`, `argparse`, `logging`, `uuid`, and `unittest` are sufficient for the remaining work. **Do not install `langchain-groq`**: Groq is accessed through its OpenAI-compatible API using `langchain-openai`.

Do not add `python-dotenv`: the assignment says no API keys may be present anywhere in the project folder. Read configuration from process environment variables; `.env.example` is documentation with placeholders only, not a real `.env` file. Do not add `pytest`, NumPy, SciPy, Shapely, FastAPI, Flask, Streamlit, PostgreSQL, Redis, a vector database, Docker, or a frontend. SQLite is the one narrow exception, used only as LangGraph's local checkpoint store—not as an application database. Use built-in `unittest`. Verify compatible package/Python versions in current official docs before pinning `requirements.txt`.

### Provider decision and open-source distinction

**Decision confirmed:** Ollama is the primary provider; Groq is the fallback. Ollama runs locally and has no hosted inference API charge, although it requires a compatible machine and a downloaded model. Groq is a hosted service and is not itself open source; its availability, free-tier limits, and pricing are controlled by Groq and may change. The project code and selected Python packages remain free/open-source.

The Groq fallback is configured through the OpenAI-compatible API because this meets the assignment's requirement for a configurable endpoint (base URL, model, and API key) while avoiding an extra provider package. The fallback is selected by changing the one `LLM_PROVIDER` setting. In this plan, **fallback means a manually selectable alternate provider**, not silent automatic failover. If Ollama is unavailable, the operator switches `LLM_PROVIDER` to `openai_compatible`; do not silently send prompts to a hosted service. This matches the assignment's provider-selection requirement and keeps privacy/cost behavior predictable.

### Provider configuration contract

Read settings directly from process environment variables with `os.getenv`; do not load a real `.env` file from inside the project. `.env.example` is a placeholder-only reference for the variable names:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=<verified-tool-capable-model>

OPENAI_COMPAT_BASE_URL=https://api.groq.com/openai/v1
OPENAI_COMPAT_MODEL=<current-supported-groq-model>
OPENAI_COMPAT_API_KEY=<set-outside-project-folder>

LANGGRAPH_CHECKPOINT_DB=checkpoints.sqlite
```

Support `LLM_PROVIDER=ollama` and `LLM_PROVIDER=openai_compatible`. Ollama is the default. For Groq, `ChatOpenAI` uses the Groq OpenAI-compatible base URL, model, and API key. The variable names remain provider-neutral so another compatible endpoint can be configured without changing code.

The coding agent must select and test an Ollama model that supports tool calling and is appropriate for the machine's available resources. Do not leave `OLLAMA_MODEL` blank in the final setup instructions. Record the exact verified model and its `ollama pull ...` command in `README.md` and `brain.md`. Do the same for the current Groq model used for the fallback. Model IDs and provider free-tier limits change; verify them from official docs at implementation time.

**Secrets rule:** never create a real `.env` file inside the project. Set `OPENAI_COMPAT_API_KEY` in the operating-system/IDE environment or load it from a secrets file stored outside the project folder. `.env.example` contains only placeholders. Never put a real key in source, logs, `brain.md`, `progress.md`, SQLite checkpoints, or committed files. Add `.env`, `*.sqlite`, `*.sqlite-wal`, and `*.sqlite-shm` to `.gitignore` as defense in depth. Automated tests must not call a paid provider.

---

## 3. Simple architecture and data flow

Keep the flow linear and visible:

```mermaid
flowchart TD
    A[run.py CLI] --> B[Load scene + optional session]
    B --> C[Merge explicit request patch + revalidate cached routes]
    C --> D[LangGraph StateGraph]
    D <--> P[(SQLite SqliteSaver checkpoints)]
    D --> E[LLM selects planning strategy/tool]
    E --> F[Deterministic route generator]
    F --> G[Deterministic full-segment validator]
    G --> H{3 distinct valid routes?}
    H -- No, within attempt budget --> E
    H -- Yes or budget reached --> I[Deterministic ranking + status]
    I --> J[Write schema-checked result JSON]
    J --> K[Commit session JSON + JSONL logs]
```

### Responsibility boundary

- **LLM:** interpret natural-language changes, select a route-generation strategy/tool, and use validator feedback to choose the next strategy.
- **Python only:** load/validate scene data, merge session constraints, generate waypoints, calculate geometry, check every segment, calculate metrics, determine distinctness, count attempts/retries, rank routes, set result status, prove only supported infeasibility cases, validate JSON schema, and write files.
- **LangGraph checkpointer:** persist graph execution state for one request/run. It does not replace the application session file.
- Do not let the LLM invent route metrics, mark a route valid, decide a mathematical infeasibility proof, or write unchecked result JSON.

### Persistence boundaries: session JSON vs LangGraph SQLite

These stores have separate, non-overlapping jobs:

| Store | What it owns | What it must not own |
|---|---|---|
| `session.json` | Stable session ID, current scene/constraints, cached candidate waypoints, and any active run metadata needed to resume. It is the source of truth across separate CLI calls. | Serialized LangGraph internals or API keys. |
| `checkpoints.sqlite` | LangGraph's per-run checkpoints and pending writes, using `SqliteSaver`. It supports inspection and resuming an unfinished graph run. | Application-wide user/session data or secrets. |
| `logs/*.jsonl` | Human-readable audit events: tool calls, strategies, attempts, validation outcomes, retries, and final decision. | API keys or provider credentials. |
| `progress.md` / `brain.md` | Coding-agent handoff and the user's project explanation. | Runtime navigation state. |

Use `langgraph-checkpoint-sqlite` and synchronous `SqliteSaver`: this is a small, single-process CLI, so an embedded local checkpointer is sufficient. Create it with the current documented `SqliteSaver` API and compile the graph with `checkpointer=...`. Pass a `config` containing a unique `thread_id` for each logical request/run. Use a new thread per run so the A, B, and B-clearance executions cannot accidentally append stale transient messages or counters to one another. Store the active run's thread ID and original graph input in `session.json` before starting, so a rerun of the same command can resume it. On normal completion, write the result and commit the new session state, then clear `active_run`.

For recovery, if `active_run` exists and the exact same scene/request/output command is repeated, load that thread's state. If a checkpoint exists and the graph has unfinished nodes, resume with `graph.invoke(None, config)`; if no checkpoint exists, start from the saved initial input; if the graph is already complete, finalize from its saved state. If a different request arrives while a run is active, do not overwrite it: write a schema-valid `error` result for the new request (with `MALFORMED_INPUT` or `OTHER` as appropriate), preserve the active run, and tell the operator to rerun the interrupted command first. Do not claim a process can resume from a checkpoint unless this path is implemented and tested.

Use synchronous graph execution with synchronous `SqliteSaver`; do not mix `ainvoke` with the sync saver. Use synchronous checkpoint durability (`durability="sync"`) if supported by the pinned LangGraph version and verify this against current official docs. Keep checkpoint state small and never include the model client's API key. This project is sequential/local; concurrent CLI processes sharing the same session/checkpoint file are out of scope and must be documented. SQLite files and their WAL/SHM sidecars are generated locally and ignored by Git.

### Suggested compact project layout

Keep modules few and single-purpose; adjust only when there is a clear reason.

```text
project/
├── run.py
├── plan.md
├── progress.md
├── brain.md
├── README.md
├── requirements.txt
├── .env.example       # placeholders/documentation only; no real .env in project
├── .gitignore
├── checkpoints.sqlite # generated locally by LangGraph; never commit
├── nav_agent/
│   ├── __init__.py
│   ├── config.py       # provider selection and settings
│   ├── models.py       # small typed data structures / state shape
│   ├── scene_io.py     # scene JSON loading and input validation
│   ├── geometry.py     # segment, box, length, clearance calculations
│   ├── planner.py      # deterministic waypoint and route candidates
│   ├── agent.py        # LangGraph + LangChain tools and request interpretation
│   ├── session.py      # merge/save persistent session state
│   └── results.py      # ranking, result JSON and schema validation
├── schema/
│   └── result.schema.json
├── datasets/
│   ├── case_a.json
│   ├── case_b.json
│   └── case_c.json
├── results/
├── logs/
└── tests/
    ├── test_scene_io.py
    ├── test_geometry.py
    ├── test_planner.py
    ├── test_agent.py     # includes SQLite checkpointer/resume tests
    └── test_cli.py
```

Do not create empty modules “for architecture”. If a file has no meaningful responsibility, leave it out. The coding agent may combine very small modules if that makes the code easier to follow, but keep geometry and LLM orchestration separate. The generated SQLite file is runtime state, not a source deliverable.

---

## 4. Technical decisions the agent must follow

### Geometry and validation

Use a point-to-AABB distance calculation and a **segment-to-AABB minimum-distance** calculation. Do not validate a segment by checking only its endpoints or by using a coarse sample interval; that can miss a collision or clearance violation between waypoints.

A straightforward exact method for a line segment `p(t) = start + t * (end - start)`, `0 <= t <= 1`:

1. For each axis, the point-to-box distance component is zero while the coordinate is inside that box interval, and is linear outside it.
2. Collect `t=0`, `t=1`, and every segment parameter where an axis crosses an obstacle min/max face. These split the segment into intervals where the active outside/inside axes do not change.
3. On each interval, squared distance to the box is a quadratic function. Check its minimum (the clamped quadratic vertex) and interval endpoints.
4. Take the smallest distance across intervals. A clearance check passes when `minimum_distance + 1e-6 >= required_clearance`; exact contact is valid. Do not round before comparing.

Keep this helper small, add comments for the mathematical idea, and test edge cases: segment through box, tangent/touching clearance, just outside clearance, degenerate segment, parallel segment, and endpoints outside bounds. Use endpoints to check bounds and altitude because the bounds are an axis-aligned convex box and z varies linearly along a segment.

### Route generation

Use a deterministic, scene-driven planner. A visibility-graph approach is the recommended starting point:

1. Add start and goal as graph nodes.
2. For every obstacle, derive candidate detour waypoints from its faces/corners offset by `clearance + a small safety margin`. Include legal horizontal detours and legal vertical levels derived from the current scene/start/goal/altitude cap. Do not use case IDs or case-specific coordinates.
3. Remove candidate nodes outside bounds or above the current altitude cap.
4. Connect two nodes only when the full segment passes the deterministic geometry validator against **all** scene constraints.
5. Search this graph deterministically for a shortest route and alternate simple paths. Use a bounded search/expansion count so a large scene cannot run indefinitely; obey 30 waypoints and 12 planning attempts.
6. Return multiple candidate paths where available. Validate them again independently before accepting them.
7. A route that is only a minor variation must not count as distinct. Apply the assignment's 0.02 m sampling and 1.5 m separation test.

The LLM must be able to choose a strategy (for example, horizontal detour first, vertical detour first, or alternate visibility paths) through a typed tool argument. The choice changes deterministic search order/strategy; it must not change the collision maths. Make retries genuinely different by recording attempted strategies/route signatures and not returning the same candidates repeatedly.

If implementation/testing shows the full visibility graph is too much for the two-day scope, simplify the candidate generation/search, **not** the validation rules or the public-case requirements. Explain any bounded-search limitation in `README.md` and `brain.md`. Never claim universal path-finding completeness if the search is heuristic.

### Infeasibility proof

Implement only proofs the code can justify. At minimum:

- Detect an invalid start or goal (outside bounds, over altitude, or too close to an obstacle).
- Detect the Case C wall: after accounting for clearance, an axis-aligned obstacle separates start from goal and spans the full allowed cross-section in the other two axes.

Also prove infeasibility when the straight-line Euclidean distance from start to goal already exceeds `max_distance`; no polyline can be shorter than the direct segment. For other scenes, if bounded search finds no route but there is no formal proof, report `not_found` with `budget_exhausted`, not `infeasible`.

### LangGraph agent loop

Use a small `StateGraph` with clear nodes and a conditional loop. The model must genuinely choose/call the deterministic route-generation tool; validator feedback returns to the model so it can select another strategy. Keep the graph sequential and small.

Recommended flow:

1. Parse the raw request into a structured patch containing only explicit changes: preference, altitude cap, distance limit, clearance, or a named obstacle set/scene. Do not let omitted fields overwrite saved values. If a requested change is ambiguous or unsupported, return a clear `error` result instead of guessing.
2. Apply the patch in deterministic session code. For `Case B obstacles`, resolve `case_b.json` beside the original `--scene` file and replace only the obstacle set plus the current scene ID; the accompanying altitude change is applied separately. Preserve bounds, start, goal, max distance, clearance, and preference unless the request explicitly changes them. The B-clearance request changes only preference.
3. Revalidate cached candidate waypoints from the session against the current constraints. Keep only routes that still pass the full validator; recompute metrics and distinctness. This makes A→B safe when obstacles/altitude change and allows B-clearance to re-rank B's feasible routes without trusting stale validation results.
4. Call the LLM with typed tool definitions and let it choose a route-generation strategy/tool. The tool receives trusted scene/constraint data from graph state; it must not take a complete scene supplied by the model.
5. One generator-tool call returns any number of candidates; Python validates every candidate and reports accepted/rejected results and metrics to the model. The model may then choose a different strategy.
6. Enforce a hard stop at 3 distinct valid routes, a proven infeasibility result, 12 generator-tool invocations, or an unrecovered tool/LLM failure. A model response without a tool call cannot be treated as success while fewer than 3 routes exist; handle it as a bounded LLM/tool-flow failure or stop with an honest partial result only when the search has actually been stopped under the status rules.
7. Perform route ranking, status selection, schema construction, and file writing in deterministic Python after the graph loop.

**Checkpointing:** Compile the graph with `SqliteSaver` and pass `{"configurable": {"thread_id": run_thread_id}}` to every invocation. A new logical request gets a new `thread_id`; reuse it only to resume that same interrupted run. Store the `run_thread_id`, exact request, resolved scene path, output path, and complete initial graph input as `active_run` in `session.json` before invoking the graph. Repeated same-command invocation resumes that run; do not use the same thread for the next completed user turn. Reset all per-run state (attempts, retries, candidate list, rejection list, tool messages/feedback, and strategy history) when creating a new run. Avoid append reducers for transient fields unless they are deliberately reset; otherwise prior turns can leak into new runs.

At least one LLM must genuinely select/call tools. Do not implement a fixed script that always calls the same functions and only asks the LLM to write a final paragraph. Keep tool names/descriptions short and precise. Use typed inputs and test tool-call handling with the offline stub. Disable parallel planner tool calls or reject/count each call separately so parallel calls cannot bypass the 12-attempt limit.

### Result JSON

Copy the supplied `schema/result.schema.json` into `schema/result.schema.json` unchanged before implementation (unless its source is absent; if so, reproduce the schema in the assignment exactly). Every request writes a result that passes it.

Required top-level fields include:

```text
schema_version, scene_id, request, status, preference,
constraints_applied, routes, recommended_route_id, attempts,
max_attempts, explanation
```

- `schema_version` is the string `"1.0"` (the supplied schema uses a string constant); `request` is the original request string.
- `status` is one of `ok`, `partial`, `infeasible`, `not_found`, `error`.
- `constraints_applied` contains start, goal, max_altitude, max_distance, clearance, and obstacle_ids (null only for error).
- `routes` has at most 3 items and contains only validated routes.
- Each route contains `id`, `rank`, `waypoints`, `length_m`, `min_clearance_m`, and `validation` with all four checks true.
- Include `rejected_routes` when helpful, with failed checks drawn only from `obstacle_clearance`, `bounds`, `altitude`, `distance`. Never put a rejected or unvalidated route in `routes`. The schema also constrains rejected-route waypoints to 2–30 valid 3D points. Therefore, if a candidate is malformed (wrong coordinate shape/type), has fewer than 2 or more than 30 waypoints, or fails only a check that has no `failed_checks` enum (for example endpoint order), do not force it into `rejected_routes`; record its complete diagnostic in `logs/*.jsonl` and omit it from that optional result field. Do not invent schema enum values.
- `attempts` is 0–12 and `max_attempts` is exactly 12. Conservatively count every route-generator tool invocation, including one that raises an exception, when it starts. One invocation returning many candidates is still one attempt; the validator's internal work is part of that attempt. This is a deliberately strict interpretation of the assignment's attempt budget: a failed call consumes a slot rather than allowing transient failures to increase the total planning calls.
- A route-generator failure can be retried at most 3 additional times after the original failed call. Those retry invocations also consume the 12-attempt budget. Invalid route candidates are not tool-call failures; they consume the attempt and trigger a different strategy.
- Include `shortfall` when required by the status. Use the supplied schema's exact `shortfall.code` values: `START_OR_GOAL_INVALID` for invalid endpoints; `DISTANCE_LIMIT` when the straight-line lower bound already exceeds `max_distance`; `WALL_SEPARATES_START_GOAL` for the proven wall-separation case; `FEWER_DISTINCT_ROUTES_EXIST` only when fewer than three distinct valid routes are formally proven to exist; `SEARCH_BUDGET_EXHAUSTED` when the 12-attempt budget is exhausted without proof; use `OTHER` only for another defensible proof. `partial` has 1–2 routes and says `proven` only with a valid proof; otherwise `budget_exhausted`. `infeasible` has zero routes and `proven`; `not_found` has zero routes and `budget_exhausted` after the full attempt budget.
- Include an `error` object for status `error`; per the supplied schema, error results have zero routes, null recommended route ID, and null `constraints_applied`. `scene_id` is required to remain a non-empty string even for malformed/missing scene files: use the parsed scene `id` when available, otherwise the scene file's basename without extension, and use `unknown` only when even a usable path is unavailable. Set `preference` to null when it cannot be determined. Keep `request` exactly as received, `attempts=0` if planning never began, `max_attempts=12`, and provide a non-empty explanation. If writing the requested output file itself fails, print a concise error to stderr and return a non-zero process exit; never claim the result was written.
- `ok` requires exactly 3 valid distinct routes. `partial` requires exactly 1 or 2. Do not misuse `partial` for zero routes.
- Route ranks are contiguous 1..N after sorting, the `recommended_route_id` equals the rank-1 route, and output numeric metrics are rounded to 3 decimals only at serialization time. Validate the final object using the original schema with `allow_nan=False` during JSON serialization.
- Explanation must quote computed metrics for a recommendation, or give the reason for failure. Do not derive metrics from the LLM's prose.

---

## 5. Edge-case and ambiguity contract

The coding agent must implement and test these cases instead of leaving behavior to model judgment:

### Scene and request input

- Coordinates and every numeric scene value must be finite numbers; reject `NaN`, positive/negative infinity, booleans masquerading as numbers, wrong-length points, missing required keys, non-positive `max_distance`, negative `clearance`, unsupported preference values, inverted bounds, and obstacle boxes whose min corner exceeds max.
- Obstacle IDs must be present and unique. A zero-thickness AABB (equal min/max on one axis) is allowed; overlapping obstacles are allowed and each is checked independently.
- **Zero-clearance interpretation:** the scene schema allows `clearance=0`, but an unsigned point-to-AABB distance is also zero for points inside the box. To preserve the stated meaning of an obstacle as an occupied solid, treat AABB interiors as forbidden even when clearance is zero; exact boundary contact is allowed at zero clearance. For positive clearance, the distance threshold already prevents contact. This is a clearly documented assumption because the assignment does not separately define zero-clearance penetration semantics; all three public cases use `0.5 m`, so this does not affect their expected runs. Add a regression test and state the assumption in README/brain.
- Treat scene bounds as inclusive. The effective allowed altitude is the intersection of scene bounds and `z <= max_altitude`; do not reject a max-altitude value merely because it is above the scene's upper Z bound.
- `preference` defaults to `shortest` when omitted; accept only `shortest` or `clearance` after defaulting. Start/goal are taken from the scene file; do not invent them from an ambiguous natural-language request.
- Validate start and goal against bounds, altitude, and every obstacle clearance before planning. If either is invalid, return a proven `infeasible` result with `shortfall.code=START_OR_GOAL_INVALID`. If the direct Euclidean start-to-goal distance exceeds `max_distance`, return proven `infeasible` with `shortfall.code=DISTANCE_LIMIT`.
- Conflicting or ambiguous constraint changes must not be guessed. Return a clear `error` result. A request that does not change a supported field uses the saved/current constraints.
- Case references are resolved case-insensitively only as the assignment describes: `Case B` → `case_b.json` beside the path supplied to `--scene`. Do not search the web or hard-code case geometry.

### Geometry and candidate routes

- Check all points/segments, not only candidate waypoints. Bounds and altitude can be checked at segment endpoints because the permitted domain is convex and each coordinate varies linearly; obstacle clearance must use the exact segment-to-AABB minimum-distance calculation.
- Include segment-through-box with safe endpoints, tangent/exact-clearance, just-under-clearance, parallel-to-face, zero-length segment, multiple/overlapping obstacles, and zero-clearance boundary-touch versus interior-penetration in tests. A clearance comparison passes when `minimum_distance + 1e-6 >= clearance`; bounds remain inclusive and are not expanded by the clearance tolerance.
- A route must have 2–30 3D waypoints, start and end exactly at the scene's start/goal, and segment edges must pass the full validator. Remove repeated graph nodes/loops from generated candidates; a degenerate route can still be valid when start equals goal, but do not manufacture loops merely to create route diversity.
- Route samples for distinctness are placed every 0.02 m along cumulative route distance, including the start and final endpoint. For routes A and B, check both directed conditions: at least one sample from A is at least 1.5 m from every sample from B, and/or at least one sample from B is at least 1.5 m from every sample from A. The pair is distinct if either directed condition passes. Compare using full precision and do not count tiny wiggles.
- Do not rely on an axis-expanded AABB as the final collision rule: that expansion is only a conservative way to propose candidate detour nodes. The exact segment-to-box validator remains authoritative.
- Bound graph-node count, path-expansion count, and per-request attempts. If a bound prevents further search, report `budget_exhausted`; never turn a computational limit into a proof of infeasibility.

### Empty obstacle set: explicit schema limitation

The assignment does not say whether `obstacles` may be empty, but its result schema requires `min_clearance_m` to be a JSON number. With no obstacle boxes, the mathematically correct minimum clearance is unbounded (+∞), which strict JSON cannot represent as a finite number, and the supplied schema does not allow `null`. **Do not fabricate `0`, a huge sentinel, or modify the supplied schema.** For this submission, treat an empty obstacle list as unsupported input and return a schema-valid `error` (`OTHER`) with a clear explanation that the assignment schema cannot represent the requested clearance metric for an empty obstacle set. Record this limitation in README/brain. If the assignment owner supplies a different convention, update this rule only with that explicit instruction.

### Session and run lifecycle

- Without `--session`, the request is one-shot and starts from the supplied scene. With a new `--session` path, initialize it from the scene. With an existing session, use its saved constraints as the base; do not silently reset them from the original `--scene` on every invocation.
- Save `session.json` with a version field and stable `session_id`. Store current scene ID/path, constraints, and cached candidate waypoints. Revalidate every cached route against the current constraints before reusing it; never trust serialized validation booleans/metrics. This is required for the A→B→B-clearance sequence.
- If only preference changes (B→B-clearance), preserve the feasible candidate set and rerank it under the new preference. If geometric constraints change (obstacles, bounds, start/goal, altitude, clearance, or max distance), revalidate cached candidates and keep only those still valid; then continue planning as needed. The current output's metrics/rank/status are always recomputed.
- For `Case B obstacles`, load case B's obstacle definitions and scene ID, but retain the session's bounds, start, goal, max distance, clearance, and preference unless the natural-language request explicitly changes them. Apply the requested altitude cap separately. For B-clearance, change only preference to `clearance`.
- Create missing parent directories for the requested result path and `logs/` as needed. Use atomic writes for session and result JSON: write a temporary file in the same directory, flush/close it, then `os.replace`. On malformed session JSON, return a clear error and do not silently overwrite the damaged file.
- Only one process may use a given session/checkpoint database at a time. Concurrent invocations are out of scope; explain this simply in README.
- The per-request `active_run` is written before graph execution and includes the exact request, resolved scene path, output path, run `thread_id`, pending constraints, and initial graph input. This allows a repeated identical CLI command to resume from the latest SQLite checkpoint. A different command must not overwrite an unfinished run.

Use this small, versioned shape for `session.json` (field names may be adjusted only if the same responsibilities remain clear):

```json
{
  "schema_version": 1,
  "session_id": "stable-uuid",
  "source_scene_dir": "absolute/path/to/datasets",
  "scene_id": "B",
  "constraints": {
    "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
    "start": [1, 5, 2],
    "goal": [9, 5, 2],
    "max_altitude": 4,
    "max_distance": 30,
    "clearance": 0.5,
    "obstacles": [
      {"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]},
      {"id": "O2", "min": [4, 0, 0], "max": [6, 2, 9]}
    ],
    "preference": "shortest"
  },
  "cached_candidate_waypoints": [],
  "active_run": null
}
```

When `active_run` is not null, it stores `thread_id`, raw request, resolved scene path, output path, `pending_constraints`, and `initial_graph_input`. Do not store API credentials or trust cached metrics/validation booleans. Cached waypoints are revalidated from scratch after loading. Only commit `pending_constraints` and the new cache once the result file has been successfully written. For a one-shot invocation without `--session`, no automatic cross-process resume is promised.

### Attempts, retries, statuses, and schema

- The 12-attempt budget counts route-generator tool invocations (including failed invocations). One tool invocation may return multiple candidates and is one attempt. Each failed generator call may be retried no more than 3 additional times; those retries count toward the same 12 attempts. Rejected candidates do not trigger the tool-failure retry counter.
- If a generator/tool failure remains unrecovered after the allowed retries, return `error` with `TOOL_FAILURE`; if the model/provider fails unrecovered, return `error` with `LLM_FAILURE`. The result schema requires zero routes for `error`, even if earlier candidates were valid.
- `infeasible` is allowed only for a proof: invalid start/goal, direct-distance lower bound exceeds `max_distance`, or the supported clearance-inflated wall-separation check. A search that runs out of attempts is `not_found`, not `infeasible`.
- `partial` has 1–2 routes. Use `shortfall.kind=proven` only if the implementation proves fewer distinct feasible routes exist; otherwise use `budget_exhausted`. `not_found` has zero routes and must use `budget_exhausted` after 12 attempts.
- Preserve the assignment schema unchanged. Do not add required output fields to it. Optional trace fields may be used only if the schema permits them; keep the minimum result shape.

---

## 6. Two-day schedule

This is a focused-work allocation, not a promise that every task will take exactly this long. Protect time for geometry and end-to-end testing; do not spend the deadline on a UI.

| Day | Stage | Target time | Finish condition |
|---|---|---:|---|
| Day 1 | 0. Repo audit, docs check, create context files, confirm selected stack/checkpointer | 45 min | Requirements understood; provider/checkpoint decisions recorded; `progress.md` + `brain.md` exist. |
| Day 1 | 1. Project skeleton, schema, scene loader, config | 1.25 h | Case A/B/C load; malformed scene fails clearly; CLI/config/checkpointer dependency ready. |
| Day 1 | 2. Geometry validator | 3 h | Exact segment checks/metrics tested; no waypoint-only collision logic. |
| Day 1 | 3. Deterministic route planner | 2 h | A and B produce useful candidates; C wall proof works; distinctness tests pass. |
| Day 2 | 4. LangChain + LangGraph agent, SQLite checkpointer, provider switch | 2.5 h | Stubbed LLM chooses tools; checkpoint/resume works; Ollama and Groq configs are verified. |
| Day 2 | 5. Session, CLI, result writer, logs | 2 h | Required CLI works; A→B→B-clearance session behavior is correct; outputs validate. |
| Day 2 | 6. Offline tests and four required runs | 3 h | All required tests pass; four result files and sample JSONL log exist. |
| Day 2 | 7. README, code walkthrough, final audit | 1.5 h | Setup/run/test/checkpoint steps documented; `brain.md` supports explaining the whole project. |

If time becomes tight, prioritize in this order: correct geometry → valid A/B routes and C status → required LLM/tool-call behavior → session and result schema → offline tests → README/brain explanation → cosmetic cleanup.

---

## 7. Stages and opening prompts for the coding agent

Run these prompts one at a time, in order. Each prompt assumes the agent can edit the project repository. Replace no assignment requirements with guesses. If a referenced source file is missing, search the repository before asking the user.

### Stage 0 — Repository audit, documentation research, and context setup

**Target:** Day 1, first 45 minutes.

**Work:**
- Inspect the existing repository and identify the actual assignment files, datasets, example output, and result schema.
- Read the assignment end-to-end. Compare the source Markdown/PDF/DOCX if present; report any mismatch rather than silently resolving it.
- Check current official documentation for LangChain, LangGraph, ChatOllama, ChatOpenAI, Ollama tool calling, Groq's OpenAI-compatible API, and LangGraph's SQLite checkpointer. Verify current imports, supported Python versions, tool-calling support, SqliteSaver lifecycle, thread_id semantics, and resume behavior for the selected models. Do not use outdated code copied from blogs.
- Use the confirmed provider choice: Ollama primary, manually selectable Groq fallback via the OpenAI-compatible endpoint. Use SQLite only as LangGraph's checkpoint saver. Record this in `progress.md` and `brain.md`; do not ask the user to decide it again.
- Create `progress.md` and `brain.md` immediately.

**Opening prompt:**

```text
You are implementing the VAVETEK Autonomous 3D Navigation AI Agent. Start by reading plan.md completely and the original assignment file(s) in the repository. Do not write application code yet.

1. Audit the repository: list the existing relevant files, datasets, sample result, and result schema. Read all assignment requirements, especially exact geometry rules, route distinctness, attempt limits, statuses, session behavior, provider switching, tests, and exact output filenames.
2. Verify current official documentation (not blog posts) for LangChain, LangGraph StateGraph/tool calling, ChatOllama, ChatOpenAI, and Groq's OpenAI-compatible endpoint. Confirm current imports and tool-calling support for the selected Ollama and Groq models. Search documentation whenever uncertain and record useful source URLs in brain.md.
3. Create progress.md with: current stage, completed/pending checklist, files inspected, confirmed decisions, blockers, and exact next action.
4. Create brain.md with: project goal, requirements summary, architecture, selected stack and reasons, key geometry/routing concepts, CLI contract, and a beginner-friendly explanation outline. Clearly mark anything not implemented yet; do not pretend it exists.
5. Record the confirmed provider decision: Ollama is primary; Groq is a manually selectable fallback through `ChatOpenAI` pointed at Groq's OpenAI-compatible base URL. Use `langchain-ollama`, `langchain-openai`, `langgraph-checkpoint-sqlite`, and `jsonschema`. Do not add `langchain-groq` or `python-dotenv`; read process environment variables directly so no real API key is stored anywhere in the project folder. Verify current official docs before installing/pinning versions.
6. Do not add any application database, UI, vector store, Docker, or dependencies not listed in plan.md. The only database-like file allowed is `checkpoints.sqlite`, used exclusively by LangGraph `SqliteSaver`. Do not hard-code public case IDs or coordinates.

Before ending, update progress.md and brain.md and summarize findings. Do not ask the user to repeat the already confirmed provider choice.
```

**Done when:** Context files exist; assignment and repository are understood; stack decision is recorded; documentation sources are captured.

### Stage 1 — Minimal project skeleton, scene loading, configuration, and schema

**Target:** Day 1, 1.5 hours.

**Work:**
- Create only the necessary project files/directories from the layout above.
- Copy all three supplied dataset files and the provided result schema exactly; do not rewrite test coordinates.
- Implement typed scene/obstacle/point data structures and simple input validation.
- Implement provider configuration using process environment variables and one `LLM_PROVIDER` selector. Never create a real `.env` file inside the project.
- Add `.env.example` with placeholders only, `.gitignore`, and `requirements.txt` including `langgraph-checkpoint-sqlite` but not `python-dotenv`.
- Do not add a separate `--resume` flag. A matching repeated CLI command automatically resumes the saved `active_run`; this keeps the required CLI small.
- Parse the required CLI arguments in `run.py`.
- Add input-loader tests for valid cases and malformed/missing fields.

**Opening prompt:**

```text
Continue the VAVETEK project. First read plan.md, progress.md, and brain.md; resume from their recorded next action. Implement Stage 1 only.

Create the smallest readable project skeleton. Copy datasets/case_a.json, case_b.json, case_c.json and schema/result.schema.json from the supplied assignment exactly. Implement scene loading and input validation for the documented scene fields: id, bounds, start, goal, max_altitude, max_distance, clearance, obstacles, preference. Validate coordinate lengths/types, min/max ordering, obstacle shape, positive max_distance, valid preference, and required fields. Do not add assumptions that conflict with the assignment.

Add simple config loading with one `LLM_PROVIDER` setting, read from `os.environ`. Default to `ollama`; when set to `openai_compatible`, use `ChatOpenAI` with the configured Groq base URL, model, and API key. Do not use `python-dotenv` and do not create a real `.env` file in the project folder; `.env.example` must contain placeholders only. Add `.gitignore` entries for `.env`, `*.sqlite`, `*.sqlite-wal`, `*.sqlite-shm`, session files, caches, and local secrets. Add `langgraph-checkpoint-sqlite` to requirements. Create the required run.py argument parser with --scene, --request, --out, and optional --session. Keep the exact required command working; do not change required argument names. Do not implement routing or the agent yet.

Use clear names, type hints, small functions, and only comments that explain non-obvious decisions. Do not introduce classes/abstractions unless they simplify the code. Use unittest. Run the Stage 1 tests and fix failures.

At completion, update progress.md with files changed, commands/tests and results, and exact next action. Update brain.md with the implemented input/config/CLI flow and a plain-English explanation.
```

**Done when:** Three scenes load; malformed input is handled; CLI arguments parse; `.env.example`, `requirements.txt`, schema, and ignore rules exist.

### Stage 2 — Deterministic 3D geometry and route validator

**Target:** Day 1, 3 hours. This is the most important correctness stage.

**Work:**
- Implement Euclidean segment length and full route length.
- Implement point-to-AABB distance and exact segment-to-AABB minimum distance using the piecewise-quadratic method described above.
- Implement segment/route bounds, altitude, obstacle clearance, max distance, waypoint count, and endpoint checks.
- Compute minimum clearance over every route segment and every obstacle.
- Return a structured validation result with each failed check; never allow an LLM to set validation flags.
- Add focused unit tests, including precision/tolerance edges.

**Opening prompt:**

```text
Read plan.md, progress.md, and brain.md, then implement Stage 2 only: the deterministic geometry engine and route validator. Do not use an LLM for any geometry or metric.

Implement readable, typed functions for Euclidean distance, segment length, route length, point-to-AABB distance, exact minimum distance between a complete line segment and an axis-aligned box, and route validation. The segment-to-box calculation must not rely on endpoint-only checks or coarse collision sampling. Use the piecewise-quadratic method in plan.md, or another mathematically exact equivalent that you can explain and test.

Check the whole route against inclusive bounds, z <= max_altitude, clearance >= required clearance with 1e-6 m tolerance, max_distance, and 2–30 waypoints. The first/last points must equal scene start/goal. Return computed length and minimum clearance plus explicit checks and failed-check names. Format only at JSON output time; keep internal values as floats.

Write tests for: direct segment through an obstacle, clear segment, tangent/exact-clearance contact (valid), just-below-clearance (invalid), segment parallel to a box face, degenerate segment, segment crossing box between safe endpoints, bounds edge (inclusive), altitude cap, distance limit, route endpoints/waypoint count, zero-thickness AABB, multiple/overlapping obstacles, and the documented zero-clearance rule (boundary touch valid, interior penetration invalid). Ensure all input numbers are finite and booleans are not accepted as numeric coordinates. Include numerical assertions with suitable tolerances.

Do not implement route generation, LangGraph, or CLI result writing in this stage. Keep functions short and explain the geometry formula in a short module docstring/comment. Run all current tests and fix them.

Update progress.md and brain.md. In brain.md, explain the segment-to-box minimum-distance method in beginner-friendly terms, why endpoint checks are insufficient, and how each validation rule is checked.
```

**Done when:** Geometry tests pass and the validator catches violations between waypoints, not just at waypoints.

### Stage 3 — Deterministic route candidate generation and distinctness

**Target:** Day 1, 2.5 hours.

**Work:**
- Implement a scene-driven deterministic planner, preferably a compact visibility graph.
- Generate obstacle-offset waypoints from the actual obstacle bounds and clearance; include horizontal and vertical detours where they fit the active bounds/altitude.
- Connect candidate nodes only when the complete segment passes Stage 2 validation.
- Find shortest and alternate simple paths with bounded work; ensure route attempts can use genuinely different strategies.
- Implement the assignment's exact route-distinctness sampling rule.
- Implement the limited, defensible infeasibility proof needed for Case C; return unknown/not-found for unproven cases.
- Do not hard-code A/B/C geometry or expected outputs.

**Opening prompt:**

```text
Read plan.md, progress.md, and brain.md, then implement Stage 3 only: deterministic route generation, alternate paths, distinctness, and conservative infeasibility checks.

Build a scene-driven planner. Prefer a small visibility graph: start/goal plus candidate detour nodes derived from obstacle face/corner offsets using clearance plus a small safety margin. Also derive horizontal detour levels from the scene bounds and start/goal coordinates; do not rely only on the eight expanded box corners, because those may not produce a same-altitude side route. Include vertical detours only when allowed by both scene bounds and max_altitude. Filter nodes outside bounds or above max_altitude. Add an edge only when the Stage 2 validator confirms the entire segment is valid. Search deterministically for shortest and alternate simple paths. Bound graph nodes/expansions, deduplicate nodes/routes, and obey the 30-waypoint limit. The expanded AABB is candidate-generation convenience only; exact segment-to-AABB distance is the validity rule.

Implement route sampling every 0.02 m along each segment and the exact distinctness definition: compare both directions; a pair is distinct only when at least one sampled point on one route is at least 1.5 m from every sampled point on the other route. Deduplicate repeated route signatures. Do not use random wiggles to manufacture distinct routes.

A planner strategy argument must exist for the future LLM tool (for example horizontal-first, vertical-first, or alternate visibility paths). Strategies may change candidate ordering/search preference, but must use the same geometry validator. Repeated attempts should not return identical candidates without a reason.

Implement only defensible infeasibility proofs: invalid start/goal and an axis-aligned obstacle that, after clearance, spans the entire allowed cross-section and separates start from goal. This must identify the supplied Case C wall. When no proof exists, return a search-exhausted outcome, not infeasible.

Test using generic temporary scenes as well as supplied cases. Verify Case A can produce three valid, distinct candidates; Case B can find a route under altitude 4 m; Case C is provably separated by the wall. Do not fake routes or hard-code scene IDs/coordinates. If the planner cannot yet satisfy A/B, adjust the generic candidate generation rather than relaxing validation.

Run all tests. Update progress.md and brain.md with the algorithm, bounds on the search, what the planner guarantees, and what it does not guarantee.
```

**Done when:** Case A has three valid distinct candidates; Case B has at least one feasible candidate; Case C's wall proof works; repeated attempts are not duplicate routes.

### Stage 4 — LangChain tools, LangGraph workflow, natural-language interpretation, and provider switch

**Target:** Day 2, 2.5 hours.

**Work:**
- Create the Ollama-primary / manually selectable Groq-fallback chat model from `LLM_PROVIDER`.
- Compile the graph with synchronous LangGraph `SqliteSaver` from `langgraph-checkpoint-sqlite`; use unique `thread_id` per request/run and `durability="sync"` where supported.
- Implement a structured natural-language constraint patch; omitted values must remain unchanged. Test requests that change each supported field (preference, altitude, max distance, clearance, named scene/obstacle set), mixed requests that change more than one field, unit/number phrasing, ambiguous requests, and requests that specify no supported change.
- Define typed tools for deterministic route generation and validation (or one tool that clearly returns generated candidates plus independent validator results if that is simpler and auditable).
- Build a compact LangGraph `StateGraph` model/tool loop where the LLM genuinely chooses tool calls/strategies.
- Track constraints, attempt count, candidates, rejections, validation results, and tool failures in graph state.
- Enforce 12 planning attempts and at most 3 additional retries for a failed tool call in code, not only in the prompt.
- Run one real, minimal Ollama tool-call smoke test to prove the configured model actually calls a tool; test Groq only when its credentials are available. Record model/provider and result without secrets.
- Keep geometry/ranking/status outside the LLM.

**Opening prompt:**

```text
Read plan.md, progress.md, brain.md, and the official documentation links collected in brain.md. Implement Stage 4 only: LangChain tools and a minimal LangGraph StateGraph agent.

Create the chat model according to `LLM_PROVIDER`: default `ollama` uses `ChatOllama`; `openai_compatible` uses `ChatOpenAI` configured with Groq's OpenAI-compatible base URL, model, and API key from process environment variables. Check current official documentation and confirm that the selected Ollama and Groq models support tool calling. Verify the actual installed Ollama model with a real minimal tool-call smoke test; record the exact working model/pull command. Do not install `langchain-groq`, `python-dotenv`, or hard-code API keys/model credentials. Switch providers by changing only `LLM_PROVIDER` (the corresponding provider settings must already be configured); do not silently fail over to Groq.

Use the LLM to interpret the natural-language request into a structured patch of only the fields the user explicitly changed: scene/obstacle set, max_altitude, max_distance, clearance, and preference. Keep omitted fields absent. Apply that patch in deterministic Python so every unchanged session constraint is preserved. Reject invalid changes cleanly.

Expose the deterministic planner and validator as clearly typed LangChain tools. The LLM must choose/call a planning strategy; do not write a fixed sequence of planner calls with an LLM-generated explanation at the end. The tool implementation must use the trusted scene/constraints from graph state, not ask the model to recreate the scene JSON. Use the current documented LangGraph StateGraph/tool-call loop (model node -> tool node -> model node; conditional edge to stop when no tool call is requested). Keep the graph and state fields minimal and explainable.

Enforce hard safety limits in Python: no more than 12 generator attempts per request, and no more than 3 retries for one failed tool call. A generator attempt means one route-generator tool call followed by validation of its returned candidates. Return rejected candidate checks and metrics to the LLM so it can choose a different strategy. The final accepted-route set and status must be determined by deterministic code only.

Create `SqliteSaver` using the current documented API (`from langgraph.checkpoint.sqlite import SqliteSaver`, from the separately installed `langgraph-checkpoint-sqlite` package). Use one unique thread_id per logical CLI run. Do not re-use a completed run's thread for the next request. Add a test proving the same thread can restore state and resume unfinished work with `graph.invoke(None, config)`; add a test proving a new run starts with a fresh thread and reset counters/candidates. Use the sync saver only with sync graph invocation. Do not place credentials in graph state.

Write offline tests with a stubbed chat model that demonstrates the LLM/tool boundary: it interprets a request, selects a tool strategy, receives validator feedback, and can select a different strategy. Simulate a tool failure and verify retry limits. Tests must not call Groq/Ollama or require internet.

Do not add multi-agent orchestration, memory frameworks, LangSmith, vector stores, RAG, an application database, or a web UI. Use the simplest documented implementation. `checkpoints.sqlite` is only the LangGraph checkpointer; `session.json` remains the source of truth for cross-command constraints. Run all tests and update progress.md and brain.md, including a plain-English explanation of each graph node and tool.
```

**Done when:** A real configured LLM smoke test demonstrates tool calling; Ollama is the default and Groq is manually selectable as the OpenAI-compatible fallback; offline stub tests prove the graph loop, checkpoint resume, and retry limits.

### Stage 5 — Session persistence, exact CLI behavior, result JSON, schema checks, and logs

**Target:** Day 2, 2 hours.

**Work:**
- Finish `run.py` with the exact required CLI contract.
- Load/save a versioned session JSON atomically; only named fields change. Persist cached candidate waypoints and revalidate before reuse.
- Persist `active_run` (thread_id, exact request, resolved scene, output path, pending constraints, initial graph input) before graph execution; resume only the exact same interrupted command.
- Resolve `Case B` relative to the original scene directory.
- Finalize route ranking, statuses, result fields, explanations, and output formatting in deterministic code.
- Validate every result against the supplied JSON schema.
- Write JSONL events for model/tool calls, generation attempts, validation outcomes, retries, and decision summaries.

**Opening prompt:**

```text
Read plan.md, progress.md, and brain.md, then implement Stage 5 only: CLI orchestration, persistent session handling, result JSON writing, schema validation, and logs.

Implement the required command exactly:
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json [--session session.json]

Keep this command unchanged. Use `session.json` for current constraints and candidate cache, and the SQLite checkpointer for per-run graph state only. Atomically write a pending `active_run` (unique thread_id plus exact request, resolved scene, output path, pending constraints, and complete initial graph input) before invoking the graph. If the same exact command is repeated while that run is active, resume from its checkpoint; if the graph has no checkpoint yet, use the saved initial input; if graph state is already complete, finalize the result from that state. Do not let a different request overwrite an active run; instead write a schema-valid error result for the new request and preserve the pending run. After the interrupted command completes and its result JSON is written, commit session constraints/cache and clear active_run.

A successful, partial, infeasible, not_found, or error request must write the appropriate result JSON. Exit code 0 whenever a result file was written. Preserve the original request string in the result. Resolve a natural-language reference such as "Case B" to case_b.json in the same directory as the --scene file. With --session, merge only explicitly changed fields and retain all other values (start, goal, bounds, max_distance, clearance, and any other unchanged constraint). The A→B request imports only Case B obstacles/scene ID and separately applies altitude 4 m; it must not overwrite other saved values. The B-clearance request changes only preference. Revalidate all cached candidate waypoints against the merged constraints and recompute their metrics. Save the updated session so the next CLI call can continue from it.

Implement deterministic final ranking with all assignment tie-break rules. Apply route distinctness before setting status. Set `ok`, `partial`, `infeasible`, `not_found`, or `error` only under the exact definitions in plan.md. Only validated routes can appear in `routes`. Use `shortfall` and `error` objects exactly as the supplied schema requires. Report attempts/max_attempts accurately. Round reported route metrics to 3 decimals, but retain full precision internally.

Copy no new schema: use schema/result.schema.json from the assignment. Validate every produced result against it using the selected `jsonschema` dependency. Do not replace schema validation with a partial hand-written check. Add tests for the fallback error-result builder when the scene JSON is unreadable, missing `id`, or malformed, and for rejected candidates that cannot legally fit the schema's `rejected_routes` shape. Also test that missing output/log parent directories are created, and that an unwritable output path returns non-zero rather than claiming success.

Write one JSON line per event under logs/: tool call, strategy, candidate count, validator outcome, rejection reason, retry, and a short final decision summary. Do not log secrets. Add a small sample log after a test run.

Run the exact CLI manually with the offline test LLM/stub or configured provider as appropriate. Verify same-command resume and different-command blocking while active_run exists. Update progress.md and brain.md with the CLI flow, session merge/cache rules, SQLite thread_id/resume behavior, output fields/statuses, and log format.
```

**Done when:** A CLI call writes a schema-valid JSON file; session changes preserve unchanged constraints; logs show a meaningful run trace.

### Stage 6 — Full offline test suite and all required public runs

**Target:** Day 2, 3 hours.

**Work:**
- Implement/document one offline test command.
- Cover all five mandatory categories, plus critical geometry and session regression cases.
- Run A → B → B-clearance in the same session and C separately. Use the configured real provider for at least one end-to-end run so the required LLM tool-selection behavior is demonstrated; keep the required test command fully offline with a stub.
- Verify actual outputs with the JSON schema and independent recomputation of metrics/validation.
- Check there are no secrets in repository/logs and no case-specific hacks.

**Opening prompt:**

```text
Read plan.md, progress.md, and brain.md, then implement Stage 6 only: complete offline tests and the required public-case outputs. Do not add features.

Create or finish a single documented offline test command, preferably:
python -m unittest discover -s tests -v

The test command must cover: successful planning, an intentionally invalid route that is rejected, proven infeasibility, malformed input, and a simulated route-tool failure. It must use a stubbed LLM and pass with no network access/API key. Also test exact-clearance tolerance, route distinctness, tie-breaking, the 12-attempt limit, the 3-additional-retry tool-failure limit, session constraint preservation, cached-route revalidation, preference-only reranking, SQLite checkpoint write/read, same-run resume after simulated interruption, and fresh-thread isolation for the next request. Include tests for non-finite numbers, bool-as-number rejection, zero-thickness/overlapping boxes, zero-clearance boundary/interior behavior, malformed-scene error-result schema fallback, and the documented empty-obstacle-list behavior.

Now run the actual required scenarios and save these exact files:
1. Case A: `Find three routes and recommend the shortest.` -> results/result_A.json.
2. Use the same session file for the follow-up: `Use case B obstacles and limit altitude to 4 m.` -> results/result_B.json. Retain all constraints not changed.
3. Still using that same session: `Now find the route with the greatest clearance among the feasible routes.` -> results/result_B_clearance.json.
4. Case C -> results/result_C.json. Report `infeasible` with a defensible wall-separation reason, or `not_found` if the code cannot prove infeasibility.

After each run, validate the JSON against schema/result.schema.json. Independently rerun the deterministic validator on each returned route; confirm endpoints, waypoint count, full-segment bounds/altitude/clearance, distance, metrics, distinctness, sort order, recommendation ID, status, and attempts. Do not edit result files manually to make them pass. Fix the implementation and rerun instead.

Verify the sample log contains tool calls, retries, and validation outcomes. Search the entire project for API-key-like strings and ensure no real secret is committed or logged. Confirm public scene geometry is loaded from JSON and not hard-coded in planner code.

Update progress.md and brain.md with actual test commands/results, required-run results, any limitations, and what remains before final handoff.
```

**Done when:** All required tests pass offline; all four named outputs exist and validate; their routes and metrics are independently rechecked.

### Stage 7 — README, explainability, cleanup, and final acceptance audit

**Target:** Day 2, final 1.5 hours.

**Work:**
- Write concise setup, Ollama-primary/Groq-fallback provider configuration, run, session, test, and output explanations.
- Include a Mermaid workflow diagram.
- Document assumptions, bounded-search limitations, and why the implementation does not claim infeasibility without proof.
- Update `brain.md` so the user can explain the project and every important module/function.
- Remove dead code, duplicated helpers, unnecessary comments, unused dependencies, and debug prints. Do not refactor working code for style alone.
- Make a final acceptance checklist against the original assignment.

**Opening prompt:**

```text
Read plan.md, progress.md, brain.md, the original assignment, README.md, and the final source tree. Implement Stage 7 only: documentation, explainability, cleanup, and final acceptance audit.

Write a concise README.md with: project purpose, requirements, environment setup, Ollama-primary/Groq-fallback provider choices, how to set process environment variables (no real .env file in the project), exact CLI command, how --session and cached candidates work, SQLite LangGraph checkpoint/resume behavior, test command, results/log/checkpoint locations, Mermaid architecture/workflow diagram, assumptions, and known limitations. Do not claim capabilities the code/tests do not demonstrate.

Update brain.md into a compact beginner-friendly explanation guide. It must explain: the end-to-end flow; what each module does; what each LangGraph node does; which tools the LLM can call; which work is deterministic; how segment-to-AABB clearance is calculated; how candidate routes are generated; how distinctness/ranking/statuses/attempts work; how session updates preserve unchanged constraints and revalidate cached routes; how SqliteSaver, thread_id, and run resumption work; how to run A/B/B-clearance/C; and how to explain the code in a short interview/project walkthrough. Add a short 60–90 second explanation script and a function-by-function map for the most important code. Keep it accurate and synchronized with the code.

Do a final cleanup only: remove unused imports, dead code, duplicated logic, debug prints, and unapproved/unneeded packages. Keep readable names and straightforward functions. Do not compress code into clever one-liners if that harms explanation. Do not add abstractions, UI, features, or performance optimization without evidence it is needed.

Run the complete offline test command and all four required CLI runs again after cleanup. Revalidate every result JSON against the supplied schema. Search for secrets. Compare the final implementation line-by-line against the assignment checklist in plan.md. Update progress.md with final status, exact commands and test results, output paths, any unmet requirement, and final handoff notes. Update brain.md with the final actual architecture and verified explanation.

At the end, report only verified facts: what is done, what tests passed, output files, how to run the project, and any honest limitations. Do not claim full completion if an acceptance item is missing.
```

**Done when:** README and brain guide match the actual code; tests and required runs pass after cleanup; progress.md contains a complete handoff state.

---

## 8. `progress.md` and `brain.md` rules

These two files are mandatory project artifacts, not optional notes.

### `progress.md` — current execution state

Update it:
- At the end of every stage.
- After a meaningful milestone or failed test.
- Before changing models, before context compaction, and whenever tokens/context are running low.
- Before stopping work for any reason.

Keep it concise and factual. Use this template:

```markdown
# Progress

## Current status
- Stage:
- Overall status: not started / in progress / blocked / complete
- Last updated:

## Completed
- [x] ...

## Pending
- [ ] ...

## Files changed
- `path`: what changed

## Commands and test results
- `command` — PASS/FAIL — short result

## Decisions
- Approved stack/provider: Python + LangChain + LangGraph; Ollama primary; Groq manually selectable fallback via OpenAI-compatible `ChatOpenAI`.
- Checkpointing: `langgraph-checkpoint-sqlite` + synchronous `SqliteSaver`; per-run thread_id. `session.json` remains application state.
- No `python-dotenv`; read process environment variables so no real key is stored in project folder.
- Other user decisions:

## Blockers / known issues
- ...

## Exact next action
1. ...

## Resume instructions
Read `plan.md`, then this file, then `brain.md`. Continue from “Exact next action”; do not redo completed work unless a test proves it is broken.
```

Do not say “tests pass” without the command and observed result. Never mark a stage complete while its done conditions are unverified.

### `brain.md` — stable project understanding and explanation guide

Update it after architecture, math, agent flow, session, and output decisions change. It should preserve the context a new coding agent/model needs and help the user explain the project without memorizing implementation details.

Required sections:

1. Project objective and exact acceptance criteria.
2. Approved stack, provider configuration, and reasons for each choice.
3. Folder/module map and what each file is responsible for.
4. End-to-end flow from CLI request to result JSON.
5. LangGraph state, nodes, conditional edges, tool descriptions, SqliteSaver, thread_id, and resume flow.
6. LLM responsibility vs deterministic Python responsibility.
7. Geometry explanation, especially exact segment-to-box clearance.
8. Route-generation approach, alternate strategies, route distinctness, and bounded-search limitation.
9. Ranking, statuses, retry/attempt counting, and result schema.
10. Session behavior, cached-candidate revalidation, and examples for A → B → B-clearance.
11. Checkpoint/session separation, run lifecycle, and checkpoint recovery limitations.
12. Commands to set up, run, and test.
13. Known limitations and decisions that remain open.
14. A short project explanation the user can speak aloud, plus an explanation of the most important functions.

Write in simple language. Explain why a choice exists, not just its name. Keep it synchronized with actual code; label unimplemented plans as plans, not facts. Avoid dumping entire source files into `brain.md`.

### Context handoff rule

When the current coding-agent context is nearly exhausted or a different model is about to take over, the current agent must first update **both** files. The next agent must read `plan.md`, `progress.md`, and `brain.md` before editing anything. `progress.md` tells it where to continue; `brain.md` explains what has already been built and why. Do not rely on chat history as the only memory.

---

## 9. Final acceptance checklist

Do not call the project finished until every applicable item is checked with evidence.

### Requirements and behavior
- [ ] The code reads arbitrary scene JSON in the required format; public cases are not hard-coded.
- [ ] Natural-language requests can change preference, altitude, distance, clearance, and obstacle set.
- [ ] Session updates change only specified fields and preserve the rest; candidate routes are revalidated after changes and reused for preference-only reranking.
- [ ] A→B updates only the Case B obstacle set/scene ID and explicitly changed altitude; B-clearance changes only preference.
- [ ] LangGraph runs a real LLM-driven tool-selection loop.
- [ ] Route generation and every geometry check are deterministic Python.
- [ ] Full segments pass bounds, altitude, obstacle clearance, and distance checks.
- [ ] Exact-clearance tolerance, route metrics, 3-decimal output, and 0.02 m / 1.5 m route distinctness match the assignment.
- [ ] Route ranking and tie-breaks match the assignment.
- [ ] Attempt count never exceeds 12; a failed tool call is retried at most 3 times.
- [ ] `ok`, `partial`, `infeasible`, `not_found`, and `error` are used honestly and schema-correctly.

### Deliverables
- [ ] `python run.py --scene ... --request ... --out ... [--session ...]` works as specified.
- [ ] `schema/result.schema.json` matches the supplied schema.
- [ ] `results/result_A.json` exists and validates.
- [ ] `results/result_B.json` exists and validates.
- [ ] `results/result_B_clearance.json` exists and validates.
- [ ] `results/result_C.json` exists and validates.
- [ ] `README.md` has setup/run/test instructions, diagram, assumptions, limitations.
- [ ] `requirements.txt` and placeholder-only `.env.example` exist; no real `.env` or API key is present anywhere in the project folder.
- [ ] A real Ollama tool-call smoke test is recorded (and Groq is tested if credentials are configured); the documented automated test command remains offline with a stub.
- [ ] `logs/` contains a sample trace with tool calls, retries, and validator outcomes.
- [ ] One documented offline test command covers success, invalid route, infeasible scene, malformed input, and simulated tool failure.
- [ ] `progress.md` and `brain.md` are current and complete enough for a new model/user to continue and explain the code.
- [ ] LangGraph uses the SQLite checkpointer with a unique thread per request; the same interrupted run can resume and a new run cannot inherit stale transient state.
- [ ] `session.json` and `checkpoints.sqlite` have clearly separate responsibilities; session/result writes are atomic.
- [ ] No application database, UI, frameworks, abstractions, or unused dependencies were added; SQLite exists only for LangGraph checkpointing.

---

## 10. Official documentation references for the coding agent

Use these as starting points, but check the live docs and current API versions again when implementing. Do not trust old snippets if the official docs have changed.

- LangGraph Python Quickstart / Graph API model-tool loop: https://docs.langchain.com/oss/python/langgraph/quickstart
- LangGraph persistence/checkpointer concepts, thread_id, resume, and durability: https://docs.langchain.com/oss/python/langgraph/persistence
- LangGraph SQLite checkpointer package and SqliteSaver API: https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver and https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-sqlite
- LangChain Python tools and typed tool definitions: https://docs.langchain.com/oss/python/langchain/tools
- LangChain ChatOllama integration: https://docs.langchain.com/oss/python/integrations/chat/ollama
- LangChain ChatOpenAI integration: https://docs.langchain.com/oss/python/integrations/chat/openai
- Ollama tool-calling documentation: https://ollama.com/blog/tool-support
- Groq OpenAI API compatibility and base URL: https://console.groq.com/docs/openai
- Groq rate limits / billing information: https://console.groq.com/docs/rate-limits and https://console.groq.com/docs/billing-faqs

### Final risk register (must be closed before submission)

| Risk / ambiguity | Required resolution |
|---|---|
| Assignment has no empty-obstacle clearance convention, while schema requires numeric `min_clearance_m`. | Use the documented safe `error` behavior; do not invent infinity/sentinel values or edit the schema. |
| The input schema permits zero clearance, but unsigned distance is zero both inside and on an AABB. | Treat obstacle interiors as occupied and forbid penetration; allow boundary touch at zero clearance. Document this explicit assumption and test it. |
| The word fallback could imply automatic provider failover. | It is a manually selectable fallback through `LLM_PROVIDER`; do not silently send data to Groq. |
| LangGraph checkpoint state can leak across turns if a thread/reducer is reused. | Unique `thread_id` per logical run; reuse only for exact interrupted-run resume; reset all run-scoped fields. |
| Session JSON and LangGraph checkpoints could duplicate state. | `session.json` owns constraints/candidate cache; SQLite owns graph execution state only. |
| Case B could accidentally overwrite all constraints. | Copy only Case B obstacles and scene ID; apply altitude separately; preserve all other session values. |
| B-clearance could rank stale routes. | Revalidate cached waypoints under current geometry, recompute metrics, then rerank. |
| Retry count could exceed 12 through failures or parallel tool calls. | Count every generator invocation, including retries; allow at most 3 extra retries per failed call; disallow/individually count parallel calls. |
| A heuristic planner could falsely claim infeasibility. | Only the explicitly implemented mathematical proofs may produce `infeasible`; otherwise `not_found`/`partial` with budget exhausted. |
| API keys could violate the assignment's project-folder restriction. | Use process environment or secrets stored outside project; `.env.example` has placeholders only; never create a real `.env` in project. |
| SQLite checkpointer APIs may change. | Coding agent verifies exact package/API/version and resume semantics from current official docs before coding; no copied stale snippets. |

**Final instruction to the coding agent:** Follow this plan in order, keep the implementation small and explainable, ask before adding any unapproved dependency, verify uncertain APIs in official documentation, and update `progress.md` and `brain.md` continuously. Passing the assignment's explicit acceptance criteria is the only definition of done.
