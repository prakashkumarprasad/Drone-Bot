# VAVETEK Autonomous 3D Navigation Agent

A Python command-line agent that reads a 3D scene JSON file and a natural-language
request, lets an LLM interpret the request and choose deterministic planning
tools, generates candidate drone routes, validates every complete segment, ranks
valid distinct routes, and writes one schema-compliant result JSON.

The LLM never computes geometry, lengths, clearance, collisions, feasibility, or
rankings. Those are ordinary Python functions in `nav_agent/`.

## Requirements

- Python 3.11 or newer (verified with Python 3.12.0).
- The pinned packages in `requirements.txt`.
- For the default provider: a running Ollama server and a tool-capable model.
  The verified model is `qwen3:4b` (`ollama pull qwen3:4b`).
- Optional: a Groq API key if you manually switch to the OpenAI-compatible
  fallback. Groq was configured and documented but was not called live in this
  project because no key was used or stored.

## Environment setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen3:4b
ollama serve   # only if it is not already running
```

The example below uses PowerShell. On macOS/Linux, use `source .venv/bin/activate`
and `export NAME=value` instead.

## Provider choices: Ollama primary, Groq manual fallback

- `LLM_PROVIDER=ollama` is the default. It uses LangChain `ChatOllama` against a
  local Ollama server. This is the primary provider and the one used for the
  verified public runs.
- `LLM_PROVIDER=openai_compatible` is a **manually selectable** fallback. It uses
  LangChain `ChatOpenAI` with Groq's OpenAI-compatible base URL, model, and key.
  There is no silent automatic failover; changing the provider is an explicit
  operator action.

Configuration is read only from **process environment variables**. There is no
`python-dotenv` dependency and no real `.env` file in the project. `.env.example`
is placeholder documentation only. Never put a real API key in the project
folder, source, logs, checkpoint database, or documentation.

PowerShell (Ollama):

```powershell
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OLLAMA_MODEL = "qwen3:4b"
$env:LANGGRAPH_CHECKPOINT_DB = "checkpoints.sqlite"   # optional; this is the default
```

PowerShell (Groq fallback):

```powershell
$env:LLM_PROVIDER = "openai_compatible"
$env:OPENAI_COMPAT_BASE_URL = "https://api.groq.com/openai/v1"
$env:OPENAI_COMPAT_MODEL = "openai/gpt-oss-20b"
$env:OPENAI_COMPAT_API_KEY = "<set in your shell or IDE only>"
```

`NAV_AGENT_LOG_DIR` optionally changes the log directory (default `logs/`).

## Exact CLI command

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json [--session session.json]
```

Exit code is `0` whenever a result file was written, including `infeasible`,
`not_found`, and `error` results. A result write failure returns non-zero. A
provider configuration failure returns code `2` before a result file is created.

### Reproduce the four required runs

Use a fresh `results/session.json` for the A → B → B-clearance sequence (delete
an old one first so A starts from `case_a.json`). Run C separately.

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session results/session.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session results/session.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session results/session.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

## Session and cached candidates

- Without `--session`, the request is one-shot and starts from the `--scene` file.
- With a new `--session` path, the session is initialized from that scene.
- With an existing session, the saved constraints are the base. A natural-language
  request changes only the fields it explicitly names; every other constraint is
  preserved.
- `Case B` resolves to `case_b.json` in the directory of the `--scene` file. Only
  the obstacle set and scene id are copied from that file; other saved
  constraints stay unchanged unless the request changes them.
- Cached candidate waypoints are stored in `session.json`. Before reuse they are
  revalidated from scratch against the current scene; cached metrics and
  validation flags are never trusted. A preference-only change plans with the new
  preference; surviving cached candidates are revalidated and can fill remaining
  route slots or be re-ranked when no new routes are returned. A
  geometry/altitude change drops routes that no longer pass.

The session file also stores a pending `active_run` record (thread id, exact
request, resolved scene/output paths, pending constraints, initial graph input).
Only after the result file is successfully written does the CLI commit the new
constraints/cache and clear `active_run`.

## SQLite LangGraph checkpoint and resume behavior

- The LangGraph graph is compiled with synchronous `SqliteSaver`.
- The checkpoint database defaults to `checkpoints.sqlite`
  (`LANGGRAPH_CHECKPOINT_DB` overrides it) and stores graph execution state only.
  It is not an application database. `session.json` remains the application
  source of truth.
- Each logical run gets a unique `thread_id`.
- Before invoking the graph, the CLI saves that thread id and the initial graph
  input in `session.json` as `active_run`.
- Repeating the exact same scene/request/output command resumes that run:
  - unfinished checkpoint: `graph.invoke(None, config, durability="sync")`;
  - no checkpoint yet: start from the saved initial input;
  - completed checkpoint: finalize from the saved state without calling the model.
- A different command while a run is active writes a schema-valid
  `MALFORMED_INPUT` error result and preserves the pending run.
- Reusing one session/checkpoint database from concurrent CLI processes is out of
  scope.

## Test command

The complete offline test command is:

```powershell
python -m unittest discover -s tests -v
```

The suite uses stubbed chat models only. It needs no network and no API key.

## Results, logs, and checkpoint locations

- Required results: `results/result_A.json`, `results/result_B.json`,
  `results/result_B_clearance.json`, `results/result_C.json`.
- Shared session for A → B → B-clearance: `results/session.json` (runtime state,
  ignored by Git).
- Logs: `logs/*.jsonl` (one JSON object per line), including
  `logs/sample_run.jsonl`.
- Checkpoints: `checkpoints.sqlite` by default (ignored by Git).
- Schema: `schema/result.schema.json`.

## Architecture and workflow

```mermaid
flowchart TD
    A[run.py CLI] --> B[Load scene or existing session]
    B --> C[Merge explicit request patch and revalidate cached routes]
    C --> D[LangGraph StateGraph]
    D <--> P[(SQLite SqliteSaver checkpoints)]
    D --> E[LLM interprets request and chooses a tool/strategy]
    E --> F[Deterministic visibility-graph planner]
    F --> G[Exact full-segment validator]
    G --> H{3 distinct valid routes, proof, or budget exhausted?}
    H -- No, attempts remain --> E
    H -- Yes or hard stop --> I[Deterministic ranking and status]
    I --> J[Validate result against schema and write atomically]
    J --> K[Commit session cache and write JSONL logs]
```

Graph loop:

```text
START -> model -> (tool_node | END) -> model -> ...
```

The model can call `interpret_request_patch`, `plan_routes`, and
`validate_route`. All three use trusted scene/constraint data from graph state;
the model supplies only explicit request fields or a planning strategy.

## Assumptions

- Scene bounds are inclusive. The effective altitude limit is the intersection of
  the scene bounds and `z <= max_altitude`.
- Candidate detour nodes use a safe margin (`clearance + 0.1 m`) and add
  exact-clearance variants on tight faces where that margin would cross another
  obstacle or an allowed bound, plus bounds-corner detour points. The exact
  geometry validator remains the sole authority on route validity.
- A clearance check passes when `minimum_distance + 1e-6 >= clearance`; exact
  contact is valid. Bounds and altitude use exact inclusive checks.
- At `clearance = 0`, touching an obstacle face/edge is allowed, but entering the
  open interior is forbidden.
- Bounds and altitude are checked at waypoints because the allowed region is
  convex and coordinates vary linearly along a segment. Obstacle clearance uses
  an exact segment-to-AABB minimum distance over the whole segment.
- Ranking uses full-precision values; metrics are rounded to three decimals only
  when serialized.
- An empty obstacle list is unsupported: the supplied schema requires a finite
  `min_clearance_m`, so the CLI returns a schema-valid `error` (`OTHER`) instead
  of inventing a sentinel value.
- A named case reference is resolved only as `case_<name>.json` beside the
  `--scene` file; arbitrary paths are rejected.

## Known limitations

- The planner is a bounded, heuristic visibility graph (at most 200 nodes,
  60,000 expansions, and 500 complete paths). It can miss a valid path in a large
  or complex scene. Exhaustion is reported as `not_found`/`budget_exhausted`,
  never as a proof of infeasibility.
- Only the implemented proofs can produce `infeasible`: invalid start/goal,
  direct start-to-goal distance greater than `max_distance`, or one
  clearance-inflated obstacle spanning the whole allowed cross-section and
  separating start from goal.
- Groq construction is covered by offline tests, but no live Groq call was made.
  Model ids and provider limits can change.
- Empty-obstacle scenes intentionally return `error` because of the schema
  limitation above.
- The project is a single-process CLI. It has no UI, application database,
  vector store, Docker setup, or automatic provider failover.
- Logs can contain scene/output paths. Review logs before sharing them.
- The LLM's strategy choice can vary between runs; the final geometry, validity,
  ranking, and status remain deterministic Python results.
