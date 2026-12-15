# Progress

## Current status
- Stage: **7 - documentation, explainability, cleanup, and final acceptance audit: COMPLETE**
- Overall status: **COMPLETE for the implemented and explicitly documented scope**
- Last updated: 2026-12-15

## Completed
- [x] Stages 1–6: scene/config/schema, exact geometry validator, deterministic
  planner, LangGraph agent with SQLite checkpointing, session/CLI/result/log
  handling, offline acceptance tests, and the four required public runs.
- [x] Stage 7: wrote `README.md` with setup, provider choices, environment-variable
  instructions, exact CLI command, session/cache behavior, checkpoint/resume,
  test command, artifact locations, Mermaid diagram, assumptions, and limitations.
- [x] Stage 7: rewrote `brain.md` as a compact beginner-friendly guide covering the
  end-to-end flow, modules, graph nodes, tools, deterministic work, geometry,
  route generation, distinctness/ranking/statuses/attempts, sessions/cache,
  SqliteSaver/thread_id/resume, required runs, a 60–90 second walkthrough, and a
  function-by-function map.
- [x] Stage 7 cleanup: removed the unused `run_agent` helper, the unused
  `PlanResult.feasible` property, stale run logs, stale/empty `.env`, and no
  unused imports or debug prints were found. Added one focused valid
  `max_distance`/`clearance` patch test to close a test-coverage gap.
- [x] Exact-clearance planner hardening: added tight-face exact-clearance
  variants, bounds-corner detour points, preference-aware shortest/clearance
  search priority, exact path-clearance tracking during search, deterministic
  candidate ranking/distinct selection, eight planner regression tests, and an
  updated required-result preference check. Regenerated `result_B.json` and
  `result_B_clearance.json`.
- [x] Re-ran the complete offline suite and all four required CLI scenarios after
  cleanup using the real local Ollama `qwen3:4b` provider.
- [x] Revalidated all four result files against the supplied schema and re-ran the
  independent required-result checker.
- [x] Secret scan over project text files and `checkpoints.sqlite` found no real
  API keys or private keys in tracked files.

## Final required results
| File | Status | Attempts | Routes | Preference | Notes |
|---|---|---:|---:|---|---|
| `results/result_A.json` | `ok` | 1 | 3 | `shortest` | Recommended route-1: length `10.277 m`, min clearance `0.600 m`. |
| `results/result_B.json` | `ok` | 1 | 3 | `shortest` | Scene `B`, `max_altitude=4.0`, obstacles `O1`/`O2`; recommended route-1 is the exact-clearance corridor: length `10.131 m`, min clearance `0.500 m`. |
| `results/result_B_clearance.json` | `ok` | 1 | 3 | `clearance` | Same B geometry/constraints; only preference changed; recommended route-1 has length `20.198 m`, min clearance `3.000 m` via bounds corners. |
| `results/result_C.json` | `infeasible` | 1 | 0 | `shortest` | Proven `WALL_SEPARATES_START_GOAL` for the supplied `wall`. |

The shared A → B → B-clearance session is `results/session.json` (runtime state,
Git-ignored). Its final state is scene `B`, `max_altitude=4.0`, preference
`clearance`, obstacles `O1`/`O2`, cached routes present, and `active_run=null`.

Final run logs (latest exact-clearance runs):
- `logs/run_20261215T123321Z_5709edf2.jsonl` — A
- `logs/run_20261215T123409Z_0c71ff95.jsonl` — B
- `logs/run_20261215T123433Z_e65a1e5a.jsonl` — B-clearance
- `logs/run_20261215T123507Z_b1877274.jsonl` — C

`logs/sample_run.jsonl` remains the sample trace with a tool call, a simulated
planner failure/retry, validator outcomes, and a decision. `checkpoints.sqlite`
is the generated LangGraph checkpoint database (Git-ignored).

## Exact commands and verified results
- `python --version` — Python 3.12.0.
- `python -m unittest discover -s tests -v` — **PASS** — **153 tests**, 0 failures
  (73.152 s) after the exact-clearance planner changes and regression tests.
- `python -m unittest tests.test_required_results -v` — **PASS** — 5 tests,
  0 failures.
- Standalone `jsonschema` validation with
  `Draft202012Validator(schema/result.schema.json)` — **PASS** — all four files
  reported `VALID`.
- Secret scan over tracked text files and `checkpoints.sqlite` for common
  key/token/private-key patterns — **PASS** — 0 hits in tracked files.
- Required CLI runs (real Ollama `qwen3:4b`, each exit code 0):
  - `python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session results/session.json`
  - `python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session results/session.json`
  - `python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session results/session.json`
  - `python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json`

## Final acceptance audit against plan.md
- [x] Arbitrary scene JSON is loaded; public scene geometry is not hard-coded.
- [x] Requests can change preference, altitude, distance, clearance, and named
  obstacle set; the applied patch preserves omitted constraints.
- [x] A→B imports only Case B obstacles/scene id plus the explicit altitude
  change; B-clearance changes only preference.
- [x] LangGraph runs a genuine LLM tool-selection loop; all geometry, validation,
  ranking, status, and output work is deterministic Python.
- [x] Whole segments are checked for bounds, altitude, obstacle clearance, and
  distance, with the exact segment-to-AABB calculation.
- [x] Clearance tolerance, 3-decimal serialization, and 0.02 m/1.5 m distinctness
  match the assignment.
- [x] Ranking and tie-breaks match the assignment.
- [x] Attempts are capped at 12; a failed tool call gets at most 3 additional
  retries; retries consume the budget; parallel calls are counted separately.
- [x] Statuses are used honestly and validate against the supplied schema.
- [x] `schema/result.schema.json` is the supplied schema.
- [x] `results/result_A.json`, `result_B.json`, `result_B_clearance.json`, and
  `result_C.json` exist and validate.
- [x] `README.md` contains setup/run/test instructions, diagram, assumptions, and
  limitations.
- [x] `requirements.txt` and placeholder-only `.env.example` exist; no real `.env`
  is present and no API key was found.
- [x] A real Ollama tool-call smoke test is recorded, and the four required runs
  used the real Ollama provider. The automated suite remains fully offline.
- [x] `logs/` contains a sample trace with tool calls, a retry, validator
  outcomes, and decisions.
- [x] The documented offline test command covers success, invalid-route rejection,
  infeasibility, malformed input, and simulated tool failure.
- [x] SQLite checkpointer uses a unique thread per request; same-run resume and
  fresh-thread isolation are tested.
- [x] `session.json` and `checkpoints.sqlite` have separate responsibilities, and
  session/result writes are atomic.
- [x] No application database, UI, extra framework, or unused dependency was
  added; SQLite is used only for LangGraph checkpointing.

## Unmet requirements / honest limitations
- No unmet assignment requirement was identified.
- Groq was **not called live** because no API key was configured. Its
  `ChatOpenAI` construction and the provider switch are covered by offline tests;
  the configured fallback model is docs-verified only.
- The planner is bounded and heuristic. It does not claim universal path-finding
  completeness; exhausted search without a proof is reported as
  `not_found`/`budget_exhausted`.
- Empty obstacle sets are intentionally unsupported and return `error`/`OTHER`
  because the supplied schema cannot represent an unbounded minimum clearance.
- Concurrent CLI processes sharing one session/checkpoint database are out of
  scope.
- Logs can contain scene/output paths; review them before sharing.

## Final handoff notes
1. Install dependencies from `requirements.txt`, then `ollama pull qwen3:4b`.
2. Set `LLM_PROVIDER=ollama` (the default), `OLLAMA_MODEL=qwen3:4b`, and optionally
   `LANGGRAPH_CHECKPOINT_DB` in the process environment. Do not create `.env`.
3. Run the exact CLI command shown in `README.md`; use `--session` for follow-up
   requests.
4. Run `python -m unittest discover -s tests -v` for the offline suite.
5. See `README.md` for the architecture diagram and limitations, and `brain.md`
   for the walkthrough and function map.
6. `checkpoints.sqlite`, `results/session.json`, and `logs/run_*.jsonl` are
   runtime artifacts and are Git-ignored.
