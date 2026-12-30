# Server and HTTP API

```bash
oracle serve --config oracle.yaml
oracle serve --models strong=http://host:8001/v1 weak=http://host:8002/v1 [--judge judge=http://host:8003/v1] [--time-limit 900]
             [--selector linucb] [--task-exemplars exemplars.yaml] [--task-blind] [--embedder st:BAAI/bge-m3] [--no-scheduler] [--router none] [--beta 0.5] [--capacity-tokens N] [--port 8300]
```

## Request fields (OpenAI-compatible)

Send to `POST /v1/chat/completions` or `POST /v1/completions`. Everything below may be at the
top level of the body, inside `extra_body` (what the OpenAI SDK's `extra_body=` produces), or,
for the id, in a header.

| field | meaning |
|---|---|
| `program_id` (or header `X-Program-ID` / `X-Session-ID`) | the program this request belongs to. Missing, empty or `null`: `"default"` (one shared, never-ending program: always send an id). |
| `program_done: true` | this is the program's last request: release the slot after the response, run the verifier. If the backend fails this request (error status, broken stream), the slot is released and the program gets no feedback, unless the request carries `program_success` or `program_payload`. |
| `program_success: 0..1` | the harness's own score (used by `reported` verifiers, and by the two-level verifier in place of rule and judge; `0` counts as a reported score too) |
| `program_payload: {...}` | data for the verifier (`status`, `timed_out`, a container id, a final state, ...); overrides what the proxy collected |
| `program_metadata: {...}` | anything for the task typer / selector (`task_type`, user, budget) |
| `force_model: name` | bypass the selector for this program's first request (still scheduled and verified); later requests keep the binding |
| `model` | ignored for routing (use any string); ORACLE replaces it with the backend's served name |

These fields are stripped before forwarding. Streaming is passed through; ORACLE turns on
`stream_options.include_usage` to read token usage from the last chunk.

## Evidence for the verifier

The two-level verifier judges the run itself, so it needs the run. The proxy keeps, per active
program, the `messages` of its latest request (they contain every earlier turn) and the text of
its latest response (content and tool calls, also when streamed). At completion they are passed
to the verifier as `trajectory` and `final`, next to the first request and the program's wall
time. A client therefore only has to mark the end of the program. `server.capture_evidence: false`
switches this off; the harness must then report the evidence in `program_payload`.

The response on record always belongs to the request on record: a new request drops the response
to the one before it. If the last request returns no output, the verifier sees a run without a
final output (the two-level rule scores it 0 without a judge call), never the tool call or answer
of an earlier turn. A request the backend fails leaves no output either, and it is not scored as
the model's work: see `program_done` above. Without a configured verifier none of this is used;
the router then learns from `program_success` alone.

A body that is not a JSON object, a `program_success` outside [0, 1], a `program_metadata` or
`program_payload` that is not an object, or an unknown `force_model` is answered with `400` and a
message before anything is bound or forwarded. The same checks apply to the `complete` endpoints
(`success`, `cost`, `payload`).

## Endpoints

| method, path | purpose |
|---|---|
| `POST /v1/chat/completions`, `POST /v1/completions` | proxy |
| `GET /v1/models` | configured models |
| `GET /programs` | active bindings |
| `GET /programs/{id}` | one binding (active or recently finished) |
| `POST /programs/{id}/complete` | body `{"success": 0..1, "cost": $, "payload": {...}}`; releases the slot and schedules verification |
| `POST /programs/complete` | same with `program_id` in the body |
| `POST /programs/{id}/release` | drop without feedback |
| `GET /state` | full JSON snapshot (router, task types, per-type policy states, feedback, verifier counts, ledgers) |
| `GET /health` | liveness + counts |
| `GET /ui` | dashboard |

A client that disconnects while held at the admission gate gets HTTP 499 and loses its place in
the queue.

## Dashboard

`/ui` polls `/state` every two seconds: active programs and verifications, per-model selection
counts and realised accuracy, per-backend ledger bars (reserved vs budget, queue, learned peak
and run time, forecast wait, measured KV usage), the active program table (with diversions
marked), recent feedback and the raw selector state (one entry per task type under
task-adaptive learning).

## Embedding the app

```python
from oracle.config import OracleConfig, build
from oracle.server import create_app

cfg = OracleConfig.load("oracle.yaml")
app = create_app(build(cfg), cfg.models, cfg.server)   # a FastAPI app; add your own routes
```
