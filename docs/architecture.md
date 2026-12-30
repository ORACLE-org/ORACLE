# Architecture

## The program is the unit

An agentic task (fix an issue, book a trip, finish a terminal job) is one *program*: a sequence of
LLM requests that share a growing prefix, interleaved with tool calls. ORACLE routes, schedules and
learns at that level, not per request. Requests of one program always go to the same backend, so
its prefix cache stays on one GPU.

Every program gets one row in a lookup table when its first request arrives:

```
R = <ID, P, T, M>        P_ID -> (t, m)      t ∈ T task types,  m ∈ M models
```

`oracle.types.Binding` is that row (it also notes the backend and which verifier scores the
program). It is created once, reused by every later request of the program, removed from the
table when the program completes (its slot is freed before the verifier runs) and kept in
`Router.finished` for the dashboard. The task type names the policy state that chose the model
and that the program's outcome will update.

Two routing mechanisms build on the table, and a scheduler follows them:

1. **Task-adaptive policy learning.** The task type is inferred from the first request, and the
   model selector keeps one policy state per type.
2. **Delayed feedback.** A finished program frees its slot at once. Verification runs
   asynchronously, and each verified outcome updates the policy of its task type when it arrives.
3. **DISC.** After the route is chosen, the dispatch scheduler admits the program against a
   per-backend KV-cache reservation ledger and may send it to a less loaded backend.

## Request flow (`oracle serve`, router + DISC)

```
client ── request(program_id) ──► proxy
                                    │ first request of the ID?
                                    ├─ no  ─► lookup table ─► forward to the bound backend
                                    └─ yes ─► Router.context()      embed the request, assign the task type t
                                              Router.propose()      the policy state of t picks a model
                                              DISC.dispatch()       read every ledger's wait forecast; maybe divert
                                              DISC.admit()          wait until the backend has room; reserve the peak
                                              Binding stored        forward
                                  ◄── response + usage ─────────  observe_request(): cost, context length -> ledger
                                                                  record_exchange(): transcript + response = evidence
...
last request (program_done) or POST /programs/{id}/complete
                                    DISC.release()                  free the reservation now
                                    FeedbackLoop.submit()           verifier runs in the background:
                                                                    runtime rule, then the graded judge
                                    reward = (1-α)·score - α·cost   update the policy state of t   (arrival order)
```

Routing only: skip the two DISC steps. Scheduling only: the "selector" is `fixed` (or your own
proposal) and nothing learns.

## Module map

```
oracle/
├── types.py             RoutingContext, Binding, ProgramOutcome
├── core.py              Oracle (router + DISC)
├── config.py            OracleConfig dataclasses, YAML loading, build()
├── routing/
│   ├── base.py          ModelSelector (select / update / estimate)
│   ├── registry.py      register_selector, make_selector, entry points
│   ├── bandit.py        linucb (default), lints, ucb, epsilon_greedy
│   ├── static.py        fixed, round_robin, random, callable
│   ├── acrouter.py      ACRouter adapter (memory + orchestrator LLM)
│   ├── routellm.py      RouteLLM adapter
│   ├── task_types.py    OnlineTaskTyper (default), MetadataTaskTyper, SingleTaskType
│   ├── adaptive.py      TaskAdaptive: one policy state per task type, cold start
│   ├── features.py      BiasFeatures, HashingFeatures, EmbeddingFeatures, TaskTypeFeatures
│   ├── reward.py        Reward (Eq. 3)
│   └── router.py        Router: lookup table + task types + selector + feedback loop
├── verification/
│   ├── twolevel.py      TwoLevelVerifier: RuntimeRule (level 1), GradedLLMJudge (level 2)
│   ├── base.py          Verifier; Reported / Callable / Command / HTTP / LLMJudge
│   ├── embeddings.py    HashingEmbedder, SentenceTransformerEmbedder, OpenAIEmbedder
│   ├── selector.py      choosing among task-specific verifiers: Prototype / Rule / Fixed
│   └── feedback.py      FeedbackLoop (delayed feedback)
├── scheduling/
│   ├── ledger.py        ReservationLedger (per backend)
│   ├── admission.py     AdmissionGate (async FIFO)
│   ├── dispatch.py      DispatchPolicy (Eq. 4)
│   ├── capacity.py      StaticCapacity, VLLMCapacity, SGLangCapacity
│   └── disc.py          DISC facade
├── server/
│   ├── app.py           FastAPI routes
│   ├── proxy.py         forwarding, SSE usage and response-text extraction
│   └── ui/index.html    dashboard
├── integrations/        thunderagent.py, fastapi.py (DISCMiddleware), litellm.py, semantic_router.py
└── sim.py               synthetic workload
```

## Design rules

* **Two pieces, no cross-imports.** `scheduling` imports nothing from `routing` or
  `verification`; the router (`routing` + `verification`) imports nothing from `scheduling`.
  Each can be used on its own.
* **Policies are plugins.** Model selectors and verifiers are small base classes with a registry;
  nothing else in the code knows which one is in use.
* **ORACLE is a layer, not a selector.** Task-adaptive policy learning wraps the selector you
  plug in and the two-level verifier feeds it; neither replaces the model-selection algorithm.
* **Pure logic, thin I/O.** Ledger, gate and dispatch rule are plain Python objects with injectable
  clocks; HTTP and metrics parsing live in `server/` and `capacity.py`.
* **Clients change one field.** `program_id`, plus an optional `program_done`. The proxy collects
  what the verifier needs from the requests it forwards.
* **Bad input fails early and loudly.** Malformed requests get a 400 before anything is bound; a
  verifier that raises or returns NaN is a failed verification and never reaches the selector;
  config mistakes are a `ValueError` at load time.
