<h1 align="center">ORACLE</h1>

<h3 align="center">A concurrency-aware routing and scheduling mechanism for agentic AI.</h3>

<p align="center">
| <a href="docs/README.md"><b>Docs</b></a> | <a href="examples/"><b>Examples</b></a> | <a href="https://arxiv.org/pdf/2607.22465"><b>Paper</b></a> |
</p>

<p align="center"><a href="https://github.com/ORACLE-org/ORACLE/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ORACLE-org/ORACLE/actions/workflows/ci.yml/badge.svg"></a></p>

---

## About

ORACLE sits between agent clients and your inference backends. It decides, once per agentic
task (a *program*: many LLM requests that share a prefix), which model runs it and when it is
admitted to that model's GPU, then learns from how the task turned out.

Two pieces, use either or both:

| Piece | What it does | Use alone |
|---|---|---|
| **Router** (`oracle.routing`, `oracle.verification`) | A training-free feedback loop on top of any model *selector* and verifier: LinUCB bandit (default), ACRouter, RouteLLM, a fixed model, or your own. A lookup table binds each program to a task type and a model once, and two mechanisms build on it. **Task-adaptive policy learning**: the task type is inferred from the program's first request, and the selector keeps one policy state per type. **Delayed feedback**: when a program ends its slot is released at once; a verifier scores the run off the critical path and the reward updates the policy of that task type. The default verifier has two levels: a free runtime rule, then a graded LLM judge. | `Router(...)` |
| **DISC** (`oracle.scheduling`) | Dispatch scheduler: a KV-cache *reservation ledger* and admission gate per backend, plus a rule that moves a program to a less loaded backend only when the shorter wait is worth the accuracy. Pure Python, no serving-stack dependency. | `DISC(...)` |

`Oracle` wires router and DISC together, and `oracle serve` exposes the result as an
OpenAI-compatible proxy with a live dashboard. Clients change one thing: they send a `program_id`.

<p align="center"><img alt="ORACLE overview" src="docs/fig_method_oracle.png" width="92%"></p>

In the [paper](https://arxiv.org/abs/2607.22465), on a mixed stream of SWE-bench Verified, BIRD and
Terminal-Bench 2.0 tasks, task-adaptive policy learning raises a bandit selector's accuracy by up to
7 percentage points at matched cost. With DISC, ORACLE reaches 1.4 to 1.8 times the program
throughput of ThunderAgent on concurrent SWE-bench Verified tasks.

### How the router learns

1. **Assign a task type.** The first request of a program is embedded and matched to the nearest
   task-type *prototype*, the mean embedding of a few example requests of that type
   (`--task-exemplars`). Nothing is trained, and a new type needs only its examples. Without
   examples the router forms the types online from the requests it sees.
2. **Select a model with that type's policy.** The selector holds an independent policy state
   for every task type, so it can spend on the strong model where that pays and save where it
   does not. A selector that learns one policy for a mixed stream has to treat all tasks alike.
3. **Record the binding.** `program ID -> (task type, model)` goes into the lookup table, and
   every later request of the program reuses it.
4. **Delayed feedback.** When the program ends its slot is released at once. The verifier then
   scores the run off the critical path, and the reward updates the policy state of the program's
   own task type. Programs may finish and be verified in any order.

## Getting started

```bash
git clone https://github.com/ORACLE-org/ORACLE.git
cd ORACLE
pip install -e ".[server]"
```

Serve two models (one per GPU) behind ORACLE, with a third model as the judge:

```bash
vllm serve Qwen/Qwen3.6-27B-FP8 --port 8001
vllm serve Qwen/Qwen3.5-9B     --port 8002
vllm serve mistralai/Devstral-Small-2-24B-Instruct-2512 --served-model-name judge --port 8003 \
           --tokenizer_mode mistral --config_format mistral --load_format mistral      # the paper's judge

oracle serve --models qwen27b=http://localhost:8001/v1 qwen9b=http://localhost:8002/v1 \
             --judge judge=http://localhost:8003/v1 --time-limit 900 \
             --task-exemplars examples/configs/task_exemplars.yaml --port 8300
# dashboard: http://localhost:8300/ui
```

Point your agent at port 8300 and add a program id:

```python
client = openai.OpenAI(base_url="http://localhost:8300/v1", api_key="EMPTY")

client.chat.completions.create(model="auto", messages=messages,
                               extra_body={"program_id": task_id})          # first request binds the program
...
client.chat.completions.create(model="auto", messages=messages,
                               extra_body={"program_id": task_id, "program_done": True})   # last request releases it
```

That is all the harness has to do. The proxy keeps the program's transcript and final response,
and because a judge is configured (`--judge`), the two-level verifier scores the run after the
last request: programs that hit the time limit or returned nothing score 0 for free, and the
judge rates the rest from 0 to 9.

If your harness grades tasks itself, pass `program_success` and that score is used instead. The
outcome can also be posted later:
`POST /programs/{id}/complete {"success": 1.0, "cost": 0.12, "payload": {...}}`.
Task-specific checkers (a test command, an HTTP service, a Python function) plug in as verifiers
too, see [verification](docs/verification.md).

### What is on by default, and upgrading from v0.1

| | v0.2 behaviour | To change it |
|---|---|---|
| **Policy state** | A selector that learns keeps one policy state per task type. This is on by default. | `--task-blind` or `router.task_adaptive: false` restores one shared policy, as in v0.1. |
| **Verifier** | No verifier is on by default. Without one the router learns only from scores the harness reports (`program_success`, or `success` on `/complete`), and a program that ends without a score is not learned from. The two-level verifier is switched on by configuring a judge: `--judge MODEL=URL`, or a `two_level` verifier in the YAML. | Leave the judge out to keep learning from reported scores only. |
| **Reported scores with a judge** | `prefer_reported` is true by default: a `program_success` sent by the harness is the score, and neither the rule nor the judge runs. That includes `program_success: 0`. | `prefer_reported: false` in the verifier's options always uses rule and judge. |
| **Evidence** | The proxy keeps, per running program, the transcript of its latest request and the response to that request, and hands both to the verifier. | `server.capture_evidence: false` keeps nothing. The caller must then send the evidence in `program_payload` (`trajectory`, `final`), or a score. |

The caller must also supply the evidence, or a score, when it uses `Router` without the proxy, and
when a program is completed although its last request got no answer. If the backend fails the
last request (an error status or a stream that breaks off), the proxy releases the program without
feedback, unless that request carried `program_success` or `program_payload`: a failed call says
nothing about the model's work. More in [verification](docs/verification.md#evidence) and the
[server API](docs/server.md#evidence-for-the-verifier).

No GPUs at hand? `oracle demo` runs a synthetic workload through several selectors, each with a
single policy state and with task-adaptive policy learning.

## Pick the pieces you need

**Routing only** (hosted APIs, no KV cache to manage):

```python
from oracle import Router, ProgramOutcome, TwoLevelVerifier

router = Router(["strong", "weak"], selector="linucb",                       # task-adaptive by default
                task_typer={"sql": sql_examples, "code": code_examples},     # a few example requests per task type
                verifier=TwoLevelVerifier.with_llm_judge("http://localhost:8003/v1", "judge", time_limit_s=900))

b = router.bind("task-17", prompt=first_user_message)      # b.task_type, b.model
...                                                       # run the agent on b.model
router.complete("task-17", ProgramOutcome("task-17", cost=0.12,
                payload={"trajectory": messages, "final": answer}))        # verify + learn, async
```

Or `oracle serve --no-scheduler`, or `scheduler: {enabled: false}` in the config.

**Scheduling only** (keep your router, add admission control):

```python
from oracle import DISC, VLLMCapacity

disc = DISC({"gpu-a": VLLMCapacity("http://localhost:8001/v1"), "gpu-b": 120_000})   # capacity from /metrics, or a number
backend, _ = disc.dispatch("gpu-a", estimates=None)   # proposal in, backend out (no estimates = no diversion)
await disc.admit("task-17", backend)                   # blocks until the ledger has room
...
disc.release("task-17", peak_tokens=31_000)           # frees the reservation, learns the peak
```

Or `oracle serve --router none`, or drop DISC into an existing stack:
[ThunderAgent](docs/integrations.md#thunderagent) (`install(ta_router, disc)`),
any OpenAI-compatible ASGI server such as SGLang or vLLM ([`DISCMiddleware`](docs/integrations.md#sglang--vllm--any-asgi-server)),
or a [LiteLLM](docs/integrations.md#litellm) router. `OutcomeReporter` sends the verdict on each finished task to
[vLLM Semantic Router](docs/integrations.md#vllm-semantic-router). That router takes a category
(`good_fit` or `underpowered`), so the adapter cuts the score at a threshold for it, while ORACLE's
own learner keeps the continuous reward.

**Both**: `Oracle(router, disc)` or `oracle serve --config examples/configs/full.yaml`.

## Swap the router backend

Task-adaptive policy learning is a layer, not a selector. It wraps whichever selector you pick:

```bash
oracle serve ... --selector linucb      # bandit (default)
oracle serve ... --selector ucb         # UCB1
oracle serve ... --selector acrouter    # ACRouter: task memory + orchestrator LLM
oracle serve ... --selector routellm    # RouteLLM pre-trained router (pip install routellm)
oracle serve ... --selector fixed       # one model
oracle serve --config examples/configs/llm_selector.yaml   # an LLM picks; ORACLE learns per task type when to follow it
oracle serve ... --task-blind           # any of the above with a single policy state
```

Your own policy is a class with two methods (and an optional third that lets DISC price a diversion):

```python
from oracle import ModelSelector, register_selector

@register_selector("greedy_mean")
class GreedyMean(ModelSelector):
    def __init__(self, models):
        super().__init__(models)
        self.n, self.s = [0] * len(models), [0.0] * len(models)
    def select(self, ctx):                 # ctx.prompt, ctx.features, ctx.task_type, ctx.metadata
        return self.models[max(range(len(self.models)), key=lambda j: self.s[j] / max(self.n[j], 1))]
    def update(self, ctx, model, reward):  # delayed reward of a finished program
        j = self.index[model]; self.n[j] += 1; self.s[j] += reward
```

The router keeps one copy of it per task type, so the class never has to model task types itself.
A policy that does not learn (a fixed rule, a pre-trained classifier) sets `learns = False` and
stays a single state. `selector: greedy_mean` in the config, or `make_selector("greedy_mean", models)`.
Packages can register selectors through the `oracle.selectors` entry point.

## Repository layout

```
oracle/
├── types.py            Binding (lookup-table row), RoutingContext, ProgramOutcome
├── core.py             Oracle: router + DISC
├── config.py           oracle.yaml <-> dataclasses, object builders
├── routing/            ModelSelector + registry; bandit, static, acrouter, routellm, llm; task types; task-adaptive layer; gate over a frozen selector; reward; Router
├── verification/       two-level verifier (runtime rule + graded judge), task-specific verifiers, embedders, FeedbackLoop
├── scheduling/         ReservationLedger, AdmissionGate, DispatchPolicy, DISC, capacity sources (vLLM/SGLang)
├── server/             FastAPI proxy, SSE pass-through, dashboard (ui/index.html)
├── integrations/       thunderagent, fastapi middleware, litellm, semantic router
└── sim.py              synthetic workload for demos and tests
examples/               runnable scripts + YAML configs
docs/                   architecture, routing, verification, scheduling, server API, integrations, configuration
tests/                  pytest (no GPUs, no network)
```

## Development

```bash
pip install -e ".[dev]"
ruff check .                 # lint
pytest -q                    # unit tests (no GPUs, no network)
oracle demo                  # synthetic end-to-end run: each selector with and without task-adaptive learning
```

## Contributing

We welcome and value any contributions and collaborations. Please create a pull request.

Every pull request runs the [CI workflow](.github/workflows/ci.yml): `ruff`, the test suite on
Python 3.10 to 3.13, the offline examples and configs, and a clean wheel build. Please run
`ruff check . && pytest -q` before opening the PR and add a test with each fix or feature; bug
reports and questions are welcome as [issues](https://github.com/ORACLE-org/ORACLE/issues).

## Citation

If you use ORACLE, please cite the [paper](https://arxiv.org/pdf/2607.22465):

```bibtex
@misc{raj2026oracle,
  title         = {ORACLE: A Concurrency-Aware Routing and Scheduling Mechanism for Agentic AI},
  author        = {Ritik Raj and Souvik Kundu and Dheemanth Joshi and Tushar Krishna},
  year          = {2026},
  eprint        = {2607.22465},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.22465}
}
```

## License

MIT. See [LICENSE](LICENSE).
