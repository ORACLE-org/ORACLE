# ORACLE

**Task-adaptive routing and concurrency-aware scheduling for AI agents**

[Quickstart](#quickstart) · [Routing](#model-selectors) · [Scheduling](#scheduling-with-disc) · [Serving](#serving) · [Results](#evaluation) · [Docs](docs/README.md) · [Examples](examples/) · [Paper](https://arxiv.org/abs/2607.22465v5)

ORACLE decides **which model should run each agent program and when it should start**.

Suppose the model that fixes the most bugs is busy. For a difficult repair, waiting may be worth it. For a routine shell task, another model may do just as well and start immediately.

- **Routing** — Keep your model selector. ORACLE learns from verified outcomes and execution costs separately for each task type.
- **Scheduling** — DISC reserves KV cache space for each program. Before the first call, it weighs the benefit of starting sooner on another backend against the expected loss in quality.

Use either component on its own or run them together. The **agent program** is the common unit of routing, scheduling, and verification. All calls in a program use the admitted model, and the final verdict informs future decisions.

## Quickstart

The synthetic demo needs Python 3.10 or newer and runs without GPUs, model servers, or API keys. Run these commands from the root of an [ORACLE](https://github.com/ORACLE-org/ORACLE) v0.2 checkout.

```bash
python -m pip install -e .
oracle demo --programs 500 --concurrency 16 --selectors linucb,epsilon_greedy
```

This runs the router and DISC together on the same simulated workload for each selector.

- For **routing**, compare each selector’s row with its `+ task-adaptive` row. Look at `accuracy` and `cost` together, then check `per_model` to see how the choices changed.
- For **scheduling**, inspect `wait_p95` and `diverted`. Repeat with `--concurrency 32` to see how admission changes under more load.

Add `--no-scheduler` to isolate routing. The demo illustrates how the system works. The [paper results](#evaluation) come from separate evaluations.

To inspect the task types ORACLE discovers and how often it tries each model, run the [routing example](examples/01_router_only.py).

```bash
python examples/01_router_only.py
```

## Model selectors

The selector chooses **which model to use**. ORACLE’s `TaskAdaptive` wrapper determines **which history it learns from**. You can change selectors without rewriting task classification, verification, or scheduling.

| What you already use | How to use it with ORACLE |
|---|---|
| A bandit | Start with `linucb`, the default, or choose `ucb`, `lints`, or `epsilon_greedy`. |
| A memory-based router | Use [ACRouter](examples/configs/acrouter.yaml) to keep separate task memories. |
| An LLM router or a pretrained selector such as RouteLLM | [`SelectorGate`](examples/configs/llm_selector.yaml) learns when to follow or override its recommendation for each task type without retraining the underlying router. |
| A custom policy | Implement `select(ctx)` and `update(ctx, model, reward)` on `ModelSelector` and [register it](examples/04_custom_selector.py). |

Learning selectors use one policy state per task type by default. A fixed rule or frozen classifier used on its own keeps its existing behavior. To give a learning selector one shared policy, set `task_adaptive=False` in Python or pass `--task-blind` to `oracle serve`.

<details>
<summary>Bring your own model selector</summary>

A learning selector only needs to choose a model and update its estimates from a reward. This example picks the model with the highest mean reward after the wrapper’s initial exploration.

```python
from oracle import ModelSelector, register_selector


@register_selector("mean_reward")
class MeanReward(ModelSelector):
    def __init__(self, models):
        super().__init__(models)
        self.count = dict.fromkeys(self.models, 0)
        self.mean = dict.fromkeys(self.models, 0.0)

    def select(self, ctx):
        return max(self.models, key=self.mean.get)

    def update(self, ctx, model, reward):
        self.count[model] += 1
        self.mean[model] += (reward - self.mean[model]) / self.count[model]
```

Once the module is imported, use `selector="mean_reward"` in the Python example below. ORACLE calls `fresh()` to create an independent copy for each task type. Override it if you need to share a client while keeping learned state separate. The [routing guide](docs/routing.md) covers plugins, features, and optional reward estimates for scheduling.

</details>

### Use your own task types

Give ORACLE a few opening requests for each type of work. It matches the first request of each new program to the nearest type by comparing embeddings.

```python
from oracle import ReportedVerifier, Reward, Router

router = Router(
    ["large", "small"],
    selector="linucb",
    task_typer={
        "repair": ["Fix the failing parser test", "Patch the crash on empty input"],
        "shell": ["Rotate the server logs", "Find which process is using port 8080"],
    },
    verifier=ReportedVerifier(),
    reward=Reward(alpha=0.1, cost_ref=0.05),
)
```

To try another learning selector, change `selector="linucb"` to `selector="ucb"`. Keep the examples, verifier, and reward unchanged. Here `alpha` controls the weight given to cost, and `cost_ref` sets the reference cost at $0.05 per program.

You can also [load examples from YAML](examples/configs/task_exemplars.yaml), read the type from program metadata, or reuse verifier classes. Without examples or verifier classes, the default router discovers types online.

By default, the wrapper starts by trying each model three times per type. For low-volume workloads, start with broader groups so each policy receives enough feedback.

### Connect an agent in Python

Use the router above if your agent already has a checker. In this example, your `run_agent` function uses the assigned model for the entire program and returns a score from 0 to 1 and the total cost in dollars. Have it report failed and timed-out runs too.

```python
from oracle import ProgramOutcome


async def run_program(program_id, prompt, run_agent):
    binding = router.bind(program_id, prompt=prompt)
    score, cost = await run_agent(model=binding.model, prompt=prompt)
    outcome = ProgramOutcome(program_id=program_id, success=score, cost=cost)
    return router.complete(program_id, outcome)
```

`router.complete` schedules the feedback update. The caller can dispatch more work immediately and await the returned task later.

## Scheduling with DISC

Concurrent agents compete for the GPU memory that holds their attention keys and values (the KV cache). A short first request can grow into a long program as the agent adds tool results and conversation history.

DISC tracks the capacity reserved on each backend. It estimates each program’s peak KV cache use and admits it when the backend has enough unreserved capacity. At completion, DISC releases the reservation immediately. Verification can finish later.

When the preferred backend is busy and the selector supplies quality estimates, DISC can send a new program to another eligible backend. It does so only when the expected benefit of starting sooner outweighs the predicted quality loss. Once the program starts, its model stays fixed.

To keep every model choice and control admission only, set `scheduler.beta` to `0`. To balance waiting time and quality, tune `beta` in the [full example](examples/configs/full.yaml). See the [scheduling guide](docs/scheduling.md) for capacity sources, reservations, and dispatch settings.

## How a program runs

1. **Choose a model.** ORACLE infers the task type from the opening request and asks that type’s policy for a model.
2. **Admit the program.** DISC checks capacity and finalizes the backend before the first call. The program ID binds later calls to that choice.
3. **Verify asynchronously.** As soon as execution ends, another program can use the freed capacity while the verifier grades the result.
4. **Learn from the outcome.** The program ID connects the verdict and execution cost to the original task type and the model that actually ran the program. Verdicts can arrive out of order.

![ORACLE binds a program to a task type and model, schedules execution with DISC, and sends the verified outcome back to that type’s policy.](docs/fig_method_oracle.png)

## Serving

Choose the components you need. ORACLE runs as a Python library or an OpenAI-compatible proxy. Use `--no-scheduler` for routing alone or `--router none` for scheduling alone.

| Deployment | Python | Example configuration |
|---|---|---|
| Hosted models or an existing scheduler | `Router` | [Routing only](examples/configs/router_only.yaml) |
| Existing router with local GPU backends | `DISC` | [Scheduling only](examples/configs/scheduler_only.yaml) |
| Task-adaptive routing and GPU admission control | `Oracle(router, disc)` | [Full configuration](examples/configs/full.yaml) |

### Run the proxy

The [full example](examples/configs/full.yaml) uses two vLLM backends on ports 8001 and 8002 and a judge on port 8003. Set the URLs, served model names, token prices, and capacity sources to match your deployment. The example reads KV capacity from vLLM metrics.

<details>
<summary>Launch the three example endpoints with vLLM</summary>

Run each command in a separate process with appropriate GPU resources. The judge’s served name must match the name in the verifier configuration.

```bash
vllm serve Qwen/Qwen3.6-27B-FP8 --port 8001
vllm serve Qwen/Qwen3.5-9B --port 8002
vllm serve mistralai/Devstral-Small-2-24B-Instruct-2512 --served-model-name judge --port 8003 \
  --tokenizer_mode mistral --config_format mistral --load_format mistral
```

</details>

Once the endpoints are available, start the proxy from the repository root.

```bash
python -m pip install -e ".[server]" openai
oracle serve --config examples/configs/full.yaml --port 8300
```

Open the dashboard at `http://localhost:8300/ui` to inspect active programs, model choices, and pending verifications. In another terminal, run the [OpenAI client example](examples/06_openai_client.py).

```bash
python examples/06_openai_client.py
```

### Connect an existing client

Give each program a unique ID and reuse it on every call in that program. Set `program_done=True` only on the final request. Here the agent drafts a query and then revises it on the same backend.

```python
from uuid import uuid4

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8300/v1", api_key="EMPTY")
program_id = uuid4().hex
messages = [{"role": "user", "content": "Write a SQLite query to count orders by customer_id."}]

draft = client.chat.completions.create(
    model="auto", messages=messages, extra_body={"program_id": program_id}
)
messages.append({"role": "assistant", "content": draft.choices[0].message.content})
messages.append({"role": "user", "content": "Keep only customers with at least five orders."})
result = client.chat.completions.create(
    model="auto",
    messages=messages,
    extra_body={"program_id": program_id, "program_done": True},
)
print(result.choices[0].message.content)
```

If your harness grades the run after the last model call, omit `program_done` and send the result once to `POST /programs/{id}/complete`. See the [server API](docs/server.md) for streaming, payloads, and completion options.

### Choose how programs are verified

- **Your harness already grades the result.** Supply `program_success` on the final request or `success` on the completion endpoint. By default, a reported score bypasses both stages of the two-level verifier.
- **You need a general verifier.** Configure `--judge MODEL=URL` or a `two_level` verifier in YAML. The runtime check gives zero to programs that hit configured limits or produce no output. The LLM judge grades the remaining runs from 0 to 9. ORACLE normalizes the grade to a score between 0 and 1.
- **Different tasks have different checkers.** Use [task-specific verifiers](examples/configs/task_specific_verifiers.yaml) to run a command, call an HTTP endpoint, or invoke a Python function.

The proxy captures the latest request transcript and response by default. A configured judge may receive that evidence. To disable automatic capture, set `server.capture_evidence: false` and have your application supply the evidence or score the verifier needs. See [verification](docs/verification.md).

## Evaluation

### Routing at matched accuracy

The [ORACLE paper (Figure 4)](https://arxiv.org/abs/2607.22465v5) compares each selector with and without task-adaptive learning. At the same accuracy on held-out tasks (about 41.2%), both selectors reduced cost per task.

| Selector | Original cost per task | Task-adaptive cost per task | Cost reduction |
|---|---:|---:|---:|
| LinUCB | 1.80¢ | 1.45¢ | **19%** |
| ACRouter | 1.68¢ | 1.47¢ | **13%** |

This comparison uses Qwen3.6-27B (FP8) and Qwen3.5-9B across 267 tasks from SWE-bench Verified, BIRD Mini-Dev, and Terminal-Bench 2.0. It shows one point on each accuracy–cost curve.

<details>
<summary>How the routing evaluation worked</summary>

The evaluation used 89 tasks from each benchmark. Each selector made seven learning passes over half the tasks, then one evaluation pass over the unseen half. The study swapped the halves and averaged results over both splits and 100 stream orders. Costs use the reference token prices in Section V-A.

</details>

### Scheduling under contention

On SWE-bench Verified with 64 concurrent programs, the [paper’s DISC experiment (Figure 7a)](https://arxiv.org/abs/2607.22465v5) compared two settings on the same Qwen pair. Admission control alone processed **163 programs per hour** and resolved **61.4%** of tasks. Allowing DISC to redirect new programs at `beta=0.5` processed **259 programs per hour** and resolved **52.1%**.

Those rates imply about **100 versus 135 resolved tasks per hour**, even as the fraction solved fell. The experiment used three streams of 324 tasks on two GH200 GPUs with a 900-second deadline per task. Choose the setting that fits your throughput and quality requirements.

## Integrations

The [integration guide](docs/integrations.md) covers ThunderAgent, ASGI servers such as vLLM and SGLang, LiteLLM, and hosted APIs. For vLLM Semantic Router, `OutcomeReporter` posts verified model-fit verdicts through the existing outcomes API. The [recording converter](tools/agent_run_recordings.py) prepares SWE-bench, Terminal-Bench 2.0, and BIRD runs for replay.

Explore the [architecture](docs/architecture.md), [DISC scheduler](docs/scheduling.md), and [configuration reference](docs/configuration.md).

## Contributing

Add tests for the behavior you change and run the local checks.

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest -q
```

The [CI workflow](.github/workflows/ci.yml) also checks examples, configuration files, and the wheel build. [Open an issue](https://github.com/ORACLE-org/ORACLE/issues) for a bug report or question.

## Citation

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

[MIT](LICENSE)
