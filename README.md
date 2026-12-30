<h1 align="center">ORACLE</h1>
<h3 align="center">Task-adaptive routing and concurrency-aware scheduling for AI agents</h3>

<p align="center">
  | <a href="docs/README.md"><b>Docs</b></a> | <a href="examples/"><b>Examples</b></a> | <a href="https://arxiv.org/pdf/2607.22465"><b>Paper</b></a> |
</p>

---

## About

ORACLE sits between agent clients and your inference backends. It decides, once per agentic task, which model runs it and when it is admitted to that model's GPU, then learns from how the task turned out.

ORACLE makes your existing model selector **task-adaptive**. If a larger model fixes more bugs but a smaller one handles routine shell commands just as well, ORACLE can learn to spend more on repairs and save on shell tasks.

| Component | What it does |
|---|---|
| [**Router**](docs/routing.md) | Chooses a model for each agent program and learns from its verified outcome and cost. |
| [**DISC**](docs/scheduling.md) | Reserves KV cache space and weighs shorter waits against potential quality loss. |

## Quickstart

Run the simulation from the repository root with Python 3.10 or later. No GPU, model server, or API key is required.

```bash
python -m pip install -e .
oracle demo --programs 500 --concurrency 16 --selectors linucb,epsilon_greedy
```

The demo runs both selectors on the same synthetic workload.

- **Routing** — Compare each selector’s `accuracy` and `cost` with its `+ task-adaptive` row. Check `per_model` to see which model handled more work.
- **Scheduling** — Run again with `--concurrency 32`. Check `wait_p95` for the 95th-percentile wait and `diverted` for how often DISC redirected work.

## How ORACLE handles a program

An agent might inspect a repository, edit several files, and run tests. All those calls belong to one **agent program**, with one model and one final verdict.

1. **Route.** ORACLE identifies the task type from the opening request. The selector recommends a model based on past outcomes for that type.
2. **Schedule.** DISC estimates the program’s peak KV cache use. If the preferred backend is busy, DISC can use the selector’s quality estimates to decide whether starting sooner on another backend is worth the tradeoff. Once the first call starts, the model stays fixed.
3. **Verify and learn.** DISC releases the reservation as soon as the program finishes. Verification runs asynchronously. ORACLE uses the verdict and execution cost to update the policy for that task type, crediting the model that actually ran the program.

## Keep your model selector

By default, the `TaskAdaptive` wrapper gives each task type its own policy. You can switch between LinUCB, [ACRouter](examples/configs/acrouter.yaml), and a [custom learning selector](examples/04_custom_selector.py) without changing verification or scheduling.

Already using an LLM router? [`SelectorGate`](examples/configs/llm_selector.yaml) learns when to follow or override its recommendations for each task type without retraining the router.

ORACLE can discover task types online or match requests to [examples you provide](examples/configs/task_exemplars.yaml). Pass `--task-blind` to `oracle serve` to compare against one shared policy.

## Connect an agent

Use ORACLE [in Python](examples/01_router_only.py) or as an OpenAI-compatible proxy. You can run [routing only](examples/configs/router_only.yaml), [scheduling only](examples/configs/scheduler_only.yaml), or both.

The [full proxy configuration](examples/configs/full.yaml) expects two vLLM backends and a judge. Set the endpoint URLs, model names, and token prices, then start the proxy.

```bash
python -m pip install -e ".[server]" openai
oracle serve --config examples/configs/full.yaml --port 8300
```

Point your client at `http://localhost:8300/v1` and use `model="auto"`. In the [OpenAI Python client](examples/06_openai_client.py), pass a unique `program_id` through `extra_body`. Reuse that ID for every call in the program and add `program_done=True` only on the final request.

Open `http://localhost:8300/ui` to inspect active programs, model choices, and pending verifications.

<details>
<summary>How to report or verify an outcome</summary>

If your agent already runs a checker, send `program_success` with the final request. If the score arrives later, omit `program_done` and submit the result to [`POST /programs/{id}/complete`](docs/server.md). A reported score bypasses both verification stages by default.

With a judge configured, the [two-level verifier](docs/verification.md) first rejects runs that hit configured limits or produce no output. The LLM judge then scores the remaining results for correctness.

By default, the proxy captures the latest transcript and response for verification. To disable capture, set `server.capture_evidence: false` and supply your own evidence or score.

</details>

## Results

The [ORACLE paper](https://arxiv.org/abs/2607.22465v5) reports the following results with Qwen3.6-27B (FP8) and Qwen3.5-9B.

**Routing at matched accuracy.** Across 267 tasks from SWE-bench Verified, BIRD Mini-Dev, and Terminal-Bench 2.0, both selectors reduced cost at about 41.2% held-out accuracy.

| Selector | Shared policy | Task-adaptive | Cost reduction per task |
|---|---:|---:|---:|
| LinUCB | 1.80¢ | 1.45¢ | **19%** |
| ACRouter | 1.68¢ | 1.47¢ | **13%** |

**Scheduling under load.** With 64 concurrent SWE-bench Verified programs, agents resolved **about 135 tasks per hour** when DISC could redirect work, up from **100** with admission control alone. Throughput rose from 163 to 259 programs per hour, while the solve rate fell from 61.4% to 52.1%.

<details>
<summary>Citation</summary>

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

</details>

[Integrations](docs/integrations.md) · [Configuration](docs/configuration.md) · [MIT License](LICENSE)
