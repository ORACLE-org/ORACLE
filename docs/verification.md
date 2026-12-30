# Verification

A verifier scores a *finished* program in [0, 1]. ORACLE runs it after the program's slot is
released, so verification never delays the next program. The score becomes the reward that the
model selector learns from.

## The two-level verifier

A benchmark's checker exists only for that benchmark. To learn on any stream of agentic tasks,
ORACLE scores runs with a verifier that does not need to know what kind of task it is looking at:

| level | class | what it does | cost |
|---|---|---|---|
| 1 | `RuntimeRule` | a run that hit its time or step limit, or ended without an output, has failed: score 0 | free |
| 2 | `GradedLLMJudge` | every other run is rated by an LLM judge from 0 to 9, scaled to [0, 1] | one judge call |

```python
from oracle import Router, TwoLevelVerifier

verifier = TwoLevelVerifier.with_llm_judge("http://localhost:8003/v1", "judge", time_limit_s=900)
router = Router(models, verifier=verifier)
```

In YAML:

```yaml
verification:
  verifiers:
    - name: two_level
      type: two_level
      options: {url: http://localhost:8003/v1, model: judge, time_limit_s: 900}
```

or `oracle serve ... --judge judge=http://localhost:8003/v1 --time-limit 900`.

The two-level verifier is not on by default: it runs once a judge is configured in one of these
three ways. Without any verifier the router learns only from the scores the harness reports
(`program_success`, `success`), and a program that ends without a score is not learned from.

The paper's judge is Devstral-Small-2-24B, served under the name `judge`:

```bash
vllm serve mistralai/Devstral-Small-2-24B-Instruct-2512 --served-model-name judge --port 8003 \
           --tokenizer_mode mistral --config_format mistral --load_format mistral
```

### Level 1: the runtime rule

`RuntimeRule(time_limit_s=None, max_steps=None, fail_statuses=..., require_output=True)` rejects
a run when

* `payload["timed_out"]` is true, or `payload["status"]` is one of `timeout`, `timed_out`,
  `time_limit`, `step_limit`, `max_steps`, `too_many_errors`;
* `time_limit_s` is set and the run's `wall_time_s` reached it (the router fills `wall_time_s`
  from the program's admission and completion times);
* `max_steps` is set and `payload["steps"]` reached it;
* there is no final output (`final`, `answer`, `output`, `patch` or `submission` in the payload).

These runs get score 0 and the judge is not called. Set `time_limit_s` to your harness's
execution budget; without it the rule only sees limits the harness reports.

### Level 2: the graded judge

`GradedLLMJudge(url, model, ...)` works with any OpenAI-compatible endpoint. The judge sees five
things: the instructions the agent ran under, the user's request, a record of the work, the
final output, and how the run ended. It is asked how likely it is that the task was fully and
correctly completed, as one digit from 0 to 9.

* **The score is graded.** When the endpoint returns token log-probabilities, the score is the
  expected digit over them divided by 9, which keeps the judge's uncertainty. Otherwise it is
  the digit the judge wrote divided by 9.
* **The answer slot is pinned.** The first request ends with an assistant prefix (`Score:`) and
  switches model "thinking" off, which vLLM supports. An endpoint that rejects an option is
  retried without it, one option at a time: the thinking switch first, then the prefix, then
  the log-probabilities. The judge remembers what worked (`describe()["mode"]`).
* **Long runs are fitted.** The record keeps the first steps and as many of the last steps as
  fit (`caps`), and it is cut further when the judge reports that its context is exceeded.
* **A failed judge is not a zero.** If the endpoint keeps failing or the reply holds no rating,
  the verification counts as failed (`feedback.failed`) and the selector is not updated.

Pick a judge from a different model family than the agents it judges where you can, so that it
does not grade its own kind of mistakes.

### What the verifier reads

Evidence comes from `ProgramOutcome.payload`:

| key | meaning |
|---|---|
| `request` | the user's request; filled from the program's first request |
| `system` | the instructions the agent ran under |
| `trajectory` | the record of the work: a string, or a list of chat messages (`role`, `content`, `tool_calls`) |
| `final` | the final output (`answer`, `output`, `patch`, `submission` are read too) |
| `status`, `timed_out`, `steps` | how the run ended, for the rule and the judge |
| `extra` | optional `{title: text}` sections shown to the judge (a final database state, a diff) |

<a id="evidence"></a>
Behind `oracle serve` you do not assemble any of this. The proxy keeps the transcript of each
program's latest request and the text of the response to that request, and hands them to the
verifier as `trajectory` and `final` (`server.capture_evidence`, on by default). Anything your
harness puts in `program_payload` takes precedence.

The two always belong to the same request. A request that gets no output (an empty reply, a
backend error, a stream that breaks off) leaves no `final` behind, so the verifier never grades
the output of an earlier turn in its place. What happens then:

* The backend answers the program's last request with a reply that has no output: the run has no
  final output, the rule scores it 0 and the judge is not called.
* The backend fails the program's last request (error status, broken stream): the program is
  released without feedback. A transport failure is not a verdict on the model. If that request
  carried `program_success` or `program_payload`, the program is verified with those.
* A program that is completed later through `/programs/{id}/complete` should send its own
  `payload.final` (or a `success`) if its last request failed.

The caller must supply the evidence itself in three cases: `server.capture_evidence: false`,
`Router` used without the proxy, and a completion after a failed last request.

With `Router` alone, pass the evidence in the outcome:

```python
router.complete(pid, ProgramOutcome(pid, cost=0.12, payload={"trajectory": messages, "final": answer}))
```

A program that reports nothing is scored 0 by the rule ("no output") and a warning is logged once.

### When the harness has its own score

`TwoLevelVerifier(..., prefer_reported=True)` (the default) uses `outcome.success` when the
harness reports one, for example from a benchmark's official checker, and falls back to rule
and judge otherwise. A reported score bypasses both levels whatever its value: `program_success: 0`
is taken as a failure without a rule check or a judge call. `prefer_reported=False` always uses
rule and judge.

`verifier.describe()` (and `feedback.verifier_details` in `/state`) reports how many programs
were scored by the harness, rejected by the rule (by reason) and judged, and the mean judge score.

## Other verifiers

```python
from oracle.verification import (ReportedVerifier, CallableVerifier, CommandVerifier,
                                 HTTPVerifier, GradedLLMJudge, LLMJudgeVerifier)
```

| class | config `type` | scores by |
|---|---|---|
| `TwoLevelVerifier(judge, rule=None)` | `two_level` | runtime rule, then a judge (above) |
| `ReportedVerifier(name, default=0.0)` | `reported` | `outcome.success` as posted by the harness |
| `CallableVerifier(name, fn)` | `python` (`target: module:function`) | your sync or async function `fn(outcome) -> float` |
| `CommandVerifier(name, command, timeout_s, parse_score)` | `command` | a shell command; exit 0 = 1.0, or the last stdout line as a float |
| `HTTPVerifier(name, url)` | `http` | `POST url` with the outcome, expects `{"score": x}` |
| `GradedLLMJudge(url, model)` | `graded_judge` | level 2 on its own, without the rule |
| `LLMJudgeVerifier(name, url, model)` | `llm_judge` | a short question-answer judge; `payload.task`, `payload.answer`, optional `payload.reference` |

`ProgramOutcome` carries `program_id`, `cost`, optional `success`, `wall_time_s` and a free-form
`payload` (the command template and HTTP verifier see it: `"docker exec {container} pytest -q"`).
Payload values usually come from the client that reported the outcome, so `CommandVerifier`
shell-quotes each one before substituting it (`quote=False` turns that off for templates whose
values you control). `Router(verifier=...)` and `Router(verifiers=...)` also accept plain
`fn(outcome) -> score` functions and wrap them.

Level 2 of the two-level verifier can be any of these: `TwoLevelVerifier(HTTPVerifier(...))`
keeps the free rule in front of your own scoring service.

Subclass `Verifier` for anything else: one `async verify(outcome) -> float`.

## Task-specific verifiers, chosen per program

When every kind of task has its own checker (a test suite for code, a state check for a
booking), a `VerifierSelector` picks one at the program's first request:
`select(ctx) -> (class, verifier_name)`.

* `PrototypeVerifierSelector(exemplars, verifier_of=None, embedder=None, min_sim=-1, default=None)`:
  `exemplars = {"swe": [...requests...], "booking": [...]}`; each class's prototype is the mean
  embedding of its examples and the nearest prototype wins. `add_task_type(name, exemplars, verifier)`
  extends it at runtime. In YAML: two or more verifiers with `exemplars`.
* `RuleVerifierSelector(fn, mapping)`: the harness tells you (`program_metadata: {task_type: swe}`).
  In YAML: `verification.metadata_key: task_type`.
* `FixedVerifierSelector(name)`: one verifier for everything (the default: the first verifier).

The class the selector finds is also the program's task type for task-adaptive policy learning,
unless you give the router a `task_typer` (`router.task_types: online` in YAML).
See `examples/configs/task_specific_verifiers.yaml`.

## Delayed feedback

`FeedbackLoop` (owned by `Router.feedback`):

1. `submit(binding, outcome)` returns immediately with an asyncio task;
2. the bound verifier runs under a concurrency limit (`max_verify_concurrency`);
3. `reward(score, cost)` is computed and `selector.update` is applied under a lock, in arrival
   order, so programs may finish and be verified in a different order from dispatch. The update
   reaches the policy state of the program's own task type, which its lookup-table row records;
4. the result is appended to `feedback.history` (dashboard: "Recent feedback") and the optional
   `on_reward(binding, score, reward)` callback fires.

A missing verifier name falls back to `outcome.success`; a verifier that raises or returns a
NaN/inf score is logged, counted in `feedback.failed`, and does not update the selector (a NaN
reward would corrupt a learner for good). `await router.feedback.drain()` waits for everything in
flight (tests, shutdown).
