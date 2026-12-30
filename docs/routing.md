# Routing

## `Router`

```python
from oracle import Router
router = Router(models, selector="linucb", selector_kwargs={}, verifier=None, verifiers={}, verifier_selector=None,
                features=None, reward=None, max_verify_concurrency=8,
                task_adaptive=None, task_typer=None, cold_start=3)
```

| Method | What it does |
|---|---|
| `bind(program_id, prompt, metadata=None, model=None)` | create the program's row: task type, verifier, then the choice of that type's policy state (or the given `model`) |
| `lookup(program_id)` | the row, or `None` |
| `complete(program_id, outcome)` | remove the row, verify in the background, update the policy state of the program's task type; returns the asyncio task (needs a running event loop) |
| `complete_sync(...)` | same, blocking (for scripts without an event loop) |
| `release(program_id)` | drop without feedback |
| `context(...)`, `propose(ctx)` / `apropose(ctx)`, `estimates(ctx)` | the pieces `bind` is made of (used by `Oracle`) |
| `state()` | JSON for the dashboard |

`models` is an ordered list, strongest (most expensive) first. Several built-ins use that order
for tie-breaks and fallbacks.

## Task-adaptive policy learning

Different kinds of task reward model spending differently. On one kind the strong model buys
many points of accuracy for little money, on another it buys almost nothing. A selector that
learns a single policy over a mixed stream averages these cases. ORACLE therefore keeps one
*policy state* of the selector per task type:

```
first request ─► task type t ─► policy state π_t picks the model m ─► binding ID -> (t, m)
program ends  ─► slot released ─► verifier scores the run ─► reward updates π_t only
```

This is a layer around the selector, not a selector. It works with the bandit, ACRouter or your
own class, and `Router` applies it to every selector that learns (`ModelSelector.learns`).
`Router(..., task_adaptive=False)`, `router.task_adaptive: false` or `oracle serve --task-blind`
gives the plain selector with one policy state.

### Task types

A `TaskTyper` assigns the type at the first request (`assign(ctx) -> str`):

| class | `task_types:` | type comes from |
|---|---|---|
| `PrototypeTaskTyper(exemplars, embedder=None, min_sim=None)` | `prototypes` (default when exemplars are given) | the nearest prototype: the paper's rule |
| `OnlineTaskTyper(embedder=None, tau=0.0)` | `online` (default without exemplars) | the embedding of the request, grouped online without labels |
| `MetadataTaskTyper(key="task_type")` | `metadata` | `program_metadata[key]`, when the harness knows the task family |
| `SingleTaskType()` | `single` | one type for everything (task-blind) |
| `CallableTaskTyper(fn)` | | your function `fn(ctx) -> str` |

`PrototypeTaskTyper` is nearest-prototype classification. You give a few example requests per
task type. The prototype `μ_t` of a type is the mean embedding of its examples, and a program
whose first request embeds to `e` gets the type `argmax_t sim(e, μ_t)` (cosine similarity).
Nothing is trained, and `add_task_type(name, exemplars)` adds a type at any time.

```python
router = Router(models, task_typer={"sql": [...], "code": [...], "terminal": [...]})    # {task type: [example request, ...]}
```

```yaml
router:
  task_type_exemplars: examples/configs/task_exemplars.yaml    # a JSON / YAML file, or the mapping inline
  task_type_min_sim: null                                      # below this similarity the type is "unknown"
  embedder: st:BAAI/bge-m3                                     # the paper's embedder
```

or `oracle serve ... --task-exemplars exemplars.yaml`. A misclassified program sends its feedback
to the wrong policy state, so check the classifier on requests you hold out. On the paper's pool
(SWE-bench Verified, Terminal-Bench 2.0, BIRD; `BAAI/bge-m3`) five examples per type classify
96% of held-out tasks correctly and ten classify 98%.

`OnlineTaskTyper` needs no examples. It uses leader clustering on mean-centred embeddings. It keeps the running mean
of all requests and one centroid per type. A new request joins the type whose centred centroid
is most similar to the centred request, if that cosine similarity is at least `tau`; otherwise
it founds a new type. Centring removes what all requests share, so the types follow what
distinguishes them. `tau = 0` is the default; a higher value gives more, narrower types.

The embedder decides how good the types are. The default `HashingEmbedder` has no dependencies
and separates requests with different vocabularies. `SentenceTransformerEmbedder("BAAI/bge-m3")`
(`embedder: st:BAAI/bge-m3`) or `OpenAIEmbedder(url, model)` separates by meaning.

Two things to know before relying on the types:

* Online types are groups of similar requests, not task families. Two kinds of task that read
  alike (two families of coding tasks, say) can share types. That costs little when the same
  model is right for both, and it is the reason to give exemplars, or `metadata` types, when
  you do know the families.
* More types mean less data per policy state. On a stream with one kind of task the layer has
  nothing to adapt to and only splits the feedback; use `task_adaptive: false` there.

If you pass a `verifier_selector` and no `task_typer`, its classes are the task types (see
[verification](verification.md)).

### Cold start

A new policy state first tries every model `cold_start` times (default 3; least tried first,
ties to the cheapest) before the selector decides. Without it a greedy or optimistic policy can
settle on the cheap model for a type and never observe the expensive one there. Tries are
counted at dispatch, so programs that arrive together spread over the models instead of all
waiting for the first verdict.

### `TaskAdaptive`

`Router` builds the layer for you. To use it directly:

```python
from oracle.routing import TaskAdaptive, LinUCB
sel = TaskAdaptive("linucb", models, cold_start=3, dim=1, alpha_ucb=0.6)   # by name + constructor arguments
sel = TaskAdaptive(LinUCB(models, dim=1))                                  # or wrap an unused instance
sel.states          # {task type: that type's own selector}
sel.tries           # {task type: dispatch count per model}
```

Each state is a copy made by `selector.fresh()` (a deep copy by default). Override `fresh()` to
share a heavy read-only member between the copies; `ACRouterSelector` does so for its embedder,
so each task type gets its own memory and one embedding model serves them all.

## Model selectors (the pluggable router backend)

A selector implements `oracle.routing.ModelSelector`:

```python
class ModelSelector:
    def select(self, ctx: RoutingContext) -> str: ...                   # required
    def update(self, ctx: RoutingContext, model: str, reward: float): ...  # required
    def estimate(self, ctx, model) -> float | None: ...                 # optional, lets DISC price a diversion
    async def aselect(self, ctx) -> str: ...                            # optional, for selectors that do I/O
    def state(self) -> dict: ...                                        # optional, dashboard
    def fresh(self) -> "ModelSelector": ...                             # optional, the copy made per task type
    learns = True                                                       # False: a policy that feedback never changes
```

`select` must return one of `self.models` (the router raises `ValueError` otherwise). A selector that
calls a service should override `aselect` with the async version of that call: `Oracle` and the
server use `aselect`, so the event loop is not blocked while the service answers (`ACRouterSelector`
does this for its orchestrator LLM); `select` stays for synchronous callers such as `Router.bind`.

`RoutingContext` carries `program_id`, `prompt` (the initial request), `features` (a vector),
`task_type` (assigned by the task typer) and `metadata` (whatever the client sent in
`program_metadata`).

A selector does not have to handle task types: the router gives each type its own copy. Set
`learns = False` on a policy that feedback never changes (a fixed rule, a pre-trained
classifier). It then stays a single state with no cold start.

Built-ins:

| name | class | learns (one state per task type) | context within a state | notes |
|---|---|---|---|---|
| `linucb` | `LinUCB` | yes | feature vector | default; `alpha_ucb` width, `lam` ridge, `dim` |
| `lints` | `LinTS` | yes | feature vector | Thompson sampling, `v` |
| `ucb` | `TypeUCB` | yes | - | UCB1; `delta`, `prior` |
| `epsilon_greedy` | `EpsilonGreedy` | yes | - | `epsilon` |
| `acrouter` | `ACRouterSelector` | yes (memory) | prompt embedding | neighbours `k`, `min_sim`, optional `orchestrator_url` for the LLM step, `explore` |
| `routellm` | `RouteLLMSelector` | no | prompt | `router` (mf, bert, ...), `threshold`; needs `routellm` |
| `llm` | `LLMSelector` | no | prompt | an LLM picks the model: `url`, `model`, `descriptions`, `objective`; one call per program, no feedback in its prompt |
| `gate` | `SelectorGate` | yes | the advisor's pick or score | learns around a frozen `advisor` selector (see below); `mode`, `alpha_ucb` |
| `fixed` | `Fixed` | no | - | `model` |
| `round_robin`, `random` | | no | - | `random` takes `weights` |
| `callable` | `CallableSelector` | no (its state lives in your functions) | - | wrap `select_fn`, `update_fn`, `estimate_fn` |

```python
oracle selectors            # prints this list with one-line docs
```

### A frozen selector as the advisor (LLM selectors)

Some selectors cannot hold feedback. An LLM that picks the model has no state but its prompt, and
outcomes written into a prompt are advice it may ignore. A pre-trained classifier has no feedback
input at all. `Router` leaves such selectors (`learns = False`) as a single state, so task-adaptive
policy learning does not reach them.

`SelectorGate` closes that gap without touching the selector. The frozen selector becomes the
*advisor*: it is asked once per program and never receives feedback. The gate makes the final
choice from the delayed rewards, so it decides under the cost weight of the reward. The gate
learns, so the router keeps one gate per task type through the usual task-adaptive path.

```python
from oracle import Router, SelectorGate, LLMSelector

llm = LLMSelector(models, url="http://localhost:8004/v1", model="selector-llm",
                  descriptions={"qwen3.6-27b": "27B, $0.32 / $3.20 per 1M tokens"}, objective="maximise score minus 0.1 x cost_usd.")
router = Router(models, selector=SelectorGate(models, advisor=llm), task_typer=exemplars, verifier=verifier)
```

In YAML: `selector: gate` with `selector_kwargs: {advisor: llm, url: ..., model: ...}`, see
`examples/configs/llm_selector.yaml`. Any selector can be the advisor (`routellm`, `callable`, your own).

| `mode` | what the gate learns per task type |
|---|---|
| `context` (default) | one reward model per candidate model with the advisor's output as context: its pick, or its scores when it reports them in `ctx.metadata["advisor_scores"]` (`LLMSelector` does, from the log-probabilities of the answer). Every outcome updates the estimate for the advice it was observed under. |
| `choices` | a bandit over `follow` and `force <model>`. An outcome is credited only to the choice that was played. |

`router.state()` shows, per task type, the gate's `follow_rate` (share of decisions that ran the
advisor's pick), what it currently does for each pick (`learned`) and a one-word `behaviour`:
follows the advisor, forces a model, or mixed.

**What a replay showed, so that you know what to expect.** We replayed stored outcomes of the
paper's pool (SWE-bench Verified, Terminal-Bench 2.0, BIRD; Qwen3.6-27B and Qwen3.5-9B; held-out
tasks) under four stored LLM selectors (Qwen3.5-4B and 9B, two prompts each), in context mode:

* One gate per task type beat one shared gate by 4.5 to 8.3 points of accuracy at matched cost.
* It matched or exceeded the LLM used alone: by 9.5 and 12.3 points for the 9B selectors, and by
  5.1 and 6.6 points for the 4B selectors, where the lower end of the 95% interval is at -1.3 and +0.4.
* It did **not** beat a per-type bandit that never sees the LLM (0.0 to +0.9 points, every interval
  spanning zero), and the gate agreed with the LLM's pick about as often as that blind bandit does
  by coincidence. The gain came from the per-type state. Those LLM picks added nothing: within a
  benchmark they predicted "the large model succeeds where the small one fails" at AUROC 0.50 to
  0.61, and they barely moved with the cost weight.
* With synthetic selectors of controlled quality (AUROC 0.5 to 0.9) the gate's agreement with the
  selector and its accuracy rose with the selector's quality. Up to AUROC 0.8 it stayed within noise
  of the better of "the selector alone" and "the per-type bandit"; at 0.9 it trailed the selector
  alone by about 2 points, the price of learning per type from few tasks.

So the gate protects a deployment from a weak selector and uses a strong one in part. It does not
make a weak LLM selector useful. The score path of `LLMSelector` has been tested against a mock
endpoint only.

### Writing your own

```python
from oracle import ModelSelector, register_selector

@register_selector("my_router")
class MyRouter(ModelSelector):
    def __init__(self, models, threshold=0.5):
        super().__init__(models)
        self.threshold = threshold
    def select(self, ctx):
        return self.models[0] if score(ctx.prompt) > self.threshold else self.models[-1]
    def update(self, ctx, model, reward):
        ...
```

Then `selector: my_router` + `selector_kwargs: {threshold: 0.7}` in the YAML, or
`make_selector("my_router", models, threshold=0.7)`. To ship it in a package, add

```toml
[project.entry-points."oracle.selectors"]
my_router = "my_pkg.routing:MyRouter"
```

`CallableSelector(models, select_fn, update_fn=None)` wraps a function when subclassing is too much.
Its state lives in your functions, so the router cannot copy it per task type; subclass
`ModelSelector` for that.

### Wrapping an external router service

Make `select` call it (HTTP, gRPC, a local model) and map its answer to one of `self.models`.
`ACRouterSelector` is an example: it calls an OpenAI-compatible orchestrator endpoint and falls
back to its memory rule on failure.

## Features

Contextual selectors read `ctx.features`, produced by a `FeatureExtractor` (`__call__(prompt, metadata) -> np.ndarray`, with a `dim`):

* `BiasFeatures()`: a constant (dimension 1). The default under task-adaptive learning: the task
  type is the context, and each policy state estimates one value per model.
* `HashingFeatures(dim=64)`: hashed bag of words + length + bias. The default for a task-blind router. No dependencies.
* `EmbeddingFeatures(embedder, dim=None)`: any embedder from `oracle.verification` (sentence-transformers, an `/v1/embeddings` endpoint), optionally random-projected to `dim`.
* `TaskTypeFeatures(task_types)`: one-hot of the task type over a known list, for a task-blind contextual learner.
* `ConcatFeatures(a, b, ...)`.

`Router` passes `dim` to `linucb`/`lints` automatically. Passing `features=` gives every policy
state a context of its own on top of the task type.

## Reward

`Reward(alpha=0.0, cost_ref=1.0)` implements

```
r = (1 - alpha) * score - alpha * min(cost / cost_ref, 1)
```

`score` comes from the verifier, `cost` from the proxy (prices per token in the model config) or
from the outcome you post. `alpha = 0` learns on accuracy alone.

Task-adaptive learning needs something to adapt to. If one model is the most accurate on every
task type and `alpha = 0`, every policy state learns the same answer and the layer changes
nothing. Its effect shows when the reward weighs cost (`alpha > 0`), because what the strong
model's extra cost buys differs between task types, or when different models are best on
different types.
