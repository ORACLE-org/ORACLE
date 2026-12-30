# Configuration (`oracle.yaml`)

`${ENV_VAR}` is expanded anywhere in the file (an unset variable is left as written). Every key is
optional except `models`; an unknown key, a wrong type or a duplicate model name is a `ValueError` at load time.

```yaml
models:                      # ordered strongest -> weakest
  - name: strong             # router name; clients may put anything in "model"
    url: http://host:8001/v1 # OpenAI-compatible base URL (ends with /v1)
    served_name: Qwen/...    # what the backend expects in "model" (default: name)
    backend: gpu-a           # scheduler backend name (default: name; share one for co-located models)
    price_in: 0.3            # $ per 1M prompt tokens
    price_out: 0.9           # $ per 1M completion tokens
    capacity: auto           # auto | vllm | sglang | static
    capacity_tokens: null    # tokens: required for static; auto uses it when set, else detects vLLM/SGLang at url
    api_key: EMPTY

router:
  enabled: true              # false = scheduling only: the fixed selector (first model or force_model), nothing learns
  selector: linucb           # see docs/routing.md
  selector_kwargs: {}        # passed to the selector's __init__
  task_adaptive: true        # one policy state of the selector per task type (selectors that learn)
  task_types: auto           # prototypes | online | metadata | single | auto (prototypes if exemplars are given,
                             # else the verifiers' task types if a verifier is chosen per program, else online)
  task_type_exemplars: null  # {task type: [example request, ...]} or a JSON / YAML file (path relative to the
                             # working directory or to this config): nearest-prototype task types
  task_type_min_sim: null    # prototypes: below this similarity the type is "unknown"
  task_type_key: null        # program_metadata key for task_types: metadata (default: task_type)
  task_type_tau: 0.0         # online types: similarity needed to join a type; higher = more, narrower types
  cold_start: 3              # tries per model before a new policy state decides for itself
  embedder: null             # hashing | st:<model> | openai:<model> (+ embedder_url); default: verification.embedder
  embedder_url: null
  features: auto             # auto (bias if task-adaptive, else hashing) | bias | hashing | embedding | task_type | hashing+task_type
  feature_dim: 64
  reward_alpha: 0.0          # Eq. 3 cost weight
  reward_cost_ref: 1.0       # cost that counts as 1
  max_verify_concurrency: 8

verification:
  verifiers:                 # empty (the default): no verifier, the router learns from reported scores only
    - name: two_level        # listing a two_level verifier (or `--judge model=url`) switches the two-level verifier on
      type: two_level        # two_level | reported | command | http | graded_judge | llm_judge | python
      options:               # constructor arguments of the verifier class; for two_level:
        url: http://host:8003/v1     # the judge's OpenAI-compatible base URL
        model: judge                 # the judge's served name (the paper's judge: mistralai/Devstral-Small-2-24B-Instruct-2512)
        api_key: EMPTY
        time_limit_s: 900            # runtime rule: the execution budget of a program
        max_steps: null              # runtime rule: step budget (payload.steps)
        prefer_reported: true        # use the harness's own score when it reports one
  # --- only when a task-specific verifier is chosen per program (see docs/verification.md) ---
  # verifiers:
  #   - name: patch_tests
  #     type: command
  #     task_type: swe       # default: name
  #     exemplars: [...]     # example initial requests (needs >= 2 verifiers with exemplars)
  #     options: {...}
  embedder: hashing          # embedder for choosing among verifiers by exemplars
  embedder_url: null
  min_sim: -1.0              # below this similarity use `default`
  default: null
  metadata_key: null         # read the verifier's task type from program_metadata[<key>] instead of embeddings

scheduler:
  enabled: true
  beta: 0.5                  # 0 = admission only
  w0: 60
  rho: 0.85
  peak_prior: 20000
  prior_weight: 5
  floor: 1.0
  per_program_overhead: 0
  duration_prior_s: 30
  max_programs: 0            # >0 = plain semaphore baseline
  poll_s: 2.0                # capacity polling
  max_wait_s: 0              # liveness valve; 0 = wait forever

server:
  host: 0.0.0.0
  port: 8300
  program_id_header: X-Program-ID
  done_key: program_done
  request_timeout_s: 900
  capture_evidence: true     # keep each program's latest transcript and response for the two-level verifier
  ui: true
  log_level: info
```

Command-line flags override the file: `--models`, `--selector`, `--task-blind`, `--embedder`,
`--judge model=url`, `--time-limit`, `--no-scheduler`, `--router none`, `--beta`,
`--capacity-tokens`, `--host`, `--port`.
