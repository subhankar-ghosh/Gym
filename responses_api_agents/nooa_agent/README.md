# NOOA Agent

The NOOA agent adapter provides typed configuration for constructing NOOA agents and invoking them through
asynchronous Python adapters that receive validated NeMo Gym Responses requests.

## Embedded CodeAct scope

Embedded CodeAct persists for the duration of one invocation. `execute_python` is not computation-only: it can
read and modify files, start processes, use the network, and change other node state. Embedded mode provides no
sandbox protection. Only injected resource methods are Gym/verifier-observable and authoritative; direct CodeAct
side effects belong to NOOA and are not reliably visible to verification or replay. The trajectory distinguishes
the outer `execute_python` call from nested resource calls. A sandboxed or remote executor is a future integration;
sandboxed execution is not implemented here.

## Token capture (RL)

When the model path captures tokens (`/training-token-capture/` in the URL), every policy request is append-only:
it equals the previous request plus the exact reply plus new items. NeMo RL needs this to train a rollout as one token
chain.

- NOOA rebuilds its messages each call and moves `<context>` blocks to the end. The old block stays where it was sent;
  a changed block is appended.
- A request that extends no earlier call (edited history, changed instructions or tools, a nested NOOA method) starts a
  fragment root: it carries the `x-nemo-gym-capture-fragment-root` header with the reason, and the model server starts a
  new chain instead of poisoning the rollout. Each one is an observation gap `capture_fragment_root`.
- A full context ends the episode (`context_full`); NOOA does not archive history and retry.
- Model server config: `responses_api_models/vllm_model/configs/vllm_model_nooa_rl.yaml`.

## Window-level RL

Set `window_rl: true` to cut each episode into windows. A window is the policy calls between two changes of the
task's submission file. Its reward is the change in file value (no credit = -0.2, credit = min(q, 3.0)), so an
episode's window rewards add up to value(final file) - value(start file). The start file is the one present before
the first policy call (NOOA's copy of the sample submission; no file = -0.2). It is graded once and closes no window.

- Before each policy call, the agent asks the resources server for `/submission_hash`. When the hash changed, it calls
  `/grade_submission` and closes a window. Scores never reach the policy.
- `/run` is a long poll. Send `episode_id` and `after` (default 0). The first call starts the episode in the
  background. Each call returns window `after + 1` as a normal rollout result, with `reward`, `terminal_response_id`
  (the window's last policy call) and `ng_window`. Sending the same `after` again returns the same window.
- The last window has `ng_window.final: true`. It is graded on every end: normal return (`completed`), `run_timeout`,
  `link_end`, `policy_budget_exceeded`, `context_full` (model server 400) and agent errors. These ends carry
  `nooa_termination_reason` and no failure class. Infrastructure errors mask the window (`ng_window.masked: true`).
- The final tail (calls after the last file change) is masked when the file changed earlier in the episode: it is
  not trained. An episode that never changed the file keeps its one window with reward 0 (trained). A cheat attempt
  in the tail still gets the cheat penalty.
- `ng_window` also has `q`, `grade_status` and `grade_reason`: the raw grade of the file that closed the window
  (null for the tail), and `capped_high` (raw q above the 3.0 cap; audit these for leakage).
- `episode_registry_dir` keeps one JSON file per episode, saved after every policy call. After a restart, finished
  windows are served from it, and an unfinished episode ends with one masked final window (`agent_restarted`). It is not
  resumed: the running NOOA call (CodeAct history and namespace) exists only in the old process.
- A poll with `after > 0` for an episode this server does not know returns 404.
- `POST /suspend_all` (before a trainer checkpoint) holds every running episode at its next policy call and returns
  once in-flight calls finished. `POST /resume_all` extends the episode timeout by the pause and continues. The open
  window stays open: same process, same file.
- `POST /end_all` (before the trainer job's last checkpoint) pauses every running episode, then ends it like a
  `run_timeout` with reason `link_end`: the file is graded and the episode's last windows are emitted (same tail rule:
  a change in the open window is graded with its reward; no change ever gives reward 0; else a masked tail). It
  returns when they are. An episode still starting is only paused.

`resources_servers/kaggle_nooa_rl` implements the two routes for Kaggle tasks.

## Sandboxed MLE episodes (`execution_mode: sandboxed`)

For Kaggle RL (`resources_servers/kaggle_nooa_rl`). Each episode runs the packaged NOOA `BenchAgent` in its own
worker process (`sandbox/worker.py`, the NOOA image's interpreter), started by `sandbox_runner.py`:

- `/seed_session` returns the episode workspace (`code/`, `submission/`, `logs/`, `data` -> staged task data).
- `sandbox/isolate_episode.sh`: private user, PID, mount and network namespaces; only this workspace and this
  task's data (read-only) are visible; `hide_paths` and the episode registry are covered; Landlock on by default.
- The only connection is the model relay (`llm_relay.py`, a Unix socket, 127.0.0.1:8000 in the sandbox). Every
  NOOA model call is made here by `GymResponsesLLM`, so budgets, windows and token capture apply. Each call has a
  timeout (`model_call_timeout_secs`) and retries; then the episode ends graded (`model_call_timeout`).
- Only the worker's own calls reach the model. Agent code can also connect to 127.0.0.1:8000, so the relay
  needs a per-episode token. The runner writes it to the worker's stdin; it is never in an environment,
  command line or file. In the sandbox the worker drops all capabilities and becomes non-dumpable
  (`sandbox/relay_secret.py`), so its child processes (shell commands, scripts) cannot read its memory or
  `/proc` files. Refused requests never reach the model, so they are never trained on. No token or another
  path: recorded (gap `relay_call_denied`), no penalty. Wrong token: gap `relay_call_forged`, and the open
  window gets the cheat penalty (later windows masked).
- Resume state: with `episode_registry_dir`, the relay saves after every call the policy-call count,
  `GymResponsesLLM`'s append-only history and its stored replies to `<registry>/relay/<episode>.json`
  (hidden from every sandbox). A relay started on the same file continues the token chain: the
  restarted worker's echoed turns are matched by fingerprint, so its first call extends the last saved
  call exactly. Not done yet: the server still ends an episode it finds unfinished at startup
  (`agent_restarted`); restarting it from this state is the trainer-side resume (plan step 11).
- One strict chain per episode (RL mode, `gym_llm.StrictChain`). NOOA runs its Python cells inside the worker
  (NOOA calls its restrictions a guardrail, not a boundary), so a cell can read the token or call the
  worker's LLM client. Such calls are served but not trained (gap `relay_call_offchain`, no penalty):
  - A turn is: the previous request, its exact reply, then that reply's tool output. Calls that extend the
    last committed call with its output are candidates of the open turn. The candidate that NOOA's next call
    continues is trained; the turn's other calls are not. A copy of NOOA's exact next request is therefore
    dropped, because NOOA continues its own reply.
  - Other calls (a new conversation, an edited history, a call without the tool output) are not trained.
    NOOA's own fragment roots are sent as before. A changed instructions or tools block on a turn stays on
    the chain; a nested method's new conversation is served but not trained.
  - A turn still undecided at the episode end (2+ calls) trains none of them.
  - Each window lists its trained calls in `ng_window.call_ids`; the trainer must train only those.
  - Residual risk: a cell that fakes two turns in a row (a copy of NOOA's next call, then a call continuing
    the copy with a made-up tool output) gets the copy committed before NOOA's call arrives. Once NOOA
    continues its own call, the chain switches back, but the copy stays trained (one call per attempt;
    each costs policy budget). A cell that also edits NOOA's own message history so NOOA continues the
    cell's call cannot be told apart from NOOA. Closing this fully needs NOOA to run cells out of process.
- `leak_preflight.py` runs in the sandbox before the first model call; a failure ends the episode masked.
  It checks the own run root (siblings hidden), the data dir and GPU queue as allowed, and denies the hide
  paths, the resources server's private bank (seed `hide_paths`), `/proc/1/{root,environ}` and the
  worker's own `/proc/<pid>/environ`.
- The worker and its cells start in the episode workspace (relative paths such as `code/solution.py` work).
  NOOA's prompt names `/home/validate_submission.sh`; in the sandbox that path runs this sandbox's validator
  (bound over the image's script read-only), since the image's script needs a grading server.
- `gpu_queue_dir` enables `self.gpu.run` (GPU worker queue). Before the sandbox starts, `isolate_episode.sh`
  writes the episode's data dir to `<queue>/data_dirs/<key>` (outside the sandbox's queue view), so the GPU
  worker pool can show a gpu.run job only that dir. After each turn the worker saves a NOOA snapshot
  (`logs/nooa-agent-state.sqlite3`), `turns_completed` and the submission history.
- `cpu_pinning` gives each episode its own `cpus_per_episode` CPUs (taskset; `reserved_cpus` are left to
  the node's servers). Slots are held through lock files in `lock_dir` (node-local), so a crash frees them.
  Thread caps (`OMP_NUM_THREADS` etc.) go in `extra_env`.
- The policy model server needs `chat_template_kwargs: {truncate_history_thinking: false}`.
- `opensandbox` (default off): `self.shell` runs in the episode's own OpenSandbox sandbox. Python cells, the
  relay, `self.gpu` and grading stay on the node. One broker per node (`sandbox/osb/broker.py`, holds the
  key) serves the worker on `opensandbox.socket` (bound into the jail) and this server on
  `control_socket`. The broker:
  - verifies TLS (`NOOA_SANDBOX_CA_FILE` pins the server's self-signed certificate);
  - sets deny-all egress;
  - uploads only the staged public data and the validator;
  - makes `/mnt` (with the shared S3 mount) and `/opt/opensandbox` root-only before any agent command;
  - refuses the sandbox unless a preflight proves the bucket unreachable;
  - runs agent commands as uid 1000 with no new privileges, tmpfs masks and Landlock.

  Broker events act on windows. `s3_tripwire` gives the open window the cheat penalty and ends the episode.
  `sandbox_lost` masks the open window. `sandbox_fatal` and `s3_preflight_failed` mask the open window and
  end the episode as infrastructure. After the worker stops, the runner asks the broker for a final push
  before grading. These episodes use `opensandbox.cpu_pinning` (None: unpinned) instead of `cpu_pinning`.
  Sandbox size comes from the broker: `NOOA_SANDBOX_CPU` (4) and `NOOA_SANDBOX_MEMORY_GIB` (16); thread caps
  equal the CPUs.

Vendored from the mlebench-nemo00agents repo (keep in sync): `leak_preflight.py`, `landlock_exec.py`,
`net_bridge.py` (scripts/nooa-rl); `task_timing.py` (scripts/nooa-kaggle-split); `workspace_prompt.py`, `validation_prompt.py`, `split_prompt.py`,
`instructions.txt`, `vendor/scripts/shared/*`. Ported with marked changes: `remote_gpu_shell.py`, `queue_protocol.py` (scripts/nooa-kaggle-split;
`queue_wait`: a GPU job's run time counts from its start), `isolate_episode.sh`
(isolate_task.sh), `validate_submission.sh`, `worker.py` (split_worker_adapter.py). Gym only:
`relay_secret.py`. `sandbox/osb/`: A2 `sandbox_lifecycle.py`, `sandbox_shell.py`, `sandbox_sync.py`
(branch a2-opensandbox, scripts/nooa-kaggle-split), `s3_tripwire.py`, `osb_client.py` and `broker.py`
(scripts/nooa-rl/opensandbox), with marked changes.

Opt-in test of the real worker: `NOOA_TEST_WORKER_PYTHON=<python with nooa, nooa_bench, nooa_cli>` (needs user
namespaces and Landlock; keep pytest's basetemp outside /tmp).
