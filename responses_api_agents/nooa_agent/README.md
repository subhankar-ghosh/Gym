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

## Window-level RL

Set `window_rl: true` to cut each episode into windows. A window is the policy calls between two changes of the
task's submission file. Its reward is the change in file value (no credit = -0.2, credit = min(q, 1.25)), so an
episode's window rewards add up to value(final file) + 0.2.

- Before each policy call, the agent asks the resources server for `/submission_hash`. When the hash changed, it calls
  `/grade_submission` and closes a window. Scores never reach the policy.
- `/run` is a long poll. Send `episode_id` and `after` (default 0). The first call starts the episode in the
  background. Each call returns window `after + 1` as a normal rollout result, with `reward`, `terminal_response_id`
  (the window's last policy call) and `ng_window`. Sending the same `after` again returns the same window.
- The last window has `ng_window.final: true`. It is graded on every end: normal return, `run_timeout`,
  `policy_budget_exceeded`, `context_full` (model server 400) and agent errors. These ends carry
  `nooa_termination_reason` and no failure class. Infrastructure errors mask the window (`ng_window.masked: true`).
- `episode_registry_dir` keeps one JSON file per episode, saved after every policy call. After a restart, finished
  windows are served from it, and an unfinished episode ends with one masked final window (`agent_restarted`). It is not
  resumed: the running NOOA call (CodeAct history and namespace) exists only in the old process.
- A poll with `after > 0` for an episode this server does not know returns 404.
- `POST /suspend_all` (before a trainer checkpoint) holds every running episode at its next policy call and returns
  once in-flight calls finished. `POST /resume_all` masks each window that spans the pause, re-grades the file (so the
  next window's reward starts from it), extends the episode timeout by the pause, and continues.

`resources_servers/kaggle_nooa_rl` implements the two routes for Kaggle tasks.
