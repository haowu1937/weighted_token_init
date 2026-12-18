# Git-Based Remote Runner Protocol

## 1. Objective and architecture

Implement or reuse a reliable Git-based task distribution system between an AI Controller (ChatGPT or Codex) and a remote Linux compute server. The server cannot run Codex or another LLM agent. The Controller cannot directly access the server's filesystem or shell. GitHub is the communication channel.

- **Controller:** develops code, defines tasks, pushes immutable code revisions, inspects results, diagnoses failures, and decides subsequent actions.
- **Runner:** a deterministic server-side service that periodically claims, executes, monitors, and delivers tasks. It never independently changes experiment logic or scientific decisions.
- **GitHub:** stores code, task manifests, control instructions, result PRs, and acceptance receipts.
- **Server:** provides authorized CPU/GPU resources and persistent storage for datasets, models, checkpoints, and full logs.

Reuse an existing working Runner and manifest schema. Do not reinstall or redesign the Runner for ordinary tasks. Project-specific scripts must travel with the requested code revision.

## 2. Repository and storage conventions

| Location | Purpose |
|---|---|
| Development branch | Source code, configurations, tests, and execution scripts |
| `lab-requests:jobs/<job_id>.json` | Immutable task requests |
| `lab-requests:receipts/<job_id>.json` | Controller acceptance receipts |
| `result/<job_id>` | Individual result delivery branch |
| `lab-results:results/<job_id>/` | Accepted result archives |
| Server persistent storage | Datasets, caches, embeddings, checkpoints, complete logs and large outputs |

Use an approved persistent storage root outside temporary worktrees. Give each task a unique output directory. Record artifact paths, sizes and checksums in compact result manifests. Do not upload large artifacts, credentials, confidential data, or unauthorized internal information to GitHub. A private repository is not automatically an approved destination for sensitive information.

## 3. Controller: dispatch a task

1. Implement code and configuration; perform available static checks and lightweight tests.
2. Commit and push the code to the development branch; obtain the full immutable commit SHA.
3. Create a unique task ID and publish its manifest to `lab-requests`.
4. Record the outstanding task and the criteria for accepting it.

A manifest must specify the target server, code SHA, command as an argument array (`argv`), execution environment, authorized resource requirements, timeout, inputs/dependencies, expected outputs, recovery requirements, and acceptance criteria. Include seeds and configuration identity when relevant. Corrections and extensions use new IDs and reference the original job; never silently replace a claimed request.

Illustrative schema (adapt to the existing implementation; values are not actual resource allocations):

```json
{
  "job_id": "exp-001-smoke",
  "experiment_id": "EXP-001",
  "purpose": "Validate the training pipeline",
  "target_server": "<SERVER_NAME>",
  "code_sha": "<FULL_COMMIT_SHA>",
  "environment": "<CONDA_ENV>",
  "argv": ["python", "-u", "scripts/train.py", "--max-steps", "100"],
  "resources": {"gpu_count": 1, "gpu_memory_gb": 16, "ram_gb": 16},
  "timeout_seconds": 1800,
  "dependencies": [],
  "seed": 42,
  "expected_outputs": ["metrics.json", "summary.json"],
  "acceptance_criteria": ["100 completed steps", "finite loss", "valid outputs"]
}
```

Declare input paths, checkpoint/resume rules, disk requirements and export limits using the actual schema or configuration. Discover unknown server capabilities with a small read-only task. Visible GPUs are not necessarily allocated GPUs.

## 4. Runner: periodic scanning and execution

Deploy one reusable Runner under the authorized server account. Configure non-interactive Git and `gh` authentication, interpreter paths, environment activation, persistent state/log directories, and bounded timeouts for network operations. Run the scanner manually once before enabling cron.

Example cron entry (replace `PROJECT` with the actual path):

```cron
* * * * * /usr/bin/flock -n -o "$HOME/PROJECT/runner/scan.lock" "$HOME/PROJECT/runner/scan-once.sh" >> "$HOME/PROJECT/runner/scan.log" 2>&1
```

Every scan must:

1. Reconcile local claimed tasks, existing processes, checkpoints, and undelivered results.
2. Fetch the request branch and necessary code references; read control instructions.
3. Discover eligible requests, validate their schema, target, immutable identity, dependencies, and authorization.
4. Check available allocated CPU/GPU, RAM and disk resources; atomically reserve/claim eligible work. If multiple runners can claim the same job, use a shared atomic claim mechanism; a local lock alone is insufficient.
5. Create an isolated worktree at the requested SHA and verify it.
6. Execute the preflight checks in the specified environment.
7. Launch the declared command independently of the scanner and persist its process identity, state, log paths and output directory.
8. Monitor running tasks, update progress, export completed results and retry pending deliveries.

Example Git operations:

```bash
git fetch origin refs/heads/lab-requests:refs/remotes/origin/lab-requests \
  "refs/heads/$DEV_BRANCH:refs/remotes/origin/$DEV_BRANCH"
git ls-tree -r --name-only origin/lab-requests -- jobs/
git show "origin/lab-requests:jobs/$JOB_ID.json"
git worktree add --detach "$JOB_DIR" "$CODE_SHA"
git -C "$JOB_DIR" rev-parse HEAD
```

Validate job IDs, paths and requested commits before use. Execute `argv` directly, without unsafe shell interpolation. Run under least privilege and restrict tasks to authorized repositories, environments and resources.

**The scanner must not wait for training to finish.** Its lock covers only reconciliation and startup. Long-running processes must not inherit the scan lock (`flock -o` helps enforce this). Subsequent scans must continue to observe progress, process control instructions, and publish results while training is running. Use the existing scheduler or independent process supervisor for execution where available.

Preflight must check input availability, environment compatibility, resource limits, output paths, checkpoint handling and result export. For expensive training, validate with a realistic smoke test first.

## 5. State, monitoring and control

Persist state atomically across scanner failures and server restarts. Separate three dimensions:

| Dimension | Example states |
|---|---|
| Execution | `PENDING`, `WAITING_FOR_GIT`, `WAITING_FOR_RESOURCES`, `CLAIMED`, `PREFLIGHT`, `RUNNING`, `PAUSED`, `COMPLETED`, `FAILED`, `STATE_UNKNOWN` |
| Delivery | `NOT_READY`, `EXPORT_PENDING`, `READY_TO_DELIVER`, `PUBLISHING`, `DELIVERED`, `DELIVERY_FAILED` |
| Acceptance | `NOT_REVIEWED`, `ACCEPTED`, `REJECTED` |

These names are conceptual; map them to the existing schema. Persist request digest, actual code SHA, task/stage identity, PID and process start identity, last successful scan, last process heartbeat, last actual progress, step/epoch count, resource usage, checkpoint identity, retry time and blocking reason.

Expose compact, sanitized status reports through the established Git channel so the Controller can distinguish a busy GPU, failed fetch, live training, stalled training, and pending delivery. Heartbeat is not proof of progress; stale heartbeat is not proof of process death.

Support scoped pause, resume and cancellation through the existing control protocol. Pausing new work must not stop scanning, status reporting or delivery. A recovery instruction for one task must not clear an unrelated manual pause. Do not kill or restart a process without checking its identity and applicable authorization.

## 6. Failure recovery

| Failure | Required behavior |
|---|---|
| Git fetch/API unavailable | Preserve running work and pending stages; record sanitized error, exit code and retry time. Retry with bounded backoff (e.g. 1, 2, 5, 15 minutes). Re-read controls before launching new work. |
| GPU/resources unavailable | Record waiting state; do not use unallocated resources or launch duplicates. |
| Scanner hangs | Bound network calls and keep training outside the scanning lock; reconcile on the next successful scan. |
| Stale heartbeat or no progress | Inspect actual process identity, progress and artifacts; do not automatically start a duplicate. |
| Server restart or interrupted training | Verify old process termination and checkpoint integrity; resume remaining work if scientifically valid. Otherwise report unknown/failed state. |
| Preflight or subprocess failure | Return exact stage, subprocess exit code, sanitized stderr/traceback, last successful operation, actual completed work and full local log path. |
| Export exceeds size limits | Keep full outputs on the server; regenerate bounded summaries only. Validate export limits before expensive execution. |
| Push or PR creation interrupted | Retain local result commit; reconcile remote branch and PR before retrying the same commit. Never repeat completed computation. |
| Acceptance fails | Preserve computation and delivery evidence; diagnose and repeat only the necessary read-only checks or corrected stage. |

Checkpoint long-running work when feasible, including model, optimizer, scheduler, RNG, step/epoch and relevant data-sampling state. Distinguish exact resume from warm start. Never claim exact recovery without evidence. Keep failed attempts and previous results traceable; do not overwrite them.

## 7. Runner: deliver success and failure via PR

Produce compact results under `results/<job_id>/` on `result/<job_id>`, based on `lab-results`. Include, as applicable:

- `request.json`, `status.json`: original request identity, requested/actual SHA, stage statuses, timestamps, exit codes and completed work.
- `summary.json`, `metrics.json` or `metrics.csv`: verified compact metrics, runtime and resource usage.
- `environment.json`, `artifacts.json`: environment identity and persistent artifact paths/checksums.
- `stdout_tail.txt`, `stderr_tail.txt`: bounded, sanitized diagnostics and pointers to complete logs.

Return failures as well as successes. Distinguish zero-step failures, partial execution, completed computation with export failure, and full completion. Enforce per-file and total export limits. Do not commit full logs or large tensors.

Commit results locally and persist `RESULT_SHA` **before** attempting publication. Example delivery operations:

```bash
branch="result/$JOB_ID"
gh pr list --repo "$REPO" --base lab-results --head "$branch" --state all \
  --json state,url,headRefOid
git push origin "$RESULT_SHA:refs/heads/$branch"
gh pr create --repo "$REPO" --base lab-results --head "$branch" \
  --title "Task result: $JOB_ID" --body-file "$PR_BODY"
```

The push/create commands are conditional: if a matching PR exists, reconcile its state and SHA rather than creating another. If an earlier request timed out, query first. An open matching PR awaits review; a merged matching PR awaits receipt reconciliation. A closed unmerged PR, SHA mismatch or ambiguous match requires explicit diagnosis. Retry the same saved result commit after publication failures; do not rerun training. Do not force-push over unexpected remote changes.

## 8. Controller: acceptance and continuation

When the Controller is active or the user says "Continue":

1. Read outstanding requests, status reports, returned PRs and existing receipts.
2. Match job ID, request digest, actual SHA, configuration, inputs and completed work against the original manifest.
3. Inspect metrics, diagnostics and artifact integrity. If necessary, dispatch a read-only server-side diagnostic or validation task.
4. Apply predefined acceptance criteria. Merge valid result PRs into `lab-results` and write `lab-requests:receipts/<job_id>.json`. A properly documented failed run may be archived without treating the experiment as successful.
5. Reconcile partial acceptance after interruptions: check whether the PR was merged and whether the receipt already exists before repeating actions.
6. Update persistent project records; if a fix is needed, push corrected code and issue a new linked task; resume only the necessary stages.

Execution success, delivery success, protocol acceptance and scientific success are distinct. An exit code of zero is insufficient evidence that the intended work was completed correctly.

The Runner can run continuously, but the Controller must not assume it remains active between conversations. Persist outstanding tasks and next actions in Git. On continuation, reconstruct state from the repository rather than restarting the project or duplicating jobs. Ask the user only when authentication, authorization, resources or an otherwise irresolvable blocker requires intervention.

## 9. Initial deployment acceptance

If no working Runner exists, provide the scanner, execution wrapper, configuration example, state management, result exporter and copyable deployment commands. If a Runner already exists, validate it instead of replacing it unnecessarily.

Before formal experiments, run an end-to-end smoke task on the actual target server: claim, exact-SHA checkout, preflight, execution, real result PR, Controller review and receipt. Also validate these fault scenarios:

1. Fetch fails after claim: unfinished stages remain recoverable; running computation continues safely.
2. Calculation completes but publishing fails: the same result is eventually delivered without duplicate computation.
3. A subprocess fails in preflight: the Controller receives the underlying error and actual completed work.
4. A long task is running: subsequent scans remain responsive and report progress.
5. A representative result approaches export limits: bounded output is delivered while originals remain intact.

Do not claim deployment or recovery works until the corresponding real evidence is available.

**Core invariants:** immutable requests and code revisions; isolated execution; non-blocking scanning; authorized resource use; persistent recovery state; idempotent delivery; explicit acceptance; no unnecessary recomputation.

## 10. WTI permanent runner v3

This section specifies how the preceding protocol applies to this repository. For deployment use [RUNNER.md](RUNNER.md). The illustrative v1 manifest and cron example above are not executable v3 configuration. The existing v2 Beauty requests remain pinned to their old runner. Keep their history and do not resubmit them.

### Trust and execution

Only one host, `aistar-server2`, and one persistent state root are authorized. Do not copy its policy onto another machine or bind a second state root to the same target. The resident service holds the existing `service.lock` throughout its lifetime. Each worker starts with closed file descriptors in its own session. Claims use an exclusive admission marker, a unique directory, a request digest, a policy snapshot and an exclusive start marker. No task can replace its own request. Preserve the full state when restoring backups.

Use `haowu1937/weighted_token_init`. The scanner validates the fetch and push URL against the canonical GitHub SSH or HTTPS remote, fetches main, lab-requests and lab-results atomically, and checks that the full SHA is a descendant of the installation anchor and an ancestor of the fetched main head. This includes merged commits. A branch name, PR head outside that history, abbreviated SHA or symlink entrypoint is invalid. The detached experiment checkout must report the exact requested SHA. The service itself stays on its separately installed release even as main advances.

Treat writers to main as people authorized to run code under the server account. Restrict changes to main, lab-requests and lab-results to trusted maintainers. Protect them against force pushes. Worktrees and argument checks isolate jobs operationally. They provide no OS sandbox against malicious reviewed-in code. Keep secrets out of source, manifests, flags and summaries. The launcher passes only selected variables and named input paths. It does not forward GitHub token variables or an SSH agent.

### Dispatch

1. Commit a reviewed adapter under `experiments/` and its scientific implementation on main. Verify the SHA and test locally. For each new training pipeline do a small representative preflight before expensive work.
2. Copy [ops/job.template.json](ops/job.template.json) to `lab-requests:jobs/<job_id>.json`. Its example path and SHA are placeholders. Use a fresh lower-case `prm-` ID, at most 62 characters, with letters, digits and hyphens. Keep the filename, target and ID consistent. The unmodified UTF-8 bytes, including terminal newline, determine the SHA-256. Limit the file to 16384 bytes. Never edit it after dispatch. The server ignores historical IDs.
3. Set schema 3 and all template fields. The environment is frec-gpu. The entrypoint is argv[2], a regular `experiments/[a-z][a-z0-9_]*.py` file. The first two values must be `python` and `-u`. Supply up to 64 distinct `--key=value` arguments, with simple scalar values or comma-separated lists. No shell, executable override, absolute path, traversal or command substitution. The experiment must validate argument meanings, data identity, scientific invariants and required packages itself.
4. Use only configured input aliases. The worker supplies `WTI_INPUT_BEAUTY` for `beauty`, and `WTI_OUTPUT` names a new empty directory. Additional local aliases may be registered through the private policy between runs. Read-only data provisioning, new dependencies or additional GPU allocations can require an operator. Never install packages into the shared environment from an experiment.
5. Declare integer CPU count, GiB of RAM and disk, zero or one GPU and required GiB of free GPU memory. CPU jobs request zero GPU memory. The default per-job ceilings are 4 CPU cores, 32 GiB RAM and 64 GiB disk. The wall timeout is 1–86400 seconds. The policy controls the number of simultaneous jobs. Resource admission checks consider reservations, affinity, host capacity and visible cgroup v2 limits. RAM and disk checks are estimates, not hard quotas. Use a single-process PyTorch CUDA workload per assigned GPU, no daemonized children or unmanaged subjobs.
6. All ordinary requests depend on `prm-smoke-001`. Add further dependencies for an acyclic workflow. The only bootstrap exception is the pinned CPU-only `experiments/link_smoke.py` without inputs or dependencies. The service never invents tasks. Include concrete acceptance criteria and an explicit `new_id_only` recovery policy. For a corrected run set `recovery.parent` to the previous ID. A failed parent is provenance, not a successful dependency.
7. Write a flat JSON object of finite aggregate numeric metrics to `$WTI_OUTPUT/summary.json` (up to 65536 bytes, exact declared keys, 1–256 entries). Optional atomic `progress.json` may contain only numeric step, epoch, loss, users_scored and checkpoint_step within 2048 bytes. Keep logs and checkpoints on the host. A regular `checkpoint.pt` is indexed by digest and size. Export is capped at 128000 bytes per result. The public bundle uses selected metadata, summary and artifact checksums. On failure it can include sanitized exception type and frame line numbers. Never pack identifiers or sensitive data into metric names or values.

### Monitor, control and review

Read `progress/runner-aistar-server2:progress.json` and `progress/<job_id>:progress.json`. The runner record contains status, version, Unix timestamp, last successful scan, current IDs, pending count, available assigned GPU count, last error, admission pause and delivery mode. It is refreshed approximately every ten minutes and on health changes. Compare job heartbeat and last_progress separately. An absent or stale update may reflect a connectivity problem. Do not infer completion or issue a replacement from elapsed time.

A request moves through PENDING (including waiting_for_resources), BLOCKED, CLAIMED, RUNNING, PAUSED and COMPLETED, FAILED or CANCELLED. STATE_UNKNOWN freezes further admissions while scans continue. Review identity and surviving work before intervening. Local PAUSE blocks new claims globally. For a scoped command commit e.g. `{"job_id":"prm-example-001","action":"pause"}` to `lab-requests:control/prm-example-001.json`. Replace only the control with resume, run or cancel as needed. Absence means run. Only the latest fetched action applies, so wait for acknowledgement before replacing it. Before claim, pause defers admission and cancel leaves a durable cancellation marker. After launch pause uses SIGSTOP and resume uses SIGCONT on the owned experiment group. Paused jobs keep reservations, GPU memory and the running wall clock. Cancel continues a paused group before TERM, then uses KILL after a grace period if necessary. A command cannot undo a terminal result or guarantee a new checkpoint. Commands require a successful scan and can race a short job's completion.

Delivery and acceptance are independent. A failed upload records DELIVERY_FAILED and retries the saved commit with backoff. Check the precise result branch and PR SHA before any manual repair. With authenticated gh the scanner requests a PR into lab-results. In BRANCH mode the controller opens the matching PR after checking for an existing one. Verify the request digest, actual code, result SHA, diagnostics and requested metrics. Review the diff, merge only the intended result into lab-results, then add a receipt as below to `lab-requests:receipts/<job_id>.json`.

```json
{
  "job_id": "prm-smoke-001",
  "decision": "accepted",
  "request_sha256": "<64 hex characters over the exact request blob>",
  "code_sha": "<actual 40-character main commit>",
  "result_sha": "<40-character result branch head before merge>"
}
```

The dependency check requires local completion, delivery, matching code and result commits, unchanged request bytes and exactly the same results subtree in lab-results. An absent, incorrect or rejected receipt leaves the dependent job BLOCKED. Preserve results and receipts. On the next conversation read the heartbeat, requests, progress, open result PRs and receipts before scheduling anything.
