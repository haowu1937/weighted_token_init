> **Retired CPU queue.** The three replica requests were cancelled. For the current AI*2 experiment use [Beauty baseline deployment](BEAUTY.md). The commands below are historical and require the former request branch.

# Independent CPU replication on Linux

This project has two pending Git requests for a single host. The server uses the same compact CPU model, data, sampling, training and evaluation programs as the published run. It does not need a GPU. The server has to start the scanner locally once. No other project's service needs to change.

## Start

Choose a private persistent directory with at least 12 GiB free for setup. Use Linux x86-64 with Bash, Git, Conda, flock, 2 CPU cores and at least 8 GiB available memory. Use one host only. The lock and job IDs are local to its persistent state directory. The account needs Git push and PR creation permission. The login and Conda setup are interactive if required. The rest runs under nohup. Do not start a second copy with different state.

```bash
(
  set -eu
  umask 077
  root="/home/shared/$USER/wti-repro"
  mkdir -p "$root"
  cd "$root"
  if [ ! -d repo/.git ]; then
    git clone https://github.com/haowu1937/weighted_token_init.git repo
  fi
  cd repo
  git fetch origin main lab-requests lab-results
  sha=$(git show origin/lab-requests:jobs/replica-study-01.json | python -c 'import json,sys; print(json.load(sys.stdin)["code_sha"])')
  git merge-base --is-ancestor "$sha" origin/main
  git checkout --detach "$sha"
  bash server.sh start
)
```

Prefer the full, independently verified SHA from the controller when available. Trust the checkout before running it. The launcher installs a dedicated Python 3.12 environment and GitHub CLI in the sibling env directory. It configures HTTPS authentication in the clone. The original conda environment is left alone. No cron entry is needed. The launcher checks both manifests against the plan built into that checkout, then runs the tests. It checks out another isolated worktree for each job.

For offline data reuse, place **all** the original files listed in checksums.txt under repo/data before starting. Use beauty.gz, yambda.parquet and vk/00.parquet through vk/24.parquet. Otherwise the server needs HTTPS access to SNAP, Hugging Face and its download hosts. Setup needs GitHub, conda-forge, PyPI and the PyTorch CPU wheel index. It checks the raw files and verifies processed hashes against cpu-full-01. Incompatible cached files cause a failure. The launcher does not overwrite existing NPZs.

## Monitor and accept

```bash
cd "/home/shared/$USER/wti-repro/repo"
bash server.sh status
tail -f ../state/scan.log
```

Ctrl+C stops tail. The scanner checks Git every minute after setup and backs off on errors. Logs, the local policy and worker states are in the sibling state directory. A PAUSE file in state stops new claims. Per-job control on lab-requests uses control/JOB.json with an action of pause, run or cancel. Timeout includes paused time. Only public, aggregate results go to GitHub. Worker logs, model states, inputs and ranks stay on the host.

1. **replica-smoke-02** replaces the optional frec-gpu smoke request for this deployment. The new target is wti-repro. The older request remains untouched and is ignored. The new smoke tests three datasets with 10 Base steps and 4 methods at steps 0 and 5, then checks rankings. A successful smoke alone cannot start the study.
2. **Controller review** follows the real [result PR](https://github.com/haowu1937/weighted_token_init/pulls). When the log shows WAITING_FOR_ACCEPTANCE, ask the controller to review replica-smoke-02. Check request digest, actual SHA, environment, verified metrics and artifacts. Merge into lab-results and create receipts/replica-smoke-02.json on lab-requests with job_id, code_sha, result_sha (PR head), decision accepted, pr and merge. The scanner also compares the archived result tree with its saved commit. An open PR, a failed smoke or a missing receipt cannot release training. No controller is assumed to be running in the background.
3. **replica-study-01** starts on the next eligible scan. It runs the seed-2026 pilot, verifies it, extends those checkpoints, completes seeds 2026–2028, verifies rankings and calculates all statistics. Each dataset and seed uses 5,000 Base steps, 7 warm starts through 5,000 steps and 7,000 fresh steps. The job compares all 774 curve rows to the pinned reference and reports differences without overwriting it. Numeric results may depend on CPU libraries. A complete run need not match all scores.
4. The service stops after confirmed PR delivery for the study or a failed smoke. Ask the controller to review the study PR. Review the 24 primary means, comparison.json, tables/curves.csv, tables/effects.csv, tables/recovery.csv, tables/purity.csv and tables/matched.csv before accepting. A failed job may be archived but cannot be accepted as a successful reproduction.

Local study tables are in ../state/jobs/replica-study-01/src/outputs/tables. The complete worker log is ../state/jobs/replica-study-01/log. Aggregates are copied to results/replica-study-01 on the result branch. PR creation and acceptance are separate.

## Recovery

Re-run bash server.sh start from the same checkout after a scanner interruption or reboot. It does not duplicate a claimed job. A stopped scanner can leave a live worker. A saved result SHA is reused after publication errors. If the machine lost a running process, inspect worker.json, supervisor.log, log, process identity and checkpoint integrity before issuing a linked recovery request. STATE_UNKNOWN does not trigger an automatic training restart. Preserve state and worktrees. Never delete claims to retry. Network failures during installation or input preparation appear in state/scan.log. Fix the cause and use the same start command. If the machine terminates user processes at logout, use a persistent login session or a site-approved service manager.

Test coverage includes a local Git remote and simulated GitHub CLI, failed fetch, live scans, subprocess failure, interrupted delivery of a 1.2 MB result, request validation, receipt and archive checks and a reference comparison. Deployment requires separate evidence from the target host.
