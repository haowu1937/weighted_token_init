# AI*2 permanent runner

The [v3 protocol](GIT_REMOTE_RUNNER_PROTOCOL.md#10-wti-permanent-runner-v3) defines the Git interface. The old [Beauty launcher](BEAUTY.md) owns the ongoing study. Keep its checkout at `0fafc68b7ba10a6f6d5c88966fb97b276f87b5bf`. The new release lives beside it, shares only persistent state and reuses the lock, result publisher and receipt checks. No change to the beam, collision policy, budgets or environment is required. Neither the old CPU queue nor the Beauty job list is eligible for v3.

## One-time installation

Use the existing unprivileged account on aistar-server2. Requirements include Linux procfs, flock, Git with atomic fetch, Bash, Python 3.10+ in frec-gpu, nvidia-smi, persistent state and noninteractive Git read/write access after logout. Ensure the SSH host key is already verified for SSH remotes. The service clears agent and token environment variables. A session-only SSH agent or credential prompt cannot support unattended boot. Use an approved machine credential or persistent credential helper outside Git. Authenticated gh is optional. No pip, Conda package changes or sudo are used.

Obtain the approved installation commit from the code_sha in the pinned `lab-requests:jobs/prm-smoke-001.json` and independently compare it with the reviewed release. Substitute it below. The checkout must be clean and the directory name must be the full SHA.

```bash
conda activate frec-gpu && (
  set -eu
  umask 077
  root=/home/shared/hao/wti-beauty
  sha=REVIEWED_40_CHARACTER_RELEASE
  d="$root/releases/$sha"
  mkdir -p "$root/releases"
  if [ ! -d "$d/.git" ]; then
    git clone --no-checkout "$(git -C "$root/repo" remote get-url origin)" "$d"
  fi
  cd "$d"
  git fetch origin main
  git merge-base --is-ancestor "$sha" origin/main
  git checkout --detach "$sha"
  test -z "$(git status --porcelain)"
  bash ops/manage.sh wait
)
```

The wait command prints the user manager and linger probes. An exclusive nohup helper checks every minute. It never signals the old service or starts experiments. It waits for the shared service lock to become available, all ten `beauty-letter-s42-02` through `beauty-letter-s51-02` success records with the pinned SHA, expected beam, four arms, matching delivered result heads and the last ten_seed_means. This is a migration check independent of scientific acceptance. A failed or missing seed requires investigation. Never fabricate completion files. The check is repeated at configuration and service startup. If all prerequisites are already satisfied, `bash ops/manage.sh install` runs synchronously. To inspect without enabling, use `bash ops/manage.sh probe` from the release.

Watch `tail -F /home/shared/hao/wti-beauty/state/migration.log`. To cancel a pending wait, create `state/cancel-migration` under the root. Remove only that flag before a later explicit retry. The pre-install helper is temporary. A reboot or a host policy killing background processes on logout can terminate it before migration. Reissue the same wait command in that case, or run install after the ten jobs finish. If configuration fails, check authentication, hostname, clean release, smoke SHA, approved GPU identity, input readability and the log. Resolve the cause and retry the same release. No training should be resubmitted.

### Service selection

1. Probe systemctl --user and loginctl. If needed, attempt to enable lingering for the current account without prompting. With a working user manager and Linger=yes the installer copies [the unit](ops/wti-permanent.service), enables it at default.target and starts it. Automatic restart delay is 20 seconds. State and home must be mounted at boot.
2. If unavailable, install one tagged line in the user's crontab. A minute watchdog starts a missing process, keeping the scanner's own backoff and exclusion lock. Check the cron daemon is enabled, the account is permitted and the home directory is accessible when logged out. A successful crontab edit alone cannot establish boot behavior. Use `WTI_FALLBACK=yes bash ops/manage.sh install` after rollback to explicitly choose this route.
3. Without either facility the last resort is nohup. It can survive a terminal disconnect subject to host policy. It provides no crash or boot restart. Do not mark the unattended requirement as passed in this mode.

Service mode is saved in state/permanent-mode. The scanner uses the recorded absolute interpreter, a fixed PATH and selected environment variables. It does not execute shell activation hooks on boot. Test any site-specific library requirements in a small preflight. The installed policy initially imports the single Beauty device as a UUID and the beauty data alias. No additional device is enabled automatically.

## Operation

```bash
s=/home/shared/hao/wti-beauty/state
bash "$s/runnerctl" status
bash "$s/runnerctl" logs
bash "$s/runnerctl" stop
bash "$s/runnerctl" start
bash "$s/runnerctl" restart
```

Use one command at a time. Stop disables scanning and new controls until start. KillMode=process deliberately leaves independent worker supervisors running with their own deadlines. A service restart reconnects by boot ID, PID and start ticks. A physical reboot cannot preserve live training. Do not use blanket kill commands. For systemd diagnostics use `journalctl --user -u wti-permanent.service -n 100 --no-pager`. The scanner log rotates at 5 MiB with five backups. Experiment logs, worktrees, checkpoints, and delivery commits persist under state/jobs/<id>. Monitor free space and back up state and release Git object stores together. Avoid worktree pruning or deleting claim markers.

The normal scan interval is 60 seconds. Failures back off to 60, 120, 240, 480 and 900 seconds. Delivery retries have independent counters. A fetched pause or cancel can take a scan interval or longer during network problems. Use state/PAUSE for a manual admission freeze. Only its owner should remove it. While idle the scanner queries assigned devices via nvidia-smi and opens no CUDA context.

For two independent single-GPU jobs, first obtain explicit assignment of both cards and wait until no v3 workers remain. Then stop, run `bash "$s/runnerctl" devices 0 1` with the actual authorized indices or UUIDs, and start again. One argument restores serial mode on that device. A job waits when the assigned GPU has another compute process or insufficient free memory. A race detected during final preflight fails safely. GPU jobs see one device and must make a PyTorch CUDA allocation. An allocation alone cannot certify scientific GPU usage. Large datasets such as VK-LSVD or Yambda may need additional approved aliases and capacity. Add them to the host-only permanent-policy.json inputs dictionary while stopped, using absolute readable paths. Never put private paths or credentials in the task JSON.

## Commissioning on the real server

The controller should read the existing bootstrap request before taking any action. Never recreate it.

1. Check `progress/runner-aistar-server2:progress.json` for the expected version, fresh scan timestamp, delivery mode and current jobs. Check for an existing manual pause. Observe a second heartbeat after approximately ten minutes during idle operation.
2. Trace the unique `prm-smoke-001` claim, exact detached SHA, CPU preflight and completed result under `result/prm-smoke-001:results/prm-smoke-001/`. The task uses no dataset, training, network from the experiment, or GPU. A fast worker may finish between two scans.
3. Verify status COMPLETED, exit_code 0, actual_sha and request_sha256, environment gpu_count 0, checks_passed 1, training_steps 0 and summary digest. Review the result PR against lab-results. In BRANCH mode the controller must open it once. Merge the reviewed subtree, then write the acceptance receipt following the protocol. Check ACCEPTED in job progress. All other v3 jobs wait for this receipt. Do not start a formal experiment as part of commissioning.
4. Confirm service mode, linger or cron availability and fresh heartbeat after disconnect. On an authorized idle restart check that no second claim, training or result PR appears. Confirm boot recovery at the next planned reboot. Never reboot a shared server as part of smoke testing. The smoke does not validate a GPU workload or survival of an actual reboot.

## Recovery, upgrade and rollback

- Missing or stale progress requires inspecting the last successful scan, permanent.log, job worker.json, supervisor.log, log, output and delivery-state.json. Recover connectivity and credentials first. A completed worker with DELIVERY_FAILED reuses its SHA. Never clear a job to retry publication. Check the exact branch and PR if a publication conflicts.
- STATE_UNKNOWN blocks admission. Confirm there is no supervisor, training process, surviving child group or queued work, and inspect persisted artifacts before acting. For an interrupted v3 job with an intact claim, stop the scanner, then run `bash "$s/runnerctl" resolve prm-JOB --confirmed-idle` using the actual lower-case ID, then start. This is a local operator attestation. It rejects a live recorded identity or known terminal result, preserves worker evidence and records FAILED for review. A lost claim or conflicting remote history requires restoring the matching backup and inspecting the remote branch. Do not reconstruct success from guesswork. Submit any approved recovery with a new linked ID and independently validated checkpoint.
- Ordinary experiment changes only need a main commit and a fresh v3 manifest. To upgrade the scanner separately, drain all workers, stop the service, prepare another reviewed SHA under releases using the installation steps, then replace the final wait command with `bash ops/manage.sh install --upgrade`. Keep the initial trust anchor and commissioning SHA. Previous policy is saved. The service never pulls new runner logic into a running release.
- To return to the preceding installed v3 release on the same host, drain workers and run `bash "$s/runnerctl" previous`. This restores the saved policy and executable link. If the unit itself changed, reinstall the previous unit and reload the user manager before starting. To disable the permanent scanner entirely use `bash "$s/runnerctl" rollback`. This stops the scanner, disables the service or removes its tagged cron entry, and keeps all state and the original checkout. It never restarts the finished Beauty loop. If the commissioning smoke itself fails, preserve its evidence. A replacement bootstrap requires a reviewed runner policy change, no silent replay or fake receipt.

For test evidence see [ops/TEST_RESULTS.md](ops/TEST_RESULTS.md). The retired CPU runbook remains in Git history at the pre-migration SHA.
