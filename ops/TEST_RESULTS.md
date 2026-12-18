# Permanent runner verification

Offline Linux run on 2026-12-18 with Python 3.12.16 and Git 2.56.1. All 19 tests passed (15 resident tests plus 4 legacy regressions, 23.353 seconds). The Bash syntax check, Python compilation and systemd-analyze unit verification also passed. Run as an unprivileged user.

```bash
python -m unittest -v permanent_test runner_test
bash -n ops/manage.sh
python -m py_compile runner.py permanent.py permanent_test.py ops/*.py experiments/link_smoke.py
systemd-analyze verify "$PWD/ops/wti-permanent.service"
```

The test suite creates local bare Git remotes, detached worktrees and Linux subprocesses. It injects failures and substitutes the test host, device readings, credential and service tools. No real GPU, GitHub PR, production state or server manager is required. Cases below omit the test_ prefix.

| Requirement | Local evidence |
|---|---|
| 1. Idle scans | idle_heartbeat_legacy_and_gate repeats successful ticks |
| 2. Continue after completion | failure_isolation_fresh_sha_and_dependency scans again after all runnable tasks end |
| 3. Discover a new job | failure_isolation_fresh_sha_and_dependency adds a new entrypoint and three requests |
| 4. New authorized SHA | trust_and_arguments rejects the unpublished commit then accepts it after main advances |
| 5. Reject unauthorized work | trust_and_arguments, no_sensitive_strings, timeout_and_bad_summary |
| 6. Prevent replay | delivery_retry_no_execution_replay and remote_claim_with_lost_local_state |
| 7. Restart and interrupted identity | restart_unknown_paused_cancelled and resolve_only_after_confirmed_interruption |
| 8. Failure isolation | failure_isolation_fresh_sha_and_dependency runs an unrelated task |
| 9. Dependency blocking | delayed_smoke_and_preclaim_cancel plus failed-parent case and successful archive/receipt setup |
| 10. Busy or unassigned GPU | gpu_wait_assign_and_parallel checks capacity, reserved card, second card and disjoint CPU sets |
| 11. Network recovery | backoff_recovery_and_exclusion injects six failures and a successful fetch |
| 12. Delivery retry | delivery_retry_no_execution_replay retries the saved commit, delivery_recovers simulates interrupted PR creation |
| 13. Preserve Beauty | idle_heartbeat_legacy_and_gate and migration_configuration require all ten fixtures and the old lock |
| 14. Heartbeat | idle_heartbeat_legacy_and_gate checks initial push, duplicate suppression and renewal |
| 15. Single instance | backoff_recovery_and_exclusion and migration_configuration exercise flock contention |
| 16. Stop and restart | worker_outlives_scanner_and_control starts two real scanner processes in succession and checks the same worker PID through pause, resume and cancel |

The isolated_nohup_install_stop_rollback test also runs the actual management script in a temporary release, refuses early migration, installs after the synthetic gate, runs the zero-training CPU worker, checks status and disables the scanner. The test substitutes local tools and a temporary Python environment. No live systemd, linger, cron, reboot or V100 behavior was measured.

**AI*2 commissioning remains pending.** Follow the [server checklist](../RUNNER.md#commissioning-on-the-real-server) after Beauty finishes. Record the observed heartbeat, PR and receipt in Git. These test results alone do not authorize a new training study.
