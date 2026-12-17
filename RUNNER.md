# Optional independent Linux smoke worker

The completed comparisons used a controller-managed CPU workspace and the GitHub connector. This separate scanner is for a trusted, single-host replication of the smoke checks. It is not deployed by pushing this repository. Do not point another project's installed scanner at a different request schema.

On a host with authenticated Git push and GitHub CLI PR access, use a dedicated clone and an activated Python environment with requirements installed. Keep data and state on persistent storage. Only enable one scanner for a given target. Review the pinned commit before trusting it.

```bash
git clone https://github.com/haowu1937/weighted_token_init.git
cd weighted_token_init
gh auth status
export WTI_STATE="$HOME/.local/state/wti"
mkdir -p "$WTI_STATE"
python prepare.py --download beauty vk yambda
python -m unittest runner_test test_wti
python preflight.py
python - <<'PY'
import os, json, pathlib, subprocess
from pathlib import Path
request=json.loads(subprocess.check_output(['git','show','origin/lab-requests:jobs/replica-smoke-01.json']))
sha=request['code_sha']
assert subprocess.check_output(['git','rev-parse',sha],text=True).strip()==sha
print('Pinned smoke revision',sha)
with (Path(os.environ['WTI_STATE'])/'policy.json').open('x') as f:
    json.dump(dict(target='wti-replica',trusted_sha=[sha],environment='frec-gpu',data=str(Path('data').resolve()),timeout=1800),f)
PY
python runner.py
```

The smoke is CPU only. Check the first scan and worker state before enabling cron. Use an absolute Python path from that environment, the absolute clone path and the same WTI_STATE. Example for the default state directory and a clone under the home directory, after substituting the interpreter path.

```cron
* * * * * /absolute/path/to/python "$HOME/weighted_token_init/runner.py" >> "$HOME/.local/state/wti/scan.log" 2>&1
```

The allowlist is deliberately restricted to the declared smoke command, one trusted SHA, one CPU and no GPU. Keep repository writers trusted. The worker checks out a detached worktree and saves its process identity in jobs/JOB/worker.json. The scanner uses a non-inherited lock and does not wait for training. A failed fetch leaves the child running. A local PAUSE file blocks new claims. A control/JOB.json file on lab-requests can set action to pause, run or cancel for that job. Timeout includes paused time. Unknown process states require manual inspection. Never relaunch against an existing claim. Failure diagnostics are bounded and full logs stay in the job directory.

A subsequent scan saves a result commit before pushing and reconciles the result branch and PR by SHA. A matching open PR awaits controller review. New scans retry delivery only. The controller checks hashes, metrics and evidence, merges accepted PRs into lab-results and creates an immutable receipt on lab-requests. Local tests exercise Git fetch failure, a live scan, a failed subprocess and a delayed publication of a 1.2 MB result using a temporary remote and simulated GitHub CLI. A real external deployment still needs independent validation.
