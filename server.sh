#!/usr/bin/env bash
# Run in a dedicated clone on a single Linux host. The state directory is a sibling.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
repo=haowu1937/weighted_token_init
base=$(dirname "$PWD")
export WTI_STATE="$base/state"
envdir="$base/env"
export PATH="$envdir/bin:$PATH"
export GIT_TERMINAL_PROMPT=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE WTI_EXPORT
mkdir -p "$WTI_STATE"
log="$WTI_STATE/scan.log"
case "${1:-}" in
  status)
    if flock -n "$WTI_STATE/service.lock" true; then echo "Scanner stopped"; else echo "Scanner active"; fi
    tail -n 14 "$log" 2>/dev/null || true
    for d in "$WTI_STATE"/jobs/replica-*; do
      [[ -d "$d" ]] || continue
      echo "$d"
      if [[ -f "$d/worker.json" ]]; then cat "$d/worker.json"; fi
      if [[ -f "$d/delivered.json" ]]; then cat "$d/delivered.json"; fi
      if [[ -f "$d/log" ]]; then tail -n 6 "$d/log"; fi
    done
    exit 0 ;;
  start)
    if ! flock -n "$WTI_STATE/service.lock" true; then echo "Already active. See bash server.sh status"; exit 0; fi
    [[ "$(git remote get-url origin)" == "https://github.com/$repo.git" ]] || { echo "Use a dedicated HTTPS clone."; exit 1; }
    git diff --quiet HEAD -- || { echo 'Tracked files changed. Check the dedicated clone.'; exit 1; }
    if [[ ! -x "$envdir/bin/python" ]]; then
      conda create -y -p "$envdir" --override-channels -c conda-forge python=3.12 pip gh
    fi
    if ! command -v gh >/dev/null; then conda install -y -p "$envdir" --override-channels -c conda-forge gh; fi
    gh auth status --hostname github.com || gh auth login --hostname github.com --git-protocol https --web
    [[ "$(gh api "repos/$repo" --jq .permissions.push)" == true ]] || { echo 'GitHub write access required'; exit 1; }
    # Keep git settings in this clone. No secrets go to Git.
    git config --local --replace-all credential.https://github.com.helper ''
    git config --local --add credential.https://github.com.helper '!gh auth git-credential'
    git config --local user.name 'WTI replica'
    git config --local user.email 'wti-replica@users.noreply.github.com'
    timeout 60 git fetch --no-tags origin main lab-requests lab-results
    timeout 60 gh pr list --repo "$repo" --base lab-results --limit 1 >/dev/null
    timeout 60 git push --dry-run origin HEAD:refs/heads/result/wti-access-check
    nohup flock -n -o "$WTI_STATE/service.lock" bash "$PWD/server.sh" supervise </dev/null >>"$log" 2>&1 &
    echo "Launched setup and scanner. Monitor with bash server.sh status"
    exit 0 ;;
  supervise) ;;
  *) echo 'Usage: bash server.sh start | status'; exit 2 ;;
esac
export GH_PROMPT_DISABLED=1
py="$envdir/bin/python"
echo "$(date -u) starting at $(git rev-parse HEAD)"
if [[ ! -e "$WTI_STATE/deps.ok" ]]; then
  "$py" -m pip install --retries 4 --timeout 120 --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu'
  "$py" -m pip install --retries 4 --timeout 120 'numpy==2.3.5' 'scipy==1.17.0' 'scikit-learn==1.8.0' 'pyarrow==26.0.1' 'matplotlib==3.10.8'
  "$py" -m pip check
  touch "$WTI_STATE/deps.ok"
fi
"$py" - <<'PY'
import os
from pathlib import Path
import replica as p, runner as r
sha=r.git('rev-parse','HEAD')
policy=dict(target=p.TARGET,trusted_sha=[sha],environment='wti-cpu-py312',data=str(Path('data').resolve()),timeout=86400)
for job in (p.SMOKE,p.STUDY):
    m=r.json.loads(r.git('show','origin/lab-requests:jobs/'+job+'.json'))
    r.check(m,policy)
path=r.STATE/'policy.json'
if path.exists() and r.read(path)!=policy:
    raise SystemExit('Existing policy belongs to a different checkout. No changes made.')
r.write(path,policy)
PY
"$py" -m unittest runner_test replica_test test_wti
if [[ ! -d "$WTI_STATE/jobs/replica-smoke-02" ]]; then
  for dataset in beauty vk yambda; do
    if [[ ! -s "data/$dataset.npz" ]]; then
      echo "Preparing $dataset"
      for attempt in 1 2 3; do
        if "$py" -u prepare.py --download "$dataset"; then break; fi
        if [[ "$attempt" == 3 ]]; then exit 1; fi
        sleep "$((attempt * 15))"
      done
    fi
  done
  "$py" replica.py inputs
fi
delay=60
while true; do
  date -u
  if "$py" -u runner.py; then
    delay=60
    for task in replica-smoke-02 replica-study-01; do
      dir="$WTI_STATE/jobs/$task"
      if [[ -s "$dir/delivered.json" ]] && { [[ "$task" == replica-study-01 ]] || grep -q '"execution": "FAILED"' "$dir/worker.json"; }; then
        echo "Delivery recorded for $task. Stopping scans. Check the PR."
        exit 0
      fi
    done
  else
    echo "Scan failed. Keeping state. Retrying in $delay seconds."
    sleep "$delay"
    delay=$((delay < 450 ? delay * 2 : 900))
    continue
  fi
  sleep 60
done
