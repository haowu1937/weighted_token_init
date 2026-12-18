#!/usr/bin/env bash
# Start once from a dedicated checkout with frec-gpu active on the assigned host.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ "$(hostname -s)" == aistar-server2 ]] || { echo "Expected aistar-server2"; exit 1; }
export WTI_STATE="$(dirname "$PWD")/state"
mkdir -p "$WTI_STATE/jobs"
export GIT_TERMINAL_PROMPT=0 GH_PROMPT_DISABLED=1
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
export BEAUTY_RAW="${BEAUTY_RAW:-$HOME/frec/graph-informed-sids-web/cache/AmazonReviews2014/Beauty/raw/reviews_Beauty_5.json.gz}"
export BEAUTY_GPU="${BEAUTY_GPU:-${CUDA_VISIBLE_DEVICES:-}}"
py="$WTI_STATE/env/bin/python"
case "${1:-start}" in
  status)
    tail -30 "$WTI_STATE/scan.log"
    for f in "$WTI_STATE"/jobs/beauty-*/worker.json; do if [[ -f "$f" ]]; then cat "$f"; fi; done
    exit 0 ;;
  start)
    [[ "${CONDA_DEFAULT_ENV:-}" == frec-gpu ]] || { echo "Activate frec-gpu"; exit 1; }
    [[ "$BEAUTY_GPU" =~ ^([0-9]+|GPU-[0-9A-Fa-f-]+)$ ]] || { echo "Set BEAUTY_GPU to a single assigned GPU index or UUID"; exit 1; }
    [[ -r "$BEAUTY_RAW" ]] || { echo "Set BEAUTY_RAW to the Beauty 5-core archive"; exit 1; }
    nvidia-smi -i "$BEAUTY_GPU" --query-gpu=name,memory.free --format=csv
    git diff --quiet HEAD -- && git diff --cached --quiet || exit 1
    git fetch origin main lab-requests lab-results
    git merge-base --is-ancestor HEAD origin/main
    git config --local user.name 'Beauty baseline worker'
    git config --local user.email 'beauty-worker@users.noreply.github.com'
    git push --dry-run origin HEAD:refs/heads/result/beauty-access-check
    python -c "import sys,torch; assert sys.version_info>=(3,10) and torch.version.cuda"
    if command -v gh >/dev/null && gh auth status --hostname github.com >/dev/null 2>&1; then
      export BEAUTY_DELIVERY=pr
    else
      export BEAUTY_DELIVERY=branch
    fi
    nohup bash beauty_server.sh serve </dev/null >>"$WTI_STATE/scan.log" 2>&1 &
    echo "Setup and scan log: $WTI_STATE/scan.log"
    echo "Delivery: $BEAUTY_DELIVERY"
    exit 0 ;;
  serve) ;;
  *) exit 2 ;;
esac
# Keep the persistent service lock outside the worker process tree.
if [[ "${2:-}" != locked ]]; then
  exec flock -n -o "$WTI_STATE/service.lock" bash beauty_server.sh serve locked
fi
official="$WTI_STATE/official"
upstream=$(python -c 'import beauty_plan; print(beauty_plan.UPSTREAM)')
if [[ ! -d "$official/.git" ]]; then
  case "$(git remote get-url origin)" in
    git@*|ssh:*) url=git@github.com:iskbaga/semantic-id-alignment.git ;;
    *) url=https://github.com/iskbaga/semantic-id-alignment.git ;;
  esac
  git clone --no-checkout "$url" "$official"
fi
git -C "$official" cat-file -e "$upstream^{commit}" || git -C "$official" fetch origin "$upstream"
if [[ ! -x "$py" ]]; then python -m venv --system-site-packages "$WTI_STATE/env"; fi
if [[ ! -f "$WTI_STATE/env/ready" ]]; then
  "$py" -m pip install --retries 2 --timeout 40 'transformers==4.48.3' 'torchdata==0.11.0' \
      'polars>=1.15,<2' 'hydra-core==1.3.2' loguru tensorboard scipy murmurhash
  "$py" -c 'from transformers import GPT2LMHeadModel; from torchdata.stateful_dataloader import StatefulDataLoader; import polars,hydra,loguru,tensorboard,scipy,murmurhash'
  touch "$WTI_STATE/env/ready"
fi
"$py" - <<'PY'
import os, json
from pathlib import Path
import runner as r, beauty_plan as p, beauty_run
sha=r.git('rev-parse','HEAD')
raw=Path(os.environ['BEAUTY_RAW']).resolve()
assert beauty_run.digest(raw)==p.RAW_SHA, 'check Beauty input digest'
policy=dict(target=p.TARGET,trusted_sha=[sha],environment='frec-gpu+beauty-venv',device=os.environ['BEAUTY_GPU'],data=str(raw))
for job in p.JOBS:
    req=json.loads(r.git('show','origin/lab-requests:jobs/'+job+'.json'))
    r.check(req,policy)
path=r.STATE/'policy.json'
if path.exists():
    assert r.read(path)==policy, 'check existing policy'
else:
    r.write(path,policy)
print('Verified',sha,len(p.JOBS),'requests')
PY
delay=60
while true; do
  if "$py" -u runner.py; then delay=60; else delay=$((delay<450 ? delay*2 : 900)); fi
  if [[ -s "$WTI_STATE/jobs/beauty-letter-s51-01/delivered.json" ]]; then exit 0; fi
  for job in "$WTI_STATE"/jobs/beauty-*; do
    if [[ -s "$job/delivered.json" ]] && grep -q '"execution": "FAILED"' "$job/worker.json"; then
      echo "Stopped after failure in $job"
      exit 1
    fi
  done
  sleep "$delay"
done
