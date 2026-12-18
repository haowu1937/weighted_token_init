# Beauty baseline reproduction on AI*2

[Upstream source](https://github.com/iskbaga/semantic-id-alignment/tree/133692ecd4ebf27f4d925a261952f8f6dec5d41c) · [Paper, Table 2](https://arxiv.org/pdf/2604.13273) · [Requests](https://github.com/haowu1937/weighted_token_init/tree/lab-requests/jobs)

The current queue targets aistar-server2. All tasks use the same pinned revision. The original CPU replication requests are retired. Keep this deployment separate from the CPU checkout and other projects.

## Launch once

On aistar-server2, activate frec-gpu (Python 3.10+ and CUDA-enabled PyTorch 2.6 recommended). Provide one assigned V100 with at least 22 GiB free, 2 CPU cores and 8 GiB available RAM. Allow 25 GiB persistent disk for the series. Use the same private directory across restarts. The worker needs Git push, access to the authors' GitHub repository and PyPI for the isolated dependency overlay. GitHub CLI is optional for delivery. Set BEAUTY_RAW to the absolute Beauty 5-core archive path if it differs from the default in beauty_server.sh. Select the assigned GPU index or UUID below. The example uses GPU 0.

```bash
conda activate frec-gpu
(
  set -eu
  umask 077
  root="/home/shared/$USER/wti-beauty"
  mkdir -p "$root"
  cd "$root"
  if [ ! -d repo/.git ]; then
    git clone git@github.com:haowu1937/weighted_token_init.git repo
  fi
  cd repo
  git fetch origin main lab-requests lab-results
  sha=$(git show origin/lab-requests:jobs/beauty-letter-smoke-01.json | python -c 'import json,sys; print(json.load(sys.stdin)["code_sha"])')
  git merge-base --is-ancestor "$sha" origin/main
  git checkout --detach "$sha"
  BEAUTY_GPU=0 bash beauty_server.sh start
)
```

Check the pinned commit against the dispatch record before launch. The detached service uses a private venv with access to the active environment's PyTorch and a separate upstream archive per job. It checks the input digest, exact command and resource policy. No CUDA fallback is allowed. Inspect status with the following commands.

```bash
cd "/home/shared/$USER/wti-beauty/repo"
bash beauty_server.sh status
tail -f ../state/scan.log
```

Local artifacts are in ../state/jobs/JOB/work/temp_files. The log, worker.json and progress.json are in ../state/jobs/JOB. Progress is published to progress/JOB while active. Results use result/JOB. If GitHub CLI authentication is unavailable, the controller opens the PR from the result branch into lab-results. Check the real GPU smoke, matching SHA, request digest, data identity, cohort fingerprints, stage list, checkpoints and finite metrics. Only after successful review and merge issue receipts/beauty-letter-smoke-01.json on lab-requests with job_id, code_sha, result_sha (original PR head), decision accepted, pr and merge. Publication alone cannot start full training.

The scanner runs one job at a time. The smoke uses blocks 1–7, 8 and 9 with one epoch per component and eight validation users. The first formal seed freezes the budgets. Subsequent seeds read them only after the first result is delivered. A failed job stops new training after delivery. Use control/JOB.json with action pause, run or cancel. Preserve claims and checkpoints after an interruption. Re-run the same launch commands to retry delivery. Investigate STATE_UNKNOWN and issue a new linked job for any needed recovery. There is no automatic mid-epoch resume.

## Scientific scope

The four methods are LETTER FT-old, FT-new, Hungarian and Full. Only raw Beauty 5-core events are used. Timestamp ties preserve source order. The notebook split uses ten blocks of up to 19,851 events. The official SASRec and collaborative Letter code use 150 and 100 epochs respectively. The collaborative forward pass indexes the learned SASRec embeddings. The common Parquet reader gets a placeholder metadata column because this path does not consume text. The authors' implementation uses three 512-entry quantization levels and a collision token, yielding four SID positions. Its GPT-2 configuration multiplies 128 by six heads for a 768-wide model.

The paper does not specify the exact epoch grids or seed values. Use seeds 42–51. On seed 42, select the Base budget by block 9 Recall@500 over epochs 5, 10, 15, 20, 25 and 30. Select the shared FT budget by training on blocks 1–7, adapting FT-old on 8 and validating on 9 at epochs 1, 2, 4, 8, 12, 16, 20, 24 and 30. Ties favor earlier checkpoints. Full starts from scratch on 1–9 with the selected Base budget. Warm starts share a Base trained on 1–8 and adapt on 9. No block 10 score is used for model selection.

The integration patches the job-local copy. It skips intermediate test scoring, implements validation selection, extends the released cutoffs to 10/100/500 and uses beam 500 with evaluation batches of four. It uses the official per-user Recall and nDCG definitions, averaging by user count. Apply the paper's old-item filter before history truncation and target construction. As in the official README, Full can retrieve items from 1–9 and the other arms from 1–8. Hungarian uses common-item counts from both all-item mappings and a complete assignment per position to avoid cross-position matches for unused tokens. These choices must accompany reported results. Table 2 values are comparison points only. A successful job need not match them.

### Constrained decoding

Both SID training scripts use `beauty_beam.py` in the job-local copy. Each process builds a prefix table from its own allowed mapping. At each step the processor masks all tokens outside the current codebook and disallowed continuations within it. It recomputes the node from the generated prefix after beam reordering. The generation routine, beam width, score normalization, candidate sets and metrics are unchanged. New environment reports include `beam_constraint=prefix_table_v1`. Existing requests pinned to earlier code keep their original processor.

For an offline comparison, set `OFFICIAL_FIXTURE` to an extracted checkout of the pinned upstream commit. Use the job's PyTorch and Transformers environment and run `python -m unittest beauty_beam_test beauty_test runner_test`. The parity test compares masked scores and all 500 ranked outputs on a synthetic catalog with a small GPT-2. It uses CUDA when available. Run it on an available device before timing real evaluations. No dataset or trained checkpoint is required.

The final seed summarizes the ten paired means when all outputs are present. No preliminary or smoke scores are paper results. Run offline tests with python -m unittest beauty_test runner_test. Set OFFICIAL_FIXTURE to the authors' checkout to check source adaptation and config keys with PyYAML.
