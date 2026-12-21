# Weighted token initialization for generative retrieval

[Experimental report](REPORT.md) · [Paired effects](results/effects.csv) · [All curves](results/curves.csv) · [Purity](results/purity.csv)

This repository tests whether an updated token should inherit a mixture of its old sources. Results refer to the compact CPU model below. They do not establish the performance of TIGER or the original Staleness architecture.

## Beauty LETTER weighted initialization

The main [Beauty method](experiments/beauty_weighted.py) averages input and output rows at SID positions 1–3 using shared-item counts. Position 4 is a collision suffix. It retains the Base checkpoint rows at their original indices and remains trainable. The refreshed SID assignments are unchanged. Both p4 maximum absolute change metrics must be zero immediately after initialization. The p4_mixed statistic describes overlap in assignments only.

The [earlier four-position version](https://github.com/haowu1937/weighted_token_init/commit/cd08b5da515dfa1eaf978d335c03c00085c2e4e4) is an ablation. Compare paired runs on seeds 42 and 43 at 416 optimizer steps, with the original input hashes, cohort fingerprint and constrained beam width 500. Use one job per authorized, available GPU.

## AI*2 operations

Use the [permanent runner installation and rollback guide](RUNNER.md) and the [Git protocol, section 10](GIT_REMOTE_RUNNER_PROTOCOL.md#10-wti-permanent-runner-v3). The [Beauty v2 study](BEAUTY.md) must finish on its current checkout before the scanner switches. The retired CPU queue is historical. The only v3 commissioning job is a zero-training CPU smoke. See [local tests and outstanding checks](ops/TEST_RESULTS.md).

## Reproduce the comparisons

Use Python 3.12 with a clean environment. The study used torch 2.6.0+cpu, numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0, pyarrow 26.0.1 and matplotlib 3.10.8. The study used OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=2 and torch.set_num_threads(1) during model fitting.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m pip install -r requirements.txt
python prepare.py --download beauty vk yambda
python -m unittest test_wti runner_test
python preflight.py
python experiment.py --out outputs/smoke --mode smoke
python experiment.py --out outputs/study --mode pilot
python experiment.py --out outputs/study --mode full --seeds 2026 2027 2028
python analyze.py
python matched.py
```

All inputs use [SHA-256 checksums](checksums.txt). Place any existing original files under the exact names shown there to skip downloading them. Rebuilding the processed NPZs requires sufficient RAM for array sorting. Existing training directories resume a compatible run, including completed pilot arms. For independent repetitions use a fresh output directory. Never load untrusted checkpoint files.

## Protocol and evidence

[Immutable requests and receipts](https://github.com/haowu1937/weighted_token_init/tree/lab-requests) and [aggregate results](https://github.com/haowu1937/weighted_token_init/tree/lab-results/results) are separate from main. The controller used GitHub's connector to stage and byte-compare the files of each pinned SHA in an isolated CPU job directory, launch bounded Python processes, verify ranks and deliver result PRs. This was an assisted CPU execution. A remote host was neither detected nor used. Scratch artifact paths and hashes attest to the run, but local scratch storage is temporary. No item or user IDs, query-level predictions or model tensors are distributed in Git.

The initial Yambda smoke ran out of suffix capacity before its first update. The repair preserves previously assigned addresses and reran only that smoke. Pilot and main runs use the repaired allocation. [Runner setup](RUNNER.md) covers independent remote deployment.

## Experimental choices

* [Beauty 5-core](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz) has 198,502 reviews. [VK-LSVD](https://huggingface.co/datasets/deepvk/VK-LSVD/tree/main/subsamples/ur0.01_ir0.01/train) uses weeks 00–24 of the 1% user and 1% item subsample, with timespent > 15, yielding 1,417,165 events. [Yambda](https://huggingface.co/datasets/yandex/yambda/blob/main/flat/50m/listens.parquet) uses flat 50M listens with played_ratio_pct ≥ 50, yielding 29,439,278 events. This follows the public data layout of the [reference implementation](https://github.com/iskbaga/semantic-id-alignment). The model and split are project-specific.
* Global time boundaries use the 60th, 78th and 80th percentiles, inclusive on the left block. VK has only week-level time, so use weeks 00–14 for Base, 15–18 for Update training, 19 for validation, 20–24 for Future. A query needs a strictly earlier event. Use the last ten events before its timestamp with source order inside completed ties. Retain repeats. Unavailable history slots contribute zero. Prior observed validation or Future events may enter subsequent histories. None enter training or token fitting.
* The candidate catalog contains every item observed through Update training. Both encoders cover the entire candidate set. FT-old extends the original addresses by encoding new items with the original codebooks. Shared items keep their original SIDs. For each dataset sample 2,048 validation and 4,096 Future queries without replacement with fixed independent RNG seeds 119 and 120. Every arm and seed uses the same queries. Targets outside the catalog count as misses. Common metrics condition on encodable targets. Positional teacher-forced cross-entropy uses only encodable targets.
* A fixed 32-dimensional Gaussian projection of binary item-user incidence gives collaborative item features. Normalize each projected row, add a fixed item-specific Gaussian component with coordinate SD 0.07 to distinguish identical audiences, and normalize again. Independently refit three levels of residual mini-batch k-means on Base and then Base plus Update training, with at most 80,000 training items per level. Position 4 is an append-only collision suffix. On overflow search the next free triplet in lexicographic order, wrapping around if needed. Vocabulary sizes per position are 64, 96 and 192 for Beauty, VK and Yambda. Use all four positions for overlap and report the suffix separately.
* Count each shared item once, including unchanged indices. Hungarian maximizes global overlap per position and relabels both histories and targets. Max copies the largest contributor with lowest-index tie breaks. Uniform and Weighted use equal and empirical shares. Norm rescales E and O to the source-weighted mean norm, preserving zero vectors. All mixtures apply to the bias. Unsupported rows use the same random draw in raw new-token order, including after Hungarian relabeling. FT-new copies by index. The routine supports tied rows, while the evaluated model has untied matrices.
* The GR model sums the four embeddings for each historical item, pools with recency weights 0.8^age, and applies a linear encoder. The decoder adds the generated prefix embedding sum and applies a linear layer, tanh and a position-specific projection with bias. Width 32. Train with mean next-token cross-entropy, batch 32, AdamW with constant LR 0.002, weight decay 0.01, gradient clipping 1.0, FP32. Base uses 5,000 optimizer steps. Every warm start resets optimizer state and shares the same precomputed minibatch stream. Fresh retraining uses 7,000 steps over the joint training pool, matching Base plus 2,000. All choices fixed before comparisons. No Future-based tuning or checkpoint selection.
* Each beam of width 20 scores the complete vocabulary by log softmax before masking invalid continuations. Keep the 20 best cumulative paths. No seen-item filtering. Ranking uses one-to-one SID leaves. Report Recall and single-target NDCG at 10 and 20.
* Paired differences are event means. Average across the three seeds and then bootstrap entire users 5,000 times within each dataset, retaining event multiplicity and common draws for all contrasts and seeds. Intervals are percentile intervals conditional on these seeds and queries. They do not estimate uncertainty from new training seeds. No adjustment for multiple comparisons. AUC uses the trapezoidal rule with actual step spacing, divided by 2,000. Validation recovery is the first observed checkpoint at or above the seed-specific Hungarian 2,000-step validation Recall@10.
* Purity is measured before permutation. All methods use the same target groups. High ≥ 0.9, medium ≥ 0.6 and < 0.9, low < 0.6. Separate unsupported rows and out-of-catalog targets. In addition to absolute size bands, match each higher-purity token to the nearest lower-purity token with target events and within 10% of its shared count. Permit reuse. Report the average difference in per-token gains, lower minus higher. Empty cells have no estimate.
