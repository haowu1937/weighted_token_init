# Does overlap-weighted token initialization improve retrieval?

**In this experiment, no consistent improvement emerged.** At 2,000 steps Weighted Average had lower mean Recall@10 than Hungarian on all three datasets. Only the Yambda interval excluded zero. Norm preservation closed the observed Yambda deficit, but its advantage over Hungarian remains uncertain.

These are results from a compact CPU experiment with projected collaborative features, residual k-means and a 32-dimensional autoregressive decoder. Each dataset uses the same 4,096 sampled Future queries across three paired seeds. All metrics below are percentages. Differences and intervals are in percentage points (pp).

## RQ1 · Retrieval at 2,000 updates

All methods cover the full training-time candidate catalog. The primary metric counts out-of-catalog targets as misses. The fresh model uses 7,000 joint training updates. Its cost is separate from the warm-start budget.

### Amazon Beauty

| Method | R@10 | R@20 | NDCG@10 | NDCG@20 | Common R@10 |
|---|---:|---:|---:|---:|---:|
| FT-old | 0.578 | 0.920 | 0.265 | 0.352 | 0.764 |
| FT-new | 0.513 | 0.806 | 0.237 | 0.312 | 0.678 |
| Hungarian | 0.529 | 0.854 | 0.239 | 0.320 | 0.700 |
| Max Overlap | 0.431 | 0.708 | 0.226 | 0.295 | 0.570 |
| Uniform Average | 0.521 | 0.716 | 0.265 | 0.315 | 0.689 |
| Weighted Average | 0.505 | 0.911 | 0.240 | 0.343 | 0.667 |
| Norm-preserving | 0.488 | 0.879 | 0.231 | 0.329 | 0.646 |
| Full retraining | 0.448 | 0.643 | 0.225 | 0.275 | 0.592 |

### VK-LSVD

| Method | R@10 | R@20 | NDCG@10 | NDCG@20 | Common R@10 |
|---|---:|---:|---:|---:|---:|
| FT-old | 0.871 | 1.522 | 0.404 | 0.568 | 1.461 |
| FT-new | 0.863 | 1.571 | 0.386 | 0.563 | 1.447 |
| Hungarian | 0.895 | 1.619 | 0.398 | 0.580 | 1.502 |
| Max Overlap | 0.863 | 1.392 | 0.406 | 0.537 | 1.447 |
| Uniform Average | 0.643 | 1.204 | 0.303 | 0.446 | 1.078 |
| Weighted Average | 0.854 | 1.546 | 0.415 | 0.590 | 1.433 |
| Norm-preserving | 0.887 | 1.489 | 0.430 | 0.582 | 1.488 |
| Full retraining | 0.781 | 1.253 | 0.361 | 0.481 | 1.310 |

### Yambda

| Method | R@10 | R@20 | NDCG@10 | NDCG@20 | Common R@10 |
|---|---:|---:|---:|---:|---:|
| FT-old | 0.757 | 1.164 | 0.411 | 0.513 | 0.834 |
| FT-new | 0.627 | 0.806 | 0.325 | 0.369 | 0.691 |
| Hungarian | 0.635 | 0.879 | 0.345 | 0.406 | 0.699 |
| Max Overlap | 0.545 | 0.757 | 0.282 | 0.336 | 0.601 |
| Uniform Average | 0.187 | 0.334 | 0.084 | 0.121 | 0.206 |
| Weighted Average | 0.439 | 0.684 | 0.225 | 0.287 | 0.484 |
| Norm-preserving | 0.684 | 0.887 | 0.354 | 0.405 | 0.753 |
| Full retraining | 0.521 | 0.863 | 0.314 | 0.400 | 0.574 |

### Paired contrasts in Recall@10

Each contrast subtracts the second method from the first. Each 95% interval resamples users 5,000 times and uses the same sampled users across methods and seeds. These intervals are conditional on the three seeds. Multiple comparisons are unadjusted.

| Dataset | Contrast | 2026 | 2027 | 2028 | Mean | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Amazon Beauty | weighted − hungarian | +0.000 | +0.098 | -0.171 | -0.024 | [-0.151, +0.092] |
| Amazon Beauty | max − hungarian | +0.220 | -0.098 | -0.415 | -0.098 | [-0.216, +0.016] |
| Amazon Beauty | weighted − max | -0.220 | +0.195 | +0.244 | +0.073 | [-0.057, +0.203] |
| Amazon Beauty | weighted − uniform | -0.146 | +0.146 | -0.049 | -0.016 | [-0.158, +0.118] |
| Amazon Beauty | norm − weighted | +0.098 | -0.098 | -0.049 | -0.016 | [-0.130, +0.097] |
| Amazon Beauty | norm − hungarian | +0.098 | +0.000 | -0.220 | -0.041 | [-0.162, +0.081] |
| VK-LSVD | weighted − hungarian | +0.000 | -0.073 | -0.049 | -0.041 | [-0.139, +0.057] |
| VK-LSVD | max − hungarian | +0.073 | -0.049 | -0.122 | -0.033 | [-0.162, +0.090] |
| VK-LSVD | weighted − max | -0.073 | -0.024 | +0.073 | -0.008 | [-0.114, +0.098] |
| VK-LSVD | weighted − uniform | +0.122 | +0.073 | +0.439 | +0.212 | [+0.073, +0.366] |
| VK-LSVD | norm − weighted | +0.098 | +0.049 | -0.049 | +0.033 | [-0.057, +0.123] |
| VK-LSVD | norm − hungarian | +0.098 | -0.024 | -0.098 | -0.008 | [-0.107, +0.090] |
| Yambda | weighted − hungarian | -0.244 | -0.073 | -0.269 | -0.195 | [-0.315, -0.075] |
| Yambda | max − hungarian | -0.049 | -0.073 | -0.146 | -0.090 | [-0.202, +0.016] |
| Yambda | weighted − max | -0.195 | +0.000 | -0.122 | -0.106 | [-0.208, -0.008] |
| Yambda | weighted − uniform | +0.342 | +0.195 | +0.220 | +0.252 | [+0.137, +0.374] |
| Yambda | norm − weighted | +0.244 | +0.146 | +0.342 | +0.244 | [+0.129, +0.371] |
| Yambda | norm − hungarian | +0.000 | +0.073 | +0.073 | +0.049 | [-0.056, +0.157] |

Weighted beat Uniform on VK-LSVD and Yambda. This establishes that source shares matter relative to equal weights in those comparisons. It does not show that mixing beats copying the largest contributor. On Yambda, Weighted trailed Max Overlap by 0.106 pp. No dataset showed a clear Max Overlap gain over Hungarian.

### What changed when row norms were restored?

The mean initial output-row norm among supported first tokens on Yambda was 1.063 for Hungarian, 0.487 for Weighted and 1.064 for Norm-preserving. Restoring both input and output norms increased Yambda Recall@10 by 0.244 pp over Weighted. Its difference from Hungarian was +0.049 pp with a 95% interval of [−0.056, +0.157]. These observations motivate separating input and output rescaling in a follow-up. They do not isolate which matrix matters.

## RQ2 · Recovery and persistence

![Mean Future Recall and NDCG at 10 over six checkpoints](results/curves.svg)

The normalized trapezoidal area over 0–2,000 steps is in Recall@10 percent. “First step” lists the validation crossing of the seed-specific Hungarian threshold in 2026, 2027 and 2028 order. A dash means it was never reached by 5,000 steps.

| Dataset | Method | AUC | Step 0 | Step 5,000 | First step |
|---|---:|---:|---:|---:|---:|
| Amazon Beauty | FT-old | 0.604 | 0.285 | 0.496 | 100 / 1000 / 2000 |
| Amazon Beauty | Hungarian | 0.269 | 0.065 | 0.439 | 1000 / 2000 / 2000 |
| Amazon Beauty | Max Overlap | 0.255 | 0.057 | 0.505 | 5000 / 2000 / 5000 |
| Amazon Beauty | Weighted Average | 0.395 | 0.065 | 0.505 | 1000 / 500 / 2000 |
| Amazon Beauty | Norm-preserving | 0.352 | 0.098 | 0.488 | 1000 / 2000 / 5000 |
| VK-LSVD | FT-old | 0.812 | 0.382 | 0.911 | 5000 / 500 / 1000 |
| VK-LSVD | Hungarian | 0.746 | 0.024 | 0.871 | 2000 / 2000 / 500 |
| VK-LSVD | Max Overlap | 0.710 | 0.016 | 0.895 | 2000 / 500 / 500 |
| VK-LSVD | Weighted Average | 0.704 | 0.008 | 0.798 | 2000 / — / 500 |
| VK-LSVD | Norm-preserving | 0.720 | 0.000 | 0.871 | 1000 / 500 / 100 |
| Yambda | FT-old | 0.681 | 0.529 | 0.822 | 500 / 500 / 2000 |
| Yambda | Hungarian | 0.338 | 0.008 | 0.814 | 2000 / 2000 / 2000 |
| Yambda | Max Overlap | 0.256 | 0.008 | 0.871 | 2000 / 5000 / 5000 |
| Yambda | Weighted Average | 0.239 | 0.024 | 0.781 | 5000 / 5000 / 5000 |
| Yambda | Norm-preserving | 0.364 | 0.016 | 0.854 | 2000 / 5000 / 2000 |

Weighted had a larger early area than Hungarian only on Beauty. On Yambda all three Weighted runs first reached the reference at 5,000 steps. Its mean gap to Hungarian narrowed from −0.195 pp at 2,000 to −0.033 pp at 5,000. FT-old had the highest early area in all three datasets. The checkpoint spacing limits the precision of recovery times.

## RQ3 · Purity of the refreshed target token

The proposed high-to-low trend cannot be established. For Beauty and VK-LSVD, all tokens in the first three positions were low purity. Yambda had medium and low first tokens, and only low tokens in positions two and three. No first-position token reached high purity. The disambiguation suffix has a different role and should be interpreted separately.

For Yambda, the first-token groups below use the original refreshed IDs and exclude the 379 targets outside the trained catalog. Differences are Weighted minus the indicated method at step 2,000.

| Seed | Purity | Tokens | Events | ΔR vs Hung. | ΔR vs Max | ΔN vs Hung. | ΔN vs Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026 | medium | 17 | 137 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2026 | low | 175 | 3580 | -0.279 | -0.223 | -0.162 | -0.139 |
| 2027 | medium | 20 | 184 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2027 | low | 172 | 3533 | -0.085 | +0.000 | -0.065 | +0.014 |
| 2028 | medium | 23 | 222 | +0.000 | +0.000 | +0.000 | +0.000 |
| 2028 | low | 169 | 3495 | -0.315 | -0.143 | -0.191 | -0.073 |

Matching medium tokens to low tokens within 10% of shared count gave 15, 19 and 19 pairs. The lower-purity gain relative to Hungarian was smaller in 2026 and equal in 2027 and 2028. Sparse hits and absent high-purity groups limit inference. Unsupported rows occurred only at the suffix and accounted for zero sampled Future targets across all runs.

## Scope and reproducibility

* Each dataset uses 2,048 validation and 4,096 Future queries. Beauty, VK-LSVD and Yambda have 2,995, 3,772 and 2,641 distinct sampled Future users. Common-target counts are 3,097, 2,442 and 3,717. Sampling uncertainty remains substantial at these hit rates.
* All 9 Base runs completed. All 63 warm-start runs and 9 fresh runs passed rank-level checks. Across the nine dataset-seed combinations the fresh runs took 80.1 seconds of measured training time, compared with 58.1 for Base and 58.0 for Weighted through 5,000 fine-tuning steps. Times exclude token fitting, evaluation and checkpoint writes. CPU contention varied.
* These budgets limit Yambda in particular. A Base run samples 160,000 examples with replacement from over 17.6 million eligible training events. This experiment evaluates a fixed-step regime. It cannot establish the ranking of methods after convergence.
* [Data, model, hyperparameters and execution details](README.md) · [Per-seed metrics and positional cross-entropy](results/curves.csv) · [Paired intervals for both denominators](results/effects.csv) · [Recovery](results/recovery.csv) · [Norms](results/norms.csv) · [Purity by position and size](results/purity.csv) · [Count-matched comparisons](results/matched.csv) · [Coverage](results/coverage.csv) · [Training time](results/cost.csv)
