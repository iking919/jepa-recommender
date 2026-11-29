# Experimental Results

## 1. Overview

This document summarizes the experimental comparison between BERT4Rec and Causal JEPA on MovieLens-1M and Amazon Beauty, including additional MovieLens-1M experiments investigating the effect of maximum sequence length.

The experiments evaluate recommendation accuracy, training time, convergence behavior, and GPU memory consumption.

Two experimental groups are reported separately:

1. **Original multi-seed experiments:** Five-seed average validation results for MovieLens-1M and Amazon Beauty.
2. **Sequence-length experiments:** Individual-run held-out test evaluations on MovieLens-1M using maximum sequence lengths of 100, 200, and 400.

These groups have different reporting protocols and should not be combined directly.

**Original multi-seed experimental protocol:**
- Five random seeds: 42, 123, 456, 789, and 2026.
- Models are evaluated using HR@5, HR@10, NDCG@5, and NDCG@10.
- Validation metrics, best epoch, epoch time, and total runtime are reported as five-seed averages.
- GPU memory measurements are individual-run peak measurements, not five-seed averages.
- Cross-seed validation results are reported separately from held-out test evaluations.

**Sequence-length experimental protocol:**
- Dataset: MovieLens-1M.
- Maximum sequence lengths: 100, 200, and 400.
- Architectures: BERT4Rec and Causal JEPA.
- Configurations: baseline and tuned.
- Evaluation metrics: HR@5, HR@10, NDCG@5, and NDCG@10.
- Results reported below are individual-run held-out test evaluations.

## 2. Recommendation Performance and Training Efficiency

### 2.1 Original Five-Seed Experiments

All metrics below represent five-seed averages.

| Dataset | Model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | Avg. Best Epoch | Avg. Epoch Time | Avg. Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MovieLens-1M | BERT4Rec | 0.1979 | 0.2929 | 0.1317 | 0.1621 | 124.0 | 1.69s | 4.22 min |
| MovieLens-1M | Causal JEPA | 0.1707 | 0.2260 | 0.1221 | 0.1399 | 29.0 | 3.61s | 2.95 min |
| Amazon Beauty | BERT4Rec | 0.0595 | 0.0868 | 0.0406 | 0.0494 | 40.6 | 11.04s | 27.59 min |
| Amazon Beauty | Causal JEPA | 0.0396 | 0.0470 | 0.0311 | 0.0335 | 94.8 | 14.59s | 33.24 min |

### 2.2 MovieLens-1M Sequence-Length Experiments

The following table reports held-out test results for the six additional MovieLens-1M experiments.

| Sequence Length | Model | Configuration | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---:|---|---|---:|---:|---:|---:|
| 100 | BERT4Rec | Baseline | 0.0169 | 0.0265 | 0.0108 | 0.0139 |
| 100 | BERT4Rec | Tuned | 0.1765 | 0.2632 | 0.1146 | 0.1426 |
| 200 | BERT4Rec | Baseline | 0.1445 | 0.2260 | 0.0958 | 0.1220 |
| 200 | BERT4Rec | Tuned | 0.1912 | 0.2844 | 0.1263 | 0.1564 |
| 400 | BERT4Rec | Baseline | 0.1540 | 0.2291 | 0.0994 | 0.1233 |
| 400 | BERT4Rec | Tuned | 0.2033 | 0.2983 | 0.1361 | 0.1669 |

### 2.3 Causal JEPA Sequence-Length Results

| Sequence Length | Model | Configuration | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---:|---|---|---:|---:|---:|---:|
| 100 | Causal JEPA | Baseline | 0.1386 | 0.1755 | 0.1010 | 0.1130 |
| 100 | Causal JEPA | Tuned | 0.1475 | 0.1937 | 0.1042 | 0.1192 |
| 200 | Causal JEPA | Baseline | 0.1543 | 0.1935 | 0.1109 | 0.1236 |
| 200 | Causal JEPA | Tuned | 0.1613 | 0.2136 | 0.1148 | 0.1317 |
| 400 | Causal JEPA | Baseline | 0.1642 | 0.2109 | 0.1163 | 0.1314 |
| 400 | Causal JEPA | Tuned | 0.1661 | 0.2210 | 0.1190 | 0.1368 |

## 3. GPU Memory Consumption

The following values represent peak GPU memory consumption from individual reported runs. They should not be interpreted as five-seed averages.

| Dataset | Model | Peak GPU Memory | Reported Seed |
|---|---|---:|---:|
| MovieLens-1M | BERT4Rec | 1.49 GB | 42 |
| MovieLens-1M | Causal JEPA | 1.00 GB | 123 |
| Amazon Beauty | BERT4Rec | 4.83 GB | 123 |
| Amazon Beauty | Causal JEPA | 5.56 GB | 2026 |

Additional per-seed measurements and sequence-length-specific memory measurements are needed before making broader claims about memory scalability.

## 4. Preliminary Findings

### 4.1 Recommendation Accuracy Across Datasets

BERT4Rec achieves higher average validation performance across all four metrics on both MovieLens-1M and Amazon Beauty.

The difference in NDCG@10 is particularly notable:

- **MovieLens-1M:** Causal JEPA is approximately 13.7% below BERT4Rec.
- **Amazon Beauty:** Causal JEPA is approximately 32.2% below BERT4Rec.

This suggests that BERT4Rec currently has a consistent recommendation-accuracy advantage, although the magnitude of that advantage varies across datasets.

### 4.2 Training Efficiency

The computational comparison varies by dataset.

**MovieLens-1M:**
- Causal JEPA has a shorter average total runtime (2.95 vs. 4.22 minutes).
- BERT4Rec has a shorter average epoch time (1.69 vs. 3.61 seconds).
- Causal JEPA reaches its best validation performance substantially earlier.

**Amazon Beauty:**
- BERT4Rec has a shorter average epoch time (11.04 vs. 14.59 seconds).
- BERT4Rec also has a shorter average total runtime (27.59 vs. 33.24 minutes).
- Causal JEPA reaches its best validation performance later.

### 4.3 GPU Memory

On MovieLens-1M, the reported Causal JEPA run uses less peak GPU memory than BERT4Rec (1.00 vs. 1.49 GB).

On Amazon Beauty, the reported Causal JEPA run uses more peak GPU memory than BERT4Rec (5.56 vs. 4.83 GB).

This suggests that the memory advantage is not consistent across datasets. Additional per-seed measurements would be useful before drawing broader conclusions.

### 4.4 Effect of Sequence Length on MovieLens-1M

The additional MovieLens-1M experiments provide an initial view of how maximum sequence length affects recommendation performance.

**Causal JEPA demonstrates a consistent improvement as sequence length increases.**

For the baseline configuration, NDCG@10 increases from 0.1130 at length 100 to 0.1236 at length 200 and 0.1314 at length 400.

The tuned configuration follows the same trend:

- Length 100: 0.1192
- Length 200: 0.1317
- Length 400: 0.1368

BERT4Rec's tuned configuration also improves with sequence length:

- Length 100: 0.1426
- Length 200: 0.1564
- Length 400: 0.1669

The highest observed test NDCG@10 is achieved by tuned BERT4Rec at sequence length 400.

These results suggest that additional user-history context benefits both architectures, with Causal JEPA showing a particularly consistent progression across the three sequence lengths.

**An important anomaly occurs in the BERT4Rec baseline at sequence length 100.**

Its test NDCG@10 is only 0.0139, compared with 0.1220 at length 200 and 0.1233 at length 400. The tuned BERT4Rec model at length 100 achieves 0.1426, suggesting that the poor baseline result is not simply caused by insufficient sequence history.

This discrepancy requires further investigation. The result should be retained in the experimental record, but it should not be treated as representative of BERT4Rec's overall performance until the cause is understood.

### 4.5 Comparison Between BERT4Rec and Causal JEPA

Across the tuned MovieLens-1M sequence-length experiments, BERT4Rec achieves higher test NDCG@10 at every sequence length:

| Sequence Length | BERT4Rec Tuned | Causal JEPA Tuned | Absolute Difference |
|---:|---:|---:|---:|
| 100 | 0.1426 | 0.1192 | 0.0234 |
| 200 | 0.1564 | 0.1317 | 0.0247 |
| 400 | 0.1669 | 0.1368 | 0.0301 |

The accuracy difference increases slightly at longer sequence lengths in these experiments.

However, these are individual-run results rather than multi-seed averages. Additional seeds are needed to establish whether the differences are statistically reliable.

## 5. Research Interpretation

The current results suggest that model performance and computational efficiency depend on the dataset being evaluated.

BERT4Rec consistently achieves stronger recommendation accuracy in the reported experiments, while Causal JEPA's computational advantages are less consistent across datasets.

The MovieLens-1M sequence-length experiments provide additional evidence that user-history length can influence recommendation performance. Both architectures improve when given longer histories, although their performance levels and rates of improvement differ.

One potential explanation is that differences in user-history length, interaction sparsity, and item distributions affect how effectively each architecture learns sequential representations.

A particularly interesting next step is to investigate whether Causal JEPA becomes more competitive when users have substantially longer interaction histories.

The current findings motivate a broader investigation into the relationship between sequential context, representation learning, recommendation accuracy, and computational cost.

## 6. Planned Experiments

The next major experiment will investigate longer user histories using the Music Listening Histories Dataset (MLHD), potentially using MLHD+.

MLHD is particularly relevant because it provides substantially longer listening histories than the MovieLens-1M sequences used in the initial experiments.

The goal is to investigate whether longer user interaction sequences change the relative performance of BERT4Rec and Causal JEPA.

### 6.1 Proposed Sequence-Length Experiments

Proposed maximum sequence lengths:

- 200
- 500
- 1,000

The actual sequence lengths and user-history distributions must be inspected before finalizing these configurations.

### 6.2 Proposed Analyses

- Comparing recommendation performance across sequence lengths.
- Measuring accuracy across user-history-length buckets.
- Comparing training time and peak GPU memory.
- Examining the effects of interaction sparsity and repeated listening events.
- Measuring model parameter counts and inference time.
- Investigating whether longer histories improve Causal JEPA's relative performance.
- Maintaining consistent evaluation protocols across models.

### 6.3 Additional Cross-Domain Investigation

BeerAdvocate is another potential dataset for evaluating recommendation performance in a different domain.

It may provide a useful additional comparison, particularly if its filtered user histories contain sufficient interactions to support longer sequential experiments.

Before adding it to the main experimental comparison, its raw data availability, interaction distribution, filtering criteria, and preprocessing requirements should be established.

## 7. Reporting Notes

- Original MovieLens-1M and Amazon Beauty validation results are five-seed averages, not held-out test results.
- GPU memory measurements are individual-run observations.
- The additional MovieLens-1M sequence-length results are individual-run held-out test evaluations.
- The sequence-length results should not be interpreted as multi-seed averages.
- Held-out test results should be documented separately from validation results used for model selection.
- Dataset-specific preprocessing and configuration details should accompany each experiment.
- Results should only be compared when the underlying experiment configurations and evaluation protocols are verified.
- The BERT4Rec sequence-length-100 baseline anomaly requires investigation and should remain documented.
- Further seeds and statistical comparisons are needed before making definitive claims about architectural differences.

## 8. Overall Research Question

The broader research question is:

**How do user-history characteristics, particularly sequence length and interaction sparsity, influence the recommendation accuracy and computational efficiency of BERT4Rec and Causal JEPA?**

The next phase will investigate this question using longer interaction histories, with particular attention to whether Causal JEPA's accuracy and efficiency characteristics change as sequential context increases.