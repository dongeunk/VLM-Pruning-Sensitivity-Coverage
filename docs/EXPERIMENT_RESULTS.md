# Experiment Results

Phase 8 completed 18,258 generations across 1,074 questions. GQA was rescored post-hoc using pinned ZOO-Prune normalization. Results under both scoring rules and the independent efficiency protocol are retained.

## Final performance with corrected GQA

| Retention | Method | POPE F1 | GQA Accuracy | TextVQA Accuracy | Avg. Rel. |
|---:|---|---:|---:|---:|---:|
| 11.1% | Full Model | 88.06% | 56.67% | 62.70% | 100.00% |
| 11.1% | Random | 80.99% | 48.00% | 35.80% | 77.93% |
| 11.1% | Sensitivity-only | 74.94% | 38.00% | 41.00% | 72.52% |
| 11.1% | Diversity-only Post | 84.76% | 47.33% | 33.13% | 77.54% |
| 11.1% | ZOO-Prune Post | 84.29% | 48.67% | 38.90% | 81.21% |
| 11.1% | Coverage-only Pre | 86.26% | 49.67% | 43.53% | 85.01% |
| 11.1% | Ours Pre | 84.62% | 47.67% | 44.73% | 83.85% |
| 11.1% | Coverage-only Post | 85.85% | 52.67% | 47.63% | 88.80% |
| 11.1% | Ours Post | 83.41% | 51.00% | 50.83% | 88.60% |
| 22.2% | Full Model | 88.06% | 56.67% | 62.70% | 100.00% |
| 22.2% | Random | 85.71% | 47.33% | 41.63% | 82.42% |
| 22.2% | Sensitivity-only | 82.89% | 40.33% | 47.10% | 80.14% |
| 22.2% | Diversity-only Post | 87.65% | 48.33% | 40.97% | 83.39% |
| 22.2% | ZOO-Prune Post | 85.65% | 49.33% | 47.87% | 86.89% |
| 22.2% | Coverage-only Pre | 87.32% | 50.33% | 48.27% | 88.32% |
| 22.2% | Ours Pre | 86.32% | 51.00% | 50.63% | 89.59% |
| 22.2% | Coverage-only Post | 86.12% | 52.33% | 55.83% | 93.07% |
| 22.2% | Ours Post | 84.62% | 53.33% | 58.40% | 94.45% |

## Original strict GQA scoring

| Retention | Method | POPE F1 | GQA Accuracy | TextVQA Accuracy | Avg. Rel. |
|---:|---|---:|---:|---:|---:|
| 11.1% | Full Model | 88.06% | 25.00% | 62.70% | 100.00% |
| 11.1% | Random | 80.99% | 20.33% | 35.80% | 76.80% |
| 11.1% | Sensitivity-only | 74.94% | 17.00% | 41.00% | 72.83% |
| 11.1% | Diversity-only Post | 84.76% | 19.00% | 33.13% | 75.03% |
| 11.1% | ZOO-Prune Post | 84.29% | 18.33% | 38.90% | 77.03% |
| 11.1% | Coverage-only Pre | 86.26% | 21.33% | 43.53% | 84.24% |
| 11.1% | Ours Pre | 84.62% | 19.67% | 44.73% | 82.03% |
| 11.1% | Coverage-only Post | 85.85% | 23.00% | 47.63% | 88.49% |
| 11.1% | Ours Post | 83.41% | 24.67% | 50.83% | 91.49% |
| 22.2% | Full Model | 88.06% | 25.00% | 62.70% | 100.00% |
| 22.2% | Random | 85.71% | 17.33% | 41.63% | 77.69% |
| 22.2% | Sensitivity-only | 82.89% | 15.67% | 47.10% | 77.31% |
| 22.2% | Diversity-only Post | 87.65% | 16.33% | 40.97% | 76.73% |
| 22.2% | ZOO-Prune Post | 85.65% | 15.67% | 47.87% | 78.76% |
| 22.2% | Coverage-only Pre | 87.32% | 18.67% | 48.27% | 83.61% |
| 22.2% | Ours Pre | 86.32% | 17.33% | 50.63% | 82.71% |
| 22.2% | Coverage-only Post | 86.12% | 20.33% | 55.83% | 89.40% |
| 22.2% | Ours Post | 84.62% | 19.67% | 58.40% | 89.30% |

## Paired image-cluster bootstrap

Entries are changes in percentage points followed by percentile 95% intervals. POPE reports F1. Avg. Rel. is the average of benchmark ratios to Full. We used 10,000 draws, seed 42, and did not adjust for multiple comparisons.

| Retention | Comparison (first minus second) | POPE F1 | GQA Accuracy | TextVQA Accuracy | Avg. Rel. |
|---:|---|---:|---:|---:|---:|
| 11.1% | Sensitivity-only ? Random | -6.05 [-10.81, -1.43] | -10.00 [-15.33, -5.00] | +5.20 [-0.37, +10.67] | -5.41 [-9.91, -0.85] |
| 11.1% | Ours Post ? Ours Pre | -1.20 [-3.49, +1.09] | +3.33 [-1.00, +7.67] | +6.10 [+1.93, +10.37] | +4.75 [+1.34, +8.14] |
| 11.1% | Coverage-only Post ? Coverage-only Pre | -0.40 [-2.65, +1.83] | +3.00 [-1.33, +7.33] | +4.10 [+0.00, +8.30] | +3.79 [+0.36, +7.15] |
| 11.1% | Ours Post ? Coverage-only Post | -2.44 [-4.49, -0.48] | -1.67 [-5.33, +1.67] | +3.20 [-0.20, +6.60] | -0.20 [-3.03, +2.64] |
| 11.1% | Coverage-only Post ? Diversity-only Post | +1.09 [-2.57, +4.56] | +5.33 [+0.67, +10.00] | +14.50 [+9.90, +19.33] | +11.26 [+7.39, +15.16] |
| 11.1% | Ours Post ? ZOO-Prune Post | -0.87 [-3.96, +2.25] | +2.33 [-1.67, +6.67] | +11.93 [+7.17, +16.77] | +7.39 [+3.60, +11.17] |
| 22.2% | Sensitivity-only ? Random | -2.82 [-6.47, +0.88] | -7.00 [-11.67, -2.67] | +5.47 [+0.17, +10.83] | -2.28 [-6.33, +1.82] |
| 22.2% | Ours Post ? Ours Pre | -1.71 [-4.01, +0.55] | +2.33 [-1.33, +6.00] | +7.77 [+4.07, +11.50] | +4.86 [+1.80, +7.93] |
| 22.2% | Coverage-only Post ? Coverage-only Pre | -1.20 [-3.40, +0.93] | +2.00 [-1.33, +5.33] | +7.57 [+3.53, +11.67] | +4.75 [+1.77, +7.82] |
| 22.2% | Ours Post ? Coverage-only Post | -1.51 [-4.02, +0.89] | +1.00 [-2.00, +4.00] | +2.57 [-0.53, +5.73] | +1.38 [-1.16, +3.99] |
| 22.2% | Coverage-only Post ? Diversity-only Post | -1.52 [-4.22, +1.03] | +4.00 [+0.00, +8.33] | +14.87 [+10.13, +19.80] | +9.68 [+6.11, +13.37] |
| 22.2% | Ours Post ? ZOO-Prune Post | -1.03 [-3.34, +1.33] | +4.00 [+0.33, +8.00] | +10.53 [+6.33, +14.80] | +7.56 [+4.17, +10.89] |

## Base / AnyRes distribution

Each cell below is the percent of selected tokens in the base view. Aggregation weights question and token counts, so the six POPE questions per image remain in the denominator. The detailed CSV includes eligible base share and retention within each view type.

| Retention | Method | POPE | GQA | TextVQA |
|---:|---|---:|---:|---:|
| 11.1% | Random | 30.0% | 34.2% | 13.5% |
| 11.1% | Sensitivity-only | 79.1% | 80.7% | 47.8% |
| 11.1% | Diversity-only Post | 19.6% | 23.4% | 14.7% |
| 11.1% | Coverage-only Pre | 29.8% | 37.0% | 15.9% |
| 11.1% | Coverage-only Post | 32.5% | 41.1% | 17.6% |
| 11.1% | ZOO-Prune Post | 45.3% | 52.9% | 28.0% |
| 11.1% | Ours Pre | 47.7% | 58.4% | 24.8% |
| 11.1% | Ours Post | 51.9% | 62.5% | 26.9% |
| 22.2% | Random | 29.4% | 33.6% | 13.2% |
| 22.2% | Sensitivity-only | 67.4% | 71.5% | 37.2% |
| 22.2% | Diversity-only Post | 20.9% | 25.0% | 14.4% |
| 22.2% | Coverage-only Pre | 29.2% | 35.7% | 16.9% |
| 22.2% | Coverage-only Post | 28.1% | 34.8% | 17.8% |
| 22.2% | ZOO-Prune Post | 38.8% | 45.9% | 23.5% |
| 22.2% | Ours Pre | 42.3% | 51.6% | 23.7% |
| 22.2% | Ours Post | 43.8% | 53.0% | 25.3% |

## Independent efficiency

The detailed table records the median and range of three isolated requests per condition, Full-relative speedup for the same question, and vision/projector, Sensitivity, Similarity/Coverage, selection, prefill and decode timings. CUDA allocator peaks and Windows process samples have separate columns.

| TextVQA p90 | E2E median (s) | Speedup vs Full | Sensitivity (ms) | Similarity/Coverage (ms) | Selection (ms) | Prefill (ms) | Decode (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 49.00 | 1.00 | ? | ? | ? | 37597.49 | 25.81 |
| ZOO-Prune Post | 15.08 | 3.25 | 1228.59 | 25.98 | 122.14 | 2221.73 | 21.56 |
| Coverage-only Post | 17.55 | 2.79 | ? | 32.51 | 3890.81 | 2215.18 | 22.32 |
| Ours Post | 18.89 | 2.59 | 1227.84 | 33.18 | 3907.53 | 2222.04 | 21.77 |

## Source tables

- [Final performance, both scoring rules](../results/FINAL_PERFORMANCE.csv)
- [Focal bootstrap intervals](../results/FOCAL_BOOTSTRAP.csv)
- [Base and tile denominators and retention](../results/BASE_TILE_AGGREGATES.csv)
- [Six-question independent efficiency summary](../results/INDEPENDENT_EFFICIENCY_SUMMARY.csv)
- [Verification and source digests](../results/VERIFICATION.json)
