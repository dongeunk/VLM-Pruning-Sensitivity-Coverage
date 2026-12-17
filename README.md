# Investigating the Role of Projector Sensitivity, Coverage, and Feature Space in Visual Token Pruning for VLMs

This study asks whether projector sensitivity helps choose visual tokens, whether vision–vision coverage improves on diversity, and whether selection works better before or after projection.
We adapt ZOO-Prune sensitivity and the vision–vision term of MMTok to a shared set of OneVision tokens. Our weighted variant uses sensitivity to initialize greedy coverage and to weight subsequent marginal gains.

Experiments use pinned LLaVA-OneVision Qwen2-0.5B in FP16, FP32 sensitivity, eight pruning methods at 11.1% and 22.2% retention, and one Full result per question. The 1,074 questions comprise 474 annotation-derived COCO POPE-style questions, 300 balanced GQA validation questions and 300 TextVQA validation questions. The study completed 18,258 generation conditions.

GQA accuracy below uses a post-hoc scoring correction aligned with pinned ZOO-Prune case and punctuation settings. Strict scores remain available. Avg. Rel. is the mean of the three benchmark scores divided by their respective Full scores.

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

## Key figures

![Average relative performance by visual-token retention budget](figures/accuracy/01_average_relative.png)

![Paired sensitivity comparisons with 95% confidence intervals](figures/accuracy/05_sensitivity.png)

![Share of selected tokens in the base view and AnyRes tiles](figures/additional/base_tile_share.png)

## Findings

- Coverage-only Post exceeded Diversity-only Post by 11.26 and 9.68 percentage points of Avg. Rel. at 11.1% and 22.2%.
- Ours Post exceeded ZOO-Prune Post by 7.39 and 7.56 points of Avg. Rel. POPE F1 was lower at both retentions.
- Ours Post exceeded Ours Pre by 4.75 and 4.86 points of Avg. Rel. Adding sensitivity to Post coverage changed Avg. Rel. by −0.20 percentage points at 11.1% retention (95% CI [−3.03, +2.64]) and +1.38 at 22.2% (95% CI [−1.16, +3.99]). Both paired image-bootstrap intervals included zero.
- In one representative TextVQA p90 request at 22.2%, Full, ZOO-Prune Post, Coverage-only Post and Ours Post took 49.00, 15.08, 17.55 and 18.89 s respectively (median of three). Ours Post spent about 3.91 s in selection versus 0.12 s for ZOO-Prune Post. The independent latency study covers six questions.

### Base-view concentration

The values below are the percentages of selected tokens in the base view. Each cell shows POPE-style / GQA / TextVQA in that order.

| Method | 11.1% retention | 22.2% retention |
|---|---:|---:|
| Random | 30.0% / 34.2% / 13.5% | 29.4% / 33.6% / 13.2% |
| Sensitivity-only | 79.1% / 80.7% / 47.8% | 67.4% / 71.5% / 37.2% |
| Coverage-only Post | 32.5% / 41.1% / 17.6% | 28.1% / 34.8% / 17.8% |
| Ours Post | 51.9% / 62.5% / 26.9% | 43.8% / 53.0% / 25.3% |

These are token-weighted shares across questions, including repeated POPE-style questions for each image. The relationship between base-view concentration and accuracy remains unverified.

## Reproduction and scope

See the [reproduction guide](docs/REPRODUCIBILITY.md), [methods](docs/METHODOLOGY.md), [full statistics](docs/EXPERIMENT_RESULTS.md), [Korean report](docs/RESEARCH_REPORT_KO.md), [limitations](docs/LIMITATIONS.md) and [follow-up questions](docs/FUTURE_WORK.md).
Full end-to-end GPU reproduction from a clean release checkout remains unverified. The aggregate verifier and selector unit tests have been checked on CPU. [Upstream code and licenses](docs/UPSTREAM_SOURCES.md)

## License and release scope

Project-owned code is available under [Apache-2.0](LICENSE). This package includes the Coverage and Sensitivity components. The Diversity implementation and its selector entry point are retained locally pending clarification of the DivPrune notices. The reported results come from the full archived experiment. [Third-party notices](THIRD_PARTY_NOTICES.md)

The study uses a single model, a fixed seed and benchmark subsets. COCO POPE-style labels were not human-reviewed. Independent efficiency is hardware-specific. Planned extensions include cheaper greedy coverage, balanced base/tile allocations, adaptive sensitivity, and repeated seeds.
