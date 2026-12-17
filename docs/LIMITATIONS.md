# Limitations

- Results come from one small VLM and one main experimental seed. The work adapts components from ZOO-Prune and MMTok to a common OneVision candidate set.
- The cohorts are fixed subsets. The 474-question COCO POPE-style set uses annotation-derived labels with no human review. Missing COCO annotations can create mislabeled negatives. The exposure audit covers known identifiers and available exact hashes from earlier records and cannot certify all historical exposure or near-duplicates.
- GQA scoring was corrected after inspecting the experiment. Both scoring variants are preserved. Response format, spacing and ambiguous referents can affect exact match and TextVQA consensus scores. Bootstrap intervals reflect variability in evaluation images, with no multiple-comparison correction or uncertainty across experimental seeds.
- Independent efficiency covers six representative questions on one GTX 1660 SUPER. PyTorch allocator peaks can exceed reported device capacity and cannot establish physical GPU residency. Some Windows dedicated/shared process samples are missing. Speedup is hardware- and workload-specific.
- Mapping validation covers direct token IDs. Generalization to many-to-one interpolation remains unverified. Candidate-level sensitivity ranks were not retained. View-local visualization preserves overlap between the base view and tiles and does not establish causal links between selection location, base preference or task performance.

