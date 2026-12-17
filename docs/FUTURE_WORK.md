# Future Work

1. Reduce exact greedy coverage cost and check whether candidate screening or approximate updates preserve selections and task scores.
2. Test matched-budget base/tile allocations and report both candidate-relative retention and end-task scores.
3. Study adaptive Sensitivity weights under a prespecified ablation, including the zero-weight and fixed-weight baselines.
4. Identify input types in which Sensitivity changes selection or accuracy, using held-out annotations and fixed subgroup definitions.
5. Compare efficient Diversity–Coverage combinations at matched wall time and token budget.
6. Isolate how nonlinear projector stages change local geometry, separating feature-space observations from causal interventions.
7. Repeat across architectures, benchmark splits and direct versus many-to-one mappings.
8. Repeat seeds and define primary comparisons before evaluation, with uncertainty across runs and appropriate multiplicity controls.

