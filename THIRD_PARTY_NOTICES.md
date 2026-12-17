# Third-party notices

The project's own code is licensed under the [Apache License, Version 2.0](LICENSE). The notices below apply to the referenced implementations and the corresponding local adaptations. The archived experiments used additional components beyond the code shipped in this package.

## ZOO-Prune / LLaVA

Copyright 2023 Haotian Liu. The referenced LLaVA file carries an Apache-2.0 header, and the pinned LLaVA subdirectory contains the Apache-2.0 license. The verified scope is the LLaVA component. [Pinned reference](https://raw.githubusercontent.com/AIM-SKKU/ZOO-Prune/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/LLaVA/llava/model/llava_arch.py) · [LLaVA license](https://raw.githubusercontent.com/AIM-SKKU/ZOO-Prune/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/LLaVA/LICENSE)

The packaged `src/pruning/sensitivity.py` re-expresses projector central differences and score normalization. Project changes include fixed shared directions generated in CPU FP32, chunked perturbation batches, an FP32 calculation path, and normalization guards. The ZOO-Prune greedy diversity wrapper and GQA evaluator sources remain outside the package.

## MMTok

Copyright (c) 2025 Zoom Communications, Inc. Upstream author credited in the source is Sixun Dong. Apache License, Version 2.0. [Pinned reference](https://raw.githubusercontent.com/Ironieser/MMTok/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/mmtok/core/semantic_selector.py) · [Pinned license](https://raw.githubusercontent.com/Ironieser/MMTok/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/LICENSE)

The packaged `src/pruning/coverage.py` re-expresses the vision–vision row-softmax and greedy coverage operations. Project changes include chunked candidate gains, an optional sensitivity weight and seed token, canonical candidate IDs, and exclusion of the original multimodal JIT pipeline. The packaged `tests/test_coverage.py` retains the vision-only parity reference and uses PyTorch normalization for its isolated fixtures. Both release files carry source and change notices.

## Material retained locally

The DivPrune reproduction referenced the Max–Min initializer. Its pinned root license is CC BY-NC 4.0, while the referenced LLaVA file contains an Apache-2.0 header. The scope of those notices for the DivPrune-specific additions remains unresolved. The release withholds `src/pruning/diversity.py`, `src/pruning/selectors.py`, and `tests/test_selectors.py`; the original files remain in the research workspace. The aggregate tables still describe the archived experiments. [Pinned DivPrune root license](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LICENSE) · [Pinned reference file](https://raw.githubusercontent.com/vbdi/divprune/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py)

PyTorch, NumPy and SciPy are installed separately and retain their own terms. The package does not distribute dependency source or binaries, model weights, benchmark images, or original data.

