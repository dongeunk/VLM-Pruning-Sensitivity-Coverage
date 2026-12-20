# 제3자 코드 및 저작권 고지 (Third-party notices)

프로젝트 자체 코드는 [Apache License, Version 2.0](LICENSE)을 적용한다. 아래는 참고한 원구현과 그에 대응하는 로컬 변경 사항에 대한 안내다. 기존 연구 실험에는 현재 공개하는 코드 이외의 구성 요소도 사용되었다. 정확한 고지를 보존하기 위해 기존 영문 원문을 아래 접을 수 있는 영역에 함께 유지한다.

## ZOO-Prune / LLaVA

Copyright 2023 Haotian Liu. 참조 LLaVA 파일에 Apache-2.0 헤더가 있고, 고정 LLaVA 하위 디렉터리에 Apache-2.0 라이선스가 있다. 확인 범위는 LLaVA 구성 요소이다. [고정 참조 파일](https://raw.githubusercontent.com/AIM-SKKU/ZOO-Prune/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/LLaVA/llava/model/llava_arch.py) · [LLaVA 라이선스](https://raw.githubusercontent.com/AIM-SKKU/ZOO-Prune/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/LLaVA/LICENSE)

공개 `src/pruning/sensitivity.py`는 Projector의 중앙차분 및 점수 정규화를 재구현했다. 변경 사항은 CPU FP32의 고정 공통 방향, 교란 입력 묶음 처리, FP32 계산 경로 및 정규화 예외 방지 로직이다. ZOO-Prune의 순차 다양성 선택기와 GQA 평가기 원본 코드는 패키지에서 제외했다.

## MMTok

Copyright (c) 2025 Zoom Communications, Inc. 원본 소스에 표시된 작성자는 Sixun Dong이다. Apache License, Version 2.0. [고정 참조 파일](https://raw.githubusercontent.com/Ironieser/MMTok/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/mmtok/core/semantic_selector.py) · [고정 라이선스](https://raw.githubusercontent.com/Ironieser/MMTok/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/LICENSE)

공개 `src/pruning/coverage.py`는 Vision–Vision 행별 Softmax와 순차 커버리지 선택 연산을 재구현했다. 변경 사항은 후보별 이득 묶음 계산, 선택적 민감도 가중치와 초기 토큰, 정규화된 후보 ID 체계, 기존 멀티모달 JIT 실행 경로 제외다. `tests/test_coverage.py`에는 Vision-only 수치 일치 참조를 유지하고 개별 테스트 입력에서 PyTorch 정규화를 사용했다. 두 공개 파일에는 출처 및 변경 사항을 표시했다.

## 공개하지 않고 로컬에 보존한 자료

DivPrune의 Max–Min 초기화 코드를 참고했다. 고정 루트 라이선스는 CC BY-NC 4.0이며 참조 LLaVA 파일에는 Apache-2.0 헤더가 있다. DivPrune에서 추가한 코드에 어떤 고지가 적용되는지는 미확정이다. 따라서 `src/pruning/diversity.py`, `src/pruning/selectors.py`, `tests/test_selectors.py`는 공개 대상에서 제외하고 원본을 로컬에 보존했다. 공개 집계는 전체 보관 실험 결과를 기록한다. [DivPrune 루트 라이선스](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LICENSE) · [고정 참조 파일](https://raw.githubusercontent.com/vbdi/divprune/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py)

PyTorch, NumPy, SciPy는 별도로 설치하며 각자의 이용 조건을 따른다. 이 패키지는 의존성의 소스나 바이너리, 모델 가중치 및 벤치마크 원본 데이터셋을 배포하지 않는다. 예외적으로 C14 및 F22-B의 원본 사진을 바탕으로 제작한 토큰 선택 시각화는 각 사진의 CC BY 2.0 조건에 따라 공개한다. [README 5절](README.md#5-sensitivity--coverage의-장점과-한계)에 사진별 저작자, 출처, 라이선스 및 수정 사항을 명시했다.

<details>
<summary>시각화 추가 이전의 영문 고지 원문 (Original third-party notices, before the qualitative figures were added)</summary>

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

</details>
