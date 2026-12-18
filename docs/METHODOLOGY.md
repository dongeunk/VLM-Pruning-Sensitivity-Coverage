# 실험 방법론

이 문서는 README의 설명을 더 구체적으로 재현할 수 있도록 모델 설정, 선택 기준의 수식, 채점 방식과 독립 효율성 측정을 정리한다.

## 1. 모델과 시각 토큰 후보

`llava-hf/llava-onevision-qwen2-0.5b-ov-hf`의 리비전 `74dd0bf867a4cda7950c17663794267c60cf4b40`을 사용했다. 가중치는 FP16, Attention은 SDPA, 배치 크기는 1, 답변 생성은 결정적 디코딩으로 고정했다.

비전 인코더는 이미지 패치의 특징 X를 출력한다. 두 개의 Linear 층과 중간 GELU 활성화 함수로 구성된 Projector는 X를 Qwen2 언어모델에 전달할 특징 Y로 변환한다. OneVision의 고정 Processor는 이미지 전체를 축소한 Base view와 AnyRes Tile을 만든다. Packing 과정에서는 Tile 격자를 합치고 패딩 영역을 제거한 뒤 학습된 이미지 줄바꿈 토큰(image-newline)을 삽입한다. [OneVision 논문](https://arxiv.org/abs/2408.03326) · [고정 모델](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/74dd0bf867a4cda7950c17663794267c60cf4b40)

X, Y 및 Sensitivity는 Packing 후 직접 살아남은 내용 토큰 ID를 기준으로 맞춘다. 검증된 매핑은 Base view, Tile 내 위치 및 구조 행을 보존한다. N은 선택 가능한 내용 토큰 수이며, 남길 토큰 수 K는 유지율에 따라 max(1, floor(N/9)) 또는 max(1, floor(2N/9))이다. 선택한 토큰의 원래 Packing 순서를 유지하고 구조적 줄바꿈 토큰과 텍스트 토큰은 모두 보존한다. 생성 전에 제거된 내용 토큰에 대응하는 Placeholder도 제거하며, 기존 생성 함수는 길이가 짧아진 입력을 받아 실행된다.

Hook으로 실제 언어모델 Prefill 및 KV-cache 길이를 확인했다. Phase 7-C2에서 K=N(토큰을 전혀 제거하지 않는 조건)은 검증한 형상에서 첫 Logits, 생성 ID, KV 길이 모두 Full과 일치했다. 여러 토큰을 하나로 보간하는 다대일 매핑 정책은 아직 검증하지 않았다. 원래 실험 실행 경로에는 검증된 OneVision 매핑과 생성 Hook이 사용됐다.

## 2. 민감도(Sensitivity)

민감도는 Projector에 입력되는 토큰을 조금 변화시켰을 때 출력이 얼마나 변하는지를 측정한다.

Projector를 M, 토큰을 xᵢ라고 하자. 입력에 크기 h만큼 정규화된 방향 uⱼ를 더하거나 빼고 출력 차이를 계산한다. 이 변화량의 L2 norm을 여러 방향에서 평균한다.

$$
s_i = \frac{1}{m}\sum_{j=1}^{m}\left\|\frac{M(x_i+h u_j)-M(x_i-h u_j)}{2h}\right\|_2
$$

uⱼ는 독립적으로 뽑은 가우시안 벡터를 길이 1로 정규화한 것이며, 모든 후보에서 같은 방향 집합을 사용한다. m=64, h=0.01, Seed 42를 고정하고 CPU에서 FP32 방향을 생성해 여러 교란 입력을 묶어서 평가한다. 모델의 원래 Projector를 FP32로 복사하고 FP32의 X를 사용해 Sensitivity를 계산한다.

Phase 3의 두 프로브에서는 FP16 교란 입력 원소의 약 71–74%가 반올림으로 인해 원래 값과 같아졌다. 선택한 교란 크기에서 FP32 계산을 사용하면 이 문제가 완화됐다. 퇴화하지 않는 민감도 점수는 Min-Max 방식으로 0~1 범위의 가중치 wᵢ로 정규화한다. 유한하지 않거나 거의 일정한 점수는 기존 예외 방지 로직으로 처리한다.

이 값은 Projector의 출력 변화량을 나타낸다. 질문에 직접적으로 얼마나 중요한 토큰인지를 검증한 점수는 아니다. Ours Pre와 Ours Post는 같은 후보별 Sensitivity 점수를 사용한다. Pre/Post에 따라 Sensitivity 계산 위치나 교란 방법이 바뀌지 않는다.

[ZOO-Prune §3.3](https://arxiv.org/html/2509.24837#S3.SS3) · [고정 ZOO-Prune 구현](https://github.com/AIM-SKKU/ZOO-Prune/blob/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/LLaVA/llava/model/llava_arch.py) · [공개 Sensitivity 코드](../src/pruning/sensitivity.py)

## 3. 다양성(Diversity)

Diversity는 선택된 토큰들과 다른 특징을 가진 토큰을 우선 선택하는 기준이다.

- **Diversity-only Post:** Projector 이후 특징에서 다른 토큰까지의 가장 가까운 코사인 거리가 가장 큰 토큰을 먼저 고른다. 이후에는 선택된 집합까지의 최소 거리 중 가장 큰 후보를 하나씩 추가한다(Max–Min).
- **ZOO-Prune Post:** 민감도가 가장 큰 토큰부터 선택하고, Max–Min 거리 점수에 wᵢ를 곱해 이후 후보를 고른다.
- **Random:** 고정 Seed로 무작위 선택한다.
- **Sensitivity-only:** wᵢ의 크기 순서대로 선택한다.

작은 공통 입력과 일치하는 방향 집합에서 참조 FP32 연산 순서를 대조했다. 원래 전체 런타임, 저랭크 옵션, 원래 정밀도 및 논문의 벤치마크 점수 재현은 검증하지 않았다. DivPrune 관련 Diversity 및 통합 선택기 코드는 라이선스 검토가 끝날 때까지 공개하지 않는다. [DivPrune 참조 구현](https://github.com/vbdi/divprune/blob/799e2d950aa01ba7860907f5a6d86061f885dca6/LLaVA/llava/model/llava_arch.py)

## 4. 커버리지(Coverage)와 결합 방법

Coverage는 선택된 토큰들이 다른 원본 토큰을 얼마나 잘 대표하는지 평가하는 기준이다. Pre의 X 또는 Post의 Y를 행별로 정규화한 특징 zᵢ를 사용한다. 두 토큰의 코사인 유사도에 온도 0.2를 적용하고 행별 Softmax로 Q를 계산한다.

$$
Q_{ij}=\operatorname{softmax}_{j}(\cos(z_i,z_j)/0.2)
$$

선택한 토큰 집합을 S라고 하면, 원본 토큰 i마다 S의 토큰 중 가장 높은 유사도를 구해 평균한다. 빈 집합에서는 Coverage를 0으로 둔다.

$$
F(S)=\frac{1}{N}\sum_{i=1}^{N}\max_{j\in S}Q_{ij}
$$

새 후보 j를 추가했을 때 Coverage가 늘어나는 정도를 한계 이득(Delta F)이라고 한다.

$$
\Delta F(j\mid S)=F(S\cup\{j\})-F(S)
$$

- **Coverage-only:** 한계 이득이 가장 큰 후보를 하나씩 추가한다.
- **Ours(결합 방법):** 민감도가 가장 큰 후보부터 시작한다. 이후에는 한계 이득에 민감도 가중치 wⱼ를 곱한 값이 가장 큰 후보를 하나씩 추가한다.

**Coverage Pre/Post 비교:** Pre는 zᵢ를 Projector 입력 X에서, Post는 Projector 출력 Y에서 얻는다. 같은 원래 토큰 ID와 예산, Coverage 목적함수 및 온도(0.2)를 사용한다. Ours에서는 Sensitivity 점수도 동일하게 유지하고 Coverage 계산에 쓰는 특징만 바꾼다. Coverage-only에는 Sensitivity가 없다. 어느 조건이든 선택한 ID의 Projector 출력 Y를 LLM에 전달한다. MMTok 대조에서는 공통 소규모 입력의 Vision–Vision 행렬, 한계 이득 및 선택 순서를 검증했다. Text–Vision Coverage, 멀티모달 가중치 및 MMTok의 원래 전체 실행 경로는 검증 범위 밖이다. [MMTok §3.1.2](https://arxiv.org/html/2508.18264) · [고정 MMTok 코드](https://github.com/Ironieser/MMTok/blob/8e2686836ed5bbe05d064f1d1c20e50c73c70b94/mmtok/core/semantic_selector.py#L104-L118) · [공개 Coverage 코드](../src/pruning/coverage.py)

## 5. 계산 비용

토큰 수 N, 특징 차원 d, 유지할 토큰 수 K, 후보 묶음 크기 c를 기준으로 한다.

| 연산 | 구현의 계산 또는 공간 비용 |
|---|---|
| 조밀한 코사인 유사도 행렬 생성 | O(N²d) |
| 행별 Softmax | O(N²) |
| 유사도 행렬 저장 공간 | O(N²) |
| Coverage 순차 선택 | O(KN²) |
| Coverage 후보 묶음의 임시 저장 공간 | O(cN) |
| Diversity 순차 갱신 (행렬 생성 이후) | O(KN) |
| 가중치 없는 Diversity의 초기 최근접 이웃 탐색 | O(N²) |

Coverage의 구현은 K번 반복하는 동안 N개의 원본 토큰 행과 N개의 후보에 대해 한계 이득을 다시 계산한다. 후보를 묶어 처리하면 임시 이득 행렬의 메모리는 제한할 수 있지만 전체 유사도 행렬은 여전히 메모리에 남는다. 반면 Diversity는 거리 행렬의 선택 열과 현재 최소 거리만 갱신한다. 위 계산량은 구현에 대한 분석이며, 실제 wall time과 특정 하드웨어 성능은 별도 실측으로 확인한다. [Coverage 구현](../src/pruning/coverage.py)

## 6. 평가 데이터 및 정답 채점

평가는 79개의 COCO val2014 이미지에서 별도로 구성한 POPE 방식 474문항, GQA balanced validation 300문항, TextVQA v0.5.1 validation 300문항으로 고정했다. 이미지 ID와 확인 가능한 해시로 선택 및 노출 감사를 수행했으며 모델 응답에 따라 평가 표본을 골라내지 않았다. GQA와 TextVQA는 이미지 단위로 표본을 뽑았다. 확보 가능한 공식 자료와 확인된 메타데이터를 기준으로 이미지 출처 및 검증을 기록했다. 과거 노출과 근접 중복 검사는 확인 가능한 범위에 한정된다. 별도 COCO 표본은 주석에서 정답을 만들었으며 사람 검토는 하지 않았다. [POPE](https://github.com/RUCAIBox/POPE) · [GQA](https://cs.stanford.edu/~dorarad/gqa/download.html) · [TextVQA](https://textvqa.org/dataset/)

| 평가 | 채점 방법 |
|---|---|
| POPE 방식 | 고정된 Yes/No 파싱 결과를 이용한 F1 |
| GQA | 사후 보정: 정답과 예측의 대소문자 무시, ASCII 문장부호 제거 후 문자열 정확 일치 |
| TextVQA | 공식 답변 정규화와 사람 답변 10개의 Leave-one-out VQA 정확도 (외부 OCR 없음) |
| Avg. Rel. | 벤치마크별 Full 대비 성능 비율의 산술평균 |

GQA의 원래 엄격 일치 점수도 보존했다. 고정 ZOO-Prune YAML은 testdev 설정에서 위 정규화 옵션을 사용하지만 본 연구는 기존 balanced validation 표본을 유지했다. [ZOO-Prune 채점 설정](https://github.com/AIM-SKKU/ZOO-Prune/blob/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/lmms_eval/tasks/gqa/gqa.yaml) · [Hugging Face ExactMatch](https://huggingface.co/spaces/evaluate-metric/exact_match/blob/4e8f692fa2bc6f54f70b617b37c7301c8ecb93af/exact_match.py)

## 7. 통계 분석

이미지 단위 Paired Cluster Bootstrap을 10,000회(Seed 42) 실행했다.

1. 매 반복에서 이미지를 복원추출한다. 특정 이미지가 뽑히면 그 이미지에 속한 질문을 함께 포함한다.
2. 비교 대상 방법들과 Full에 동일한 이미지 표본을 적용한다.
3. POPE의 F1은 재추출한 TP, FP, FN을 이용해 다시 계산한다.
4. Avg. Rel.은 벤치마크별로 독립 재추출하고, 그 반복에서 Full 대비 비율을 새로 계산해 평균한다.
5. 성능 차이 분포의 2.5번째 및 97.5번째 백분위수로 95% 신뢰구간을 구한다.

다중 비교 보정을 적용하지 않았다. 이 방식은 평가 이미지의 표본 변동을 반영하는 것이며 여러 실험 Seed에 따른 변동을 추정하지 않는다.

## 8. 독립 추론 효율성

각 데이터셋에서 Packed 토큰 수의 중앙값과 90분위 근처 문항을 하나씩, 총 6개 선정했다. 문항마다 Full 하나와 가지치기 조건 16개를 대상으로 각 조건 1회 워밍업 및 3회 실측을 수행했다.

각 요청마다 Vision, Projector, 필요한 경우 Sensitivity, 토큰 선택 및 생성을 모두 새로 계산했다. 동기화한 실제 경과시간(wall time)은 이미지 파일 읽기, Decode, Processor, 데이터 전송 및 계측된 모델 생성을 포함한다. 모델 로딩과 Allocator 정리는 별도다. CUDA allocator 카운터, Windows 프로세스 메모리 샘플 및 GPU의 물리 장치 용량은 서로 다른 측정값으로 구분했다.
