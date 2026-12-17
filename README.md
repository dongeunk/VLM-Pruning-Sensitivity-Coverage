# VLM Token Pruning — 민감도(Sensitivity)와 커버리지(Coverage)

**시각 토큰을 줄일 때, 중요한 토큰을 남기는 것과 이미지 전체를 잘 대표하는 것 중 무엇이 더 효과적일까?**

시각언어모델(VLM)의 추론 효율을 높이기 위해 ZOO-Prune과 MMTok의 아이디어를 결합하고, **토큰 선택 기준과 Projector 전후 특징 공간**이 질문 응답 성능에 어떤 영향을 미치는지 비교한 개인 연구 프로젝트다.

- **Coverage와 Diversity 비교** — 다른 토큰과 얼마나 다른지를 보는 Diversity보다, 원래 토큰 전체를 얼마나 잘 대표하는지를 보는 Coverage가 두 유지율에서 높은 평균 상대 성능을 기록했다.
- **Sensitivity의 역할 분석** — Projector 입력에 작은 변화를 주었을 때 출력이 크게 변하는 토큰을 우선 선택하는 방식의 효과를 조사했다. Coverage에 Sensitivity를 추가한 효과는 두 유지율 모두에서 통계적으로 명확하지 않았다.
- **Projector 전후 비교** — 같은 토큰 후보와 선택 기준을 사용했을 때, Projector 이후(Post) 공간에서 선택한 방법이 이전(Pre) 공간보다 평균적으로 좋은 결과를 보였다.

LLaVA-OneVision Qwen2-0.5B의 고정 부분집합 1,074문항, 총 18,258개 추론 조건에 한정된 연구 결과다. 이전 연구 [VLM-Pruning-Spatial-Coverage](https://github.com/dongeunk/VLM-Pruning-Spatial-Coverage)와는 모델과 실험 조건이 다르다.

## 1. 연구 배경

VLM은 이미지를 작은 패치 단위로 나누고, 각 패치의 특징을 시각 토큰으로 만들어 언어모델에 전달한다. 이미지가 복잡하거나 고해상도일수록 시각 토큰 수가 늘어나 추론 시간과 메모리 사용량이 증가할 수 있다.

시각 토큰 가지치기(Visual Token Pruning)는 일부 토큰만 남겨서 이 부담을 줄이는 방법이다. 그러나 토큰을 줄이는 것만큼 **어떤 토큰을 남길 것인지**가 중요하다.

관련 논문에서 다음 두 접근에 주목했다.

- **ZOO-Prune:** Projector의 민감도(Sensitivity)와 토큰 간 다양성(Diversity)을 이용해 토큰을 선택한다.
- **MMTok:** 남겨진 토큰이 원래 토큰들의 정보를 얼마나 잘 대표하는지 커버리지(Coverage)로 평가한다.

민감도가 높다는 것이 실제 질문 응답에 중요하다는 의미인지, 또 단순히 서로 다른 토큰들을 선택하는 것보다 이미지 전체를 대표하도록 선택하는 방식이 더 효과적인지 확인하고자 했다. 두 논문의 핵심 요소를 동일한 OneVision 모델과 토큰 후보에서 비교했다. 원 논문 전체를 그대로 재현한 실험은 아니다.

## 2. 연구 질문

| 질문 | 실험 비교 |
|---|---|
| Coverage가 Diversity보다 유리한가? | Coverage-only Post vs Diversity-only Post |
| Sensitivity가 실제로 필요한가? | Ours Post vs Coverage-only Post |
| Projector 이전과 이후 중 어느 공간이 유리한가? | Ours Pre vs Ours Post, Coverage-only Pre vs Post |
| 토큰 감소가 실제 추론 시간 절감으로 이어지는가? | Full 및 가지치기 방법의 독립 추론 시간 비교 |

## 3. 실험 방법

### 3.1 토큰 선택 기준

- **Random(무작위):** 토큰을 무작위로 선택한다.
- **Sensitivity(민감도):** Projector에 입력되는 토큰을 조금씩 변화시킨 뒤 출력이 얼마나 달라지는지 측정한다. 이는 Projector 출력의 변화량이지, 질문에 대한 직접적인 중요도는 아니다.
- **Diversity(다양성):** 이미 선택한 토큰들과 최대한 다른 특징을 가진 토큰을 추가한다.
- **Coverage(커버리지):** 선택한 토큰들이 원래 토큰 전체의 특징을 잘 대표하도록 하나씩 추가한다.
- **Ours(결합 방법):** 먼저 민감도가 가장 높은 토큰을 선택하고, 이후에는 Coverage가 증가하는 정도와 민감도를 함께 고려한다.

### 3.2 Projector 전후 특징 공간

Projector는 이미지에서 추출한 특징을 언어모델이 처리할 수 있는 형태로 변환하는 모듈이다.

```mermaid
flowchart LR
    I["입력 이미지"] --> V["비전 인코더"]
    V --> X["Pre 특징"]
    X --> P["Projector"]
    P --> Y["Post 특징"]
    Y --> L["언어모델"]
    X -. "Pre 선택 기준" .-> S["유지할 토큰 ID"]
    Y -. "Post 선택 기준" .-> S
    S -. "선택한 ID만 전달" .-> L
```

Pre는 변환 이전의 특징으로, Post는 변환 이후의 특징으로 어떤 토큰을 남길지 판단한다. 비교할 때 동일한 토큰 후보와 예산을 사용하며, 구조를 나타내는 줄바꿈 토큰과 텍스트는 유지한다. 여기서 Pre/Post는 선택 기준을 계산하는 특징 공간의 차이이지, Vision 또는 Projector 계산 전체를 생략했다는 뜻은 아니다.

[자세한 방법론과 수식](docs/METHODOLOGY.md)

### 3.3 평가 조건

| 항목 | 설정 |
|---|---|
| 모델 | LLaVA-OneVision Qwen2-0.5B |
| 유지율 | 11.1%, 22.2% (내용 시각 토큰 기준) |
| COCO 기반 POPE 방식 | 이미지 79장, 474문항, 객체 존재 여부 |
| GQA | Balanced validation 300문항, 이미지 내용 이해 |
| TextVQA | Validation 300문항, 이미지 속 문자 이해 |
| 본실험 | 1,074문항 × (Full 1회 + 8가지 방법 × 2가지 유지율) = 18,258조건 |
| 통계 분석 | 동일 이미지를 함께 재추출하는 Bootstrap 10,000회(Seed 42), 95% 신뢰구간 |
| 독립 효율성 평가 | 대표 6문항, 실측 306회 및 워밍업 102회 |

POPE 방식 표본은 COCO 주석으로 따로 구성했으며 공식 POPE 전체 평가셋은 아니다. 사람 정답 검토는 하지 않았다. GQA는 본실험 이후 ZOO-Prune의 대소문자와 ASCII 문장부호 정규화 규칙을 모든 방법에 동일하게 적용해 재채점했으며 기존의 엄격 일치 점수도 보존했다.

## 4. 연구 결과

### 4.1 전체 성능 비교

아래 표는 GQA 사후 보정 점수를 사용한다. Avg. Rel.(평균 상대 성능)은 세 벤치마크 각각의 점수를 같은 데이터의 Full 점수로 나눈 비율을 평균한 값이다. 따라서 Full이 100%라고 해서 모든 질문에 정답을 맞혔다는 뜻은 아니다.

| 토큰 유지율 | 방법 | POPE F1 | GQA 정확도 | TextVQA 정확도 | 평균 상대 성능 (Avg. Rel.) |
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

![토큰 유지율에 따른 방법별 평균 상대 성능](figures/accuracy/01_average_relative.png)

11.1% 유지율에서는 Coverage-only Post가 88.80%로 가지치기 방법 중 가장 높았고, 22.2%에서는 결합 방법인 Ours Post가 94.45%로 가장 높았다. Ours Post는 ZOO-Prune Post보다 각각 7.39%p, 7.56%p 높은 평균 상대 성능을 기록했다. 다만 POPE F1은 두 유지율에서 더 낮았다. 개선은 특히 TextVQA에서 크게 나타났다.

### 4.2 구성 요소별 비교(Ablation Study)

| 평균 상대 성능 차이 | 11.1% 유지율 | 22.2% 유지율 |
|---|---:|---:|
| Coverage-only Post − Diversity-only Post | +11.26%p | +9.68%p |
| Ours Post − ZOO-Prune Post | +7.39%p | +7.56%p |
| Ours Post − Ours Pre | +4.75%p | +4.86%p |
| Ours Post − Coverage-only Post | −0.20%p | +1.38%p |

![Sensitivity 추가 효과를 비교한 95% 신뢰구간](figures/accuracy/05_sensitivity.png)

Coverage-only Post에 Sensitivity를 추가한 효과의 95% 신뢰구간은 11.1%에서 [−3.03, +2.64]%p, 22.2%에서 [−1.16, +3.99]%p였다. 두 구간이 모두 0을 포함하므로 현재 표본에서는 Sensitivity가 평균 상대 성능을 일관되게 개선한다고 결론 내리기 어렵다. 효과가 전혀 없음을 증명한 것은 아니다.

Projector 이후에 선택 기준을 계산한 Ours Post는 Ours Pre보다 높은 평균 상대 성능을 기록했다. Coverage-only에서도 같은 방향의 차이가 나타났다. Projector의 비선형 변환이 개선의 원인인지는 아직 검증하지 못했다.

위 신뢰구간은 같은 이미지를 함께 재추출하는 방법으로 계산했으며 다중 비교 보정은 적용하지 않았다. [전체 성능표와 신뢰구간](docs/EXPERIMENT_RESULTS.md)

### 4.3 Sensitivity는 어느 위치의 토큰을 선택하는가?

OneVision의 AnyRes 구조는 이미지 전체를 축소한 Base view와 세부 영역을 나눈 고해상도 Tile로 구성된다. Sensitivity-only는 Base view의 토큰을 집중적으로 선택하는 경향을 보였다.

각 칸은 선택된 전체 토큰 중 Base view 비중이며, POPE 방식 / GQA / TextVQA 순서다.

| 방법 | 유지율 11.1% | 유지율 22.2% |
|---|---:|---:|
| Random | 30.0% / 34.2% / 13.5% | 29.4% / 33.6% / 13.2% |
| Sensitivity-only | 79.1% / 80.7% / 47.8% | 67.4% / 71.5% / 37.2% |
| Coverage-only Post | 32.5% / 41.1% / 17.6% | 28.1% / 34.8% / 17.8% |
| Ours Post | 51.9% / 62.5% / 26.9% | 43.8% / 53.0% / 25.3% |

![Base view와 AnyRes tile의 선택 토큰 비중](figures/additional/base_tile_share.png)

예를 들어 GQA 11.1% 유지율에서 Sensitivity-only는 선택 토큰의 80.7%를 Base view에서 가져왔다. Random은 34.2%, Coverage-only Post는 41.1%, Ours Post는 62.5%였다. 문항별 토큰을 합산한 값으로, POPE 이미지별 여섯 질문을 모두 포함한다. Base 집중이 성능 저하를 일으켰다는 인과관계는 검증하지 않았다.

## 5. 실제 추론 효율성

GTX 1660 SUPER에서 대표 6문항을 대상으로 각 방법의 독립 실행 시간을 측정했다. 아래는 TextVQA의 토큰 수 90분위 대표 문항에서 22.2% 유지율을 적용한 결과(세 번 실측의 중앙값)다.

| 방법 | 전체 추론 시간 | Full 대비 속도 배율 |
|---|---:|---:|
| Full | 49.00초 | 1.00배 |
| ZOO-Prune Post | 15.08초 | 3.25배 |
| Coverage-only Post | 17.55초 | 2.79배 |
| Ours Post | 18.89초 | 2.59배 |

이 입력에서 결합 방법은 Full보다 빠르지만 ZOO-Prune보다 느렸다. ZOO-Prune의 토큰 선택 연산은 약 0.12초, Ours Post는 약 3.91초가 걸렸다. 따라서 토큰 수를 줄이는 것뿐 아니라 Coverage 자체의 선택 비용도 줄여야 한다.

![정확도와 독립 추론 시간 비교](figures/efficiency/accuracy_vs_latency.png)

여섯 문항의 독립 측정이므로 전체 데이터의 평균 추론 시간이나 다른 GPU의 성능으로 일반화할 수 없다. [효율성 상세 결과](docs/EXPERIMENT_RESULTS.md)

## 6. 연구를 통해 확인한 점

처음에는 민감도가 높은 토큰을 우선 선택하면서 이미지 전체를 대표하는 토큰을 추가하면 성능이 더 좋아질 것으로 생각했다. 그러나 동일한 조건에서 비교해 보니 Coverage 자체의 효과가 컸고, 민감도를 결합했을 때의 추가 효과는 표본과 유지율에 따라 달라졌다.

또한 민감도 기반 선택은 Base view에 집중되는 경향을 보였으며, 정확도 관점에서 유리한 방법이라도 토큰을 선택하는 데 많은 시간이 들면 추론 효율 측면에서는 불리할 수 있었다.

이런 관찰을 바탕으로 **어떤 선택 기준이 효과적인가뿐 아니라, 어떤 입력과 모델에서 그 기준이 효과적인가**를 후속 연구 질문으로 삼았다.

- Coverage 반복 선택의 계산 비용 줄이기
- Base view와 Tile에 배분되는 토큰을 같은 예산에서 조절해 비교하기
- 입력 특성에 따라 민감도 가중치를 조절하는 방법 검증하기
- Projector 전후의 특징 변화와 토큰 선택 결과를 추가 비교하기
- 다른 모델, 평가 표본, Seed로 반복 검증하기

이는 후속 연구 계획이며 완료된 실험은 아니다. [연구 한계](docs/LIMITATIONS.md) · [후속 연구](docs/FUTURE_WORK.md)

## 7. 연구 환경과 재현 범위

| 항목 | 환경 |
|---|---|
| 모델 | [LLaVA-OneVision Qwen2-0.5B](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/74dd0bf867a4cda7950c17663794267c60cf4b40) |
| GPU | NVIDIA GTX 1660 SUPER |
| 실행 환경 | Windows 11, Python 3.11.15, PyTorch 2.13.0+cu126, Transformers 5.15.1 |
| 수치 정밀도 | 모델 FP16, Sensitivity 계산 FP32 |

이 저장소는 민감도와 커버리지 연산 코드, CPU 단위 테스트, 결과 집계, 연구 문서를 제공한다. Diversity 관련 구현과 통합 선택기는 라이선스 적용 범위가 확인될 때까지 공개하지 않는다. 전체 GPU 실험의 새로운 환경 재현은 검증되지 않았고 모델 가중치, 데이터셋 원본 이미지, 원시 추론 기록은 포함하지 않는다.

[재현 절차와 공개 범위](docs/REPRODUCIBILITY.md) · [로컬 실행 안내](LOCAL_CONFIGURATION.md) · [코드 출처](docs/UPSTREAM_SOURCES.md)

## 8. 저장소 구조

```text
VLM-Pruning-Sensitivity-Coverage/
├── README.md                 # 연구 소개
├── configs/                  # 공개 실험 설정
├── docs/                     # 방법론, 상세 연구 보고서, 실험 결과
├── figures/                  # 성능, 공간 분포, 독립 효율성 그래프
├── results/                  # 공개 집계 결과와 검산 기록
├── scripts/                  # 집계 검산 코드
├── src/pruning/              # Sensitivity 및 Coverage 구현
├── tests/                    # 공개 코드의 CPU 테스트
├── LICENSE
└── THIRD_PARTY_NOTICES.md     # 참조 코드 및 저작권 고지
```

[한국어 상세 연구 보고서](docs/RESEARCH_REPORT_KO.md) · [교수님 컨택용 연구 요약](docs/RESEARCH_SUMMARY_KO.md)

## 참고 논문 및 자료

- [ZOO-Prune](https://arxiv.org/abs/2509.24837) — Projector 민감도와 다양성 기반 토큰 선택
- [MMTok](https://arxiv.org/abs/2508.18264) — 시각·텍스트 정보를 대표하는 Coverage 기반 토큰 선택
- [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) — 실험에 사용한 VLM
- [POPE](https://github.com/RUCAIBox/POPE) · [COCO](https://cocodataset.org/) · [GQA](https://cs.stanford.edu/~dorarad/gqa/download.html) · [TextVQA](https://textvqa.org/dataset/)

프로젝트 자체 코드는 [Apache-2.0](LICENSE)이며 참조 구현의 적용 범위와 수정 사항은 [제3자 저작권 고지](THIRD_PARTY_NOTICES.md)에 따른다.
