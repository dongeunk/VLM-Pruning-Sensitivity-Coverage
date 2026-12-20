# 시각 토큰 가지치기에서 민감도와 커버리지의 역할 분석

**연구 질문:** 제한된 시각 토큰 예산에서 중요한 토큰을 우선 선택하는 것과 전체 정보를 대표하는 토큰을 선택하는 것 중 어느 방식이 더 효과적인가?

## 연구 동기와 방법

VLM의 시각 토큰을 줄이면 언어모델이 처리하는 입력이 짧아지지만, 선택 기준에 따라 필요한 정보가 손실될 수 있습니다. [ZOO-Prune](https://arxiv.org/abs/2509.24837)은 Projector 민감도(Sensitivity)와 다양성(Diversity)을 사용하고, [MMTok](https://arxiv.org/abs/2508.18264)은 선택 토큰이 원본 전체의 특징을 얼마나 잘 대표하는지 커버리지(Coverage)로 평가합니다.

ZOO-Prune의 Diversity를 MMTok에서 착안한 시각 토큰 간 Coverage로 대체하고 민감도와 결합한 방법(Ours)을 구성했습니다. 구성 요소를 분리하여 비교하고, Coverage를 Projector 이전(Pre)과 이후(Post) 중 어느 특징으로 계산하는 것이 유리한지도 조사했습니다.

**Pre/Post의 차이:** Pre는 Projector 입력(비전 인코더 출력), Post는 Projector 출력을 이용해 Coverage를 계산합니다. Coverage-only에는 Sensitivity를 사용하지 않으며, Ours Pre/Post에는 동일한 Sensitivity(입력을 교란해 출력 변화량을 측정)를 사용합니다. 두 조건 모두 선택한 토큰에 해당하는 Projector 출력을 언어모델에 전달합니다. ZOO-Prune Post와 Diversity-only Post의 Post는 Diversity를 Projector 출력에서 계산한다는 뜻입니다.

LLaVA-OneVision Qwen2-0.5B에서 POPE 방식 474문항, GQA 300문항, TextVQA 300문항을 고정해 **1,074문항·18,258개 추론 조건**을 평가했습니다. 내용 시각 토큰 유지율은 11.1%, 22.2%로 통제했습니다. 원 논문 전체를 재현한 것이 아니라 핵심 연산을 공통 모델과 평가 조건에 적용한 비교 연구입니다.

## 주요 결과

| 비교 | 11.1% 유지 | 22.2% 유지 |
|---|---:|---:|
| Coverage-only Post 평균 상대 성능 | **88.80%** | 93.07% |
| Ours Post 평균 상대 성능 | 88.60% | **94.45%** |
| Coverage-only Post − Diversity-only Post | +11.26%p | +9.68%p |
| Ours Post − ZOO-Prune Post | +7.39%p | +7.56%p |
| Ours Post − Ours Pre | +4.75%p | +4.86%p |
| Ours Post − Coverage-only Post | −0.20%p | +1.38%p |

평균 상대 성능은 세 벤치마크 각각의 Full 대비 성능 비율을 평균한 지표입니다. 이미지 단위 paired cluster bootstrap 10,000회에서 Coverage와 Diversity의 평균 성능 차이 및 Ours의 Pre/Post 차이는 두 유지율에서 95% 신뢰구간이 0을 제외했습니다. 다중 비교에 대한 보정은 하지 않았습니다.

Ours Post는 ZOO-Prune 기반 비교군보다 두 유지율 모두 유의하게 높은 평균 상대 성능을 기록했습니다. TextVQA에서는 전체 가지치기 방법 중 가장 높은 정확도(50.83% / 58.40%)를 달성했고, Coverage-only Post 대비 +3.20%p / +2.57%p의 추가 향상이 관찰됐습니다. 다만 이 추가 향상은 통계적으로 유의하지 않았으며, POPE F1은 Coverage-only Post보다 낮았습니다. Sensitivity 추가에 따른 평균 상대 성능 차이의 신뢰구간도 두 유지율 모두 0을 포함했습니다([−3.03, +2.64]%p / [−1.16, +3.99]%p). **이는 입력 특성에 따라 Sensitivity를 효과적으로 활용할 가능성을 보여줍니다.**

추가 분석에서는 GQA 11.1% 유지율에서 Sensitivity-only가 전체를 축소한 Base view에서 80.7%의 토큰을 선택한 반면, Random은 34.2%, Coverage-only Post는 41.1%를 선택했습니다. 이러한 집중 현상이 성능에 미치는 인과적 영향은 아직 검증하지 않았습니다.

## 추론 효율과 연구의 한계

GTX 1660 SUPER에서 대표 6문항으로 306회 독립 실측을 수행했습니다. TextVQA 토큰 수 90분위 대표 문항의 22.2% 유지율에서 Full 49.00초, ZOO-Prune Post 15.08초, Ours Post 18.89초였습니다. Coverage의 반복 선택 비용을 줄이는 것이 중요한 후속 과제임을 확인했습니다. 이 실측을 전체 데이터의 평균 속도로 일반화할 수는 없습니다.

이 연구는 단일 모델과 기본 단일 Seed, 고정 부분집합에 한정됩니다. COCO 기반 POPE 방식의 정답은 주석에서 구성했으며 사람 검토를 생략했습니다. GQA는 사후에 동일한 정규화 규칙을 모든 방법에 적용해 재채점하고 기존 점수도 보존했습니다.

## 후속 연구 방향

- Coverage 연산의 계산 비용을 줄이는 방법
- Base view와 Tile 간 토큰 배분이 성능에 미치는 영향
- 입력에 따라 Sensitivity의 가중치를 조절하는 방법

[README](../README.md) · [상세 연구 보고서](RESEARCH_REPORT_KO.md) · [실험 결과와 신뢰구간](EXPERIMENT_RESULTS.md) · [실험 방법론](METHODOLOGY.md)
