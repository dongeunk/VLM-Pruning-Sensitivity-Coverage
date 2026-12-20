# VLM Visual Token Pruning — Sensitivity & Coverage

**제한된 시각 토큰 예산에서 민감도(Sensitivity)와 커버리지(Coverage)는 정보 보존과 질문 응답 성능에 어떤 영향을 미치는가?**

시각언어모델(VLM)의 추론 효율화를 위해 [ZOO-Prune](https://arxiv.org/abs/2509.24837)의 **Sensitivity(민감도)**와 [MMTok](https://arxiv.org/abs/2508.18264)에서 착안한 **시각 토큰 간 Coverage(커버리지)**를 결합하고, 각 요소가 실제로 성능 향상에 기여하는지 검증한 개인 연구 프로젝트다.

**LLaVA-OneVision Qwen2-0.5B · POPE 방식 / GQA / TextVQA · 1,074문항 · 18,258개 추론 조건**

## 1. 핵심 결과

평균 상대 성능(Avg. Rel.)은 세 벤치마크에서 각각 토큰을 제거하지 않은 Full 모델의 성능을 100%로 두고, 상대 성능을 평균한 값이다. 정답률과는 다른 지표다.

| 연구 질문 | 실험에서 확인한 결과 |
|---|---|
| Coverage가 Diversity보다 효과적인가? | Coverage-only Post가 Diversity-only Post보다 평균 상대 성능에서 **+11.26%p / +9.68%p** 높았다. |
| Sensitivity와 결합할 때 Coverage가 Diversity보다 효과적인가? | Ours Post(Sensitivity + Coverage)가 ZOO-Prune 기반 비교군(Sensitivity + Diversity)보다 평균 상대 성능에서 **+7.39%p / +7.56%p** 높았다. |
| Coverage를 Projector 전후 중 어디에서 계산하는 것이 좋은가? | Ours Post(Projector 후)가 Ours Pre(Projector 전)보다 평균 상대 성능에서 **+4.75%p / +4.86%p** 높았다. |
| Sensitivity를 추가하면 어떤 효과가 있는가? | Coverage 단독 대비 TextVQA에서는 **+3.20%p / +2.57%p**의 향상이 관찰되었으나 통계적으로 유의하지 않았다. 평균 상대 성능 차이도 유의하지 않았다(−0.20%p / +1.38%p). |

수치는 내용 시각 토큰을 각각 **11.1% / 22.2%** 남긴 조건의 차이다. 이 실험에서는 Coverage의 기여가 비교적 명확했으며, Sensitivity의 추가 효과는 벤치마크에 따라 다른 양상을 보였다.

[연구 요약](docs/RESEARCH_SUMMARY_KO.md) · [상세 연구 보고서](docs/RESEARCH_REPORT_KO.md) · [전체 성능표 및 신뢰구간](docs/EXPERIMENT_RESULTS.md)

![8가지 가지치기 방법의 토큰 유지율별 평균 상대 성능](figures/overview/average_relative.png)

**Ours Post는 두 유지율 모두 ZOO-Prune 기반 비교군보다 높은 평균 상대 성능을 기록했다.** 11.1% 유지율에서는 81.21%에서 88.60%로(+7.39%p), 22.2% 유지율에서는 86.89%에서 94.45%로(+7.56%p) 향상됐으며, 특히 TextVQA에서 개선이 컸다.

전체 가지치기 방법 중에서는 11.1%에서 Coverage-only Post(88.80%), 22.2%에서 Ours Post(94.45%)가 가장 높은 평균 상대 성능을 기록했다. **TextVQA에서는 Ours Post가 두 유지율 모두 가장 높은 성능을 기록했다(50.83% / 58.40%).**

결과는 아래에 명시한 단일 모델과 고정 평가 부분집합에 한정된다.

## 2. 연구 배경과 가설

VLM은 이미지를 여러 시각 토큰으로 변환해 언어모델에 전달한다. 고해상도 이미지일수록 토큰 수가 늘어나 입력 처리 시간과 메모리 부담이 증가한다. 시각 토큰 가지치기(Visual Token Pruning)는 일부 토큰을 제거하면서 질문에 필요한 정보를 최대한 보존하는 방법이다.

두 논문의 선택 기준에 주목했다.

| 접근 | 어떤 토큰을 남기는가? |
|---|---|
| ZOO-Prune | Projector가 입력 변화에 민감하게 반응하는 토큰과, 이미 선택한 토큰에 비해 다른 특징을 가진 토큰을 우선 선택한다. |
| MMTok | 선택한 토큰들로 원래 토큰들의 특징을 얼마나 잘 대표할 수 있는지 평가한다. |

**초기 가설:** Diversity는 서로 다른 특징을 가진 토큰을 선택하는 데 집중하는 반면, Coverage는 제한된 토큰으로 원본 전체의 특징을 얼마나 잘 대표할 수 있는지 고려한다. 따라서 정보 보존이라는 가지치기의 목적에는 Coverage가 더 효과적일 수 있으며, 여기에 Sensitivity를 결합하면 중요한 정보도 함께 보존할 수 있을 것으로 가정했다.

이에 따라 ZOO-Prune의 Diversity를 MMTok에서 착안한 시각 토큰 간 Coverage로 대체한 결합 방법(Ours)을 구성했다. 이후 구성 요소를 하나씩 분리해 비교했다. 두 논문의 핵심 연산을 공통 모델에 이식한 것으로, 원 논문 전체의 재현이나 논문 간 직접적인 성능 순위 비교는 아니다.

## 3. 실험 방법

### 토큰 선택 기준

- **Sensitivity:** Projector 입력에 작은 변화를 주었을 때 출력이 얼마나 달라지는지 측정한다. 질문 관련성을 직접 측정하는 점수는 아니다.
- **Diversity:** 이미 고른 토큰들과 가장 다른 후보를 하나씩 추가한다.
- **Coverage:** 원래 토큰 전체를 대표하는 정도가 가장 많이 증가하는 후보를 하나씩 추가한다.
- **Ours:** 처음에는 민감도가 가장 높은 토큰을 선택한 뒤, Coverage 증가량 × 민감도 가중치가 가장 큰 토큰을 반복해서 추가한다.

무작위 선택(Random), 민감도 단독, 다양성 단독, ZOO-Prune 기반 결합, 커버리지 단독과 Ours를 비교한다.

### Pre / Post: Coverage를 계산하는 위치

**Pre와 Post**는 Coverage를 계산할 때 Projector 입력 X(Pre)와 출력 Y(Post) 중 어느 특징을 사용하는지 구분한 것이다. ZOO-Prune Post는 Projector 출력 Y에서 Diversity를 계산하며, 아래 세 결합 방법은 동일한 Sensitivity를 사용한다.

![ZOO-Prune Post, Ours Pre, Ours Post의 특징 공간 및 토큰 선택 방식 비교](figures/overview/pruning_methods_comparison.svg)

- **ZOO-Prune Post vs. Ours Post:** 같은 특징 공간에서 Diversity와 Coverage 비교
- **Ours Pre vs. Ours Post:** Coverage를 계산하는 특징 공간 비교

Coverage-only와 Diversity-only는 각 선택 기준을 Sensitivity 없이 적용한 조건이다. 모든 방법은 동일한 후보와 유지율을 사용하며, 선택된 토큰의 Projector 출력 Y를 LLM에 전달한다. Pre에서도 전체 후보에 대해 Projector 연산을 수행한다.

11.1%, 22.2%는 내용 시각 토큰 기준 유지율이며, 텍스트와 구조적 이미지 줄바꿈 토큰은 유지한다.

[자세한 방법론 및 수식](docs/METHODOLOGY.md)

### 평가 설계

| 항목 | 설정 |
|---|---|
| 모델 | LLaVA-OneVision Qwen2-0.5B |
| COCO 기반 POPE 방식 | 이미지 79장, 474문항 · 객체 존재 여부(F1) |
| GQA | Balanced validation 300문항 · 이미지 내용 이해(정확도) |
| TextVQA | Validation 300문항 · 이미지 속 문자 이해(VQA 정확도) |
| 본실험 | 1,074문항 × (Full 1회 + 8가지 방법 × 2가지 유지율) = 18,258조건 |
| 통계 분석 | 이미지 단위 paired cluster bootstrap 10,000회, 95% 신뢰구간 |
| 독립 효율성 평가 | 대표 6문항, 실측 306회 및 워밍업 102회 |

토큰 매핑 및 생성 경로를 검증하고, 토큰을 전혀 제거하지 않는 K=N 조건에서 테스트한 네 Grid 모두 Full과 첫 logits, 생성 ID 및 KV-cache 길이가 일치함을 확인했다.

## 4. 구성 요소별 분석

### 4.1 어떤 선택 기준이 성능 향상에 기여했는가?

아래는 평균 상대 성능 차이(%p)와 95% 신뢰구간이다.

| 비교 (앞 방법 − 뒤 방법) | 11.1% 유지 | 22.2% 유지 |
|---|---:|---:|
| Coverage-only Post − Diversity-only Post | +11.26 [7.39, 15.16] | +9.68 [6.11, 13.37] |
| Ours Post − ZOO-Prune Post | +7.39 [3.60, 11.17] | +7.56 [4.17, 10.89] |
| Ours Post − Ours Pre | +4.75 [1.34, 8.14] | +4.86 [1.80, 7.93] |
| Ours Post − Coverage-only Post | −0.20 [−3.03, 2.64] | +1.38 [−1.16, 3.99] |

동일한 이미지를 방법 간 함께 재추출하여 성능 차이를 계산했다. 다중 비교 보정은 적용하지 않았다. Sensitivity 추가 효과의 두 신뢰구간은 0을 포함하므로 효과가 없다고 단정할 수도, 효과가 있다고 확정할 수도 없다. Coverage와 Post에 대한 긍정적인 차이 역시 현재 평가 표본에 한정되며, Projector 이후 특징에서 성능이 높아진 원인은 별도로 검증해야 한다.

Diversity에 Sensitivity를 더했을 때 평균 상대 성능은 +3.67%p / +3.50%p 높아졌지만, Coverage에 Sensitivity를 더했을 때는 −0.20%p / +1.38%p의 차이를 보였다(11.1% / 22.2% 유지율 순서). 함께 사용하는 선택 기준에 따라 Sensitivity의 역할이 달라질 가능성이 있으며, 두 추가 효과의 차이가 통계적으로 유의한지는 별도로 검증해야 한다.

### 4.2 벤치마크별 성능 비교

4.1의 네 가지 비교를 벤치마크별로 살펴봤다. 각 칸은 내용 시각 토큰을 **11.1% / 22.2%** 남겼을 때의 성능 차이(%p)이며, 양수는 앞 방법의 성능이 더 높다는 뜻이다.

| 비교 (앞 방법 − 뒤 방법) | POPE 방식 (F1) | GQA (정확도) | TextVQA (VQA 정확도) |
|---|---:|---:|---:|
| Coverage-only Post − Diversity-only Post | +1.09 / −1.52 | +5.33 / +4.00 | +14.50 / +14.87 |
| Ours Post − ZOO-Prune Post | −0.87 / −1.03 | +2.33 / +4.00 | +11.93 / +10.53 |
| Ours Post − Ours Pre | −1.20 / −1.71 | +3.33 / +2.33 | +6.10 / +7.77 |
| Ours Post − Coverage-only Post | −2.44 / −1.51 | −1.67 / +1.00 | +3.20 / +2.57 |

- **Coverage vs. Diversity:** Coverage-only Post는 TextVQA에서 두 유지율 모두 큰 성능 향상을 보였다.
- **Ours Post vs. ZOO-Prune Post:** GQA와 TextVQA에서는 성능이 높았지만 POPE 방식에서는 소폭 낮았다.
- **Ours Post vs. Ours Pre:** Post에서 GQA와 TextVQA 성능은 높았지만 POPE 방식에서는 낮았다.
- **Sensitivity 추가 효과:** Coverage-only Post에 Sensitivity를 더한 Ours Post는 TextVQA에서 두 유지율 모두 개선됐으나 통계적으로 유의하지 않았다.

TextVQA에서 Sensitivity 추가 효과를 제외한 앞의 세 비교는 두 유지율 모두 95% 신뢰구간이 0을 제외했다. Ours Post와 ZOO-Prune Post의 차이는 GQA에서는 22.2% 조건에서만 0을 제외했고, POPE 방식에서는 두 유지율 모두 0을 포함했다. 위 유의성 판단에는 다중 비교 보정을 적용하지 않았다.

이 결과는 벤치마크별로 효과적인 토큰 선택 기준이 다를 가능성을 보여준다. 다만 이미지 해상도와 원본 토큰 수 역시 다르므로, 질문 유형에 따라 선택 기준의 효과가 달라지는지는 후속 연구에서 분리해 검증하고자 한다.

[벤치마크별 전체 성능표 및 95% 신뢰구간](docs/EXPERIMENT_RESULTS.md)

## 5. Sensitivity + Coverage의 장점과 한계

### 5.1 Base view와 Tile의 토큰 선택 경향

실험에 사용한 **LLaVA-OneVision Qwen2-0.5B** 모델은 고해상도 이미지를 두 가지 방식으로 처리한다.

- **Base view:** 이미지 전체를 축소한 시각 토큰으로, 장면 전체와 맥락을 파악하는 데 도움이 된다.
- **Tile:** 이미지를 여러 영역으로 나누어 고해상도로 처리한 시각 토큰으로, 작은 물체나 글자 등 세부 정보를 파악하는 데 도움이 된다.

GQA에서 가지치기 전 내용 시각 토큰은 Base view가 33.3%, Tile이 66.7%였다. 11.1% 유지율에서 300문항의 선택 토큰 누계(방법당 73,062개)를 비교했다.

| 방법 | Base view 비중 | Tile 비중 |
|---|---:|---:|
| Random | 34.2% | 65.8% |
| Sensitivity-only | **80.7%** | **19.3%** |
| Diversity-only Post | 23.4% | 76.6% |
| ZOO-Prune Post | 52.9% | 47.1% |
| Coverage-only Post | 41.1% | 58.9% |
| Ours Post | 62.5% | 37.5% |

관찰된 분포와 선택 기준을 함께 해석하면 다음과 같다.

- **Sensitivity:** Base 토큰을 상대적으로 선호하며 일부 특징이 두드러지는 영역에 집중하는 경향이 있다. Projector의 입력 변화에 민감한 특징이 반드시 질문에 중요한 것은 아니다.
- **Diversity:** 선택 집합의 특징 다양성을 높인다. GQA와 POPE에서 원래 후보 구성과 비교해 Tile 비중이 상대적으로 높았다. TextVQA에서는 원래 후보 비중과 유사하므로 모든 태스크에서 Tile을 선호한다고 일반화할 수는 없다.
- **Coverage:** 전체 시각 토큰의 특징을 잘 대표하는 토큰을 선택한다.
- **Ours Post:** Coverage 증가량에 Sensitivity 가중치를 반영하므로 Coverage-only보다 Base 비중이 높아지는 경향을 보였다. 동일한 예산 안에서 선택 순위와 배분이 달라지는 것이지 토큰을 추가로 남기는 것은 아니다.

GQA 11.1% 조건에서 Sensitivity-only의 정확도는 38.0%로 Random(48.0%)보다 낮았지만 Ours Post에서는 Base 집중이 완화되고 정확도가 51.0%로 높아졌다. 다만 Base 집중 또는 완화가 성능 차이의 직접적인 원인인지는 검증하지 않았다.

[전체 Base/Tile 분포 그림](figures/additional/base_tile_share.png) · [벤치마크별 성능](docs/EXPERIMENT_RESULTS.md)

### 5.2 장점 사례 — TextVQA의 문자 정보 보존 (C14)

**질문:** 이 가게에서는 어떤 종류의 음악을 연주하는가? (22.2% 유지율)

![C14 TextVQA 22.2% 유지율: 원본과 다섯 방법의 Base-only, Tile-only, 통합 선택 비교](figures/qualitative/C14_22p2.png)

*원본 사진: Brett Jordan, [Brendan Behan](https://www.flickr.com/photos/x1brett/1204676088/) ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)), TextVQA / Open Images ID `48d130043bbf9df7`. 수정: 토큰 선택 영역의 색상 오버레이, 비선택 영역의 밝은 반투명(흐림) 처리, 비교 패널 구성.*

| 방법 | LIVE MUSIC 영역 덮임률 | 모델 응답 | 점수 |
|---|---:|---|---:|
| Sensitivity-only | 50.8% | tandoori | 0.00 |
| Diversity-only Post | 41.1% | hip hop | 0.00 |
| ZOO-Prune Post | 46.6% | live | **1.00** |
| Coverage-only Post | 67.6% | guitar | 0.00 |
| Ours Post | **70.2%** | **live music** | 0.90 |

Ours Post는 다섯 방법 중 LIVE MUSIC 영역을 가장 넓게 보존했고(70.2%), 실제 간판 문구와 동일한 답변을 생성했다. ZOO-Prune은 해당 영역의 46.6%를 덮고 `live`라고 응답했다.

TextVQA의 점수 차이는 사람의 정답과 일치하는 정도를 평가하기 때문이다. 정답 10개 중 `live`는 6개, `live music`은 3개였으므로 각각 1.00점과 0.90점을 받았다. 두 응답 모두 의미상 적절하며, Ours Post가 더 완전한 간판 문구를 출력했다.

**장점:** Sensitivity와 Coverage의 결합이 문자 인식에 중요한 시각 정보를 보존하는 데 도움이 될 가능성을 보여준다. 전체 TextVQA에서도 Coverage-only보다 +3.20%p / +2.57%p 높았다(11.1% / 22.2%, 통계적으로 유의하지 않음).

### 5.3 한계 사례 — POPE의 작은 배경 객체 식별 실패 (F22-B)

**질문:** 이미지에 자동차가 있는가? (22.2% 유지율, 정답 Yes)

![F22-B POPE 22.2% 유지율: 원본과 다섯 방법의 Base-only, Tile-only, 통합 선택 비교](figures/qualitative/F22-B_22p2.png)

*원본 사진: Chris Osborne, [streatham common kite day in full effect. nice bit of wind for it! #fb](https://www.flickr.com/photos/45809285@N00/4510111045/) ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)), COCO val2014 이미지 ID `433515`. 수정: 토큰 선택 영역의 색상 오버레이, 비선택 영역의 밝은 반투명(흐림) 처리, 비교 패널 구성.*

| 방법 | 자동차 영역 덮임률 | 모델 응답 | 점수 |
|---|---:|---|---:|
| Sensitivity-only | **73.3%** | No | 0 |
| Diversity-only Post | 52.3% | No | 0 |
| ZOO-Prune Post | 44.3% | No | 0 |
| Coverage-only Post | 22.7% | Yes | **1** |
| Ours Post | 35.6% | No | 0 |

Ours Post는 Coverage-only보다 자동차 영역을 더 넓게 덮고도 오답을 생성했다. Base 선택 비중은 25.9%에서 37.5%로 증가했고, Tile 비중은 74.1%에서 62.5%로 감소했다.

**한계:** Sensitivity와 Coverage를 결합할 때 작은 객체를 식별하는 데 필요한 세밀한 Tile 정보가 부족해질 가능성이 있다. Coverage-only만 정답인 26개 조건 중 23개(88.5%)에서 Ours Post는 존재하는 객체를 발견하지 못했다. 전체 POPE F1도 Coverage-only보다 낮았다.

두 그림은 각 사진의 CC BY 2.0 조건에 따라 공개한다. 영역 덮임률은 지정한 객체·문자 영역 중 선택 토큰의 이미지 패치에 포함되는 픽셀 비율이며, 단어별 선택량이나 실제 추론 근거를 측정한 것은 아니다. 원인 가설은 추가 실험으로 검증할 필요가 있다.

## 6. 토큰을 줄이면 실제로 얼마나 빨라지는가?

GTX 1660 SUPER에서 TextVQA의 토큰 수 90분위 대표 문항에 대한 22.2% 유지율 조건을 독립 측정했다. 아래는 각각 세 번 실측한 전체 추론 시간의 중앙값이다.

| 방법 | 전체 추론 시간 | Full 대비 속도 배율 |
|---|---:|---:|
| Full | 49.00초 | 1.00배 |
| ZOO-Prune Post | 15.08초 | 3.25배 |
| Coverage-only Post | 17.55초 | 2.79배 |
| Ours Post | 18.89초 | 2.59배 |

Ours Post는 Full보다 빨랐지만 ZOO-Prune 기반 비교군보다는 느렸다. 토큰 선택 연산만 보면 Ours Post 약 3.91초, ZOO-Prune Post 약 0.12초였다. Coverage의 반복 선택 비용이 추가적인 시간 부담으로 작용했다. 대표 6문항에 대한 실측이므로 전체 평가 데이터나 다른 하드웨어의 평균 속도로 일반화할 수 없다.

[효율성 세부 결과](docs/EXPERIMENT_RESULTS.md) · [정확도와 실측 시간 비교 그림](figures/efficiency/accuracy_vs_latency.png)

## 7. 결론과 후속 연구

본 연구에서는 ZOO-Prune의 Sensitivity와 MMTok에서 착안한 Coverage를 결합하고, 각 구성 요소가 시각 토큰 가지치기 성능에 미치는 영향을 분석했다.

실험 결과, **Coverage는 Diversity보다 높은 평균 상대 성능을 보였으며, Projector 이후의 특징 공간에서 Coverage를 계산했을 때 성능이 향상되었다.** Ours Post는 ZOO-Prune 기반 비교군보다 두 유지율 모두 유의하게 높은 평균 상대 성능을 기록했고, 22.2% 유지율에서 전체 가지치기 방법 중 가장 높은 평균 상대 성능을 달성했다. 유의성 판단에는 다중 비교 보정을 적용하지 않았다.

Sensitivity를 추가했을 때 모든 벤치마크에서 성능이 향상된 것은 아니지만, **통계적으로 유의하지는 않더라도 TextVQA에서는 두 유지율 모두 추가적인 성능 향상이 관찰되었다(+3.20%p / +2.57%p).** 이는 시각 정보와 질문 유형에 따라 Sensitivity가 효과적으로 활용될 가능성을 보여준다.

이를 바탕으로 다음 연구에서 검증하고 싶은 질문은 다음과 같다.

- 입력 특성에 맞춰 Sensitivity의 가중치를 조절하면 고정 가중치보다 효과적인가?
- Sensitivity와 Coverage에 Query 정보를 결합하면 질문에 필요한 시각 정보를 더욱 효과적으로 보존할 수 있는가?
- Coverage의 반복 선택 비용을 줄이면서 성능을 유지할 수 있는가?
- Base view와 Tile 사이의 토큰 배분을 조절하면 세부 정보 보존에 도움이 되는가?
- 어떤 토큰 선택 기준과 질문 유형에서 Sensitivity가 효과적인가?

**한계:** 단일 모델·기본 단일 Seed의 고정 부분집합을 사용했다. POPE 방식 표본은 공식 전체 POPE 평가셋이 아니라 COCO 주석을 이용해 별도 구성했으며 사람 정답 검토는 하지 않았다. GQA는 본실험 이후 모든 방법에 동일하게 대소문자와 ASCII 문장부호 정규화 규칙을 적용해 재채점했으며 기존 엄격 일치 점수도 보존했다.

[한계 상세](docs/LIMITATIONS.md) · [후속 연구 계획](docs/FUTURE_WORK.md) · [이전 연구: VLM-Pruning-Spatial-Coverage](https://github.com/dongeunk/VLM-Pruning-Spatial-Coverage) (다른 모델과 평가 조건)

## 8. 공개 자료와 재현 범위

| 자료 | 내용 |
|---|---|
| [연구 요약](docs/RESEARCH_SUMMARY_KO.md) · [상세 보고서](docs/RESEARCH_REPORT_KO.md) | 연구 과정과 분석 |
| [방법론](docs/METHODOLOGY.md) · [실험 결과](docs/EXPERIMENT_RESULTS.md) | 수식, 전체 성능표, 신뢰구간, 효율성 |
| [Sensitivity](src/pruning/sensitivity.py) · [Coverage](src/pruning/coverage.py) | 공개 핵심 연산 코드 |
| [results/](results/) · [figures/](figures/) | 집계 CSV 및 연구 그림 |
| [집계 검산](scripts/verify_results.py) · [tests/](tests/) | 집계 일관성 확인 및 CPU 단위 테스트 |
| [재현 절차](docs/REPRODUCIBILITY.md) · [실행 안내](LOCAL_CONFIGURATION.md) | 환경, 사용법과 공개 범위 |

실험 환경은 Windows 11, GTX 1660 SUPER, Python 3.11.15, PyTorch 2.13.0+cu126, Transformers 5.15.1이다. 모델 FP16, Sensitivity는 FP32로 계산했다.

이 저장소에서는 핵심 연산 및 집계 검산을 실행할 수 있다. 라이선스 검토 중인 Diversity와 통합 선택기 코드, 원시 데이터와 모델 가중치는 공개되지 않았으며 전체 GPU 추론의 새 환경 재현은 검증되지 않았다.

## 참고 논문

- [ZOO-Prune](https://arxiv.org/abs/2509.24837) — Projector 민감도와 다양성 기반 선택
- [MMTok](https://arxiv.org/abs/2508.18264) — 시각·텍스트 정보의 Coverage 기반 선택
- [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) — 실험에 사용한 모델
- [POPE](https://github.com/RUCAIBox/POPE) · [COCO](https://cocodataset.org/) · [GQA](https://cs.stanford.edu/~dorarad/gqa/download.html) · [TextVQA](https://textvqa.org/dataset/)

프로젝트 자체 코드는 [Apache-2.0](LICENSE)이다. 참조 코드의 범위와 수정 사항은 [제3자 고지](THIRD_PARTY_NOTICES.md) 및 [코드 출처](docs/UPSTREAM_SOURCES.md)에 기록했다.
