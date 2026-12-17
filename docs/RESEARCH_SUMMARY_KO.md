# 시각 토큰 가지치기에서 민감도, 커버리지 및 특징 공간의 역할 분석

## 연구 동기와 접근

VLM에서 시각 토큰을 줄이면 LLM의 prefill과 KV-cache 부담은 낮아지지만, 어떤 토큰을 남기는지와 선택 연산의 비용이 성능을 좌우합니다. ZOO-Prune은 Projector 입력을 조금 바꾸었을 때 출력이 얼마나 변하는지 측정한 민감도(Sensitivity)를 다양성(Diversity)에 결합합니다. MMTok은 남겨진 토큰이 원본 토큰들을 얼마나 잘 대표하는지 커버리지(Coverage)로 평가합니다. 두 접근을 LLaVA-OneVision Qwen2-0.5B의 공통 토큰 집합에 적용해 **Coverage와 Diversity, Sensitivity 가중치, Projector 전후 표현 공간**의 역할을 비교했습니다. [ZOO-Prune](https://arxiv.org/abs/2509.24837) · [MMTok](https://arxiv.org/abs/2508.18264)

고정 부분집합 1,074문항에서 Full과 8개 Pruning 방법을 비교해 18,258개 조건을 완료했습니다. 유지율은 11.1%와 22.2%입니다. POPE 방식 문항 474개, GQA 300개, TextVQA 300개를 사용했습니다. GQA 채점은 실험 이후 원본 ZOO-Prune 정규화 규칙에 맞게 보정하고 엄격 문자열 일치 결과도 보존했습니다.

## 주요 발견

| 비교 | 11.1% | 22.2% |
|---|---:|---:|
| Ours Post의 Avg. Rel. | 88.60% | 94.45% |
| Coverage-only Post − Diversity-only Post | +11.26%p | +9.68%p |
| Ours Post − ZOO-Prune Post | +7.39%p | +7.56%p |
| Ours Post − Ours Pre | +4.75%p | +4.86%p |
| Ours Post − Coverage-only Post | −0.20%p | +1.38%p |

Avg. Rel.은 각 벤치마크 성능을 Full 성능으로 나눈 뒤 평균한 값입니다. Ours Post의 ZOO-Prune 대비 이득은 TextVQA에서 컸지만 POPE F1은 두 예산에서 낮았습니다. Coverage-only Post에 Sensitivity를 추가했을 때 Avg. Rel. 차이의 95% 신뢰구간은 11.1%에서 [−3.03, +2.64]%p, 22.2%에서 [−1.16, +3.99]%p였으며 두 구간 모두 0을 포함했습니다. Projector 이후(Post) 공간의 평균 성능은 높았으나 Projector의 비선형 변환을 원인으로 확정할 수는 없습니다. [전체 결과와 구간](EXPERIMENT_RESULTS.md)

선택 토큰 중 Base view 비중은 POPE 방식/GQA/TextVQA 순으로 11.1% 유지율에서 Sensitivity-only 79.1/80.7/47.8%, Random 30.0/34.2/13.5%, Ours Post 51.9/62.5/26.9%였습니다. 22.2%에서도 Sensitivity-only는 67.4/71.5/37.2%로 Random의 29.4/33.6/13.2%보다 높았습니다. 문항별 토큰을 합산한 비중이며, 이 집중 현상과 성능 간 인과관계는 검증하지 않았습니다.

## 효율성과 사례

GTX 1660 SUPER에서 대표 6문항으로 독립 실측 306회를 수행했습니다. TextVQA p90의 22.2% 조건에서 Full 49.00초, ZOO-Prune Post 15.08초, Ours Post 18.89초였고, 선택 함수는 약 0.12초와 3.91초였습니다. 이 대표 입력에서는 Coverage의 반복 선택 비용이 드러났습니다.

C06의 거울 질문에서 Ours Post가 ZOO-Prune의 오답을 바로잡았지만, C12의 휴대전화 질문에서는 Ours Post, Sensitivity-only, Diversity-only Post가 오답이었고 ZOO-Prune Post와 Coverage-only Post는 정답이었습니다. C14의 live(1.0)와 live music(0.9)은 정답 일치 빈도에 따른 점수 차이의 가능성을 보여 줍니다. C13의 채소 질문은 Coverage-only Post를 결합 방법이 이기지 못한 예시입니다. C04에서는 Pre가, C09에서는 Post가 유리했습니다. 사례는 전체 빈도나 인과를 대신하지 않습니다.

## 한계와 후속 연구

단일 모델과 기본 단일 Seed, 고정 부분집합을 사용했으며 별도 COCO POPE 방식 정답을 사람이 검토하지 않았습니다. 독립 추론 시간 측정도 여섯 문항에 한정됩니다. 후속 연구에서는 Coverage 계산량을 줄이는 선택 전략, Base와 tile 간 균형, 입력별 적응형 Sensitivity를 우선 검증하고자 합니다. 이후 비선형 Projector의 표현 변화가 어떤 입력에서 실제로 도움이 되는지 다른 모델과 Seed에서 확인하겠습니다. [상세 연구 보고서](RESEARCH_REPORT_KO.md)
