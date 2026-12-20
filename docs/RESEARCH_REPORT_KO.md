# 시각 토큰 가지치기에서 민감도, 커버리지 및 특징 공간의 역할 분석

## 1. 초록

소형 LLaVA-OneVision의 동일한 시각 토큰 후보에 Sensitivity, Diversity, Coverage를 적용해 1,074문항과 18,258 생성 조건에서 비교했다. Coverage-only Post는 Diversity-only Post보다 두 유지율에서 평균 상대 성능이 높았다. Ours Post의 Avg. Rel.은 11.1%에서 88.60%, 22.2%에서 94.45%였으며, ZOO-Prune 기반 비교군보다 +7.39%p / +7.56%p 높았다. Coverage에 Sensitivity를 더했을 때 TextVQA에서는 +3.20%p / +2.57%p 향상이 관찰됐으나 통계적으로 유의하지 않았고, Avg. Rel. 차이의 두 신뢰구간도 0을 포함했다. TextVQA 대형 대표 입력에서는 Coverage의 선택 비용이 뚜렷했다. [최종 표와 통계](EXPERIMENT_RESULTS.md)

## 2. 연구 배경

시각 토큰을 줄이면 LLM prefill과 KV-cache가 줄어들 수 있다. 어느 토큰을 유지할지 정하는 연산에도 비용이 들어간다. 이 연구는 토큰의 개별 민감도, 나머지 토큰을 대표하는 정도, 그 기준을 계산하는 표현 공간을 공통 후보와 예산 아래 분리해 검토했다.

## 3. 관련 연구

ZOO-Prune은 Projector 입력을 조금씩 교란해 출력 변화량을 측정하는 민감도(Sensitivity)와 Max–Min 다양성(Diversity)을 결합한다. MMTok은 남겨진 토큰이 원래 정보를 잘 대표하도록 시각 및 텍스트 기준의 커버리지(Coverage)를 최적화한다. 이 실험은 OneVision의 직접 매핑 후보에서 ZOO-Prune의 Sensitivity와 MMTok의 Vision–Vision 항을 선택적으로 이식하고 Pre/Post 공간을 비교했다. 원 논문의 모델군, 전체 파이프라인, 벤치마크 점수 재현은 검증 범위 밖이다. [ZOO-Prune](https://arxiv.org/abs/2509.24837) · [MMTok](https://arxiv.org/abs/2508.18264) · [LLaVA-OneVision](https://arxiv.org/abs/2408.03326)

## 4. 연구 질문

1. Sensitivity를 같은 공간의 Coverage에 더하면 성능이 개선되는가?
2. Post 공간에서 Coverage가 Diversity보다 좋은 선택 기준인가?
3. Coverage 계산에 사용하는 Projector 전후 특징의 차이는 유지율과 벤치마크에 따라 어떻게 나타나는가?
4. 대표 입력에서 독립 E2E와 계산·메모리 비용이 어떻게 바뀌는가?

## 5. 실험 방법

FP16 Vision/LLM과 Linear–GELU–Linear Projector를 고정하고, 별도 FP32 Projector 복사본에서 정규화 Gaussian 방향 64개와 h=0.01을 사용해 central difference의 L2 norm을 평균했다. FP16 비교에서는 perturbation이 자주 반올림돼 입력과 같아졌다. 직접 매핑된 X와 Y에서 동일한 내용 후보를 사용했고, 두 유지율의 K는 각각 max(1, floor(N/9)) 및 max(1, floor(2N/9))로 계산했다. 구조적 newline과 텍스트는 보존했다. Coverage는 행별 Softmax cosine에 대한 평균 최대 Coverage를 사용하고, Ours는 초기 최대 Sensitivity와 이후 Sensitivity 가중 marginal gain을 사용한다. 작은 공통 입력의 수치 대조를 통과했으며 원본 논문의 전체 실행 경로 및 혼합 토큰으로의 일반화는 일부만 검증되었다. [수식과 구현](METHODOLOGY.md)

**Pre/Post의 정의:** Coverage-only Pre와 Ours Pre는 Projector 입력 X에서, Coverage-only Post와 Ours Post는 Projector 출력 Y에서 시각 토큰 간 Coverage를 계산한다. Coverage-only에서는 Sensitivity를 사용하지 않으며 Ours의 두 조건은 같은 Sensitivity 점수를 사용한다. 선택한 토큰 ID에 대응하는 Y를 LLM에 전달하는 절차는 동일하다. Diversity-only Post와 ZOO-Prune Post는 Y에서 Diversity를 계산한다.

## 6. 실험 환경 및 평가 조건

별도 COCO val2014 POPE 방식 표본 474문항(79장), GQA balanced validation 300문항, TextVQA v0.5.1 validation 300문항을 사용했다. 각 문항에서 Full 1개와 8방법 × 2예산을 실행했다. GQA와 TextVQA는 고정 이미지 단위 표본이다. 데이터 노출 감사에서는 알려진 이전 500장과 확인 가능한 연결 ID, JPEG 및 정규화 RGB 해시를 대조했다. 활성 COCO 79장에는 기존 감사 기준에서 근접 중복 플래그가 없었다. 미기록 노출이나 변형 중복은 남아 있으며 COCO 기반 정답은 사람이 검토하지 않았다.

GQA에는 본실험 이후 pinned ZOO-Prune 설정의 대소문자 무시 및 ASCII 문장부호 제거를 적용했다. 응답과 표본을 동결했고 기존 엄격 일치 결과를 별도 보존했다. TextVQA는 공식 복수 정답 기반 점수이며, POPE는 고정 yes/no 파싱으로 F1을 계산했다. [GQA 고정 설정](https://github.com/AIM-SKKU/ZOO-Prune/blob/c7d05ca3a12a23f3138efd9c021445e2939d8d4f/lmms_eval/tasks/gqa/gqa.yaml) · [ExactMatch 구현](https://huggingface.co/spaces/evaluate-metric/exact_match/blob/4e8f692fa2bc6f54f70b617b37c7301c8ecb93af/exact_match.py)

## 7. 실험 결과

Coverage-only Post−Diversity-only Post의 Avg. Rel. 차이는 11.1%에서 +11.26%p, 22.2%에서 +9.68%p였다. Ours Post−ZOO-Prune Post는 각각 +7.39%p, +7.56%p였다. 이 비교에서 POPE F1은 각각 −0.87%p, −1.03%p였고 TextVQA는 +11.93%p, +10.53%p였다. GQA는 +2.33%p와 +4.00%p였다. Avg. Rel.은 벤치마크별 Full 대비 비율의 산술평균이다. [두 유지율 전체 표](EXPERIMENT_RESULTS.md)

## 8. 통계 분석

방법 간 동일한 이미지를 복원추출하는 이미지 단위 Bootstrap(Paired Cluster Bootstrap) 10,000회(Seed 42)를 사용했다. POPE는 같은 이미지의 여섯 질문을 묶어 TP/FP/FN으로 F1을 다시 계산했다. Avg. Rel.은 벤치마크별로 독립 추출하고 매 반복에서 동일 이미지의 방법·Full 점수를 이용해 비율을 다시 계산했다.

| 비교 | 11.1% 차이와 95% CI (%p) | 22.2% 차이와 95% CI (%p) |
|---|---:|---:|
| Coverage-only Post − Diversity-only Post | +11.26 [7.39, 15.16] | +9.68 [6.11, 13.37] |
| Ours Post − ZOO-Prune Post | +7.39 [3.60, 11.17] | +7.56 [4.17, 10.89] |
| Ours Post − Ours Pre | +4.75 [1.34, 8.14] | +4.86 [1.80, 7.93] |
| Coverage-only Post − Coverage-only Pre | +3.79 [0.36, 7.15] | +4.75 [1.77, 7.82] |
| Ours Post − Coverage-only Post | −0.20 [−3.03, +2.64] | +1.38 [−1.16, +3.99] |
| Sensitivity-only − Random | −5.41 [−9.91, −0.85] | −2.28 [−6.33, +1.82] |

Ours Post 대 ZOO-Prune의 POPE 구간은 두 유지율 모두 0을 포함한다. GQA는 11.1%에서 0을 포함하고 22.2%에서 양수였으며, TextVQA는 두 구간 모두 양수였다. Sensitivity를 추가한 Ours Post는 TextVQA에서 Coverage-only Post보다 두 유지율 모두 높은 성능을 보였으나, 해당 차이와 평균 상대 성능 차이의 신뢰구간은 모두 0을 포함했다. 이 결과는 동등성 검정이 아니며 구간에는 다중 비교 보정이 없다. [벤치마크별 구간](EXPERIMENT_RESULTS.md)

## 9. 추론 효율성 분석

GTX 1660 SUPER에서 대표 6문항에 독립 실측 306회와 워밍업 102회를 완료했다. 같은 문항 Full 대비 속도 배율은 조건별 세 번의 중앙값으로 구했다. Phase 8 공유 캐시 시간과 분리했으며 전체 벤치마크 평균으로 일반화할 수 없다.

TextVQA p90의 후보는 N=6,318, 22.2% K=1,404였다. Full 49.00초, ZOO-Prune Post 15.08초, Coverage-only Post 17.55초, Ours Post 18.89초였다. ZOO-Prune의 선택 함수는 약 122 ms, Ours Post는 약 3,908 ms였다. 유사도 행렬은 O(N²d), Softmax는 O(N²), 반복 Coverage gain 계산은 O(KN²)이며, Diversity의 행렬 생성 후 증분 갱신은 O(KN)이다. 이 입력에서 선택 함수 비용이 관찰된 병목이다. [독립 효율성 표](EXPERIMENT_RESULTS.md) · [Sensitivity와 선택 비용](../figures/additional/sensitivity_and_greedy_cost.pdf) · [Prefill 시간과 길이](../figures/additional/prefill_time_and_length.pdf)

Full에서 최대 CUDA allocated가 7,451,336,704 bytes로 보고 장치 용량 6,442,123,264 bytes를 넘었다. 독립 실측의 최대 CUDA reserved는 7,971,274,752 bytes였다. 물리 VRAM의 직접 피크를 나타내는 수치는 아니다. 306개 실측 중 9개는 Windows 전용·공유 메모리 샘플이 누락됐다. 다른 GPU의 속도나 실제 전용·공유 메모리 배분은 이 값으로 추정하지 않는다.

## 10. 대표 사례 분석

전체 유형의 빈도와 비율은 Phase 9-D가 보존한다. 아래 사례는 15개의 대표 예시 중 여섯 건이다.

| 사례 | 유지율 | 응답 결과 |
|---|---:|---|
| C06 · GQA | 11.1% | 세면대 위 거울. Full과 Ours Post는 no 정답, ZOO-Prune은 yes 오답. |
| C14 · TextVQA | 11.1% | LIVE MUSIC 질문에서 ZOO-Prune indian 0점, Ours Pre live 1점, Ours Post live music 0.9점. 답변 의미보다 주석 일치 빈도가 0.1점 차이에 영향을 줄 수 있다. |
| C12 · POPE 방식 | 22.2% | 휴대전화 존재. ZOO-Prune, Coverage-only Post, Ours Pre 정답, Ours Post 오답. |
| C13 · GQA | 22.2% | 접시 위 채소. Full과 Coverage-only Post carrot 정답, ZOO-Prune onion, Ours Post broccoli. |
| C04 · TextVQA | 11.1% | 표지판 첫 단어. Ours Pre와 ZOO-Prune ensure 정답, Ours Post work safe 오답. |
| C09 · GQA | 11.1% | 나무 바닥 색. Ours Pre brown 오답, Ours Post white 정답. |

C01의 purple과 문장형 답, C05의 brew dog와 brewdog, C11의 단답 no와 설명형 부정은 형식 민감도를 보여 준다. C15는 Full과 Ours Post 모두 0.3점이었다. C10에는 0과 90 칼로리 표기가 서로 다른 제품에 나타나 참조 대상의 해석이 달라질 수 있다. 공식 점수는 그대로 유지했다. 기존 15개 분석 그림은 Base 및 Tile 내부 격자 시각화이며, 원시 사례 표와 함께 로컬에 보존한다.

별도로 선택 토큰의 기하학적 패치 범위를 원본 픽셀 좌표에 투영한 C14(TextVQA)와 F22-B(POPE 방식) 시각화를 공개했다. [README 5절](../README.md#5-sensitivity--coverage의-장점과-한계)에서는 두 사례의 22.2% 유지율을 비교한다. C14에서 Ours Post는 LIVE MUSIC 영역을 가장 넓게 덮었고, F22-B에서는 Coverage-only Post보다 자동차 영역을 더 넓게 덮었지만 오답을 생성했다. 영역 덮임률은 토큰의 기하학적 패치 범위이며 실제 추론 근거나 인과관계를 나타내지는 않는다.

## 11. 결과 해석

초기 가설과 달리 Post의 평균 상대 성능이 더 높은 패턴을 관찰했다. Projector의 비선형성이 원인인지 직접 검증하지 않았다. 11.1%에서 Sensitivity-only의 Base 선택 비중은 POPE/GQA/TextVQA에서 79.1/80.7/47.8%였고, Random은 30.0/34.2/13.5%였다. 분모는 검증된 전체 문항의 토큰 누계다. POPE에서는 같은 이미지의 여섯 질문을 모두 포함한다. Base 집중이 성능 저하를 유발하는지는 검증하지 않았다. [Base와 tile 비율](../figures/additional/base_tile_share.pdf) · [후보 대비 유지율](../figures/additional/base_tile_retention.pdf)

## 12. 연구의 한계

단일 소형 모델, 주요 단일 Seed, 고정된 데이터 부분집합, 사람 검토 없는 COCO 기반 정답 및 제한적인 노출 감사가 적용된다. GQA는 사후 보정이며 답변 형식의 영향을 받는다. 이미지 bootstrap은 표본 변동만 반영하며 다중 비교 보정은 적용하지 않았다. 효율성은 GTX 1660 SUPER의 여섯 문항에 한정된다. 다대일 매핑과 Sensitivity 후보 순위, Base 집중의 인과 효과는 검증 범위 밖이다. [전체 한계](LIMITATIONS.md)

## 13. 후속 연구 방향

Coverage 탐색 비용 저감, 동일 예산에서의 Base/tile 균형, 입력별 적응형 Sensitivity, Diversity와 Coverage의 효율적 결합을 후속 가설로 제시한다. 비선형 Projector 표현 비교는 개입 실험으로 점검하고, 모델·데이터·Seed를 확장한다. [후속 과제](FUTURE_WORK.md)

## 14. 결론

현재 실험 조건에서 Vision–Vision Coverage는 Diversity보다 높은 Avg. Rel.을 보였고, Coverage를 Post 공간에서 계산하는 것이 평균적으로 유리했다. Ours Post는 ZOO-Prune 기반 비교군보다 두 유지율 모두 유의하게 높은 Avg. Rel.을 보였으며, 22.2%에서 전체 가지치기 방법 중 가장 높은 평균 상대 성능을 달성했다.

Sensitivity 결합이 모든 벤치마크에서 추가 성능 향상으로 이어지지는 않았지만, TextVQA에서는 두 유지율 모두 Coverage 단독 대비 개선이 관찰됐다(+3.20%p / +2.57%p, 통계적으로 유의하지 않음). 이는 입력 특성에 따라 Sensitivity가 효과적으로 활용될 가능성을 보여준다. 대형 입력의 Coverage 선택 비용을 줄이고 입력에 따라 선택 기준과 가중치를 조절하는 방법을 후속 연구 과제로 제시한다. 유의성 판단에는 다중 비교 보정을 적용하지 않았다.

## 15. 참고 자료

- [LLaVA-OneVision](https://arxiv.org/abs/2408.03326)
- [ZOO-Prune](https://arxiv.org/abs/2509.24837)
- [MMTok](https://arxiv.org/abs/2508.18264)
- [POPE](https://github.com/RUCAIBox/POPE) · [COCO](https://cocodataset.org/)
- [GQA](https://cs.stanford.edu/~dorarad/gqa/download.html) · [TextVQA](https://textvqa.org/dataset/)
