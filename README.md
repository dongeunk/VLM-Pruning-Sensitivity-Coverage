# VLM 시각 토큰 가지치기 — Sensitivity & Coverage

**제한된 시각 토큰 예산에서 민감도(Sensitivity)와 커버리지(Coverage)는 정보 보존과 질문 응답 성능에 어떤 영향을 미치는가?**

시각언어모델(VLM)의 추론 효율화를 위해 [ZOO-Prune](https://arxiv.org/abs/2509.24837)의 **Sensitivity(민감도)**와 [MMTok](https://arxiv.org/abs/2508.18264)의 **Coverage(커버리지)**를 결합하고, 각 요소가 실제로 성능 향상에 기여하는지 검증한 개인 연구 프로젝트다.

**LLaVA-OneVision Qwen2-0.5B · 3개 평가 데이터 · 1,074문항 · 18,258개 추론 조건**

## 1. 핵심 결과

**Pre / Post의 의미:** Diversity 와 Coverage를 계산할 때 Projector 이전(Pre) 또는 이후(Post)의 시각 토큰 특징을 사용한다는 뜻이다. Sensitivity 계산 방식은 Pre / Post와 무관하다.

| 연구 질문 | 실험에서 확인한 결과 |
|---|---|
| Coverage가 Diversity보다 효과적인가? | Coverage 단독이 평균 상대 성능에서 **+11.26%p / +9.68%p** 높았다. |
| Sensitivity와 결합할 때 Coverage가 Diversity보다 효과적인가? | Ours Post(Sensitivity + Coverage)가 ZOO-Prune 기반 비교군(Sensitivity + Diversity)보다 평균 상대 성능에서 **+7.39%p / +7.56%p** 높았다. |
| Sensitivity를 추가하면 어떤 효과가 있는가? | Coverage 단독 대비 평균 상대 성능의 유의한 개선은 확인되지 않았으나(−0.20%p / +1.38%p), TextVQA에서는 **+3.20%p / +2.57%p**의 향상이 관찰됐다(두 유지율 모두 통계적으로 유의하지 않음). |
| Coverage를 Projector 전후 중 어디에서 계산하는 것이 좋은가? | 결합 방법의 Post가 Pre보다 **+4.75%p / +4.86%p** 높았다. |

수치는 내용 시각 토큰을 각각 **11.1% / 22.2%** 남긴 조건의 차이다. 이 실험에서는 Coverage의 기여가 비교적 명확했으며, Sensitivity의 추가 효과는 벤치마크에 따라 다른 양상을 보였다.

[연구 요약](docs/RESEARCH_SUMMARY_KO.md) · [상세 연구 보고서](docs/RESEARCH_REPORT_KO.md) · [전체 성능표 및 신뢰구간](docs/EXPERIMENT_RESULTS.md)

![8가지 가지치기 방법의 토큰 유지율별 평균 상대 성능](figures/overview/average_relative.png)

**Ours Post는 두 유지율 모두 ZOO-Prune 기반 비교군보다 높은 평균 상대 성능을 기록했다.** 11.1% 유지율에서는 81.21%에서 88.60%로(+7.39%p), 22.2% 유지율에서는 86.89%에서 94.45%로(+7.56%p) 향상됐으며, 특히 TextVQA에서 개선이 컸다.

전체 가지치기 방법 중에서는 11.1%에서 Coverage-only Post(88.80%), 22.2%에서 Ours Post(94.45%)가 가장 높은 평균 상대 성능을 기록했다.

평균 상대 성능(Avg. Rel.)은 각 벤치마크의 점수를 가지치기하지 않은 Full의 점수로 나눈 뒤 평균한 값이다. **94.45%는 세 평가의 Full 대비 상대 성능이지, 정답률 94.45%가 아니다.** 결과는 아래에 명시한 단일 모델과 고정 평가 부분집합에 한정된다.

## 2. 연구 배경과 가설

VLM은 이미지를 여러 시각 토큰으로 변환해 언어모델에 전달한다. 고해상도 이미지일수록 토큰 수가 늘어나 입력 처리 시간과 메모리 부담이 증가한다. 시각 토큰 가지치기(Visual Token Pruning)는 일부 토큰을 제거하면서 질문에 필요한 정보를 최대한 보존하는 방법이다.

두 논문의 선택 기준에 주목했다.

| 접근 | 어떤 토큰을 남기는가? |
|---|---|
| ZOO-Prune | Projector가 입력 변화에 민감하게 반응하는 토큰과, 이미 선택한 토큰에 비해 다른 특징을 가진 토큰을 우선 선택한다. |
| MMTok | 선택한 토큰들로 원래 토큰들의 특징을 얼마나 잘 대표할 수 있는지 평가한다. |

**초기 가설:** 서로 다른 토큰을 모으는 Diversity 대신 전체를 대표하는 Coverage를 사용하고, 여기에 Sensitivity를 결합하면 더 효과적으로 정보를 보존할 수 있을 것으로 생각했다.

이에 따라 ZOO-Prune의 Diversity를 MMTok에서 착안한 시각 토큰 간 Coverage로 대체한 결합 방법(Ours)을 구성했다. 이후 구성 요소를 하나씩 분리해 비교했다. 두 논문의 핵심 연산을 공통 모델에 이식한 것으로, 원 논문 전체의 재현이나 논문 간 직접적인 성능 순위 비교는 아니다.

## 3. 실험 방법

### 토큰 선택 기준

- **Sensitivity:** Projector 입력에 작은 변화를 주었을 때 출력이 얼마나 달라지는지 측정한다. 질문 관련성을 직접 측정하는 점수는 아니다.
- **Diversity:** 이미 고른 토큰들과 가장 다른 후보를 하나씩 추가한다.
- **Coverage:** 원래 토큰 전체를 대표하는 정도가 가장 많이 증가하는 후보를 하나씩 추가한다.
- **Ours:** 처음에는 민감도가 가장 높은 토큰을 선택한 뒤, Coverage 증가량 × 민감도 가중치가 가장 큰 토큰을 반복해서 추가한다.

무작위 선택(Random), 민감도 단독, 다양성 단독, ZOO-Prune 기반 결합, 커버리지 단독과 Ours를 비교한다.

### Pre / Post: Coverage를 계산하는 위치

Projector는 비전 인코더에서 나온 시각 토큰의 특징(X)을 언어모델이 사용할 특징(Y)으로 변환한다. 본 연구의 Coverage Pre/Post 비교에서는 **Sensitivity가 아니라 Coverage 계산에 사용하는 특징만 바꾼다.**

| 방법 | Coverage 계산에 사용하는 특징 | Sensitivity |
|---|---|---|
| Coverage-only Pre | Projector 입력 X | 사용하지 않음 |
| Coverage-only Post | Projector 출력 Y | 사용하지 않음 |
| Ours Pre | Projector 입력 X | 사용함 |
| Ours Post | Projector 출력 Y | 사용함 |

Ours Pre와 Ours Post는 모두 Projector 입력에 작은 변화를 주고 출력 변화량을 측정하는 동일한 Sensitivity를 사용한다. 두 방법의 차이는 Coverage를 계산할 때 X와 Y 중 어느 쪽을 사용하는지뿐이다. 참고로 Diversity-only Post와 ZOO-Prune Post는 Projector 출력 Y에서 Diversity를 계산한다.

**세 결합 방법 비교: ZOO-Prune 기반 비교군과 Ours**

세 방법은 동일한 Sensitivity를 사용한다. 아래 그림에서 색이 있는 부분은 Diversity 또는 Coverage를 계산할 때 사용하는 특징 공간이다.

```mermaid
flowchart LR
    subgraph ZOO["ZOO-Prune Post"]
      direction TB
      ZX["비전 인코더 출력 X"] --> ZP["Projector"]
      ZP --> ZY["Projector 출력 Y<br/>Diversity 계산"]
      ZY --> ZS["Sensitivity + Diversity<br/>토큰 선택"]
      ZS --> ZL["선택된 Y를 LLM에 전달"]
    end
    subgraph PRE["Ours Pre"]
      direction TB
      AX["비전 인코더 출력 X<br/>Coverage 계산"] --> AP["Projector"]
      AP --> AY["Projector 출력 Y"]
      AY --> AS["Sensitivity + Coverage<br/>토큰 선택"]
      AS --> AL["선택된 Y를 LLM에 전달"]
    end
    subgraph POST["Ours Post"]
      direction TB
      BX["비전 인코더 출력 X"] --> BP["Projector"]
      BP --> BY["Projector 출력 Y<br/>Coverage 계산"]
      BY --> BS["Sensitivity + Coverage<br/>토큰 선택"]
      BS --> BL["선택된 Y를 LLM에 전달"]
    end
    classDef diversity fill:#fff2df,stroke:#b45309,color:#78350f,stroke-width:2px
    classDef coverage fill:#e8f1ff,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    class ZY diversity
    class AX,BY coverage
```

ZOO-Prune Post와 Ours Post를 비교하면 **같은 특징 공간에서 Diversity와 Coverage의 차이**를 확인할 수 있고, Ours Pre와 Ours Post를 비교하면 **Coverage 계산 위치의 차이**를 확인할 수 있다. 세 방법 모두 같은 토큰 후보와 예산을 사용하고, 선택한 ID에 해당하는 Projector 출력 Y를 언어모델에 전달한다. Pre에서도 전체 후보에 대해 Projector 연산을 수행한다. 이미지 줄바꿈과 텍스트 토큰은 보존하므로 11.1%, 22.2%는 전체 언어모델 입력 길이가 아닌 내용 시각 토큰 기준이다.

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

동일한 이미지를 방법 간 함께 재추출하여 성능 차이를 계산했다. 다중 비교 보정은 적용하지 않았다. Sensitivity 추가 효과의 두 신뢰구간은 0을 포함하므로 효과가 없다고 단정할 수도, 효과가 있다고 확정할 수도 없다. Coverage와 Post에 대한 긍정적인 차이 역시 현재 평가 표본에 한정된다.

### 4.2 벤치마크에 따라 성능 향상에 차이가 있었는가?

Ours Post와 ZOO-Prune Post의 벤치마크별 성능 차이를 비교했다.

| 벤치마크 | 11.1% 유지 | 22.2% 유지 |
|---|---:|---:|
| POPE 방식 (F1) | −0.87%p | −1.03%p |
| GQA (정확도) | +2.33%p | +4.00%p |
| TextVQA (VQA 정확도) | **+11.93%p** | **+10.53%p** |
| 평균 상대 성능 (Avg. Rel.) | +7.39%p | +7.56%p |

모든 벤치마크에서 일관된 성능 향상이 나타난 것은 아니다. 객체 존재 여부를 평가하는 POPE 방식에서는 소폭 하락했고, 이미지 이해를 평가하는 GQA와 이미지 속 문자를 이해하는 TextVQA에서는 향상됐다. 특히 TextVQA에서 개선 폭이 컸다. 다중 비교 보정 전 95% 신뢰구간은 TextVQA에서 두 유지율 모두 0을 제외했으며, GQA에서는 22.2% 조건에서만 0을 제외했다. POPE에서는 두 유지율 모두 0을 포함했다.

TextVQA에서는 Sensitivity를 제외한 Coverage-only Post도 Diversity-only Post보다 각각 14.50%p, 14.87%p 높은 성능을 기록했다. 이는 Coverage 자체의 기여에 주목할 필요가 있음을 보여준다. 작업별로 필요한 시각 정보가 다를 가능성이 있으나, 이미지 해상도와 원본 토큰 수의 영향도 함께 존재하므로 작업 유형에 따른 선택 기준의 효과는 후속 연구에서 분리해 검증하고자 한다.

[벤치마크별 전체 성능표 및 95% 신뢰구간](docs/EXPERIMENT_RESULTS.md)

### 4.3 Sensitivity는 어떤 토큰에 집중하는가?

실험에 사용한 **LLaVA-OneVision Qwen2-0.5B** 모델은 고해상도 이미지를 두 가지 방식으로 처리한다.

- **Base view:** 이미지 전체를 축소한 것으로, 전체적인 장면과 맥락을 파악하는 데 도움이 된다.
- **Tile:** 이미지를 여러 영역으로 나눈 것으로, 작은 물체나 글자 등 세부 정보를 파악하는 데 도움이 된다.

GQA에서 가지치기 전 토큰은 Base view가 33.3%, Tile이 66.7%였다. 토큰을 11.1%만 남긴 뒤, **선택된 토큰이 어디에서 왔는지** 비교했다.

| 방법 | Base view 비중 | Tile 비중 |
|---|---:|---:|
| Random | 34.2% | 65.8% |
| Sensitivity-only | **80.7%** | **19.3%** |
| Coverage-only Post | 41.1% | 58.9% |
| Ours Post | 62.5% | 37.5% |

예를 들어 토큰 100개를 남긴다고 가정하면, Sensitivity-only는 약 81개를 Base view에서, 약 19개를 Tile에서 선택한 셈이다. 반면 Coverage-only Post는 Tile에서도 약 59개를 선택한다.

Sensitivity만 사용하면 이미지 전체를 담은 토큰에 선택이 집중되어 세부 정보가 충분히 남지 않을 가능성이 있다. 실제로 이 조건에서 Sensitivity-only의 GQA 정확도는 38.0%로 Random(48.0%)보다 낮았다. Coverage를 함께 사용한 Ours Post에서는 Base view 집중이 완화되고 정확도도 51.0%로 높아졌다.

**Projector의 입력 변화에 민감한 토큰이 반드시 질문에 답하는 데 중요한 토큰인 것은 아닐 수 있다.** 이러한 Base view 집중 경향은 세 벤치마크에서 모두 관찰됐지만, 집중 현상이 성능 저하의 직접적인 원인인지는 아직 검증하지 않았다.

[전체 Base/Tile 분포 그림](figures/additional/base_tile_share.png) · [벤치마크별 점수와 추가 비교](docs/EXPERIMENT_RESULTS.md)

## 5. 토큰을 줄이면 실제로 얼마나 빨라지는가?

GTX 1660 SUPER에서 TextVQA의 토큰 수 90분위 대표 문항에 대한 22.2% 유지율 조건을 독립 측정했다. 아래는 각각 세 번 실측한 전체 추론 시간의 중앙값이다.

| 방법 | 전체 추론 시간 | Full 대비 속도 배율 |
|---|---:|---:|
| Full | 49.00초 | 1.00배 |
| ZOO-Prune Post | 15.08초 | 3.25배 |
| Coverage-only Post | 17.55초 | 2.79배 |
| Ours Post | 18.89초 | 2.59배 |

Ours Post는 Full보다 빨랐지만 ZOO-Prune 기반 비교군보다는 느렸다. 토큰 선택 연산만 보면 Ours Post 약 3.91초, ZOO-Prune Post 약 0.12초였다. Coverage의 반복 선택 비용이 추가적인 시간 부담으로 작용했다. 대표 6문항에 대한 실측이므로 전체 평가 데이터나 다른 하드웨어의 평균 속도로 일반화할 수 없다.

[효율성 세부 결과](docs/EXPERIMENT_RESULTS.md) · [정확도와 실측 시간 비교 그림](figures/efficiency/accuracy_vs_latency.png)

## 6. 결론과 후속 연구

Sensitivity와 Coverage를 결합하는 것이 항상 유리할 것으로 예상했지만, 구성 요소를 분리해 보니 **Coverage 자체가 큰 역할을 했고 Sensitivity의 추가 효과는 불확실했다.** Coverage를 Projector 이후 특징으로 계산했을 때 평균 상대 성능이 높았지만 그 원인은 아직 검증하지 못했다.

이를 바탕으로 다음 연구에서 검증하고 싶은 질문은 다음과 같다.

- Coverage의 반복 선택 비용을 줄이면서 성능을 유지할 수 있는가?
- Base view와 Tile 사이의 토큰 배분을 조절하면 세부 정보 보존에 도움이 되는가?
- 입력 특성에 맞춰 Sensitivity의 가중치를 조절하면 고정 가중치보다 효과적인가?

**한계:** 단일 모델·기본 단일 Seed의 고정 부분집합을 사용했다. POPE 방식 표본은 공식 전체 POPE 평가셋이 아니라 COCO 주석을 이용해 별도 구성했으며 사람 정답 검토는 하지 않았다. GQA는 본실험 이후 모든 방법에 동일하게 대소문자와 ASCII 문장부호 정규화 규칙을 적용해 재채점했으며 기존 엄격 일치 점수도 보존했다.

[한계 상세](docs/LIMITATIONS.md) · [후속 연구 계획](docs/FUTURE_WORK.md) · [이전 연구: VLM-Pruning-Spatial-Coverage](https://github.com/dongeunk/VLM-Pruning-Spatial-Coverage) (다른 모델과 평가 조건)

## 7. 공개 자료와 재현 범위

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
