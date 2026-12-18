# 사례 분석: 선택 토큰과 질문 응답

Phase 9-D에서는 본실험 1,074문항의 방법별 응답 차이를 집계한 후, 비교 결과 유형별로 Seed 42를 사용해 선택한 15개 대표 사례를 살펴봤다. 이 사례들은 무작위 대표 표본이 아니므로 성공·실패 비율이나 일반적인 성능 차이는 전체 평가 결과([성능표 및 신뢰구간](EXPERIMENT_RESULTS.md))에서 판단해야 한다.

## 그림 읽는 방법

- **Base:** 전체 이미지를 축소한 view. **Tile:** 고해상도 이미지의 세부 영역.
- 파란색: 선택된 토큰. 연한 회색: 선택되지 않은 유효 후보. 진한 회색: 제거된 패딩 등 유효 후보 밖의 영역.
- 그림은 각 view의 토큰 격자를 나타내며, 원본 이미지에 투영한 위치나 Sensitivity 점수의 히트맵이 아니다. 따라서 특정 물체나 글자가 보존·손실됐다는 인과관계를 그림만으로 주장하지 않는다.
- 점수는 Phase 8 및 GQA 사후 정규화 결과를 그대로 사용한다. TextVQA에서는 부분 점수가 가능하다.

공개용 SVG는 공유된 Phase 9-D 토큰 시각화의 27×27 격자에서 색상별 선택 상태를 읽어 다시 그렸다. 모든 15개 사례에서 8방법의 후보 및 선택 개수, 해당 비교쌍의 overlap과 Jaccard가 기존 그림의 값과 일치했다. 원시 선택 ID를 다시 읽거나 GPU 추론을 수행한 것은 아니다.

원본 사진은 개별 재배포 권리를 확인하지 못해 포함하지 않았다. 데이터셋 및 이미지 ID를 아래에 남기며, 질문은 한국어로 요약했다. 데이터 출처: [COCO 이용조건](https://cocodataset.org/dataset/termsofuse.htm), [GQA](https://cs.stanford.edu/~dorarad/gqa/download.html), [TextVQA](https://textvqa.org/dataset/). POPE 방식은 COCO 주석으로 구성한 별도 표본이며 사람 정답 검토는 수행하지 않았다.

## 사례에서 확인한 내용

| 관찰 | 사례 |
|---|---|
| Sensitivity 추가가 도움이 된 사례 | C06, C09, C14, C15(부분 점수) |
| Coverage 단독보다 Sensitivity 결합 점수가 낮은 사례 | C02, C03, C08, C12, C13 |
| Pre/Post 비교에서 Pre가 높거나 Full이 높은 사례 | C04, C10, C14 |
| 답변 형식에 따른 채점 차이가 있는 사례 | C01, C05, C09, C10, C11 |
| ZOO-Prune 기반 비교군이 높은 점수를 얻은 사례 | C02, C04, C07, C12 |

위 분류는 서로 중복되며, 전체 데이터의 유형별 비율이 아니다.

## 15개 사례

### C01 · GQA · 11.1% 유지

- **질문:** 옷 색상
- **이미지 ID:** `2404210` · **정답 주석:** `purple` · **Full 응답(점수):** `Purple (1)`

![C01의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C01.svg)

**해석:** Ours Post는 `purple`(1점), ZOO-Prune Post는 `The outfit is purple.`(0점)이다. 의미는 동일하므로 답변 형식에 따른 채점 차이가 핵심이다. 이 사례만으로 색상 정보 보존 능력의 우위를 입증할 수 없다.

### C02 · TextVQA · 22.2% 유지

- **질문:** 주황색 간판의 상호
- **이미지 ID:** `b9aa71c9eb453aab` · **정답 주석:** `unanswerable / tns / swiss` · **Full 응답(점수):** `diner express (0)`

![C02의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C02.svg)

**해석:** ZOO-Prune Post와 Coverage-only Post는 `tns`(1점), Ours Post는 `diner`(0점)이다. Sensitivity 결합이 Coverage 단독보다 낮은 점수를 얻었으며 정답 주석도 여러 형태여서 해석에 주의한다.

### C03 · POPE 방식 · 22.2% 유지

- **질문:** 책의 존재 여부
- **이미지 ID:** `154705` · **정답 주석:** `yes` · **Full 응답(점수):** `no (0)`

![C03의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C03.svg)

**해석:** Coverage-only Post와 Diversity-only Post는 `yes`(1점)였지만 Full과 Ours Post는 `no`(0점)였다. COCO 주석 기준 결과이며, 사람이 객체 존재를 별도로 검토한 결과는 아니다.

### C04 · TextVQA · 11.1% 유지

- **질문:** 안내 표지판의 첫 단어
- **이미지 ID:** `64897b2a0f6f89f2` · **정답 주석:** `ensure` · **Full 응답(점수):** `ensure (1)`

![C04의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C04.svg)

**해석:** Ours Pre, Coverage-only Pre 및 ZOO-Prune Post는 `ensure`(1점), Ours Post와 Coverage-only Post는 `work safe`(0점)였다. 이 문항에서는 Coverage 계산 공간의 Post 변경이 개선으로 이어지지 않았다.

### C05 · TextVQA · 22.2% 유지

- **질문:** 맥주 제조사 명칭
- **이미지 ID:** `d54e6d457355b017` · **정답 주석:** `brew dog / jura` · **Full 응답(점수):** `brew dog (1)`

![C05의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C05.svg)

**해석:** Coverage-only Post와 Ours Post는 `brew dog`(1점), Diversity-only Post와 ZOO-Prune Post는 `brewdog`(0점)이다. 띄어쓰기 차이로 인해 점수가 달라졌으므로 글자 인식 자체의 큰 개선이라고 해석하지 않는다.

### C06 · GQA · 11.1% 유지

- **질문:** 세면대 위에 거울이 있는가
- **이미지 ID:** `2408466` · **정답 주석:** `no` · **Full 응답(점수):** `No (1)`

![C06의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C06.svg)

**해석:** Ours Post는 `no`(1점)로 Full과 일치했다. Sensitivity-only, ZOO-Prune Post, Coverage-only Post 및 Ours Pre는 `Yes`(0점)였다. Random과 Diversity-only Post도 정답을 얻었으므로 Ours만의 성공은 아니다.

### C07 · POPE 방식 · 11.1% 유지

- **질문:** 자동차의 존재 여부
- **이미지 ID:** `184611` · **정답 주석:** `yes` · **Full 응답(점수):** `Yes (1)`

![C07의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C07.svg)

**해석:** ZOO-Prune Post만 Full과 동일하게 `Yes`(1점)라고 답했다. Ours Post를 비롯한 나머지 가지치기 방법은 부정 응답으로 0점이다. 작은 원거리 객체 정보가 남았는지는 격자만으로 단정할 수 없다.

### C08 · POPE 방식 · 22.2% 유지

- **질문:** 배낭의 존재 여부
- **이미지 ID:** `546685` · **정답 주석:** `no` · **Full 응답(점수):** `no (1)`

![C08의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C08.svg)

**해석:** Coverage-only Pre/Post는 `no`(1점), Ours Pre/Post는 `yes`(0점)이다. 이 문항에서는 Sensitivity 추가가 COCO 주석 기준 성능을 낮췄다.

### C09 · GQA · 11.1% 유지

- **질문:** 나무 바닥 색상
- **이미지 ID:** `2381683` · **정답 주석:** `white` · **Full 응답(점수):** `white (1)`

![C09의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C09.svg)

**해석:** Ours Pre 및 Coverage-only Post는 `brown`(0점), Ours Post는 `white`(1점)였다. Random은 의미상 정답인 긴 문장을 출력해 0점 처리됐다는 점도 고려한다.

### C10 · TextVQA · 22.2% 유지

- **질문:** 병당 열량
- **이미지 ID:** `9263605410aee40c` · **정답 주석:** `0 / zero / 90` · **Full 응답(점수):** `0 (1)`

![C10의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C10.svg)

**해석:** Ours Pre는 `900`(0점), Ours Post 및 Coverage-only Post는 `90`(0.3점)이다. 부분 점수의 향상은 있으나 Full의 정답과 일치하지 않는다. 여러 제품과 상이한 정답 주석으로 해석 범위가 제한된다.

### C11 · GQA · 11.1% 유지

- **질문:** 자전거 오른쪽 인물이 청바지를 입었는가
- **이미지 ID:** `2344827` · **정답 주석:** `no` · **Full 응답(점수):** `yes (0)`

![C11의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C11.svg)

**해석:** Ours Post와 Coverage-only Post는 `no`(1점), ZOO-Prune Post와 Ours Pre는 같은 뜻의 완전한 부정 문장(0점)을 생성했다. 생성 내용은 정답 의미에 가까우므로 형식 차이를 시각 정보 보존 차이로 해석하면 안 된다.

### C12 · POPE 방식 · 22.2% 유지

- **질문:** 휴대전화의 존재 여부
- **이미지 ID:** `226762` · **정답 주석:** `yes` · **Full 응답(점수):** `yes (1)`

![C12의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C12.svg)

**해석:** Coverage-only Post, Ours Pre, ZOO-Prune Post는 `yes`(1점), Ours Post는 `no`(0점)였다. Sensitivity-only와 Diversity-only Post도 0점이다. Ours Post에서는 Base 선택이 상대적으로 집중된 모습이 관찰되지만 오답의 원인이라고 확정할 수 없다.

### C13 · GQA · 22.2% 유지

- **질문:** 접시 위 채소의 종류
- **이미지 ID:** `2362562` · **정답 주석:** `carrot` · **Full 응답(점수):** `Carrot (1)`

![C13의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C13.svg)

**해석:** Coverage-only Post만 Full과 동일하게 `Carrot`(1점)라고 답했다. Ours Post는 `broccoli`(0점)였다. Sensitivity 결합의 한계를 보여주는 문항이다.

### C14 · TextVQA · 11.1% 유지

- **질문:** 가게에서 연주하는 음악의 종류
- **이미지 ID:** `48d130043bbf9df7` · **정답 주석:** `live / live music / 440` · **Full 응답(점수):** `live (1)`

![C14의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C14.svg)

**해석:** Coverage-only Post는 `gins`(0점), Ours Post는 `live music`(0.9점)을 생성했다. Ours Pre 및 Coverage-only Pre는 `live`(1점)였다. Sensitivity 추가가 Post 공간에서 도움이 된 사례지만 Pre가 더 높은 점수를 기록했다.

### C15 · TextVQA · 22.2% 유지

- **질문:** 타자 소매의 번호
- **이미지 ID:** `8cf28803cc5df381` · **정답 주석:** `45 / 18` · **Full 응답(점수):** `18 (0.3)`

![C15의 8개 방법별 토큰 선택 격자와 응답](../figures/case_analysis/C15.svg)

**해석:** Coverage-only Post는 `twenty-five`(0점), Ours Post와 Sensitivity-only는 `18`(0.3점)이다. Full도 같은 부분 점수를 얻었으며, 소매 번호와 유니폼 번호를 구분하기 어려운 사례이므로 완전한 정답 회복으로 보지 않는다.

## 요약

같은 유지율이라도 선택 기준에 따라 토큰 분포와 답변이 달라졌다. Sensitivity는 일부 문항에서 Coverage의 결과를 개선했지만 다른 문항에서는 오히려 점수가 하락했다. 또한 문자열 일치 및 여러 정답 주석으로 생기는 점수 차이가 관찰됐다. 따라서 평균 상대 성능 및 신뢰구간에 기반해 주된 결론을 내리고, 사례는 입력에 따른 차이를 이해하고 후속 가설을 세우는 보조 근거로 사용한다.

[README로 돌아가기](../README.md)
