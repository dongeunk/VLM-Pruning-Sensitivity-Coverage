# 실험 재현 및 검산 안내

## 1. 공개 집계 결과 검산 (CPU)

저장소에는 집계 CSV와 Python 표준 라이브러리만 사용하는 검산 코드가 포함되어 있다. 저장소 루트에서 아래 명령을 실행한다. 공급된 네 가지 CSV가 들어 있는 폴더를 지정할 수 있다.

```cmd
python scripts\verify_results.py --results results
```

검산 코드는 Full 대비 평균 상대 성능을 다시 계산하고, 저장된 비교 차이, 공간별 토큰 분모, 독립 측정 표본의 완료 범위를 확인한다. 이미지 단위 Bootstrap 신뢰구간을 다시 구하려면 로컬에 보존한 문항별 원시 기록이 필요하다. 원본 이미지가 포함된 대표 사례 그림의 재생성에는 원본 이미지가 필요하다. 초기 공개 패키지에서는 이미지 포함 그림을 제외했으나, 개별 사진의 라이선스를 확인한 C14(11.1%, 22.2%) 및 F22-B(22.2%) 시각화는 [README 5절](../README.md#5-sensitivity--coverage의-장점과-한계)에 출처 및 수정 사항을 명시하여 공개한다.

### README 요약 그래프 다시 그리기 (선택 사항)

Matplotlib이 설치된 환경에서 아래 명령을 실행하면 공개 집계 CSV로부터 [README 요약 그래프](../figures/overview/average_relative.png)를 다시 생성할 수 있다. 모델 실행이나 원시 데이터는 필요하지 않다.

```cmd
python scripts/plot_readme_summary.py
```

## 2. 기록된 실험 환경

| 항목 | 버전 및 환경 |
|---|---|
| OS | Windows 11 |
| Python | 3.11.15 |
| GPU | GTX 1660 SUPER (Compute Capability 7.5) |
| PyTorch | 2.13.0+cu126 |
| CUDA 빌드 | 12.6 |
| Transformers | 5.15.1 |
| Pillow | 12.3.0 |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| Matplotlib | 3.11.1 |

다른 장치에서는 호환되는 PyTorch 및 CUDA 환경을 사용해야 한다. 기존 CPU 단위 테스트는 표준 라이브러리의 unittest를 사용한다. 모델 체크포인트는 적용되는 이용 조건에 따라 원출처에서 확보해야 한다. [고정 모델 체크포인트](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/74dd0bf867a4cda7950c17663794267c60cf4b40)

## 3. 전체 GPU 실험의 재현 범위

기존 실험은 경로와 해시를 고정한 Manifest 및 로컬 평가기 스냅샷을 사용했다. 이 저장소는 공개된 Coverage·Sensitivity 연산의 CPU 단위 테스트와 집계 검산을 제공한다. 원본 이미지를 입력하는 전체 GPU 추론을 새 환경에서 다시 수행하려면 별도의 경로 이식 및 검증이 필요하며, 아직 완료하지 않았다. 라이선스 적용 범위가 확인되지 않은 Diversity 및 통합 선택기는 공개 대상에서 제외했다.

본실험의 고정 Manifest 해시는 로컬 Phase 9-E 검증 기록에 보존했다. 데이터셋 및 모델 가중치는 재배포하지 않는다. 데이터셋을 독립적으로 확보할 경우 아래 원출처를 참고한다.

- [POPE](https://github.com/RUCAIBox/POPE)
- [GQA](https://cs.stanford.edu/~dorarad/gqa/download.html)
- [TextVQA](https://textvqa.org/dataset/)
- [COCO](https://cocodataset.org/)
