# 로컬 실행 안내

## 공개 결과 검산

저장소 루트에서 다음 명령을 실행한다. Python 표준 라이브러리만 사용하며, 결과 CSV가 있는 폴더를 인수로 전달할 수 있다.

```cmd
python scripts/verify_results.py --results results
```

## 공개 선택 연산의 단위 테스트

고정 의존성을 설치한 환경에서 다음 명령을 실행한다.

```cmd
python -B -m unittest discover -s tests -p "test_*.py"
```

PyTorch는 각 컴퓨터와 호환되는 버전을 사용한다. 전체 추론에는 고정 모델 스냅샷, 데이터셋 Manifest, 출력 기록의 경로 이식 작업이 추가로 필요하다. 개인 자료나 원본 데이터는 포함하지 않는다. [재현 절차](docs/REPRODUCIBILITY.md) · [실험 설정](configs/public_study.json)
