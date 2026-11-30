# ATS-SMOTE v0.2 진행 기록

설계 기준: `docs/DESIGN_v0.2.md` (읽기 전용). 세션이 끊기면 이 파일을 읽고 "현재 상태"부터 이어서 진행한다.

## 현재 상태

- 0단계, 1단계 통과. 2단계(벤치마크 기반) 진행 중.

## 0단계: 시작 전 점검 (2026-11-30)

| # | 항목 | 결과 |
| --- | --- | --- |
| 1 | `docs/DESIGN_v0.2.md` 숙지 | 완료 (656줄 전체) |
| 2 | `gh` 로그인 계정 | `hublemon` 확인 |
| 3 | 저장소 로컬 git 신원 | `hublemon <113337611+hublemon@users.noreply.github.com>`로 설정. author·committer 모두 확인. `GIT_AUTHOR_*`/`GIT_COMMITTER_*` 환경 변수 없음 |
| 4 | `.claude/settings.local.json` | 새로 만듦: `{"attribution": {"commit": "", "pr": "", "sessionUrl": false}}`. 전역 `~/.config/git/ignore`가 이 파일을 제외함 |
| 5 | git 훅 | `.githooks/commit-msg`, `.githooks/pre-push` 작성, `chmod +x` 완료. 직접 실행 시험 통과(아래). `git config --local core.hooksPath .githooks`는 Claude Code 자동 승인 분류기가 거부해 사용자가 직접 실행했고, 등록된 것을 확인했다 |
| 6 | 가상환경·패키지 | 완료. `requirements-reproduce.txt`, `results/v0.2/environment.json`에 기록 |

### 훅 직접 실행 시험 (점검 5)

`.githooks/commit-msg <메시지 파일>`의 종료 코드:

| 메시지 | 종료 코드 | 기대 |
| --- | --- | --- |
| `Co-Authored-By: x <x@y>` 트레일러 | 1 | 거부 |
| 본문만 | 0 | 통과 |
| `🤖 Generated with [Claude Code](...)` | 1 | 거부 |
| `Claude-Session: ...` | 1 | 거부 |
| `Generated-by: ...` | 1 | 거부 |

시험 파일은 `/tmp` 대신 세션 임시 폴더에 두었다. `pre-push`는 푸시를 하지 않으므로 실행 시험을 하지 않았다.

### 환경 (점검 6)

- Python 3.10.12, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, imbalanced-learn 0.14.0 (v0.1의 `.venv`를 그대로 사용).
- 추가 설치: pandas 2.3.3, PyYAML 6.0.4, baycomp 1.0.3, smote-variants 1.0.1, metric-learn 0.7.0, seaborn 0.13.2.
- 비교군 import 확인: Geometric SMOTE(`imblearn_extra`), LoRAS(`pyloras`), `baycomp.SignedRankTest`, smote-variants의 `Safe_Level_SMOTE`·`LN_SMOTE`·`MWMOTE`(작은 데이터에서 실행까지 확인).
- v0.1 테스트 54개 통과(패키지 추가 뒤 재확인).
- CPU: i7-11800H, 물리 8코어/논리 16. 메모리 15GB(점검 시 가용 약 6GB).

## 1단계: 생성기 수정과 동결 (2026-11-30)

수정·추가 파일

- `src/ats_smote/sampler.py`: 기준점 중심 r-simplex, 라운드 방식 배치 생성, 새 공개 API, 없어진 인자에 대한 `TypeError`, `_select_dimension`·`_select_basis` 훅.
- `src/ats_smote/acceptance.py`(신규): C/M/S/Q 규칙을 독립 함수로 분리. 평가 순서는 Q → C → S → M이고, 거절은 처음 어긴 규칙 하나로 센다.
- `src/ats_smote/geometry.py`: 배치 가중 국소 PCA와 차원 추정기 4종(`variance`, `gap`, `mle`, `fixed`).
- `src/ats_smote/neighbors.py`(신규): kd-tree/brute force 이웃 검색.
- `src/ats_smote/validation.py`: 새 인자 검증.
- `experiments/legacy_v01/`(신규): 태그 `v0.1.0`의 샘플러를 그대로 복사한 비교용 동결본. v0.1 실험 스크립트(`run_benchmarks.py`, `geometry_study.py`)는 이 동결본을 쓰도록 바꿨다.
- `experiments/stage1_gate.py`(신규), `results/v0.2/stage1_gate.json`.
- `tests/test_sampler.py`(재작성), `tests/test_properties.py`·`tests/test_geometry.py`(신규), `tests/test_experiments.py`(수정).
- `CHANGELOG.md`: 0.2.0 항목(인자 대응표, 같은 시드라도 v0.1과 출력이 다르다는 점). `pyproject.toml` 버전 0.2.0.

실행한 명령과 결과

| 명령 | 결과 |
| --- | --- |
| `python -m pytest` | 157개 통과 |
| `ruff check .` | 통과 |
| `python -m experiments.stage1_gate` | 아래 표 |
| `python examples/quickstart.py` | 정상 실행 |

통과 조건 확인

1. **성질 테스트 전부 통과.** 강체 변환 등변성(설정 10종 × 검색 방식 2종), 스케일 등변성(7배, 0.001배), r=1·필터 끔·s=1 ⇒ SMOTE 동치, 주변 공간 simplex 포함, 접공간 사영의 수축성.
   - SMOTE 동치는 설계대로 조건부 성분을 따로 검정했다(기준점당 2,000개, 총 24,000개): 기준점 빈도 카이제곱, 기준점별 이웃 선택 카이제곱(imbalanced-learn SMOTE의 `nn_k_`가 돌려준 이웃 집합 기준), 보간 계수 KS. 모두 p > 0.001.
   - imbalanced-learn은 기준점을 알려 주지 않아 SMOTE 출력과의 이표본 비교는 기준점 방향에 무관한 양(정렬하지 않은 점 쌍, 접은 보간 계수 |2u−1|)으로 했다.
   - 검정력 확인: `spread=0.9`, `k_neighbors=4`, 강한 C 규칙처럼 조금만 달라도 같은 검정이 p < 1e-6으로 기각한다.
2. **희소 원환 침범률** (v0.1 프로토콜: 5시드 × 3-fold, 훈련 소수 8개)

   | 방법 | 침범률 (평균 ± 표준편차) |
   | --- | --- |
   | v0.1 `ats_no_boundary` | 0.992 ± 0.006 |
   | SMOTE | 0.267 ± 0.051 |
   | v0.2 G1·A0 (r=2 강제, 필터 없음, `k_dim=3`으로 보호 규칙 끔) | 0.503 ± 0.078 |
   | v0.2 G1·A1, G1·A2 | 0.000 |
   | v0.2 기본값 (r=1 후퇴: `insufficient_local_data`) | 0.000 |

   G1·A0는 0.992보다 크게 낮아졌다(통과). 설계의 시제작 기대값 약 0.49와 맞고, SMOTE의 0.267보다는 높다. 원환의 참 차원이 1인데 r=2를 강제했기 때문이다. v0.1과 SMOTE 수치는 `results/summary.csv`의 값(0.9925, 0.2667)을 그대로 재현한다.

참고 측정 (단일 스레드, 정식 측정은 6단계)

- F9 설정(d=20, 가우시안 두 덩어리): 소수 200/다수 4,000에서 v0.1 2.23초 → v0.2 0.058초(약 38배), 소수 800/다수 16,000에서 18.8초 → 0.51초(약 37배).
- n=10⁴에서 SMOTE 대비 14–46배였다. 수용 검사에서 다수 클래스 질의가 필요한 후보가 남기 때문이다. H4의 "SMOTE 대비 10배 이내"는 달성하지 못할 가능성이 크다.

## 결정 기록

| # | 결정 | 이유 |
| --- | --- | --- |
| D1 | 로컬 `main`을 `1632b67` → `32de9e5`로 fast-forward | 원격에 GitHub 웹에서 만든 커밋 1개(`.github/workflows/ci.yml` 추가)가 더 있었다. 설계 문서가 `32de9e5` 기준이고, 맞추지 않으면 마지막 푸시가 거절된다. 히스토리 재작성은 아니다 |
| D2 | 새 가상환경을 만들지 않고 기존 `.venv`(Python 3.10.12)를 사용 | v0.1 재현 환경과 같고 필요한 패키지가 모두 설치된다 |
| D3 | `pyproject.toml`의 상한(`scikit-learn<1.8`, `imbalanced-learn<0.15`)을 바꾸지 않음 | 설치 버전(1.7.2, 0.14.0)이 상한 안이라 충돌이 없다. scikit-learn 1.8 이상은 Python 3.10을 지원하지 않는다 |
| D4 | smote-variants를 `--no-deps`로 설치하고 metric-learn·seaborn만 추가 | 선언된 의존성(tensorflow, keras, mkl 등 30개, 약 3GB)은 세 비교군이 불러오지 않는다. 임시 가상환경에 전체 의존성을 설치해 `tensorflow`가 import되지 않음을 확인한 뒤 결정했다. mkl·intel-openmp를 넣지 않아 시간 측정 환경도 단순해진다 |
| D5 | 보호 규칙(`k_dim > (n_min−1)/2` → r=1)을 `dim_estimator="fixed"`를 포함한 모든 추정기에 적용. 끄려면 `k_dim`을 작게 준다 | 설계 B3가 G1·A0 시험에 "보호 규칙 끔"을 따로 요구하므로, 보호 규칙은 추정기와 독립이어야 한다. 공개 인자를 늘리지 않았다 |
| D6 | C 규칙 위반을 `rejections["radius"]`로 센다 | 설계의 진단 키가 `radius, majority, support, clique` 네 개다. v0.2 후보는 이웃 반경을 넘지 않으므로(s ≤ 1, 사영은 수축) 반경 거절은 C 규칙뿐이다 |
| D7 | Q 규칙의 척도 h_i = 기준점의 샘플링 이웃 거리 중앙값, 대상은 기준점을 포함한 simplex 꼭짓점 전체 | B1은 S 규칙의 척도만 바꿨다. Q는 설계 표의 `c·h_i`(처음 안의 k-이웃 중앙값)를 그대로 쓴다 |
| D8 | 경로 이름을 `tangent` → `simplex`로 변경 | `projection="ambient"`이면 접공간이 아니다 |
| D9 | 수용 규칙을 거리 경계(삼각부등식)로 먼저 판정하고, 판정이 안 되는 후보만 트리에 질의 | 판정 결과는 직접 계산과 같고(테스트로 확인) 질의 수가 준다. M 규칙은 `d_min/ρ` 반경 안에 다수 점이 있는지로 판정한다 |
| D10 | kd-tree → brute force 전환 기준을 특징 12개로 설정(`_neighbor_search`로 변경 가능) | 예비 측정에서 d=12일 때 kd-tree가 최대 3배 느렸고 brute force는 최대 1.2배 느렸다. 두 방식의 출력은 같다. 6단계에서 정식 측정으로 확인한다 |
| D11 | 같은 시드의 출력이 `batch_size`와 `n_jobs`에 의존하지 않도록 라운드마다 난수를 한 번에 뽑음 | 재현성. 추가 메모리는 O(남은 행 × k)로 d와 무관하다 |
| D12 | `mle` 추정기는 Levina–Bickel 국소 추정치의 역수를 이웃에서 평균한 뒤 반올림 | 점별 추정이 이웃 8개로는 너무 흔들린다(MacKay–Ghahramani 보정) |

## 남은 위험

- 설계 문서의 시제작 수치(예: 희소 원환 침범률 약 0.49)는 numpy 2.5 / scikit-learn 1.9 / scipy 1.18 환경에서 나왔다. 이 컴퓨터는 버전이 달라 난수 흐름과 수치가 조금 다를 수 있다.
- 메모리 15GB에서 작업자 8개를 쓰면 큰 실데이터(protein_homo, 약 14.6만 행)와 비용 측정 n=10⁶에서 메모리가 모자랄 수 있다. 해당 단계에서 작업자 수를 줄여야 할 수 있다.
- 원격의 CI 워크플로는 `python examples/quickstart.py`를 실행한다. v0.2에서 API가 바뀌므로 7단계 전에 이 예제를 새 API로 고쳐야 한다.
- `docs/FABLE_PROMPT.md`는 추적하지 않는 파일로 남아 있다. 커밋 여부는 사용자가 정한다.
