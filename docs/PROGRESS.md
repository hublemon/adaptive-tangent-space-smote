# ATS-SMOTE v0.2 진행 기록

설계 기준: `docs/DESIGN_v0.2.md` (읽기 전용). 세션이 끊기면 이 파일을 읽고 "현재 상태"부터 이어서 진행한다.

## 현재 상태

- 0–7단계 완료. 사용자 요청으로 `main`과 태그 `v0.2.0`을 푸시했고, 원격 CI가 Python 3.10–3.13에서 통과했다(아래 「푸시와 원격 CI」).
- 결과 요약은 `results/v0.2/REPORT.md`, 표는 `results/v0.2/TABLES.md`, 검증 기록은 `docs/VALIDATION.md`에 있다.

단계별 소요 시간(커밋·로그 시각 기준, KST)

| 단계 | 시각 | 소요 | 결과 |
| --- | --- | --- | --- |
| 0 시작 전 점검 | 15:39–15:55 | 16분 | 통과(훅 등록 한 줄은 사용자가 실행) |
| 1 생성기 수정과 동결 | 15:55–16:17 | 22분 | 통과 |
| 2 벤치마크 기반 | 16:17–16:37 | 20분 | 통과 |
| 3 파일럿과 사전 등록 | 16:37–17:08 | 31분(파일럿 실행 20.7분) | 통과 |
| 4 합성 본실험 | 17:08–19:32 | 2시간 24분(실행 2시간 17분) | 통과. 가설은 지지되지 않음 |
| 5 실데이터 | 19:34–20:43 | 1시간 9분(실행 66분) | 통과 |
| 6 비용 | 20:41–22:26 | 1시간 45분(측정 1시간 36분) | 통과. H4는 세 조건 중 하나만 충족 |
| 7 정리 | 22:26– | 약 20분 | 통과 |

## 순서 증거: 사전 등록 커밋

두 커밋의 해시와 파일 SHA-256이다. 실행 중 채팅에도 출력했다(외부 기록용).

| 무엇 | 커밋 | 시각 (KST) | 파일 | SHA-256 |
| --- | --- | --- | --- | --- |
| 사전 등록 (본실험 전) | `8f477f8ab6119cf9b6871295020fcd4164cf0aca` | 2026-11-30 17:07:56 | `docs/PREREGISTRATION.md` | `c0164484d5d92f3c3af2a0b9d01ff8480b36b184da5b18e4a28bc061446c20d7` |
| 사용 규칙 (실데이터 실행 전) | `52160073062932a9819c51ab7bf0b62ce92631bb` | 2026-11-30 19:32:22 | `docs/WHEN_TO_USE.md` | `dbc4cb1671db94e80bf37c8e773b84fd478da22d17331fcca0957d859b0f6d1e` |
| 〃 | 〃 | 〃 | `results/v0.2/real/prior_classification.csv` | `e18d6df38cb6edfedfc30da1536070796d16521966b53e3f3a1565ef3eab4596` |

합성 본실험과 실데이터 실험의 원자료 각 행에는 실행 당시 `docs/PREREGISTRATION.md`의 SHA-256(`preregistration_sha256`)과 커밋 해시(`git_commit`)가 들어 있다. `docs/WHEN_TO_USE.md`는 실데이터 실험 뒤에 §4를 덧붙이므로 최종본의 SHA-256은 위 값과 다르다. 위 값은 커밋 `5216007` 시점의 파일이다.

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

## 2단계: 벤치마크 기반 (2026-11-30)

수정·추가 파일

- `src/ats_smote/bench/dgp.py`: 계열 S1(평탄), S2(초구면), S2cap(넓이 1인 구면 캡, 곡률 조절), S3(다봉), S4(미관측 경계). `sample()`, `manifold_distance()`, `majority_distance()`, `is_intrusion()`, `bayes_score()`.
- `src/ats_smote/bench/metrics.py`: 침범률, 다양체 거리, 커버리지 이득, improved precision/recall, 퍼짐 척도, 차원 정확도, 고정 FPR 재현율, ECE.
- `baselines/simplicial.py`: Simplicial SMOTE (재구현). 논문과 다른 점은 모듈 문서에 적었다.
- `experiments/arms.py`: G0–G5 × A0–A3(24개), skip 2개, 퍼짐 맞춤 4개, 비율 4개, 외부 비교군 14개. G4·G5는 훅을 덮어쓴 하위 클래스.
- `experiments/common.py`, `experiments/run_synthetic.py`: YAML 설정 기반 실행기. (셀, 반복) 단위로 저장하며 이미 있는 (팔, 분류기) 행은 건너뛴다.
- `experiments/calibrate.py`, `results/v0.2/calibration.json`: 계열별 δ 보정.
- `experiments/configs/smoke.yaml`.
- `tests/test_bench.py`, `tests/test_baselines.py`, `tests/test_runner.py`(실험 스모크 테스트 포함).
- `pyproject.toml`: 선택 의존성 `experiments`(pandas, pyyaml 추가), `comparators`. `MANIFEST.in`, `.gitignore`(`results/v0.2/_work/`).

실행한 명령과 결과

| 명령 | 결과 |
| --- | --- |
| `python -m pytest` | 252개 통과 |
| `ruff check .` | 통과 |
| `python -m experiments.calibrate` | 아래 표 |
| `python -m experiments.run_synthetic experiments/configs/smoke.yaml` | 2셀 × 2반복, 실패 없음 |
| 중심점 셀 1회 반복(임시 설정, 팔 48개 × 분류기 3–4개) | 705행, 실패 0 |

통과 조건 확인

1. **셀 1개가 끝까지 돈다.** 스모크 설정과 중심점 셀(S1·S2·S4, 팔 48개)이 실패 없이 돌았다.
2. **중심점의 베이즈 AP ≈ 0.8.** 중심점(r=2, σ⊥=0.05, IR=20)에서 이분법으로 δ를 정하고 새 표본 3개로 확인했다.

   | 계열 | δ | 베이즈 AP (평균 ± 표준편차) |
   | --- | --- | --- |
   | S1 | 0.157 | 0.807 ± 0.002 |
   | S2 | 0.169 | 0.800 ± 0.006 |
   | S2cap (R=1) | 0.169 | 0.799 ± 0.004 |
   | S3 (c=2) | 0.167 | 0.796 ± 0.001 |
   | S4 | 0.146 | 0.800 ± 0.004 |

   보정은 참 분포만 쓴다(샘플러·분류기 없음).
3. **비교군 설치.** 설치에 실패한 비교군은 없다. smote-variants는 D4대로 설치했다.

실측 시간 (단일 스레드, 반복 1회)

- 중심점 스위프 셀(팔 48개): (셀, 반복)당 약 85–90초. 분류기 학습·예측이 거의 전부다(RF 0.87초, HGB 0.44초, kNN 0.40초/팔). 리샘플링은 48개 팔 합쳐 0.8초.
- 격자 셀(팔 19개): 약 30–100초(n_min=160, D=100, IR=50이 느림).
- 설계 그대로(86셀 × 30반복)면 약 40 CPU시간, 8코어로 약 5시간이다. 설계 추정(약 2시간)의 2.5배이므로 파일럿에서 R과 범위를 조정한다.

## 3단계: 파일럿과 사전 등록 (2026-11-30)

수정·추가 파일

- `experiments/dimension_study.py`, `results/v0.2/dimension_study/`: 차원 추정기 정확도 연구.
- `experiments/configs/pilot.yaml`, `experiments/pilot_report.py`, `results/v0.2/pilot/`: 파일럿.
- `experiments/check_test_weighting.py`, `results/v0.2/test_weighting/`: 가중 테스트 평가 검증.
- `experiments/run_synthetic.py`, `experiments/common.py`, `src/ats_smote/bench/metrics.py`: 가중 테스트 표본, 설계별 반복 수, 분류기 없는(기하 지표만) 셀.
- `experiments/run_real.py`, `experiments/configs/real.yaml`, `results/v0.2/real_datasets.csv`: 실데이터 실행기와 데이터셋 표(모델 학습 없음).
- `experiments/run_cost.py`: 비용 측정 실행기.
- `src/ats_smote/diagnose.py`: `diagnose()`.
- `analysis/stats.py`, `analysis/synthetic.py`, `analysis/figures.py`: 대비·구간·판정·보정, 표, 그림.
- `experiments/configs/main.yaml`, `docs/PREREGISTRATION.md`.
- 테스트: `tests/test_analysis.py`, `tests/test_real_and_diagnose.py`, `tests/test_runner.py` 보강.

실행한 명령과 결과

| 명령 | 결과 |
| --- | --- |
| `python -m experiments.dimension_study` | 선정 셀 18개 평균 정확도: gap 0.469, mle 0.382, variance 0.353 → `gap` 선정 |
| `python -m experiments.run_synthetic experiments/configs/pilot.yaml --jobs 8` | 12셀 × 10반복, 11,900행, 실패 0, 20.7분 |
| `python -m experiments.pilot_report results/v0.2/pilot` | 아래 |
| `python -m experiments.check_test_weighting` | 단일 팔 AP 평균 오차 +0.0007, P1 짝 차이 평균 오차 −0.0001, 짝 차이 SD 0.0060 → 0.0068 |
| `python -m experiments.run_real experiments/configs/real.yaml --list` | 27개 데이터셋 표 |
| `python -m pytest` | 269개 통과 |

파일럿에서 본 것(분산·시간·실패만)

- 대비별 짝 ΔAP의 표준편차: 셀에 따라 0.001–0.017. 대비별 최댓값은 P1 0.0099, P2 0.0147, P3 0.0121, P4 0.0125, P5 0.0092, P6 0.0096, P7 0.0169.
- 설계 공식으로 필요한 R: 모든 셀·대비에서 22 이하.
- (셀, 반복) 작업당 시간(작업자 8개 동시 실행 기준): 팔 48개 셀 87–99초, 팔 19개 셀 18초(n_min=10)–110초(n_min=160, D=100, IR=50).
- 작업자 8개를 동시에 돌리면 코어당 속도가 단독 실행의 약 60%로 떨어진다.

통과 조건 확인

- R과 팔 수를 확정했다: 주 중심점 R=60, 나머지 R=30. 팔은 계열 중심점 4개 셀에서 48개, 그 밖의 셀에서 18개.
- ROPE(±0.005), 기본 수용 규칙(A2), τ 규칙(`"auto"`)은 바꾸지 않았다.
- `docs/PREREGISTRATION.md`를 본실험 전에 커밋했다(아래 「사전 등록 커밋」).

## 4단계: 합성 본실험 (2026-11-30)

수정·추가 파일

- `results/v0.2/main/rows.csv.gz`(146,340행), `cells.csv`: 원자료.
- `results/v0.2/tables/*.csv`, `results/v0.2/figures/*.png`, `results/v0.2/TABLES.md`: 원자료에서 만든 표와 그림.
- `analysis/report.py`, `analysis/real.py`, `analysis/cost.py`, `analysis/tables_md.py`, `tests/test_report.py`.
- `src/ats_smote/diagnose.py`(`USAGE_RULE`), `src/ats_smote/__init__.py`(`diagnose`, `format_diagnosis` 공개), `examples/quickstart.py`.
- `experiments/classify_datasets.py`, `results/v0.2/real/meta_features.csv`, `results/v0.2/real/prior_classification.csv`.
- `docs/WHEN_TO_USE.md`(§1–§3), `docs/ALGORITHM.md`, `experiments/README.md`, `baselines/README.md`.

실행한 명령과 결과

| 명령 | 결과 |
| --- | --- |
| `python -m experiments.run_synthetic experiments/configs/main.yaml --jobs 8` | 86셀, 2,640작업, 146,340행, 실패 0, 작업 중단 0. Bayes AP 4.5분 + 본 작업 2시간 12분 |
| `python -m analysis.report synthetic` | 표 16개, 그림 7개 |
| `python -m analysis.tables_md` | `results/v0.2/TABLES.md` |
| `python -m experiments.run_real experiments/configs/real.yaml --meta` | 메타 특징 27행(모델 학습 없음) |
| `python -m experiments.classify_datasets` | 사전 분류: 모두 「이득 기대 안 함」 |
| `python -m pytest` | 279개 통과 |

원자료의 모든 행은 커밋 `f83c00d`(작업 트리 깨끗함)에서 만들어졌고 `preregistration_sha256`이 `c0164484…`이다.

주 가족(S1·S2 중심점, n=60, 수준 1−0.05/14의 BCa 구간)

| 대비 | S1 평균 [구간] | S1 판정 | S2 평균 [구간] | S2 판정 |
| --- | --- | --- | --- | --- |
| P1 G3·A2 − G0·A2 | +0.0020 [−0.0014, +0.0053] | 불확정 | −0.0004 [−0.0013, +0.0006] | 실질적 동등 |
| P2 G3·A2 − G2·A2 | −0.0008 [−0.0043, +0.0031] | 실질적 동등 | +0.0009 [−0.0002, +0.0022] | 실질적 동등 |
| P3 G2·A2 − G1·A2 | −0.0028 [−0.0056, −0.0001] | 불확정 | −0.0004 [−0.0013, +0.0003] | 실질적 동등 |
| P4 G3·A2 − G4·A2 | +0.0001 [−0.0044, +0.0045] | 실질적 동등 | +0.0047 [+0.0037, +0.0058] | 불확정 |
| P5 G3·A2 − G5·A2 | −0.0008 [−0.0045, +0.0027] | 실질적 동등 | +0.0005 [−0.0006, +0.0016] | 실질적 동등 |
| P6 G3·A2 − G3·A1 | −0.0011 [−0.0038, +0.0017] | 실질적 동등 | +0.0001 [−0.0006, +0.0008] | 실질적 동등 |
| P7 G3·A2 − 퍼짐을 맞춘 SMOTE | −0.0031 [−0.0067, +0.0006] | 불확정 | −0.0025 [−0.0036, −0.0013] | 실질적 동등 |

가설 판정(사전 등록 §2의 규칙)

- **H1 미지지.** P1은 S2에서 「실질적 동등」, S1에서 「불확정」이다. 「이득」인 중심점이 없다.
- **H2 기각(S1, S2 모두).** 예측 영역 7셀에 「이득」이 하나도 없다(S1: 실질적 동등 7, S2: 실질적 동등 6·불확정 1). 영역 지도 40셀 전체로도 「이득」 0, 「실질적 동등」 32, 「불확정」 8.
- **H2' 기각.** (σ⊥×곡률) 15셀 중 σ⊥>0인 12셀 모두에서 사영이 합성점을 참 다양체에서 더 멀게 했다(구간 전체가 0보다 큼). σ⊥=0인 3셀은 차이가 없다. 부호가 바뀌는 경계는 없다.
- **H3 기각.** S4, ρ_obs=0, n_min=40에서 침범률 차이(A2 − A1)는 +0.0012, 구간 [−0.0054, +0.0075]로 0을 포함한다. 구성상 셀을 뺀 나머지 15셀도 FDR q가 모두 0.918이다.
- **결과 유형.** A–D 어느 것도 해당하지 않는다(B는 수용 규칙의 「이득」이, C는 SMOTE 대비 「이득」이, D는 P1의 「손해」가 필요하다). 사전 등록대로 「혼합」으로 쓰고 수치를 그대로 보고한다. 보조 대비로는 수용 규칙(G3·A2 − G3·A0)이 S1에서 −0.0069 [−0.0092, −0.0043], SMOTE 대비(G3·A2 − G0·A0)가 S1 −0.0037, S2 −0.0048, S4 −0.0124(「손해」)였다.

통과 조건 확인

- 영역 지도(`results/v0.2/figures/phase_diagram_P1.png`)와 사용 규칙 초안(`docs/WHEN_TO_USE.md` §1–§3)을 만들었다.
- 사용 규칙과 사전 분류를 실데이터 실행 전에 커밋했다(「순서 증거」 표).

남은 위험(이 단계에서 드러난 것)

- S2·S4에서는 분류기의 AP(중심점 0.07–0.12)가 무작위 기준선(0.048)에 가깝다. 난이도를 베이즈 AP로 맞췄지만 실제 분류기는 그에 한참 못 미친다. S2의 r≥3 셀과 n_min이 작은 셀의 「실질적 동등」은 바닥 효과일 수 있다. S1은 AP 0.17–0.53으로 차이를 볼 수 있는 범위다.
- 차원 추정(`gap`)의 정확도가 영역 지도에서 0.3–0.7이다. "차원 적응"을 제대로 시험했다고 보기 어렵다.

## 5단계: 실데이터 (2026-11-30)

수정·추가 파일

- `results/v0.2/real/rows.csv.gz`(25,160행): 원자료.
- `results/v0.2/tables/real_*.csv`, `real_*.json`, `results/v0.2/figures/real_cd_diagram.png`, `real_p1_by_dataset.png`.
- `docs/WHEN_TO_USE.md` §4–§5, `results/v0.2/REPORT.md` §4.

실행한 명령과 결과

| 명령 | 결과 |
| --- | --- |
| `python -m experiments.run_real experiments/configs/real.yaml --jobs 8` | 26개 데이터셋, 분할 370개, 25,160행, 실패 0, 시간 초과 0, 66분 |
| `python -m analysis.report real` | 아래 |

원자료의 모든 행은 커밋 `74abfa2`(작업 트리 깨끗함)에서 만들어졌고 `preregistration_sha256`이 `c0164484…`이다. protein_homo는 사전 등록한 크기 규칙으로 돌리지 않았다. 나머지 26개는 모든 팔·분류기·분할이 성공해 전부 검정에 들어갔다.

결과(사전 등록 §7의 분석)

- **주 검정 P1**: 데이터셋별 ΔAP_norm 평균 +0.0012, 95% BCa 구간 [−0.0007, +0.0033] → 「실질적 동등」. Wilcoxon p = 0.227. 베이즈 부호순위: 기준 우세 0.000, ROPE 0.999, 팔 우세 0.001.
- P7: −0.0003 [−0.0044, +0.0027] → 「실질적 동등」. G3·A2 − SMOTE: −0.0013 [−0.0051, +0.0019] → 「불확정」. G3·A2 − 무보정: −0.0253 [−0.0433, −0.0132] → 「손해」.
- **사전 예측 적중률 22/26 = 84.6%.** 모두 「이득 기대 안 함」으로 분류했고 P1 > +0.005인 데이터셋이 4개(car_eval_4, arrhythmia, ozone_level, us_crime)였다. 한 그룹이 비어 그룹 간 차이는 계산하지 않았다.
- Friedman p = 6.2×10⁻⁷, Nemenyi 임계차 3.58. 평균 순위는 무보정 3.62, Geometric SMOTE 5.38, SMOTE 5.73, G3·A2 6.58, …, SMOTE-ENN 9.92.
- Spearman(P1, 훈련 소수 수) = −0.54(p = 0.004). 기술 통계다.

남은 위험(이 단계에서 드러난 것)

- 사용 규칙이 조건 없는 규칙이라 적중률이 "이득이 드물다"는 것 이상을 말하지 못한다.
- 이 모음에서는 모든 오버샘플링이 무보정보다 AP_norm이 낮았다(SMOTE − 무보정 −0.0240). 합성 벤치마크에서는 반대였다. 합성 벤치마크가 실데이터의 이 성질을 재현하지 못한다는 뜻이다.

## 6단계: 비용 (2026-11-30)

수정·추가 파일

- `results/v0.2/cost/runs.csv`(호출별), `summary.csv`(중앙값), `slopes.csv`.
- `results/v0.2/tables/cost_summary.csv`, `cost_slopes.csv`, `cost_stage_breakdown.csv`, `cost_h4.json`.
- `results/v0.2/figures/cost_scaling.png`, `cost_dimension.png`, `cost_performance.png`.
- `analysis/cost.py`(공통 구간 기울기), `analysis/figures.py`, `analysis/report.py`, `tests/test_report.py`.
- `results/v0.2/REPORT.md` §5, `README.md`.

실행한 명령과 결과

| 명령 | 결과 |
| --- | --- |
| `python -m experiments.run_cost` (다른 작업 없이, 단일 스레드) | 측정 125건 중 123건 완료, 2건 시간 초과(10⁶행의 G3·A2와 kd-tree 강제). 1시간 36분 |
| `python -m analysis.report cost` | 표 4개, 그림 3개 |
| `python -m analysis.tables_md` | `results/v0.2/TABLES.md` 22개 절 |

H4 판정(사전 등록 §8의 세 조건, 특징 16개, IR=20)

| 조건 | S1 | 가우시안 두 덩어리 | 판정 |
| --- | --- | --- | --- |
| n=10⁵에서 v0.1보다 10배 이상 빠르다 | 11.1배(9.15초 대 101.3초) | 30.2배(10.1초 대 306.6초) | 충족 |
| n=10⁵에서 SMOTE의 10배 이내다 | 124배(SMOTE 0.074초) | 134배 | 미달 |
| log–log 기울기 차 ≤ 0.2 (10³–10⁵) | 1.44 대 0.98, 차 0.46 | 1.42 대 0.98, 차 0.44 | 미달 |

- 시간의 87%(10만 행에서 9.14초 중 7.94초)가 수용 검사다. 규칙을 끈 G3·A0는 0.177초로 SMOTE의 2.4배이고 기울기는 0.96이다.
- 10⁶행(S1): SMOTE 5.39초, G3·A0 6.54초, Simplicial SMOTE (재구현) 15.0초. 기본값은 600초 상한을 넘었다.
- 특징 수(n=10⁴): kd-tree는 8개까지 brute force보다 빠르고(0.075초 대 0.128초) 16개부터 느리다(0.394초 대 0.137초, 128개에서 12.2초 대 0.44초). D10의 전환 기준(12개)과 맞는다.
- 메모리(10만 행, 최대 RSS 증가): SMOTE 77MB, v0.2 90MB, v0.1 126MB.

통과 조건 확인

- 비용 표·그림과 판정을 보고서 §5에 넣었다. 미달한 두 조건을 그대로 적었고 "SMOTE보다 빠르다"는 주장은 하지 않는다.

남은 위험(이 단계에서 드러난 것)

- v0.1과 SMOTE-ENN의 10만 행 값은 1회 측정이다(D29). 10⁶행은 S1 데이터에서 다섯 방법만 쟀다.
- 한 컴퓨터, 단일 스레드 측정이다. 다른 컴퓨터에서의 배수는 다를 수 있다.

## 7단계: 정리 (2026-11-30)

수정·추가 파일

- `README.md`(v0.2로 다시 씀: 결과 요약, 새 API 표, 인자 대응은 `CHANGELOG.md`), `results/v0.2/REPORT.md`, `docs/VALIDATION.md`(v0.2 절), `MANIFEST.in`.
- `CHANGELOG.md`, `CITATION.cff`, `pyproject.toml`(0.2.0), `docs/ALGORITHM.md`, `docs/WHEN_TO_USE.md`는 앞 단계에서 커밋했다.

실행한 명령과 결과(CI 워크플로의 단계와 같다)

| 명령 | 실험 환경(선택 의존성 전부) | 새 가상환경 `.[dev,experiments]`, Python 3.10.12 | 같은 조건, Python 3.12.13 |
| --- | --- | --- | --- |
| `python -m pytest --cov=ats_smote --cov-report=term-missing` | 279개 통과, 커버리지 98% | 273개 통과, 6개 건너뜀 | 273개 통과, 6개 건너뜀 |
| `ruff check .` | 통과 | 통과 | 통과 |
| `python examples/quickstart.py` | 종료 코드 0 | 종료 코드 0 | 종료 코드 0 |
| `python -m build` | sdist·wheel 생성 | 실행 안 함 | 실행 안 함 |
| `python -m twine check dist/*` | 둘 다 통과 | 실행 안 함 | 실행 안 함 |

- 건너뛴 6개는 `comparators` 선택 의존성이 필요한 테스트다. CI 워크플로는 이 의존성을 설치하지 않는다.
- `python -m analysis.report all`과 `python -m analysis.tables_md`를 커밋된 원자료로 다시 돌렸다. 베이즈 부호순위 확률 열(파일 3개)을 뺀 모든 표와 그림이 바이트 단위로 같았다(D35).
- wheel을 별도 가상환경에 설치해 site-packages에서 불러와 `fit_resample`이 도는 것을 확인했다.
- 빌드 산출물은 저장소 밖(세션 임시 폴더)에 만들었다. `dist/`에는 v0.1 산출물이 그대로 있고 git이 무시한다.
- 이 시점에는 원격 CI가 v0.2 코드로 돌지 않았다(푸시하지 않았으므로). Python 3.11과 3.13은 로컬에서 확인하지 않았다. 푸시 뒤의 결과는 아래 「푸시와 원격 CI」에 있다.

통과 조건 확인

- 테스트·린트·예제·빌드가 모두 통과했다. 로컬 주석 태그 `v0.2.0`을 만들었다. 푸시, 태그 푸시, 릴리스 생성은 하지 않았다.

## 푸시와 원격 CI (2026-11-30)

7단계를 마친 뒤 사용자가 푸시를 요청했다.

| 시각(KST) | 한 일 | 결과 |
| --- | --- | --- |
| 22:36 | `git push origin main` (`32de9e5..82bcfdd`, 15커밋) | CI 실행 [46430114830](https://github.com/hublemon/adaptive-tangent-space-smote/actions/runs/46430114830) 성공 |
| 22:39 | `git push origin v0.2.0` (CI 통과를 확인한 뒤) | CI 실행 [46430537188](https://github.com/hublemon/adaptive-tangent-space-smote/actions/runs/46430537188) 성공 |

- 두 실행 모두 Python 3.10, 3.11, 3.12, 3.13 네 작업이 성공했다. 작업마다 pytest 273개 통과·6개 건너뜀, 커버리지 98%, `ruff check` 통과, quickstart 종료 코드 0, `twine check` 통과였다.
- 이 컴퓨터에 저장된 HTTPS 자격 증명으로는 푸시가 403으로 거부되어, `gh` CLI에 로그인된 `hublemon` 계정을 두 푸시 명령에만 썼다. git 설정은 바꾸지 않았고 훅은 그대로 돌았다.
- 이 기록을 추가한 커밋은 태그 뒤에 온다. 태그 `v0.2.0`은 그대로 `82bcfdd`를 가리킨다. GitHub 릴리스는 만들지 않았다.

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
| D10 | kd-tree → brute force 전환 기준을 특징 12개로 설정(`_neighbor_search`로 변경 가능) | 예비 측정에서 d=12일 때 kd-tree가 최대 3배 느렸고 brute force는 최대 1.2배 느렸다. 두 방식의 출력은 같다. 6단계 측정으로 확인했다: n=10⁴에서 kd-tree는 특징 8개까지 빠르고 16개부터 느리다 |
| D11 | 같은 시드의 출력이 `batch_size`와 `n_jobs`에 의존하지 않도록 라운드마다 난수를 한 번에 뽑음 | 재현성. 추가 메모리는 O(남은 행 × k)로 d와 무관하다 |
| D12 | `mle` 추정기는 Levina–Bickel 국소 추정치의 역수를 이웃에서 평균한 뒤 반올림 | 점별 추정이 이웃 8개로는 너무 흔들린다(MacKay–Ghahramani 보정) |
| D13 | S2를 초구면 S^r(반지름 1)로, 곡률 수준은 넓이 1인 구면 캡(R = 2, 1, 0.5)으로 구현. 토러스·Swiss roll은 만들지 않음 | 난이도 보정과 베이즈 후회에 베이즈 사후확률이 필요하다. 초구면은 모든 r에서 닫힌 식이 있고(r=5 격자 포함), 캡은 패치 크기를 고정한 채 곡률만 바꿀 수 있다(전체 구는 반지름을 바꿔도 표본 간격/반지름 비가 같아 곡률이 독립적으로 변하지 않는다). 캡의 밀도는 닫힌 식이 없어 조밀한 표본의 커널 합으로 계산한다 |
| D14 | 다수 클래스 구성: S1은 평행 패치 80% + 배경 20%, S2는 안팎 동심 구면 50%씩, S3은 평행 패치 60% + 틈 20% + 배경 20%, S4는 내부 공 50% + 바깥 구면 50%. 배경은 침범률 계산의 다수 지지에서 제외 | 설계가 비율을 정하지 않았다. 배경은 공간을 채우므로 포함하면 모든 점이 침범이 된다. S2는 곡률로 생기는 안쪽 이탈이 드러나도록 양쪽에 다수를 둔다 |
| D15 | 베이즈 AP는 셀마다 한 번, 양성 5,000개 표본으로 추정한 상수 | 반복마다 다시 계산하면 캡·공 계열에서 느리고, 후회는 셀 단위 기준값이면 충분하다 |
| D16 | Simplicial SMOTE (재구현): kNN 그래프는 합집합 대칭화, p는 simplex 차원, 기본값 k=5·p=3, 클릭은 Bron–Kerbosch | 논문이 대칭화 규칙·기본값·클릭 알고리즘을 밝히지 않았고 p의 뜻이 절마다 다르다. 저자 저장소는 비어 있다 |
| D17 | 퍼짐 척도 = 합성점에서 가장 가까운 훈련 소수 점까지 평균 거리 / 훈련 소수의 5-NN 평균 거리 | 외부 비교군은 기준점을 알려 주지 않는다. 기준점을 아는 ATS 계열은 기준점 기준 값(`spread_anchor`)도 함께 기록한다 |
| D18 | 합성 실험에서도 표준화를 훈련 표본에 맞춘 뒤 샘플러를 적용. 참 분포 지표는 역변환한 좌표에서 계산 | 실데이터 프로토콜·실제 사용 방식과 같게 한다(v0.1과 같은 방식) |
| D19 | 원자료는 `rows.csv.gz`로 저장. (셀, 반복) 단위 중간 파일은 `results/v0.2/_work/`에 두고 커밋하지 않음 | 약 24만 행 × 90열의 CSV는 저장소에 넣기에 크다 |
| D20 | `class_weight` 팔은 kNN에서 돌리지 않음 | kNN에는 클래스 가중치가 없다 |
| D21 | 기본 차원 추정기를 `gap`으로 변경. 첫 실행 뒤 `gap` 정의의 결함(특징 수 m ≤ max_dim이면 스펙트럼의 끝을 무한대 간격으로 보아 항상 m을 고름)을 고치고 같은 규칙으로 다시 실행 | 설계가 정확도로 고르라고 정했다. 선정 규칙은 실행 전에 모듈에 적어 두었다. 결함은 D=10인 선정 셀에 영향이 없어 수정 전후의 선정 점수가 같다(첫 실행 출력은 `dimension_study/first_run`에 보존). 중심 잡음 수준에서는 세 추정기 모두 정확도가 낮다는 점을 보고서에 적어야 한다 |
| D22 | 합성 테스트 표본을 양성 2,000개 + 양성당 음성 5개로 뽑고 음성에 IR/5 가중치 | 예측이 분류기 시간의 절반 이상이었다. 가중 추정량은 편향이 없고 짝 차이의 SD가 14% 늘어난다(검증) |
| D23 | 주 중심점(S1, S2) R=60, 나머지 R=30 | 파일럿 SD로 설계 공식의 필요 R ≤ 22(가중 뒤 ≤ 29). 주 가족은 보정 구간으로 ROPE 판정을 하므로 반폭 0.005 이하가 되도록 60 |
| D24 | 팔 48개 전체는 계열 중심점 4개 셀(S1, S2, S3, S4)에서만, 나머지 스위프·격자 셀은 격자용 18개 | 설계 그대로는 약 15시간이다. 주 가족과 영역 지도, P1·P7은 그대로 유지된다 |
| D25 | (ρ_obs×n_min)과 (σ⊥×곡률) 격자는 분류기 없이 기하 지표만 | H3(침범률)과 H2'(다양체 거리)의 측정치는 분류기가 필요 없다. 설계의 축소 순서 첫 항목 |
| D26 | 실데이터: 크기(c = 훈련 행 × 특징)에 따라 5-fold × 4/2/1회, protein_homo 제외, 임계값 튜닝용 안쪽 CV 생략 | 크기로 추정한 계산량이 약 60 CPU시간이었다. 규칙은 크기만으로 정했고 실데이터 모델은 등록 전에 학습하지 않았다 |
| D27 | 파일럿 요약은 표준편차·시간·실패만 계산 | 파일럿 성능으로 기본값을 고르지 않기 위해서다. 스모크 실행(2반복, 보정 전 δ)에서 팔별 AP 평균이 화면에 한 번 출력된 사실은 사전 등록 문서에 적었다 |
| D28 | 사용 규칙 = "이득이 기대되는 데이터셋 없음"(조건 없는 규칙), 26개 데이터셋 모두 「이득 기대 안 함」 | 사전 등록 §7: 영역 지도에 「이득」인 셀이 없으면 이렇게 하기로 정했다 |
| D29 | 비용 측정에서 워밍업 호출이 60초를 넘으면 이후 1회만 잰다(`calls` 열에 기록). 10⁶행은 S1 데이터와 일부 방법만 잰다 | 느린 방법(v0.1, LoRAS, SMOTE-ENN)이 10분 상한 근처에서 3–5회 반복하면 측정에만 수 시간이 걸린다. 사전 등록 §8의 반복 수에서 벗어난 점이므로 기록한다 |
| D30 | 최대 RSS는 데이터 적재와 모듈 import 뒤에 커널의 최대값 카운터를 초기화하고 잰다 | 프로세스 시작부터의 최대값은 데이터 생성 때의 임시 배열을 포함해 샘플러의 메모리를 가린다 |
| D31 | 실데이터 실행을 시작 50초 만에 한 번 중단하고, 저장된 행을 지운 뒤 다시 시작 | 커밋하지 않은 README 초안 때문에 행에 `git_dirty=True`가 찍혔다. 초안을 저장소 밖으로 옮겨 작업 트리를 깨끗하게 한 뒤 커밋 `74abfa2`에서 다시 돌렸다. 코드·설정·시드는 같으므로 결과에는 영향이 없다. 중단한 실행의 결과는 보지 않았다 |

| D32 | H4의 기울기 비교는 두 방법이 모두 끝난 규모(10³–10⁵)에서만 한다 | SMOTE는 10⁶행까지 끝났고 기본값은 10⁶행에서 시간 초과였다. 구간이 다르면 기울기를 비교할 수 없다(SMOTE의 10³–10⁶ 기울기는 1.27, 10³–10⁵는 0.98). 전체 구간 기울기도 `cost_slopes.csv`에 함께 둔다 |
| D33 | `MANIFEST.in`에 `exclude docs/FABLE_PROMPT.md` 추가 | 추적하지 않는 작업 지시 파일이 로컬에서 만든 sdist에 들어가지 않게 한다 |
| D34 | 비용–성능 그림은 G0·A0, G3·A0, G0·A2, G3·A2와 비교군에만 이름표를 붙임 | 팔 48개에 모두 붙이면 읽을 수 없다. 점은 모두 그린다 |
| D35 | 베이즈 부호순위 확률이 재실행마다 0.001 안팎 달라지는 것을 고치지 않고 문서에 적음 | `analysis/stats.py`는 사전 등록에 SHA-256으로 고정돼 있다. 이 함수는 전역 난수 시드를 고정하지만 `baycomp`는 자체 표집기를 써서 시드가 전달되지 않는다. 7단계에서 표·그림을 원자료로 다시 만들어 이 세 열만 다른 것을 확인했다. 판정에는 쓰지 않는 보조 통계이고, 커밋된 값은 처음 분석 실행의 값이다 |

## 남은 위험

- 설계 문서의 시제작 수치(예: 희소 원환 침범률 약 0.49)는 numpy 2.5 / scikit-learn 1.9 / scipy 1.18 환경에서 나왔다. 이 컴퓨터는 버전이 달라 수치가 조금 다르다(1단계 게이트 실측 0.503).
- S2·S4의 「실질적 동등」은 바닥 효과일 수 있고, 차원 추정 정확도가 0.3–0.7이라 "차원 적응"을 제대로 시험했다고 보기 어렵다(4단계).
- 사용 규칙이 조건 없는 규칙이라 적중률(22/26)은 "이득이 드물다"는 것 이상을 말하지 못한다(5단계).
- 비용은 한 컴퓨터의 단일 스레드 측정이고, 가장 느린 두 방법의 10만 행 값은 1회 측정이다(6단계).
- 원격 CI는 `82bcfdd`에서 통과했다. Python 3.11과 3.13은 원격에서만 확인했고, `comparators` 의존성이 필요한 테스트 6개는 원격에서 돌지 않는다.
- `docs/FABLE_PROMPT.md`는 추적하지 않는 파일로 남아 있다. 커밋 여부는 사용자가 정한다.
