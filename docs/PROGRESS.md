# ATS-SMOTE v0.2 진행 기록

설계 기준: `docs/DESIGN_v0.2.md` (읽기 전용). 세션이 끊기면 이 파일을 읽고 "현재 상태"부터 이어서 진행한다.

## 현재 상태

- 0단계(시작 전 점검) 통과. 1단계(생성기 수정과 동결) 진행 중.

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

## 결정 기록

| # | 결정 | 이유 |
| --- | --- | --- |
| D1 | 로컬 `main`을 `1632b67` → `32de9e5`로 fast-forward | 원격에 GitHub 웹에서 만든 커밋 1개(`.github/workflows/ci.yml` 추가)가 더 있었다. 설계 문서가 `32de9e5` 기준이고, 맞추지 않으면 마지막 푸시가 거절된다. 히스토리 재작성은 아니다 |
| D2 | 새 가상환경을 만들지 않고 기존 `.venv`(Python 3.10.12)를 사용 | v0.1 재현 환경과 같고 필요한 패키지가 모두 설치된다 |
| D3 | `pyproject.toml`의 상한(`scikit-learn<1.8`, `imbalanced-learn<0.15`)을 바꾸지 않음 | 설치 버전(1.7.2, 0.14.0)이 상한 안이라 충돌이 없다. scikit-learn 1.8 이상은 Python 3.10을 지원하지 않는다 |
| D4 | smote-variants를 `--no-deps`로 설치하고 metric-learn·seaborn만 추가 | 선언된 의존성(tensorflow, keras, mkl 등 30개, 약 3GB)은 세 비교군이 불러오지 않는다. 임시 가상환경에 전체 의존성을 설치해 `tensorflow`가 import되지 않음을 확인한 뒤 결정했다. mkl·intel-openmp를 넣지 않아 시간 측정 환경도 단순해진다 |

## 남은 위험

- 설계 문서의 시제작 수치(예: 희소 원환 침범률 약 0.49)는 numpy 2.5 / scikit-learn 1.9 / scipy 1.18 환경에서 나왔다. 이 컴퓨터는 버전이 달라 난수 흐름과 수치가 조금 다를 수 있다.
- 메모리 15GB에서 작업자 8개를 쓰면 큰 실데이터(protein_homo, 약 14.6만 행)와 비용 측정 n=10⁶에서 메모리가 모자랄 수 있다. 해당 단계에서 작업자 수를 줄여야 할 수 있다.
- 원격의 CI 워크플로는 `python examples/quickstart.py`를 실행한다. v0.2에서 API가 바뀌므로 7단계 전에 이 예제를 새 API로 고쳐야 한다.
- `docs/FABLE_PROMPT.md`는 추적하지 않는 파일로 남아 있다. 커밋 여부는 사용자가 정한다.
