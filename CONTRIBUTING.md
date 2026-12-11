# 팀 협업 규칙 (제안)

이 문서는 기존 README의 협업 원칙을 구체화한 초안입니다. 팀 합의 및 PR 병합 이후 적용합니다.

## 작업 흐름

1. 작업 시작 전 `git fetch origin`으로 원격 상태를 확인합니다.
2. 깨끗한 작업 트리에서 `git switch main`, `git pull --ff-only origin main` 후 새 브랜치를 만듭니다.
3. 변경 범위만 명시적으로 stage하고 `git diff --cached`를 확인합니다.
4. 브랜치를 push하고 Draft PR을 만듭니다. 검증·리뷰 준비 후 Ready for review로 전환합니다.
5. 다른 팀원 1명 이상이 검토하고 병합합니다. main 직접 push 및 공유 브랜치 강제 push는 하지 않습니다.

## 이름

브랜치: `<영역>/<작업명>` (영어 소문자, kebab-case)

| 영역 | 예시 |
|---|---|
| data | data/data-v3-aug150 |
| model | model/ssdlite-baseline |
| exp | exp/compare-imgsz |
| infer | infer/ensemble-nms |
| docs | docs/readme-redesign |
| refactor | refactor/source-structure |
| fix | fix/label-mapping |

기존 브랜치 이름을 강제로 변경하지 않습니다. 새 브랜치는 위 규칙을 적용하고, 진행 중인 브랜치는 작업 완료 후 정리합니다.

커밋: `type(scope): 변경 목적` (설명은 한국어 또는 영어, 한 가지 목적씩)
- `feat(data): add synthetic augmentation pipeline`
- `fix(eval): 클래스 매핑 오류 수정`
- `exp(yolo): compare image sizes`
- `docs(readme): clarify dataset versions`
- `refactor(src): separate model modules`
- `test(eval): add regression checks`
- `chore(repo): update ignore rules`

커밋 제목은 한 줄의 변경 목적을 중심으로 작성합니다. 실험 ID는 포함할 수 있지만, 점수·학습 세부 조건·담당자 등은 커밋 본문 또는 실험 기록에 남깁니다.

허용 type: feat, fix, exp, docs, refactor, test, chore, submit. GitHub 자동 생성 merge commit 및 이미 공유된 기록은 그대로 둡니다.

Python 파일·함수: snake_case, 클래스: PascalCase, 상수: UPPER_SNAKE_CASE. 파일명에 공백, 괄호, '+', '최종본', 개인 이름 대신 역할과 기능을 사용합니다. 기존 경로를 변경할 때는 이전→새 경로 표, 참조 수정, 실행 검증 및 팀원 공지가 필요합니다.
실행 단계 폴더는 `sNN_기능명` 형식(Python import 가능)을 사용합니다. [소스 구조](src/README.md)를 참고합니다.
실험 ID: EXP-xxx, 데이터 버전: DATA-Vx 또는 명시된 변형명. 기존 ID/태그는 유지합니다.

## 검증과 데이터

- 원본 이미지, 체크포인트, ZIP, 가상환경, 개인 인증정보는 Git에 올리지 않습니다. Drive에 두고 버전·경로·해시·검수 상태를 기록합니다.
- 표준 실험 비교는 기존 실제 val 34장 기준이며 합성 val 결과는 별도 기록합니다.
- [DATA-V3-AUG150 데이터 카드](datasets/DATA-V3-AUG150/README.md)에 등록된 합성 데이터는 실제 데이터와 구분하며, 패키지 등록은 학습 사용 승인과 다릅니다. 검수 및 대회 규정 확인 상태를 명시합니다.
- 제출·실험은 [실험 기록](experiments/log.csv) 및 [실험 규칙](experiments/README.md)에 연결합니다.
- 실패·중단된 실험도 결과/원인/다음 조치를 기록합니다.
- 소스 이동 시 import, subprocess, 노트북, 문서, Android, 가중치 로딩 경로 확인 및 실행/평가 회귀 검증이 필요합니다. 이전 경로를 없애는 경우 영향 범위와 변경된 실행 명령을 PR에 명시합니다.

## 추가 문서

- [저장소 구조 개선안](docs/repository-structure.md)
- [PR 템플릿](.github/pull_request_template.md)
