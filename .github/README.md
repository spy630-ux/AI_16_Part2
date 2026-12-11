# GitHub 협업 및 자동화

PR 작성 양식과 GitHub Actions 워크플로를 관리합니다.

| 파일 | 역할 |
|---|---|
| [pull_request_template.md](pull_request_template.md) | PR 유형, 변경 목적, 검증 및 실험 정보 작성 양식 |
| [workflows/android.yml](workflows/android.yml) | Android Debug APK 빌드 및 산출물 등록 |

Android 워크플로는 `main` Push와 PR에서 지정된 Android 경로가 변경되거나 수동 실행될 때 동작합니다. 이 폴더에는 실험 데이터·가중치·개인 인증정보를 저장하지 않습니다.

브랜치, 커밋, 리뷰 및 병합 규칙은 [CONTRIBUTING.md](../CONTRIBUTING.md)를 참고합니다.
