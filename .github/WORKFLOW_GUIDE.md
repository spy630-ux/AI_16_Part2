# GitHub 협업 및 자동화

PR 작성 양식과 GitHub Actions 워크플로를 관리합니다.

| 파일 | 역할 |
|---|---|
| [pull_request_template.md](pull_request_template.md) | PR 유형, 변경 목적, 검증 및 실험 정보 작성 양식 |
| [Android 빌드 설정](https://github.com/spy630-ux/AI_16_Part2/blob/feat/android-app/.github/workflows/android.yml) | 별도 앱 개발 브랜치에 보존된 APK 빌드 설정 |

현재 모델 개발 브랜치에는 Android APK 워크플로를 두지 않습니다. 앱 개발 및 빌드는 `feat/android-app` 브랜치에서 관리합니다. 이 폴더에는 실험 데이터·가중치·개인 인증정보를 저장하지 않습니다.

브랜치, 커밋, 리뷰 및 병합 규칙은 [CONTRIBUTING.md](../CONTRIBUTING.md)를 참고합니다.
