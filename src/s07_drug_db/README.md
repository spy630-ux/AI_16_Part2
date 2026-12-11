# 의약품 사전 (drug_dict.sqlite)

식약처 공공데이터로 만든 모바일용 의약품 사전입니다. 현재 국내에서 유통 중인 의약품 28,289종이 들어 있습니다.

- 결과물: `assets/01_drug_db/drug_dict.sqlite.gz`(압축 19MB, 압축을 풀면 83MB)
- 샘플: [SAMPLE.md](SAMPLE.md) (타이레놀정500, 스포라녹스캡슐, 위고비프리필드펜)

## 포함 기준
- 허가 상태가 `정상`인 품목만 넣었습니다. 취소, 취하, 유효기간만료, 폐업 품목은 제외했습니다.
- 수출용 품목은 제외했습니다.
- 주사제는 환자가 직접 놓는 자가주사제만 넣었습니다(229종). 인슐린, GLP-1 펜, 아달리무맙 펜, 성장호르몬 등입니다.
- 병원 전용 주사제, 수액, 투석액, 조영제, 의료용 가스, 혈액제제는 제외했습니다.
- 구성: 전문의약품 20,701종, 일반의약품 7,588종

## 출처 / 라이선스
공공데이터포털에서 받은 식품의약품안전처 데이터 3종입니다.
- 의약품 제품 허가정보: https://www.data.go.kr/data/15095677/openapi.do
- 의약품개요정보(e약은요): https://www.data.go.kr/data/15075057/openapi.do
- 의약품안전사용서비스(DUR)품목정보: https://www.data.go.kr/data/15059486/openapi.do

공공누리 제2유형(출처표시, 상업적 이용금지)이므로 앱 화면에 출처를 표시해야 합니다.

## 테이블
| 테이블 | 내용 |
|--|--|
| `drugs` | 품목 1행. 긴 설명문은 `*_id` 컬럼으로 `texts`를 참조합니다 |
| `texts` | 중복을 제거한 설명문 본문. 복제약끼리 같은 문장이 많아 320MB에서 83MB로 줄었습니다 |
| `drugs_view` | `drugs`와 `texts`를 조인한 뷰. 조회할 때는 이것을 쓰면 됩니다 |
| `dur` | 품목별 DUR 주의 항목: 임부금기, 특정연령대금기, 노인주의, 용량주의, 투여기간주의, 효능군중복, 분할주의 |
| `item_ingr` | 품목과 DUR 성분코드의 연결 |
| `ddi` | 병용금기 성분 조합과 그 사유 (원본 79만 건을 성분 단위로 정리) |
| `meta` | 출처와 빌드 통계 |

`drugs_view` 주요 컬럼:
- 기본 정보: `item_seq`, `name`, `company`, `otc`, `drug_class`, `ingredients`, `form`, `self_injectable`, `chart`(성상)
- 허가 문서: `efficacy`, `dosage`, `side_effects`, `contraindications`, `cautions`, `warnings`, `interactions`, `pregnancy`, `child`, `elderly`, `overdose`, `general`, `storage`, `valid_term`
- 쉬운 설명(e약은요): `easy_efficacy`, `easy_usage`, `easy_warning`, `easy_precaution`, `easy_interaction`, `easy_side_effects`, `easy_storage`
- 코드와 이미지: `image_url`, `edi_code`, `atc_code`

### 조회 예시
```sql
-- 품목 상세
SELECT * FROM drugs_view WHERE item_seq = '200003092';
-- 병용금기 (같이 먹으면 안 되는 성분 + 사유)
SELECT DISTINCT x.mix_ingr_name, x.reason
FROM item_ingr i JOIN ddi x ON x.ingr_code = i.ingr_code
WHERE i.item_seq = ?;
-- DUR 주의
SELECT type, ingredient, content FROM dur WHERE item_seq = ?;
```

## 다시 만들기
```bash
pip install requests ijson
set DATA_GO_KR_KEY=<공공데이터포털 일반 인증키(Decoding)>
python src/s07_drug_db/fetch_mfds.py data/raw      # API 수집 (약 1시간, 원본 약 3GB)
python src/s07_drug_db/slim.py data/raw            # 상세 원문에서 정상 품목만 추출
python src/s07_drug_db/build_drug_db.py data/raw assets/01_drug_db/drug_dict.sqlite
```
- `classify.py`: 주사제, 자가주사제, 병원 전용 품목을 분류하는 규칙입니다.
- `build_drug_db.py`: XML 문서 정제, 주의사항 항목 분류, 길이 요약, 중복 제거, DUR 병합을 합니다.

## 참고: 모델 학습 56종 중 현재 유통 목록에 없는 7종
| item_seq | 제품명 | 상태 |
|--|--|--|
| 200300416 | 다보타민큐정 | 취하 (2026-02-09) |
| 200902214 | 큐시드정 | 유효기간만료 (2025-07-01) |
| 199201807 | 뉴로메드정 | 허가 목록에 없음 |
| 200202194 | 리렉스펜정 | 허가 목록에 없음 |
| 200500251 | 가바토파정 | 허가 목록에 없음 |
| 200611524 | 마도파정 | 허가 목록에 없음 |
| 201006967 | 울트라셋이알서방정 | 허가 목록에 없음. 새 품목번호 202201173으로 재등록됨 |

이 7종은 기존 `assets/01_drug_db/drug_full_dictionary.json`의 정보를 그대로 쓰고, 앱에서 "현재 유통 안 됨"으로 표시하는 방식을 권장합니다.
