# 매뉴얼 기반 상담 지원 MVP

첨부 매뉴얼의 내용은 오래된 연구 자료입니다. **의료 전문가 검증 전 실제 응급상황에 사용하지 마세요.** 출동 결정과 응급처치 지도를 수행하는 상담원의 검토가 필요합니다.

현재 `.env`와 `.env.example`은 로컬 Ollama의 `qwen3.5:4b`를 사용합니다. `LLM_PRIVACY_MODE=local_only`로 외부 전송을 차단하며, 같은 기기의 모델에 요약할 신고 발화나 규칙으로 해석하지 못한 질문·답변을 전달합니다. 실행 방법은 [백엔드 README](../README.md#실행)를 참고하세요.

## 설치와 실행

Python 3.10 이상과 프로젝트 가상환경을 사용합니다.

```powershell
cd C:\Users\lemon\Desktop\emergency_backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
```

기존 `.env`가 있으면 그 파일에 RAG 설정을 추가하세요. API 키는 백엔드 `.env`의 `GEMINI_API_KEY` 또는 `RAG_LLM_API_KEY`에 입력합니다.

임베딩 모델을 처음 한 번 내려받습니다. 이후 인덱싱과 앱은 로컬 파일만 읽습니다.

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', local_dir='models/rag_embedding', allow_patterns=['*.json','model.safetensors','sentencepiece.bpe.model','1_Pooling/*'])"
.\.venv\Scripts\python.exe index_manuals.py --manual "C:\Users\lemon\Desktop\119구급상황관리센터 상담 매뉴얼.pdf" --sop "C:\Users\lemon\Desktop\재난현장 표준작전절차 SOP 501.pdf"
.\run.ps1
```

PDF 추출만 검토하려면 인덱싱 명령에 `--extract-only`를 붙입니다. 완료된 인덱스만 `current.json`으로 공개합니다. 인덱싱 중 오류가 나면 기존 공개 버전을 계속 사용할 수 있습니다. PDF·임베딩·규칙을 갱신한 후 다시 인덱싱하고 서버를 재시작하세요.

프런트엔드는 `emergency_frontend`에서 `npm install`, `npm run dev`로 실행합니다. 텍스트로 시험하려면 아래의 `POST /api/v1/rag/recommend`에 화자별 대화를 보냅니다. 파일·실시간 녹음은 전사에 같은 RAG 경로를 적용합니다. 화면과 다운로드에는 상담 조언과 예시 질문을 표시합니다. 질문의 출처 정보는 백엔드에서 관리합니다.

## 환경변수

| 변수 | 기본값 | 용도 |
| --- | --- | --- |
| `RAG_ENABLED` | 코드 기본 false, 예시 환경 true | 기존 음성 처리 경로에 RAG 연결 |
| `RAG_DATA_DIR` | `data/rag` | 버전별 원문·JSON·Chroma 위치 |
| `RAG_EMBEDDING_MODEL` | `models/rag_embedding` | 인덱싱과 검색에 같은 모델 사용 |
| `RAG_LLM_PROVIDER` | 코드 `gemini`, 예시·현재 `openai_compatible` | `gemini`, `openai_compatible`, `disabled` |
| `RAG_LLM_MODEL` | 예시·현재 `qwen3.5:4b` | 호환 API에 등록된 모델 이름 |
| `RAG_LLM_API_KEY` | 비어 있음 | Gemini에서는 `GEMINI_API_KEY` 사용 가능 |
| `RAG_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | 호환 모델 API의 기본 URL |
| `RAG_LLM_REASONING_EFFORT` | 예시·현재 `none` | Ollama에 별도의 추론 텍스트 생성을 끄도록 요청 |
| `RAG_LLM_COMPACT_REQUEST` | 예시·현재 `true` | 로컬 호환 API의 실시간 분석에 기존 분리 작업 모드 적용 |
| `RAG_LLM_TIMEOUT_SECONDS` | 코드 20, 예시·현재 95 | 로컬 모델 초기 로딩과 생성을 포함한 요청 시간 예산 |
| `RAG_LLM_ATTEMPT_TIMEOUT_SECONDS` | 10 | 모델 한 번의 앱 대기시간 |
| `RAG_LLM_MAX_RETRIES` | 예시·현재 0 | Gemini 모델 목록을 다시 시도할 최대 횟수 |
| `RAG_LLM_FALLBACK_MODELS` | 예시·현재 `[]` | 같은 키로 사용할 Gemini 대체 모델 목록 |

실시간에서는 전사와 상태를 계속 갱신하면서 원본 KoELECTRA 추정 결과와 대화로 상담 조언을 구성합니다. 녹음이 끝나면 마지막 조언과 예시를 유지하고 최종 전사로 요약만 요청합니다. 파일·텍스트 API는 조언과 요약을 단일 응답에 담습니다. LLM이 꺼져 있으면 조언과 요약을 생략합니다. 기존 응답 필드는 API 호환을 위해 유지합니다.

Gemini에 전달하는 HTTP deadline은 최소 10초입니다. 이보다 짧으면 모델 API가 HTTP 400으로 거부할 수 있습니다. 앱은 별도의 `RAG_LLM_TIMEOUT_SECONDS` 예산을 적용해 설정 시간에 처리를 취소합니다. 구조화 응답 스키마를 거부한 400만 스키마 없는 JSON 형식으로 한 번 전환하며, 다른 400은 같은 요청을 반복하지 않습니다. 로그에는 오류 유형·HTTP 상태·허용된 원인 코드만 남깁니다.

## 데이터와 원문 추적

`data/rag/current.json`이 선택한 `releases/<버전>`에 다음 자료가 생성됩니다.

| 파일 | 내용과 출처 |
| --- | --- |
| `sources/manual.pdf`, `sources/sop501.pdf` | 인덱싱에 사용한 원본 사본 |
| `documents.json` | 문서명·SHA256·전체 페이지 수 |
| `pages.json` | 페이지 텍스트·블록 좌표·표 셀과 병합 셀의 빈 값 |
| `protocols.json` | 도입부 및 33개 주증상·사고 범주, 원문 질문 셀·표 |
| `chunks.json` | 원문 질문·분류 조건·절차·응급처치 안내 단위 |
| `transitions.json` | 원문 이동 조건·대상 표기·번호/이름 불일치 검토 표시 |
| `review.json` | 원문 빈 셀·질문 번호 중복·분기/도형 추출 검토 항목 |
| `bindings.json` | 개발자가 구현한 질문-상태 필드 연결·우선순위·평가 가능한 조건 |
| `recommendation_questions.json` | 상담용 문구·확인 항목·적용 조건·PDF 원문 및 보조 근거 |
| `binding_review.json` | 자동 평가하기 어려운 조건과 추천 제외 이유 |
| `manifest.json` | 공개 버전·모델·원문·개수·전문가 검증 여부 |
| `chroma/` | 프로토콜·종류·페이지 메타데이터와 벡터 인덱스 |

`pdf_page`는 첫 장을 1로 세는 실제 PDF 쪽수입니다. `printed_page`는 인쇄된 쪽수이며 문서 중간에서 다시 시작할 수 있습니다. `question_id`는 시스템이 부여한 고유 식별자이고 `original_question_id`는 원문의 번호 또는 하위 문자입니다. 원문에 번호가 없으면 null입니다. 질문이 아닌 절차·분류 조건의 질문 ID도 null입니다.

상담 매뉴얼 PDF 8쪽은 도입부, 11~45쪽은 33개 범주, 46~63쪽은 도착 전 안내·마무리 자료입니다. SOP는 신고접수·지령·상황관리와 위치정보 등 부속 절차를 보존합니다. 단순 문자 수로 청킹하지 않으며 표의 질문 셀·분류 셀·안내 셀과 절차 문단을 사용합니다. 33번 기타 상황의 핵심 질문 셀에는 질문 문장이 없어 검토 항목으로 남깁니다. 원문에 있는 오탈자·번호 중복·불일치는 원문 JSON에서 보존합니다.

## 원문과 개발자 규칙

`origin=pdf_extraction`인 내용은 PDF에서 추출했습니다. 질문 문구·원문 분류·도착 전 안내의 내용은 이 자료를 사용합니다. 표의 공간적 연결, 도형 화살표, 조건의 적용 범위와 현행 의료적 유효성은 전문가 검토 대상입니다.

`rules.py`, `state.py`, `bindings.json`은 개발자가 작성한 소프트웨어 규칙입니다. 증상 이름의 검색 가설 연결, 상태 필드 이름, 발화의 명시적 긍정·부정 처리, 추천 순서와 중복 제거를 담당합니다. 구현 규칙은 새로운 의료 판단 기준을 추가하는 근거가 될 수 없습니다. 복합 조건과 불명확한 이동 분기는 원문과 검토 목록에 보관하고 추천에서 보류합니다.

저장소의 [추천 질문 JSON](../app/rag/recommendation_questions.json)은 상담 매뉴얼 245개 질문과 SOP 501 신고접수 절차의 위치·회신 번호 확인 근거를 포함합니다. 원문 PDF 두 개의 SHA256을 함께 기록합니다. 인덱싱 시 새 버전에도 같은 형식으로 생성됩니다. 기존 공개 인덱스에는 일치하는 기본 JSON을 사용하고, 다른 원문 버전은 해당 버전의 원문과 규칙에서 추천 데이터를 구성합니다. 의미 검색 인덱스는 기존 인덱싱 도구에서 유지합니다.

## 상담 상태와 추천

조언 단계에서는 상담 내용과 원본 KoELECTRA 추정으로 지금 확인할 항목을 최대 두 개 고릅니다. 신고에서 직접 확인된 증상은 세부 상태를, 신고에 나오지 않은 추정 증상은 유무를 확인합니다. 화면용 증상 분류는 별도 모델로 처리합니다. 원본 모델이 추정한 증상을 확인할 때는 `suspected_symptom`이 설정되며, 화면에는 ‘의심 증상’으로 표시합니다. 증상과 관련된 조언을 우선 배치하고 위치나 신고 경위는 남는 자리에 표시합니다. 서버는 선택한 항목을 확인 조언으로 표시하고, 적용 조건을 통과한 같은 항목의 질문을 추천 JSON에서 최대 두 개 조회합니다. 검색 결과가 없는 항목은 조언만 표시합니다. 화면과 다운로드에는 예시 질문 문장만 포함합니다.

전체 대화 이력을 매번 전달합니다. 선택적으로 직전 `state`를 `previous_state`로 보낼 수 있습니다. 발화 ID는 이력 안에서 고유해야 합니다. 상태에는 `confirmed`, `unknown`, `uncertain`과 원문 증거·발화 ID·추출 출처를 기록합니다. `confirmed`는 대화에서 명시적으로 보고됐다는 뜻입니다. 모델의 증상 예측은 `uncertain`인 동반 증상 확인 후보로 활용합니다.

추천은 위험 조건 확인, 미확인 필수 정보, 주증상 핵심 질문, 추가 확인 순서입니다. 확인된 항목과 이미 묻고 답변을 기다리는 질문은 제외합니다. 불확실·충돌하는 응답은 재확인할 수 있습니다. 현재 상태에서 평가 가능한 분기만 통과시킵니다. 근거 질문이 부족하면 0개와 `insufficient_evidence`를 반환합니다.

의식·호흡이 없거나 불확실하게 보고되면 도입부 원문과 SOP를 근거로 `requires_immediate_operator_review=true`를 반환합니다. 호환 질문은 최대 1개이며 원문 위험 조건과 검토 여부는 API 필드에 남습니다. 이는 원문의 위험 조건 확인을 보조하는 개발 규칙이며 자동 출동 결정이 아닙니다.

상담원 질문과 바로 다음 답변을 확인 항목으로 연결합니다. 화자 정보가 없는 STT 발화에 질문과 답이 함께 담기면 문장 경계를 사용합니다. 답변 대상이나 긍정·부정이 모호하면 미확정으로 둡니다. 의식·호흡의 존재 여부와 정상 상태 여부는 구분합니다.

규칙으로 해석할 수 있는 답변에는 모델을 호출하지 않습니다. 맥락이 필요한 경우 로컬 모델에 질문·답변 최대 세 쌍만 보내 최소 원문 인용을 찾습니다. 모델이 찾은 인용은 같은 확인 항목의 규칙으로 검증합니다. 근거가 부족하거나 모델 연결이 끊기면 해당 상태를 미확정으로 유지하고 규칙 추천을 제공합니다. 의식·호흡·현장 안전의 답변은 규칙에서 처리합니다.

요약은 신고 발화에서 별도 프롬프트로 작성합니다. 근거 발화 ID와 수치를 검증한 경우 `summary_provider=llm`을 반환합니다. 질문 문구와 이유는 추천 데이터와 대화 상태를 사용합니다. `source_excerpt`에 질문 원문을, `supporting_sources`에 보조 출처를 함께 제공합니다.

`SYMPTOM_MODEL_PATH`는 화면에 표시할 증상 분류 모델입니다. `SYMPTOM_ESTIMATOR_MODEL_PATH`에 별도 KoELECTRA 체크포인트를 지정하면 신고자 발화에서 상담 조언에 사용할 증상 후보를 찾습니다. 조언 단계는 화면용 분류 점수를 사용하지 않습니다. 신고에서 이미 확인된 증상은 세부 정보의 확인 대상으로 사용하고, 신고에 없는 추정 증상은 유무 확인 대상으로 사용합니다. 추정 모델이 실패하면 대화 근거로 조언을 계속 처리합니다.

현장 안전 질문은 교통사고·가스 누출 등 신고에서 확인된 현장 위험이나 안전 여부가 명시적으로 불확실한 경우에 사용합니다. 위험 상태와 필수 위치·회신 번호를 확인한 뒤 신고 증상에 맞는 질문을 우선합니다. 질문의 PDF 원문과 쪽수는 표시 문구와 함께 보존합니다.

앱은 분석 기록을 저장하지 않습니다. 종료 후 한정 구간 원음 재검토를 위해 최대 녹음 길이 안의 PCM을 세션 RAM에 보관하고 종료 시 참조를 해제합니다. Chroma에는 첨부 매뉴얼만 저장합니다. 로컬 LLM에는 NER를 거치지 않은 상담 전사가 입력됩니다.

## API 예시

`POST /api/v1/rag/recommend`에 다음 JSON을 보냅니다. Swagger UI `/docs`에서도 실행할 수 있습니다.

```json
{
  "conversation": [
    {"id": "0", "speaker": "caller", "text": "어머니가 머리가 아프고 토한다고 해요."},
    {"id": "1", "speaker": "operator", "text": "의식이 있습니까?"},
    {"id": "2", "speaker": "caller", "text": "네, 의식은 또렷해요."}
  ],
  "use_llm": false
}
```

화면에 사용하는 응답은 `advice`(최대 2개)와 `advice_status`입니다. 각 조언은 `field`, `text`, `examples`(0~2개), `suspected_symptom`을 담습니다. 호환 필드인 `questions`는 0~3개이고 각각 `question`, `reason`, `related_symptom`, `priority`, `field`, `source`, `source_excerpt`, `supporting_sources`, `selection_origin`을 포함합니다. `source`의 식별자는 내부 근거 검증과 API 호환성을 위해 보존하며 사용자 화면과 다운로드에는 표시하지 않습니다. `summary`, `summary_provider`, `state`, `safety_alerts`, `classification_references`, `instruction_references`, `research_notice`, `retrieval`, `llm_status`, `llm_error_code`도 반환합니다. 인덱스가 없으면 `index_unavailable`입니다.

`GET /api/v1/rag/status`로 버전·33개 범주·추출/검토 개수를 확인합니다. `GET /api/v1/rag/sources/manual#page=8`처럼 인덱싱한 원문을 열 수 있습니다. 기존 파일·실시간 응답의 `rag` 필드에 같은 결과가 포함됩니다. `manual_grounded=true`는 질문이 해당 원문에 연결됐다는 의미이며 현행 의료 지침 검증을 의미하지 않습니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m ruff check .
```

상태 갱신, 부정·화자·충돌 처리, 조건 충족, 근거 부족, LLM 실패·잘못된 인용, 텍스트 API와 음성 분석 연동을 검사합니다. 실제 첨부 PDF의 표·분기 검토와 현장 성능 평가는 별도로 수행해야 합니다.

과거 LLM 활성화 검증에서는 실제 가상 대화 생성에 성공한 `gemini-3.1-flash-lite`를 RAG 우선 모델로, `gemini-3.5-flash-lite`를 대체 모델로 `.env`에 설정했습니다. 기본 Gemini 분석 경로의 모델은 별도로 유지합니다. 제공자 503은 완전히 제거할 수 없으며 모델별 사용량 제한과 가용성에 따라 모든 시도가 실패할 수 있습니다. 그 경우 실시간 전사와 로컬 결과를 유지합니다.

실시간에서는 전사, 상담 조언, 요약을 단계별로 보냅니다. 요약이 생성되기 전에 상담 조언을 표시합니다. 변경 전후 측정은 [추천 벤치마크](RAG_BENCHMARK.md)에 정리했습니다.

숫자 근거는 실제 신고자 보고 전체와 대조합니다. 유효한 인용이 필요하며 대화에 없는 의료 수치는 거부합니다. 매뉴얼 인덱스가 없으면 로컬 LLM으로 대화 요약만 시도합니다.
