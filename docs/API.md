# API 명세서

| 기능 | HTTP | Path |
| --- | --- | --- |
| 녹음 파일 전체 분석 | POST | `/api/v1/analysis/file` |
| 실시간 음성 분석 | WebSocket | `/api/v1/analysis/realtime` |
| 분석 설정 조회 | GET | `/api/v1/analysis/config` |
| 고정 분석 예시 조회 | GET | `/api/v1/analysis/example` |
| 서버 상태 확인 | GET | `/api/v1/health` |
| 텍스트 상담 조언과 예시 질문 | POST | `/api/v1/rag/recommend` |
| Google 로그인 세션 검증 | GET | `/api/v1/auth/session` |
| 매뉴얼 인덱스 현황 | GET | `/api/v1/rag/status` |
| 인덱싱한 근거 PDF | GET | `/api/v1/rag/sources/{document_id}` |

RAG 요청·응답 필드와 실행 예시는 [RAG 문서](RAG.md)에 있습니다. `RAG_ENABLED=true`인 파일·실시간 응답은 `rag`에 상담 조언, 대화 상태, 원문 근거를 포함합니다. `manual_grounded`는 원문 근거 질문 또는 매뉴얼에서 찾은 예시 질문이 있을 때 `true`입니다. `analysis.recommended_questions`는 호환용 질문 배열입니다. 운영의 Google 로그인 세션과 분석 요청에는 Google ID 토큰이 필요합니다.

## 현재 개인정보·AI 설정

운영 환경은 로컬 Ollama를 사용합니다. 모델 호출이 실패해도 전사와 증상 분류는 계속 처리하며, 대화 근거가 충분하면 확인 항목 규칙만으로 조언을 제시할 수 있습니다. `RAG_LLM_PROVIDER=disabled`일 때는 LLM 조언과 요약을 생략합니다.

설정 응답에는 `llm_privacy_mode`, `llm_local_configured`, `llm_external_enabled`, `llm_features_enabled`를 추가했다. 이 정보가 없는 구버전 서버에는 프런트엔드가 고정 예시 외 입력을 보내지 않는다. `llm_local_configured`는 설정 유무이며 모델 품질·가용성 보장이 아니다.

`Transcript.revision`은 원음 정정 세대 번호다. `Segment.recognition_status`는 `recognized`, `needs_review`, `rechecked` 중 하나다. 의심 구간은 임의의 환자 상태로 사용하지 않는다. 종료 시 `{"type":"reviewing","range":{"start":48,"end":66}}` 이벤트 후 정정된 누적 전사를 더 높은 순번의 `audio` update로 보내고 증상·질문을 다시 계산한다. 기존 전사 세대의 늦은 결과는 화면에서 무시한다. `processing_lag_seconds`는 입력 대비 처리 대기량이며 모델 실행 시간 자체가 아니다. 상세 시험·한계는 [안정화 기록](PRIVACY_STABILITY.md)을 참고한다.

## 녹음 파일 전체 분석 — POST /api/v1/analysis/file

### Request body

`multipart/form-data`

| 필드 | 타입 | 필수 | 값 |
| --- | --- | --- | --- |
| `file` | binary file | O | wav, mp3, m4a, webm, ogg, mp4 |
| `language` | string | X | `ko`(기본), `en`, `ja`, `auto` |

기본 최대 용량은 50 MiB, 길이는 600초입니다. 실제 제한은 설정 조회 응답을 따릅니다.

### Response body

성공(200)은 파일 전체를 분석한 `AnalysisResponse`를 반환합니다. 운영의 로컬 RAG 경로에서는 `symptoms`에 화면용 KoELECTRA 결과, `rag.advice`에 상담 조언, `rag.summary`에 검증된 요약이 들어갑니다. 아래 JSON은 `RAG_ENABLED=false`이고 외부 분석이 허용된 레거시 Gemini 경로의 응답 예시입니다.

```json
{
  "status": "completed",
  "is_demo": false,
  "transcript": {
    "text": "여보세요. 아버지가 갑자기 쓰러지셨어요. 숨을 안 쉬는 것 같아요. 빨리 와주세요.",
    "language": "ko",
    "duration_seconds": 8.0,
    "segments": [
      {
        "start": 0.0,
        "end": 8.0,
        "text": "여보세요. 아버지가 갑자기 쓰러지셨어요. 숨을 안 쉬는 것 같아요. 빨리 와주세요.",
        "speaker": "unknown",
        "speaker_id": null
      }
    ],
    "provider": "faster-whisper:small",
    "diarization_available": false
  },
  "analysis": {
    "summary": "신고자의 아버지가 쓰러졌으며 호흡이 없을 가능성이 보고되었습니다.",
    "symptoms": [
      {
        "code": "collapse",
        "label": "쓰러짐",
        "evidence": "갑자기 쓰러지셨어요",
        "score": null
      },
      {
        "code": "suspected_no_breathing",
        "label": "호흡 없음 의심",
        "evidence": "숨을 안 쉬는 것 같아요",
        "score": null
      }
    ],
    "recommended_questions": [
      {
        "question": "환자가 있는 정확한 위치는 어디인가요?",
        "purpose": "현장 위치 확인"
      },
      {
        "question": "환자를 불렀을 때 반응이 있나요?",
        "purpose": "의식 상태 확인"
      }
    ]
  },
  "speakers": {
    "available": false,
    "provider": null,
    "segments": []
  },
  "symptoms": [
    {
      "code": "collapse",
      "label": "쓰러짐",
      "evidence": "갑자기 쓰러지셨어요",
      "score": null
    },
    {
      "code": "suspected_no_breathing",
      "label": "호흡 없음 의심",
      "evidence": "숨을 안 쉬는 것 같아요",
      "score": null
    }
  ],
  "local_questions": [],
  "symptom_provider": "gemini:gemini-3.5-flash-lite",
  "analysis_provider": "gemini:gemini-3.5-flash-lite",
  "manual_grounded": false,
  "requires_operator_review": true,
  "warnings": [
    "AI 결과는 신고접수 담당자의 판단 보조 정보이며 확정 진단이나 출동 결정이 아닙니다.",
    "공식 응급 매뉴얼 검색 자료가 연결되지 않아 질문은 매뉴얼 근거가 검증되지 않았습니다.",
    "화자 분류 결과를 사용할 수 없어 화자는 unknown으로 표시합니다."
  ]
}
```

| 필드 | 타입 / 값 |
| --- | --- |
| `status` | 파일 성공 응답은 `completed`; 실시간은 `pending`, `completed`, `unavailable`, `no_speech` |
| `is_demo` | boolean |
| `transcript` | 전사 텍스트·언어·길이·시간 구간·화자·제공자 |
| `transcript.segments[].speaker` | `caller`, `operator`, `unknown` |
| `analysis` | 상황 요약·증상·확인 질문 객체. 실시간 처리 중 또는 실패 시 `null` |
| `analysis.recommended_questions` | `{question: string, purpose: string}` 배열. RAG는 0~3개, 기존 Gemini 경로는 1~5개 |
| `symptoms` | `{code, label, evidence, score}` 배열, 최대 10개; 완료 시 `analysis.symptoms`와 동일 |
| `symptoms[].code` | KoELECTRA는 `fever`, `nausea_vomiting`, `headache`, `abdominal_pain`, `dizziness`, `laceration`, `general_weakness`, `breathing_difficulty` 반환. 기존 코드 `collapse`, `suspected_no_breathing`, `altered_consciousness`, `chest_pain`, `bleeding`, `seizure`, `burn`, `trauma`, `other`도 허용 |
| `symptoms[].evidence` | string 또는 `null` |
| `symptoms[].score` | 0~1 또는 `null`; Gemini 추출은 `null` |
| `local_questions` | `{question, purpose}` 배열. RAG에서는 원문 질문, 기존 실시간 경로에서는 기본 확인 질문 |
| `speakers.segments` | `{start: number, end: number, speaker_id: string, role: caller/operator/unknown}` 배열. Wav2Vec2의 `speaker_0`, `speaker_1`은 분류 클래스 ID |
| `speakers.processed_until` | 실시간 분리 모드에서 화자 분류가 처리한 음성의 끝 시각(초). 그 이후의 구간은 화자 분류 대기 중입니다. |
| `symptom_provider` | string 또는 `null` |
| `analysis_provider` | string; 설정된 분석 모델에 따라 달라짐 |
| `manual_grounded` | 원문 근거 질문이 있을 때 `true` |
| `rag` | 상담 조언·요약·대화 상태·매뉴얼 근거·검토 정보 또는 `null` |
| `rag.advice` | 최대 2개. 각 항목은 `field`, `text`, `examples`(0~2개), `suspected_symptom`(문자열 또는 `null`) |
| `rag.advice_status` | `pending`, `completed`, `unavailable`, `disabled` |
| `requires_operator_review` | `true` |
| `warnings` | string 배열 |

`transcript.warnings`는 전사 품질 경고 배열이며 기본값은 `[]`입니다. 비정상 반복을 한 번 재인식한 뒤에도 긴 반복이 남으면 해당 반복 부분을 제외하고 경고를 반환합니다. 이 경고는 응답의 `warnings`에도 포함되며 실시간 세션 후속 업데이트에서도 유지됩니다.

실패: 해당 HTTP 상태와 아래 공통 객체를 반환합니다. `code`는 프로그램 처리용이며 사용자 화면에 직접 표시하지 않습니다.

```json
{
  "error": {
    "code": "GEMINI_FAILED",
    "message": "음성 분석을 완료하지 못했습니다. 잠시 후 다시 시도해 주세요."
  }
}
```

## 실시간 음성 분석 — WebSocket /api/v1/analysis/realtime

### Request body

연결 직후 JSON text:

```json
{
  "type": "start",
  "encoding": "pcm_s16le",
  "sample_rate": 16000,
  "channels": 1,
  "language": "ko"
}
```

| 필드 | 필수 | 값 |
| --- | --- | --- |
| `type` | O | `start` |
| `encoding` | X | `pcm_s16le`(고정·기본) |
| `sample_rate` | X | `16000`(고정·기본) |
| `channels` | X | `1`(고정·기본) |
| `language` | X | `ko`(기본), `en`, `ja`, `auto` |
| `operator_voice_sample` | X | `false`(기본). `true`면 통화 전 상담원 음성 등록 요청 |

`ready` 응답 이후 binary message로 16 kHz, mono, signed PCM16 little-endian을 연속 전송합니다. 권장 프레임은 100ms(3,200바이트), 최대는 1초(32,000바이트)이며 파일 헤더와 base64는 포함하지 않습니다.

상담원 음성 등록은 `GET /api/v1/analysis/config`가 `operator_voice_sample_supported=true`를 반환할 때 사용할 수 있습니다.

1. 시작 메시지에 `"operator_voice_sample": true`를 포함합니다.
2. 서버가 `operator_voice_sample_required` 이벤트로 `sentences`, `min_speech_seconds`, `max_sample_seconds`, `max_frame_bytes`를 반환합니다. 상담원 한 명이 안내 문장을 읽는 동안 같은 PCM 형식으로 전송합니다. 샘플은 최대 20초이며, 실제 발화가 최소 4초 필요합니다.
3. `{"type":"operator_voice_sample_end"}`를 보냅니다. 서버의 `ready`를 받은 뒤 통화 음성 전송을 시작합니다.

등록 음성은 전사·요약·질문 추천 입력과 통화 길이 계산에서 제외합니다. 특징 벡터는 해당 WebSocket에서만 사용합니다. 등록을 요청하지 않으면 시작 메시지 뒤에 바로 `ready`가 옵니다. 지원하지 않는 모델은 `OPERATOR_VOICE_UNAVAILABLE`, 짧거나 발화가 부족한 샘플은 `OPERATOR_VOICE_TOO_SHORT`, 길이 제한을 넘은 샘플은 `OPERATOR_VOICE_TOO_LONG`, 구간 간 음성 특징이 불일치하면 `OPERATOR_VOICE_INCONSISTENT`를 반환하고 연결을 닫습니다.

녹음 종료 시 마지막 binary message 다음에 JSON text:

```json
{"type": "finish"}
```

### Response body

JSON text 메시지:

| 메시지 | 필드 |
| --- | --- |
| 준비 | `type="ready"`, `encoding="pcm_s16le"`, `sample_rate=16000`, `channels=1`, `window_seconds=number` (전사 구간의 최대 길이), `max_frame_bytes=32000` |
| 음성 처리 결과 | `type="update"`, `stage="audio"`, `sequence=integer`, `window={start:number,end:number}`, `data=AnalysisResponse` |
| 먼저 표시할 전사 | `type="update"`, `stage="transcript"`, 이어지는 `audio`와 같은 `sequence` 및 `window`. 화자 분류나 매뉴얼 검색이 진행 중일 때 Whisper의 누적 전사를 먼저 반환. `audio`가 같은 발화의 화자를 갱신함 |
| 로컬 증상 결과 | `type="update"`, `stage="symptoms"`, 같은 `sequence`와 `window`, `data.symptom_provider`가 분류기를 식별하며 `data.symptoms`가 비어 있을 수 있음. 분류 실패 시 `error` 필드를 포함하며 상황 분석은 계속됨 |
| 상황 분석 결과 | `type="update"`, `stage="analysis"`, `sequence=integer`, `window={start:number,end:number}`, `data=AnalysisResponse`; 실패 시 `error={code:string,message:string}` 추가 |
| 정상 종료 | `type="finished"`, `windows_processed=integer`, `duration_seconds=number` |
| 오류 종료 | `type="error"`, `error={code:string,message:string}` |

`data`는 파일 분석의 `AnalysisResponse`와 같은 구조입니다. `sequence`는 입력 구간 번호이며 같은 구간의 `audio`와 `analysis`는 같은 번호입니다. 서로 다른 구간의 응답은 순서가 바뀔 수 있습니다. `window.start/end`와 모든 발화 시간은 세션 시작 기준 초입니다.

`audio` 단계의 전사와 화자 구간은 누적됩니다. 경계에서 복구한 타임스탬프는 직전 `window`에 걸칠 수 있습니다. 실시간 RAG는 녹음 중 최신 누적 전사에 대한 상담 조언을 `analysis` 이벤트의 `data.rag.advice`로 보냅니다. 증상은 `symptoms` 이벤트로 전달합니다. `finish` 이후에는 남은 전사·화자 처리를 마치고 최종 요약을 보냅니다. 프런트엔드는 이전에 표시한 상담 조언을 유지합니다.

레거시 Gemini 상황 분석은 `realtime_analysis_min_interval_seconds` 이상의 간격으로 최신 누적 전사를 사용합니다. RAG의 조언·종료 요약은 설정 및 요청 모드에 따라 별도로 처리됩니다.

준비 응답 예시:

```json
{
  "type": "ready",
  "encoding": "pcm_s16le",
  "sample_rate": 16000,
  "channels": 1,
  "window_seconds": 6.0,
  "max_frame_bytes": 32000
}
```

오류 종료 응답 예시:

```json
{
  "type": "error",
  "error": {
    "code": "STT_FAILED",
    "message": "음성 분석을 완료하지 못했습니다. 잠시 후 다시 시도해 주세요."
  }
}
```

## 분석 설정 조회 — GET /api/v1/analysis/config

### Request body

없음.

### Response body

성공(200), 기본 설정 예시:

```json
{
  "supported_audio_formats": ["wav", "mp3", "m4a", "webm", "ogg", "mp4"],
  "max_upload_mb": 50,
  "max_audio_seconds": 600.0,
  "languages": ["ko", "en", "ja", "auto"],
  "transcriber": "faster-whisper",
  "diarizer": "speaker-not-connected",
  "operator_voice_sample_supported": false,
  "symptom_classifier": "symptom-not-connected",
  "koelectra_symptom_labels": ["고열", "구토·오심", "두통", "복통", "어지러움", "열상", "전신쇠약", "호흡곤란"],
  "example_preview": {
    "quote": "열이 39도이고 토하고 머리가 아파요.",
    "symptom_labels": ["고열", "구토·오심", "두통"]
  },
  "situation_analyzer": "gemini:gemini-3.5-flash-lite",
  "history_enabled": false,
  "manual_grounded": false,
  "streaming_mode": "pcm_s16le",
  "realtime_window_seconds": 6.0,
  "realtime_analysis_timeout_seconds": 25.0,
  "realtime_analysis_min_interval_seconds": 10.0,
  "realtime_sample_rate": 16000,
  "realtime_channels": 1
}
```

## 고정 분석 예시 조회 — GET /api/v1/analysis/example

### Request body

없음.

### Response body

성공(200): 파일 분석과 같은 `AnalysisResponse` 구조이며 아래 값이 고정됩니다.

| 필드 | 값 |
| --- | --- |
| `status` | `completed` |
| `is_demo` | `true` |
| `transcript.text` | `119입니다. 어떤 증상이 있나요? 열이 39도이고 토하고 머리가 아파요.` |
| `transcript.duration_seconds` | `7.0` |
| `transcript.provider` | `example` |
| `symptom_provider` | `example` |
| `analysis_provider` | `example` |
| `analysis.symptoms`, `symptoms` | 고열·구토·오심·두통 예시, 각각 `score=null` |
| `warnings` | 고정 예시 안내 및 담당자 검토·매뉴얼 미연결 안내 |

## 서버 상태 확인 — GET /api/v1/health

### Request body

없음.

### Response body

성공(200):

```json
{
  "status": "ok",
  "gemini_configured": true,
  "storage": "none"
}
```

`gemini_configured`는 키 입력 여부를 나타내는 boolean이며, 실제 모델 실행이나 외부 API 호출 성공 여부를 나타내지는 않습니다.


상담 조언은 최근 대화와 원본 KoELECTRA 추정을 함께 보고 확인할 항목을 최대 두 개 선택합니다. 대화에서 직접 확인된 증상은 세부 상태를, 아직 신고에 나오지 않은 추정 증상은 유무를 확인합니다. 실시간 녹음 종료 시 마지막 조언과 예시를 유지하고 요약만 실행합니다. `rag.advice`의 각 항목에는 `field`, `text`와 `examples`가 있습니다. `suspected_symptom`은 원본 KoELECTRA 추정의 확인 조언에 연결된 증상명이며 그 외에는 `null`입니다. 예시는 검증된 매뉴얼 질문 검색 결과이며 조언당 최대 두 개입니다. 일치하는 예시가 없으면 빈 배열입니다. `rag.advice_status`는 조언 처리 상태를, `rag.summary`는 별도 요약을 담습니다. 기존 `questions` 필드는 API 호환용입니다. 즉시 확인이 필요한 경우 `rag.requires_immediate_operator_review`와 `rag.safety_alerts`가 제공됩니다.
