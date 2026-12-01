from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas import Speaker

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = Field(default=45, gt=0, le=300)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    google_auth_required: bool = False
    google_oauth_client_id: str = ""
    google_auth_access: Literal["allowlist", "verified_google_accounts"] = "allowlist"
    google_allowed_emails: list[str] = Field(default_factory=list)
    max_upload_mb: int = Field(default=50, ge=1, le=100)
    max_audio_seconds: float = Field(default=600, gt=0, le=3600)
    max_concurrent_inferences: int = Field(default=2, ge=1, le=16)
    inference_queue_timeout_seconds: float = Field(default=10, gt=0, le=300)
    whisper_model: str = "small"
    whisper_realtime_model: str = ""
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_local_files_only: bool = False
    whisper_cpu_threads: int = Field(default=4, ge=1, le=32)
    whisper_beam_size: int = Field(default=1, ge=1, le=10)
    whisper_realtime_beam_size: int = Field(default=1, ge=1, le=5)
    torch_cpu_threads: int = Field(default=2, ge=1, le=16)
    transcriber_factory: str = ""
    diarizer_factory: str = ""
    speaker_model_path: str = ""
    speaker_class_roles: tuple[Speaker, Speaker] = ("unknown", "unknown")
    classifier_factory: str = ""
    symptom_model_path: str = ""
    symptom_tokenizer_path: str = ""
    symptom_estimator_model_path: str = ""
    realtime_window_seconds: float = Field(default=6, ge=0.5, le=10)
    realtime_pause_split: bool = False
    realtime_analysis_timeout_seconds: float = Field(default=25, gt=0, le=120)
    realtime_analysis_min_interval_seconds: float = Field(default=10, ge=0, le=60)
    realtime_queue_windows: int = Field(default=4, ge=1, le=20)
    ws_idle_timeout_seconds: float = Field(default=120, gt=0, le=3600)
    rag_enabled: bool = False
    rag_data_dir: str = "data/rag"
    rag_embedding_model: str = "models/rag_embedding"
    rag_search_top_k: int = Field(default=20, ge=3, le=100)
    rag_route_max_distance: float = Field(default=0.25, ge=0, le=2)
    rag_llm_provider: Literal["gemini", "openai_compatible", "disabled"] = "gemini"
    rag_llm_model: str = ""
    rag_llm_api_key: SecretStr = SecretStr("")
    rag_llm_base_url: str = "http://127.0.0.1:11434/v1"
    rag_llm_reasoning_effort: Literal["", "none"] = ""
    # compact 요청의 출력 한도. 잘림 원인은 한도가 아니라 필드 순서였다(llm.py 참고).
    rag_llm_max_tokens: int = 320
    rag_llm_compact_request: bool = False
    # [실험] 실시간 후속 질문은 규칙+질문지 문장 틀로만 고른다. LLM은 요약에만 쓴다.
    rag_rule_questions: bool = False
    # [실험] 위치·회신번호는 추천 질문에서 빼고 화면에 확인 상태로만 보인다.
    # 나이는 나이 조건이 붙은 매뉴얼 질문이 있을 때만 추천한다.
    rag_hide_intro_questions: bool = False
    # [실험] 규칙이 못 읽은 답만 로컬 LLM에 예/아니오/모름으로 묻는다(비교 버전).
    rag_llm_answer_check: bool = False
    # [실험] 증상 연계 질문 + 상황 태그 모드.
    # 켜면 범주 선택·Chroma 검색·매뉴얼 질문 경로를 쓰지 않는다.
    rag_symptom_questions: bool = False
    rag_symptom_max_questions: int = 3
    # [실험] 상황 태그(교통사고·추락 등) 질문. 사용자 결정: 증상 질문만 낸다 -> 기본 꺼짐.
    rag_symptom_tag_questions: bool = False
    rag_symptom_child_max_age: int = 6
    rag_symptom_fertile_min_age: int = 12
    rag_symptom_fertile_max_age: int = 50
    rag_llm_state_fill: bool = False  # [실험] LLM으로 미확인 상태표 칸 채우기 (로컬 LLM만)
    rag_llm_timeout_seconds: float = Field(default=20, gt=0, le=120)
    rag_llm_attempt_timeout_seconds: float = Field(default=10, gt=0, le=60)
    rag_llm_max_retries: int = Field(default=1, ge=0, le=2)
    rag_llm_fallback_models: list[str] = ["gemini-3.1-flash-lite"]
    llm_privacy_mode: Literal["local_only", "redacted_cloud"] = "local_only"
    llm_cloud_policy_acknowledged: bool = False
    whisper_repair_model: str = ""
    realtime_adaptive_batch: bool = True
    realtime_batch_seconds: float = Field(default=18, ge=6, le=24)
    realtime_review_enabled: bool = True

    @model_validator(mode="after")
    def validate_google_auth(self):
        if self.google_auth_required:
            if not self.google_oauth_client_id.endswith(".apps.googleusercontent.com"):
                raise ValueError("GOOGLE_OAUTH_CLIENT_ID must be a Google web client ID")
            if self.google_auth_access == "allowlist":
                if not self.google_allowed_emails or any(
                    "@" not in email or email != email.strip()
                    for email in self.google_allowed_emails
                ):
                    raise ValueError(
                        "GOOGLE_ALLOWED_EMAILS must contain the allowed Google accounts"
                    )
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
