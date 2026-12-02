import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.config import Settings
from app.rag.advice import advice_with_examples
from app.rag.engine import RagEngine, conditions_met
from app.rag.extract import question_parts
from app.rag.llm import RagLLM
from app.rag.rules import binding_for
from app.rag.schemas import (
    ConsultationState,
    ManualChunk,
    Observation,
    Source,
    Turn,
)
from app.rag.state import update_state
from app.schemas import SpeakerSpan, Symptom


@pytest.fixture
def engine():
    questions = []
    texts = [
        ("location", "환자가 발생한 위치가 어디입니까?"),
        ("callback", "전화번호가 어떻게 됩니까?"),
        ("scene_safety", "당신은 안전합니까?"),
        ("with_patient", "지금 환자와 함께 있습니까?"),
        ("age", "환자가 몇 살입니까?"),
        ("consciousness", "의식이 있습니까?"),
        ("breathing", "숨을 쉽니까?"),
    ]
    for order, (key, text) in enumerate(texts):
        source = Source(
            document_id="manual",
            document_name="fixture.pdf",
            sha256="0" * 64,
            pdf_page=8,
            printed_page="1",
            protocol_id="INTRO",
            question_id=key,
        )
        questions.append(
            ManualChunk(
                id=key,
                source=source,
                protocol_name="도입부 수보",
                kind="question",
                text=text,
                order=order,
            )
        )
    procedure = ManualChunk(
        id="procedure",
        source=questions[0].source.model_copy(),
        protocol_name="도입부 수보",
        kind="procedure",
        order=0,
        text="의식이 없거나/불확실한 경우, 호흡이 없거나/불확실한 경우에는 원문 위험 조건 검토",
    )
    result = RagEngine(Settings(_env_file=None, rag_llm_provider="gemini"))
    result._store = SimpleNamespace(
        questions=questions,
        chunks=[*questions, procedure],
        bindings={q.source.question_id: binding_for(q) for q in questions},
        manifest={"release": "fixture", "review_items": 0},
        search=lambda query, protocols, kind="question": (
            [] if kind == "protocol" else [(q, 0.1) for q in questions]
        ),
    )
    return result


def caller(text, id="0"):
    return Turn(id=id, speaker="caller", text=text)


def add_headache_protocol(engine):
    source = engine._store.questions[0].source.model_copy(
        update={"protocol_id": "P03", "pdf_page": 13, "question_id": None}
    )
    engine._store.chunks.append(
        ManualChunk(
            id="headache-protocol",
            source=source,
            protocol_name="두통",
            kind="protocol",
            text="3. 두통\n의식이 또렷합니까?",
            order=0,
        )
    )


def test_estimates_are_grounded_questions_without_creating_new_facts(engine):
    add_headache_protocol(engine)
    estimate = Symptom(code="headache", label="두통", score=0.98)
    clear = [
        caller(
            "아버지가 주저앉았어요. 의식이 또렷하고 호흡이 정상이에요. "
            "주소는 서울시 중구 세종대로 110입니다. 전화번호는 010-0000-0000입니다. 52살입니다."
        )
    ]
    result = engine.recommend(clear, semantic=False, estimates=[estimate])
    assert "protocol:P03" not in result.state.fields
    question = result.questions[-1]
    assert question.field == "symptom_presence:headache"
    assert question.source.pdf_page == 13 and question.source_excerpt == "3. 두통"
    duplicates = engine.recommend(clear, [estimate], semantic=False, estimates=[estimate])
    assert question.field not in {q.field for q in duplicates.questions}
    assert "P03" not in duplicates.state.protocol_ids
    denied = engine.recommend([caller("두통은 없어요.")], semantic=False, estimates=[estimate])
    assert question.field not in {q.field for q in denied.questions}


def test_realtime_advice_uses_only_original_estimates_and_survives_summary(backend, engine):
    for settings in (backend.service.settings, engine.settings):
        settings.rag_enabled = True
        settings.rag_llm_provider = "openai_compatible"
        settings.rag_llm_compact_request = True
    backend.service.rag = engine
    display_symptom = Symptom(code="headache", label="두통", score=0.9)
    estimate = Symptom(code="dizziness", label="어지러움", score=0.8)
    backend.service.classifier = SimpleNamespace(
        name="test-primary", predict=lambda text: [display_symptom]
    )
    backend.service.symptom_estimator = SimpleNamespace(
        predict=lambda text, **kwargs: [display_symptom, estimate]
    )

    async def choose(turns, state, estimates, options):
        assert "쓰러지셨어요" in turns[0].text
        assert [item.code for item in estimates] == ["headache", "dizziness"]
        assert "symptom_detail:headache" not in options
        return [
            list(options).index(field)
            for field in ("symptom_presence:headache", "symptom_presence:dizziness")
        ]

    engine._llm = SimpleNamespace(
        extract_answers=AsyncMock(side_effect=lambda state, turns: state),
        generate_advice=AsyncMock(side_effect=choose),
        summarize=AsyncMock(
            return_value={
                "llm_status": "completed",
                "summary_provider": "llm",
                "summary": "쓰러짐 신고",
            }
        ),
        close=AsyncMock(),
    )
    frame = b"\x01\x00" * 8000
    with backend.client.websocket_connect("/api/v1/analysis/realtime") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "ready"
        socket.send_bytes(frame)
        while (event := socket.receive_json())["stage"] != "analysis":
            assert event["type"] == "update", event
        rag = event["data"]["rag"]
        assert rag["advice_status"] == "completed"
        assert rag["advice"] == [
            {
                "field": "symptom_presence:headache",
                "text": "환자에게 두통이 동반되는지 확인하세요.",
                "examples": [],
                "suspected_symptom": "두통",
            },
            {
                "field": "symptom_presence:dizziness",
                "text": "환자에게 어지럼이 동반되는지 확인하세요.",
                "examples": [],
                "suspected_symptom": "어지러움",
            },
        ]
        socket.send_bytes(frame[: len(frame) // 2])
        socket.send_json({"type": "finish"})
        final = None
        while (event := socket.receive_json())["type"] != "finished":
            if event["stage"] == "analysis":
                final = event["data"]
    assert final["rag"]["summary"]
    assert [symptom["code"] for symptom in final["symptoms"]] == ["headache"]
    assert final["rag"]["advice"] == rag["advice"]
    assert final["rag"]["advice_status"] == "completed"
    assert final["transcript"]["text"].count("쓰러지셨어요") == 2
    assert engine._llm.generate_advice.await_count == 1


def test_advice_examples_are_bounded_distinct_and_keep_empty_matches():
    options = {"location": "위치 확인", "symptom_onset": "시작 시점 확인", "age": "나이 확인"}
    candidates = [
        SimpleNamespace(field="location", question=question)
        for question in (
            "정확한 위치가 어디인가요?",
            "정확한 위치가 어디인가요",
            "주소가 어떻게 되나요?",
            "몇 층인가요?",
        )
    ]
    result = advice_with_examples(options, [0, 0, 8, 1, 2], candidates)
    assert [item.field for item in result] == ["location", "symptom_onset"]
    assert result[0].examples == ["정확한 위치가 어디인가요?", "주소가 어떻게 되나요?"]
    assert result[1].examples == []


def test_confirmed_fields_are_not_repeated_and_negation_is_clause_scoped(engine):
    result = engine.recommend(
        [
            caller(
                "주소는 서울시 강남구 1번지입니다. 전화번호는 010-1234-5678이고 35살입니다. "
                "의식은 또렷하고 호흡은 정상입니다. 구토는 없고 머리가 아파요."
            )
        ]
    )
    assert result.state.fields["callback"].value == "010-1234-5678"
    assert result.state.fields["vomiting"].value == "no"
    assert result.state.protocol_ids == ["P03"]
    assert not {"callback", "location", "age", "consciousness", "breathing"} & {
        q.field for q in result.questions
    }
    assert len(result.questions) <= 3


def test_urgent_report_returns_source_alert_without_waiting_for_llm(engine):
    engine.settings.rag_llm_provider = "disabled"

    def forbidden_search(*args, **kwargs):
        raise AssertionError("Urgent source alerts must precede embedding work")

    engine._store.search = forbidden_search
    turns = [caller("의식이 없고 숨을 안 쉬어요.")]
    result = engine.recommend(turns)
    assert result.requires_immediate_operator_review
    assert len(result.questions) <= 1
    assert result.safety_alerts[0].source.pdf_page == 8
    assert "지연시키지" in result.message
    assert asyncio.run(engine.refine(turns, result)).llm_status == "disabled"
    assert "urgency" not in result.model_dump()


def test_source_question_answer_updates_dynamic_field_and_enables_branch(engine):
    source = engine._store.questions[0].source.model_copy(
        update={"question_id": "P03-P013-Q04", "protocol_id": "P03"}
    )
    parent = engine._store.questions[0].model_copy(
        update={"text": "두통이 갑자기 발생했습니까?", "source": source}
    )
    child = parent.model_copy(update={"text": "(예) 언제 시작했습니까?", "condition_text": "(예)"})
    turns = [Turn(id="0", speaker="operator", text=parent.text), caller("네", "1")]
    state = update_state(turns, [parent])
    assert state.fields[source.question_id].value == "yes"
    assert conditions_met(binding_for(child, parent), state)


def test_reported_vomiting_is_extracted_as_current_information(engine):
    result = engine.recommend([caller("어머니가 토한다고 해요.")])
    assert result.state.fields["vomiting"].value == "yes"
    assert "P10" in result.state.protocol_ids


def test_question_selection_prioritizes_reported_symptom_and_gates_scene_safety(engine):
    specific = engine._store.questions[0].model_copy(
        update={
            "id": "sudden-headache",
            "text": "두통이 갑자기 발생했습니까?",
            "source": engine._store.questions[0].source.model_copy(
                update={"protocol_id": "P03", "question_id": "sudden-headache"}
            ),
        }
    )
    engine._store.questions.append(specific)
    engine._store.bindings[specific.id] = binding_for(specific)
    result = engine.recommend(
        [caller("머리가 아파요. 의식은 또렷하고 호흡은 정상입니다.")], semantic=False
    )
    assert "머리가 갑자기 아프기 시작했나요?" in {q.question for q in result.questions}
    assert "scene_safety" not in [q.field for q in result.questions]
    collision = engine.recommend([caller("교통사고가 났어요.")], semantic=False)
    safety = next(q for q in collision.questions if q.field == "scene_safety")
    assert safety.question == "지금 신고하시는 곳은 안전한가요?"
    assert safety.source_excerpt == "당신은 안전합니까?"


def test_fainting_questions_are_grounded_without_generated_wording(engine):
    turns = [caller("아버지가 잠깐 쓰러졌어요.")]
    result = engine.recommend(turns)
    assert result.questions
    assert all(q.selection_origin == "developer_rule" for q in result.questions)
    assert all(q.source.question_id and q.source_excerpt for q in result.questions)
    assert result.state.fields["protocol:P12"].status == "confirmed"


def test_indexed_classification_is_not_exposed_as_an_assessment(engine):
    engine._store.chunks.append(
        ManualChunk(
            id="classification",
            source=engine._store.chunks[0].source.model_copy(
                update={"protocol_id": "P03", "question_id": None}
            ),
            protocol_name="fixture",
            kind="classification",
            text="구토가 동반된 두통",
            source_category="긴급",
            order=0,
        )
    )
    body = engine.recommend([caller("머리가 아프고 계속 토해요.")]).model_dump()
    assert body["classification_references"] == []
    assert "urgency" not in body and "manual_urgency" not in body


def test_operator_questions_are_not_facts_and_answer_respects_polarity(engine):
    question = engine._store.questions[-1].model_copy(update={"text": "호흡이 정상입니까?"})
    turns = [Turn(id="0", speaker="operator", text=question.text)]
    assert update_state(turns, [question]).fields["breathing"].status == "unknown"
    state = update_state([*turns, caller("아니요", "1")], [question])
    assert state.fields["breathing"].value == "abnormal"


def test_conflicting_and_uncertain_reports_need_confirmation(engine):
    result = engine.recommend([caller("의식이 있어요."), caller("의식이 없어요.", "1")])
    assert result.state.fields["consciousness"].status == "uncertain"
    assert result.requires_immediate_operator_review
    result = engine.recommend([caller("숨을 쉬는지 모르겠어요.")])
    assert result.state.fields["breathing"].status == "uncertain"
    assert result.requires_immediate_operator_review


def test_current_update_and_previous_state_are_consistent(engine):
    turns = [caller("의식이 없어요."), caller("지금은 의식이 있어요.", "1")]
    first = engine.recommend(turns)
    second = engine.recommend(turns, previous=first.state)
    assert first.state.fields["consciousness"].value == "present"
    assert (
        second.state.fields["consciousness"].model_dump()
        == first.state.fields["consciousness"].model_dump()
    )


def test_branch_requires_confirmed_parent_condition(engine):
    question = engine._store.questions[0].model_copy(
        update={
            "text": "(12-50세 여자라면) 현재 임신 중입니까?",
            "condition_text": "(12-50세 여자라면)",
        }
    )
    binding = binding_for(question)
    assert not conditions_met(binding, ConsultationState())
    state = ConsultationState(
        fields={
            "age": Observation(status="confirmed", value="35"),
            "sex": Observation(status="confirmed", value="female"),
        }
    )
    assert conditions_met(binding, state)
    state.fields["age"].status = "uncertain"
    assert not conditions_met(binding, state)


def test_no_candidate_and_missing_index_have_explicit_status(engine, tmp_path):
    for question in engine._store.questions:
        engine._store.bindings[question.source.question_id]["review_reasons"] = ["검토 필요"]
    assert engine.recommend([caller("두통이 있어요.")]).status == "insufficient_evidence"
    unavailable = RagEngine(Settings(_env_file=None, rag_data_dir=str(tmp_path)))
    result = unavailable.recommend([caller("두통이 있어요.")])
    assert result.status == "index_unavailable"
    assert result.questions == []


def test_missing_index_does_not_disable_llm_summary(tmp_path):
    engine = RagEngine(Settings(_env_file=None, rag_data_dir=str(tmp_path)))
    turns = [caller("머리가 아파요.")]

    async def summarize(turns_arg, result):
        assert turns_arg == turns and result.questions == []
        return {"llm_status": "completed", "summary_provider": "llm", "summary": "두통 신고"}

    engine._llm = SimpleNamespace(summarize=summarize)
    result = asyncio.run(engine.refine(turns, engine.recommend(turns)))
    assert result.status == "index_unavailable"
    assert result.questions == []
    assert result.summary == "두통 신고"


@pytest.mark.parametrize(
    "raw",
    [
        TimeoutError(),
        '{"quotes":["73요"]}',
        '{"quotes":["네"]}',
    ],
)
def test_llm_failure_preserves_rules_and_invalid_evidence_is_rejected(engine, raw):
    turns = [
        Turn(id="1", speaker="operator", text="환자 연세가 어떻게 되세요?"),
        caller("명단을 보고 있습니다, 52요.", id="2"),
    ]
    engine.settings = Settings(_env_file=None, rag_llm_provider="openai_compatible")
    engine._llm = RagLLM(engine.settings)
    engine._llm._local_request = (
        AsyncMock(side_effect=raw) if isinstance(raw, Exception) else AsyncMock(return_value=raw)
    )
    initial = engine.recommend(turns)
    result = asyncio.run(engine.refine(turns, initial, mode="questions"))
    assert result.state == initial.state
    assert result.questions == initial.questions


def test_extraction_preserves_order_and_separates_arrow_notes():
    text = (
        "1. 의식이 또렷합니까?\n2. 경련을 했습니까?\n(예) ---->☞ 5. 경련/발작\n"
        "3. 갑자기 발생했습니까?\n(예) a. 언제 시작했습니까?"
    )
    parts = list(question_parts(text))
    assert [part[0] for part in parts] == ["1", "2", "3", "a"]
    assert all("☞" not in part[1] for part in parts)


def test_text_api_validates_history_and_serves_rules_without_llm(backend, engine):
    backend.service.rag = engine
    response = backend.client.post(
        "/api/v1/rag/recommend",
        json={
            "conversation": [{"id": "0", "speaker": "caller", "text": "머리가 아파요."}],
            "use_llm": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["questions"]
    assert "연구용" in body["research_notice"]
    response = backend.client.post(
        "/api/v1/rag/recommend",
        json={
            "conversation": [{"id": "0", "text": "A"}, {"id": "0", "text": "B"}],
            "use_llm": False,
        },
    )
    assert response.status_code == 422


@pytest.mark.parametrize("supported", [True, False])
def test_text_api_keeps_rule_questions_when_summary_is_ungrounded(backend, engine, supported):
    engine.settings.rag_llm_provider = "openai_compatible"
    engine._llm = RagLLM(engine.settings)
    backend.service.rag = engine

    async def respond(key, system, payload, schema, **kwargs):
        if "checks" in schema["properties"]:
            assert payload["rows"] == [["unknown", "39도인가요? 환자가 가슴이 아파요."]]
            return '{"checks":[2]}'
        assert payload == {"rows": [["0", "환자가 가슴이 아파요."]]}
        assert set(schema["properties"]) == {"summary", "summary_turn"}
        return json.dumps(
            {
                "summary": "가슴 통증이 보고되었습니다." if supported else "체온이 39도입니다.",
                "summary_turn": "0",
            }
        )

    engine._llm._local_request = respond
    response = backend.client.post(
        "/api/v1/rag/recommend",
        json={"conversation": [{"id": "0", "text": "39도인가요? 환자가 가슴이 아파요."}]},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["questions"] and result["questions_status"] == "completed"
    assert result["advice"][0]["field"] == "location"
    assert all(item["selection_origin"] == "developer_rule" for item in result["questions"])
    if supported:
        assert result["llm_status"] == "completed"
        assert result["summary"] == "가슴 통증이 보고되었습니다."
    else:
        assert result["llm_status"] == "partial"
        assert result["llm_error_code"] == "SUMMARY_UNGROUNDED"
        assert result["summary"] is None


def test_audio_pipeline_serves_grounded_questions_when_llm_is_disabled(backend, engine):
    from app.schemas import AnalysisResponse, Transcript

    backend.service.rag = engine
    backend.service.settings.rag_enabled = True
    backend.service.settings.rag_llm_provider = "disabled"
    engine.settings.rag_llm_provider = "disabled"
    result = AnalysisResponse(
        transcript=Transcript(text="머리가 아파요.", provider="fixture"),
        analysis_provider="fixture",
    )
    completed = asyncio.run(backend.service.complete(result))
    assert backend.analyzer.calls == []
    assert completed.manual_grounded
    assert completed.analysis is None
    assert completed.rag.summary is None
    assert completed.rag.summary_provider == "disabled"
    assert len(completed.local_questions) == len(completed.rag.questions) > 0


def test_compact_rag_uses_structural_candidates_while_semantic_search_loads(engine):
    engine.settings.rag_llm_provider = "openai_compatible"
    engine.settings.rag_llm_compact_request = True
    engine._store.semantic_ready = False

    def unavailable_search(*args, **kwargs):
        raise AssertionError("A request must not wait for the cold embedding model")

    engine._store.search = unavailable_search
    result = engine.recommend([caller("머리가 아파요.")])
    assert result.retrieval["mode"] == "question_catalog"
    assert "warning" not in result.retrieval
    assert result.questions


def test_realtime_audio_event_serves_rule_questions_before_summary(backend, engine):
    backend.service.rag = engine
    backend.service.settings.rag_enabled = True
    with backend.client.websocket_connect("/api/v1/analysis/realtime") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "ready"
        socket.send_bytes(b"\x01\x00" * 8000)
        event = socket.receive_json()
        assert event["stage"] == "audio"
        assert event["data"]["rag"]["questions"] and event["data"]["local_questions"]
        assert event["data"]["manual_grounded"]
        assert event["data"]["rag"]["state"]
        socket.send_json({"type": "finish"})
        while socket.receive_json()["type"] != "finished":
            pass


def test_realtime_cancels_inflight_advice_and_summarizes_final_tail(backend, engine):
    for settings in (backend.service.settings, engine.settings):
        settings.rag_enabled = True
        settings.rag_llm_provider = "openai_compatible"
        settings.rag_llm_compact_request = True
    backend.service.rag = engine
    classifier_started = threading.Event()
    speaker_started = threading.Event()
    release_classifier = threading.Event()
    second_question_started = threading.Event()
    question_cancelled = threading.Event()
    classifier_counts, speaker_durations, question_counts, summary_counts = [], [], [], []

    def classify(text):
        classifier_counts.append(text.count("쓰러지셨어요."))
        classifier_started.set()
        assert release_classifier.wait(10)
        return [Symptom(code="altered_consciousness", label="의식 저하")]

    backend.service.classifier = SimpleNamespace(name="test-symptoms", predict=classify)

    def diarize(audio, _state):
        speaker_durations.append(audio.duration_seconds)
        speaker_started.set()
        assert release_classifier.wait(10)
        return [
            SpeakerSpan(start=0, end=audio.duration_seconds, role="caller", speaker_id="caller")
        ]

    backend.service.diarizer = SimpleNamespace(name="test-speakers", diarize=diarize)

    async def extract_answers(state, turns):
        question_counts.append(len(turns))
        if len(question_counts) == 2:
            second_question_started.set()
            try:
                await asyncio.Future()
            finally:
                question_cancelled.set()
        return state

    async def summarize(turns, result):
        summary_counts.append(len(turns))
        assert result.questions
        return {"llm_status": "completed", "summary_provider": "llm", "summary": "쓰러짐 신고"}

    engine._llm = SimpleNamespace(
        extract_answers=extract_answers,
        generate_advice=AsyncMock(return_value=[0]),
        summarize=summarize,
        close=AsyncMock(),
    )
    frame = b"\x01\x00" * 8000
    with backend.client.websocket_connect("/api/v1/analysis/realtime") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "ready"
        try:
            socket.send_bytes(frame)
            assert socket.receive_json()["stage"] == "audio"
            assert classifier_started.wait(2)
            assert speaker_started.wait(2)
            release_classifier.set()
            while (questions := socket.receive_json())["stage"] != "analysis":
                assert questions["type"] == "update"
            assert questions["data"]["rag"]["summary"] is None
            assert questions["data"]["rag"]["questions"][0]["selection_origin"] == "developer_rule"
            socket.send_bytes(frame)
            while (second := socket.receive_json())["stage"] != "audio" or second["sequence"] != 2:
                assert second["type"] == "update"
            assert second_question_started.wait(2)
            socket.send_bytes(frame)
            while (third := socket.receive_json())["stage"] != "audio" or third["sequence"] != 3:
                assert third["type"] == "update"
            release_classifier.set()
            while True:
                live = socket.receive_json()
                assert live["type"] == "update", live
                if (live["stage"], live["sequence"]) == ("symptoms", 3):
                    break
            assert live["data"]["symptoms"][0]["label"] == "의식 저하"
            socket.send_bytes(frame[: len(frame) // 2])
            socket.send_json({"type": "finish"})
        finally:
            release_classifier.set()
        updates = []
        while (event := socket.receive_json())["type"] != "finished":
            updates.append(event)
    summaries = [
        event
        for event in updates
        if event["stage"] == "analysis" and event["data"]["rag"]["summary"]
    ]
    assert [event["sequence"] for event in summaries] == [4]
    final = summaries[0]["data"]
    assert final["rag"]["questions"] == questions["data"]["rag"]["questions"]
    assert final["rag"]["advice"] == questions["data"]["rag"]["advice"]
    assert not any(
        event["stage"] == "analysis" and not event["data"]["rag"]["summary"] for event in updates
    )
    assert final["symptoms"] == live["data"]["symptoms"]
    assert final["speakers"]["segments"][-1]["end"] == 1.75
    assert all(segment["speaker"] == "caller" for segment in final["transcript"]["segments"])
    assert question_cancelled.is_set()
    assert classifier_counts == [1, 2, 3, 4]
    assert speaker_durations == [0.5, 0.5, 0.5, 0.25]
    assert question_counts == [1, 2]
    assert summary_counts == [4]


def test_local_context_extracts_only_a_literal_linked_answer(engine):
    turns = [
        Turn(id="1", speaker="operator", text="환자 연세가 어떻게 되세요?"),
        caller("명단을 보고 있습니다, 52요.", id="2"),
    ]
    settings = Settings(_env_file=None, rag_llm_provider="openai_compatible")
    engine.settings = settings
    engine._llm = RagLLM(settings)
    engine._llm._local_request = AsyncMock(
        return_value=json.dumps(
            {
                "quotes": ["52요"],
            }
        )
    )
    original = engine.recommend(turns)
    assert original.state.fields["age"].status == "uncertain"
    result = asyncio.run(engine.refine(turns, original, mode="questions"))
    assert result.state.fields["age"].value == "52"
    assert result.state.fields["age"].origin == "llm_extraction"
    assert "age" not in {q.field for q in result.questions}
    assert result.summary is None
    assert engine._llm._local_request.await_count == 1


def test_reported_symptom_outranks_intake_even_without_model_labels(backend, engine):
    engine.settings.rag_llm_provider = "openai_compatible"
    engine._llm = RagLLM(engine.settings)

    async def respond(key, system, payload, schema, **kwargs):
        if "checks" in schema["properties"]:
            assert "classified_symptoms" not in payload
            assert payload["estimated_symptoms"] == []
            basic = [
                index
                for index, (_, text) in payload["options"].items()
                if text
                in (
                    "환자의 정확한 위치를 확인하세요.",
                    "신고자에게 다시 연락할 수 있는 전화번호를 확인하세요.",
                )
            ]
            assert len(basic) == 2
            return json.dumps({"checks": basic})
        return json.dumps({"summary": "환자가 두통을 호소합니다.", "summary_turn": "0"})

    engine._llm._local_request = AsyncMock(side_effect=respond)
    backend.service.rag = engine
    predict = backend.service.classifier.predict = Mock(
        side_effect=AssertionError("Advice must not call the display classifier")
    )
    response = backend.client.post(
        "/api/v1/rag/recommend",
        json={"conversation": [{"id": "0", "speaker": "caller", "text": "머리가 아파요."}]},
    )
    predict.assert_not_called()
    body = response.json()
    assert body["summary"] == "환자가 두통을 호소합니다."
    assert body["summary_provider"] == "llm"
    assert [item["field"] for item in body["advice"]] == [
        "symptom_detail:headache",
        "symptom_onset",
    ]
    assert body["questions"][0]["selection_origin"] == "developer_rule"
    assert "urgency" not in body and "manual_urgency" not in body
    assert engine._llm._local_request.await_count == 2
    turns = [caller("토했어요.")]
    preview = engine.preview_advice(turns, engine.recommend(turns))
    assert preview[0].field == "symptom_detail:nausea_vomiting"
    assert preview[0].suspected_symptom is None


def test_rag_503_after_finish_preserves_transcription_and_questions(backend, engine):
    calls = []

    async def summarize(turns, result):
        calls.append(1)
        return {
            "llm_status": "unavailable",
            "summary_provider": "unavailable",
            "llm_error_code": "UPSTREAM_UNAVAILABLE",
        }

    engine._llm = SimpleNamespace(
        extract_answers=AsyncMock(side_effect=lambda state, turns: state),
        generate_advice=AsyncMock(return_value=[0]),
        summarize=summarize,
        close=AsyncMock(),
    )
    backend.service.rag = engine
    backend.service.settings.rag_enabled = True
    with backend.client.websocket_connect("/api/v1/analysis/realtime") as socket:
        socket.send_json({"type": "start"})
        assert socket.receive_json()["type"] == "ready"
        socket.send_bytes(b"\x01\x00" * 8000)
        assert socket.receive_json()["stage"] == "audio"
        initial = socket.receive_json()
        assert initial["stage"] == "analysis"
        assert initial["data"]["rag"]["llm_status"] == "not_requested"
        assert initial["data"]["rag"]["summary"] is None
        assert initial["data"]["rag"]["questions"] and initial["data"]["local_questions"]
        assert initial["data"]["transcript"]["text"]
        socket.send_json({"type": "finish"})
        completed = socket.receive_json()
        assert completed["stage"] == "analysis"
        assert completed["data"]["rag"]["summary_provider"] == "unavailable"
        assert completed["data"]["rag"]["llm_error_code"] == "UPSTREAM_UNAVAILABLE"
        assert completed["data"]["rag"]["questions"]
        assert completed["data"]["rag"]["advice"] == initial["data"]["rag"]["advice"]
        assert socket.receive_json()["type"] == "finished"
    assert len(calls) == 1
    assert engine._llm.generate_advice.await_count == 1


def test_llm_summary_keeps_manual_safety_alerts(engine):
    turns = [caller("의식이 없고 숨을 안 쉬어요.")]
    original = engine.recommend(turns)
    engine._llm = SimpleNamespace(
        extract_answers=AsyncMock(side_effect=AssertionError("urgent rules must run alone")),
        summarize=AsyncMock(return_value={"summary": "요약", "summary_provider": "llm"}),
    )
    refined = asyncio.run(engine.refine(turns, original))
    assert refined.summary_provider == "llm"
    assert refined.requires_immediate_operator_review
    assert refined.safety_alerts == original.safety_alerts
    assert refined.questions == original.questions
    engine._llm.extract_answers.assert_not_called()


def test_voice_completion_uses_llm_summary(backend, engine):
    from app.schemas import AnalysisResponse, Transcript

    engine._llm = SimpleNamespace(
        extract_answers=AsyncMock(side_effect=lambda state, turns: state),
        generate_advice=AsyncMock(return_value=[0]),
        summarize=AsyncMock(
            return_value={
                "llm_status": "completed",
                "summary_provider": "llm",
                "summary": "두통 악화 신고",
            }
        ),
        close=AsyncMock(),
    )
    backend.service.rag = engine
    backend.service.settings.rag_enabled = True
    original = AnalysisResponse(
        transcript=Transcript(text="머리가 심하게 아파요.", provider="fixture"),
        analysis_provider="fixture",
    )
    result = asyncio.run(backend.service.complete(original))
    assert result.analysis.summary == result.rag.summary
    assert "urgency" not in result.analysis.model_dump()


@pytest.mark.parametrize("reply", ["아마 52요.", "52인지 53인지 모르겠어요.", "저는 52요."])
def test_uncertain_or_other_subject_does_not_call_model(engine, reply):
    turns = [
        Turn(id="1", speaker="operator", text="환자 연세가 어떻게 되세요?"),
        caller(reply, id="2"),
    ]
    engine.settings = Settings(_env_file=None, rag_llm_provider="openai_compatible")
    engine._llm = RagLLM(engine.settings)
    engine._llm._local_request = AsyncMock(side_effect=AssertionError("unexpected LLM call"))
    original = engine.recommend(turns)
    result = asyncio.run(engine.refine(turns, original, mode="questions"))
    assert result.state.fields["age"].status == "uncertain"
    engine._llm._local_request.assert_not_called()
