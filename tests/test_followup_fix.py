"""[실험] 후속 질문 규칙 보강 테스트 (try/followup-fix)."""

import pytest

from app.config import Settings
from app.rag.engine import RagEngine
from app.rag.schemas import Turn
from app.rag.state import update_state
from app.schemas import Symptom


def turn(i, speaker, text):
    return Turn(id=str(i), speaker=speaker, text=text)


@pytest.fixture(scope="module")
def real_engine():
    engine = RagEngine(Settings(_env_file=None, rag_llm_provider="disabled"))
    try:
        engine.store()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        pytest.skip("index supplied PDFs first")
    return engine


# --- 규칙만 (색인 없이) ---


def test_paraphrased_question_and_yes_with_detail_confirms_vomiting():
    turns = [
        turn(0, "caller", "엄마가 배가 아프대요"),
        turn(1, "operator", "토하셨어요?"),
        turn(2, "caller", "네 아까 한 번요"),
    ]
    state = update_state(turns, [])
    assert state.fields["vomiting"].status == "confirmed"
    assert state.fields["vomiting"].value == "yes"


def test_short_no_variant_is_an_answer():
    turns = [turn(0, "operator", "의식은 또렷하세요?"), turn(1, "caller", "아뇨 좀 멍해요")]
    state = update_state(turns, [])
    # 값(no→absent) 대응은 기존 규칙 그대로다. 여기선 답으로 인정되는지만 본다.
    assert state.fields["consciousness"].status == "confirmed"


def test_answer_detail_wins_over_yes_prefix():
    turns = [turn(0, "operator", "숨은 쉬세요?"), turn(1, "caller", "네, 숨은 잘 쉬어요.")]
    state = update_state(turns, [])
    assert state.fields["breathing"].status == "confirmed"
    assert state.fields["breathing"].value == "normal"


def test_bare_yes_to_negative_question_is_not_confirmed():
    turns = [turn(0, "operator", "토하지는 않았어요?"), turn(1, "caller", "네")]
    state = update_state(turns, [])
    assert state.fields["vomiting"].status == "unknown"


def test_answer_in_second_caller_turn_is_linked():
    turns = [
        turn(0, "operator", "환자분 의식은 있으세요?"),
        turn(1, "caller", "잠시만요"),
        turn(2, "caller", "네 대답은 해요"),
    ]
    state = update_state(turns, [])
    assert state.fields["consciousness"].value == "alert"


def test_unknown_speaker_question_counts_without_diarizer():
    turns = [turn(0, "unknown", "의식은 있으세요?"), turn(1, "unknown", "네, 말은 하세요.")]
    state = update_state(turns, [])
    assert state.fields["consciousness"].value == "alert"


def test_hazard_cue_marks_scene_safety_uncertain():
    turns = [turn(0, "caller", "칼에 찔렸어요. 찌른 사람이 아직 근처에 있어요.")]
    state = update_state(turns, [])
    assert state.fields["scene_safety"].status == "uncertain"


# --- 실제 매뉴얼 색인 ---


def fields(result):
    return [q.field for q in result.questions]


def test_paraphrased_vomiting_question_is_not_recommended_again(real_engine):
    turns = [
        turn(0, "caller", "엄마가 배가 아프대요"),
        turn(1, "operator", "토하셨어요?"),
        turn(2, "caller", "네 아까 토했어요"),
    ]
    result = real_engine.recommend(turns, semantic=False)
    assert result.state.fields["vomiting"].value == "yes"
    assert "vomiting" not in fields(result)


def test_symptom_model_vomiting_fills_state(real_engine):
    turns = [turn(0, "caller", "엄마가 아까부터 속이 계속 안 좋대요")]
    symptoms = [Symptom(code="nausea_vomiting", label="구토·오심", score=0.99)]
    result = real_engine.recommend(turns, symptoms, semantic=False)
    fact = result.state.fields["vomiting"]
    assert (fact.status, fact.value, fact.origin) == ("confirmed", "yes", "symptom_model")
    assert "vomiting" not in fields(result)


def test_dialogue_no_is_not_overwritten_by_symptom_model(real_engine):
    turns = [turn(0, "operator", "토하셨어요?"), turn(1, "caller", "아뇨 안 토했어요")]
    symptoms = [Symptom(code="nausea_vomiting", label="구토·오심", score=0.88)]
    result = real_engine.recommend(turns, symptoms, semantic=False)
    assert result.state.fields["vomiting"].value == "no"


def test_stabbing_report_does_not_put_safety_question_first(real_engine):
    turns = [
        turn(0, "caller", "서울역 앞인데요 사람이 칼에 찔렸어요."),
        turn(1, "operator", "환자분 의식 있으세요?"),
        turn(2, "caller", "네 의식은 있어요. 피가 많이 나요."),
    ]
    result = real_engine.recommend(turns, semantic=False)
    assert "P26" in result.state.protocol_ids
    assert "scene_safety" not in fields(result)


def test_stabbing_with_hazard_cue_asks_safety(real_engine):
    turns = [turn(0, "caller", "사람이 칼에 찔렸어요. 찌른 사람이 아직 근처에 있어요.")]
    result = real_engine.recommend(turns, semantic=False)
    assert fields(result)[0] == "scene_safety"


def test_traffic_collision_still_asks_safety(real_engine):
    result = real_engine.recommend([turn(0, "caller", "교통사고가 났어요.")], semantic=False)
    assert "scene_safety" in fields(result)


# --- ③ LLM 상태표 채우기 (HTTP는 가짜 응답) ---


def fill_with(monkeypatch, answer, turns, fields, state=None, base_url="http://127.0.0.1:11434/v1"):
    import asyncio
    import json

    import httpx

    from app.rag.llm import RagLLM

    settings = Settings(
        _env_file=None,
        rag_llm_provider="openai_compatible",
        rag_llm_base_url=base_url,
        rag_llm_compact_request=True,
    )
    sent = []

    async def post(self, url, **kwargs):
        sent.append(kwargs["json"])
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    llm = RagLLM(settings)
    state = state or update_state(turns, [])
    return asyncio.run(llm.fill_state(turns, state, fields)), sent


def test_llm_fill_confirms_field_with_caller_evidence(monkeypatch):
    turns = [
        turn(0, "operator", "환자분 상태는 어떠세요?"),
        turn(1, "caller", "지금 임신 8개월이에요"),
    ]
    filled, sent = fill_with(monkeypatch, {"f_1": "yes", "t_1": "1"}, turns, ["pregnancy"])
    fact = filled.fields["pregnancy"]
    assert (fact.status, fact.value, fact.origin, fact.turn_id) == (
        "confirmed",
        "yes",
        "llm_extraction",
        "1",
    )
    assert sent[0]["max_tokens"] < 100


def test_llm_fill_rejects_operator_evidence(monkeypatch):
    turns = [turn(0, "operator", "토하셨어요?"), turn(1, "caller", "잘 모르겠어요")]
    filled, _ = fill_with(monkeypatch, {"f_1": "yes", "t_1": "0"}, turns, ["vomiting"])
    assert filled.fields["vomiting"].status == "unknown"


def test_llm_fill_contradicting_rule_becomes_uncertain(monkeypatch):
    turns = [turn(0, "caller", "숨은 잘 쉬어요"), turn(1, "caller", "조금 헐떡여요")]
    filled, _ = fill_with(monkeypatch, {"f_1": "no", "t_1": "1"}, turns, ["breathing"])
    assert filled.fields["breathing"].status == "uncertain"


def test_llm_fill_failure_returns_none(monkeypatch):
    turns = [turn(0, "caller", "엄마가 아파요")]
    filled, _ = fill_with(monkeypatch, '{"f_1": "ye', turns, ["vomiting"])
    assert filled is None


def test_llm_fill_is_local_only(monkeypatch):
    turns = [turn(0, "caller", "엄마가 토했어요")]
    filled, sent = fill_with(
        monkeypatch,
        {"f_1": "yes", "t_1": "0"},
        turns,
        ["vomiting"],
        base_url="https://x.example/v1",
    )
    assert filled is None and sent == []


def test_llm_fill_rejects_inferred_consciousness(monkeypatch):
    # "머리가 아파요"는 의식 확인 답이 아니다 (실제 qwen3.5:4b가 이렇게 채운 사례).
    turns = [
        turn(0, "unknown", "머리가 너무 아파요."),
        turn(1, "unknown", "아니요, 이제는 안 아파요."),
    ]
    filled, _ = fill_with(monkeypatch, {"f_1": "yes", "t_1": "0"}, turns, ["consciousness"])
    assert filled.fields["consciousness"].status == "unknown"


# --- 규칙 질문 모드: 실시간 질문에 LLM을 쓰지 않는다 ---


def rule_engine(real_engine):
    settings = Settings(
        _env_file=None,
        rag_llm_provider="openai_compatible",
        rag_llm_base_url="http://127.0.0.1:11434/v1",
        rag_llm_compact_request=True,
        rag_rule_questions=True,
    )
    engine = RagEngine(settings)
    engine._store = real_engine.store()
    return engine


def test_rule_mode_questions_skip_llm(real_engine):
    import asyncio
    from types import SimpleNamespace

    engine = rule_engine(real_engine)

    async def forbidden(*args, **kwargs):
        raise AssertionError("실시간 질문 경로에서 LLM을 부르면 안 된다")

    engine._llm = SimpleNamespace(enrich=forbidden, fill_state=forbidden)
    turns = [turn(0, "caller", "엄마가 머리가 너무 아프대요")]
    base = engine.recommend(turns, semantic=False)
    result = asyncio.run(engine.refine(turns, base, mode="questions")).for_client()
    assert result.question_source == "rule" and result.questions
    assert all(q.selection_origin == "developer_rule" for q in result.questions)
    assert any(q.criteria for q in result.questions)


def test_rule_mode_combined_asks_llm_for_summary_only(real_engine):
    import asyncio
    from types import SimpleNamespace

    from app.rag.enrichment import Enrichment

    engine = rule_engine(real_engine)
    calls = []

    async def enrich(turns, result, context=None, **options):
        calls.append(options)
        return Enrichment(state=result.state, status="completed", summary="두통 신고.")

    engine._llm = SimpleNamespace(enrich=enrich)
    turns = [turn(0, "caller", "엄마가 머리가 너무 아프대요")]
    base = engine.recommend(turns, semantic=False)
    result = asyncio.run(engine.refine(turns, base)).for_client()
    assert calls == [{"summary_only": True}]
    assert result.summary == "두통 신고." and result.questions


def test_rule_mode_recommend_without_llm_is_shown(real_engine):
    engine = rule_engine(real_engine)
    turns = [turn(0, "caller", "엄마가 머리가 너무 아프대요")]
    shown = engine.recommend(turns, semantic=False).for_client()
    assert shown.questions and "판정이 아니며" in shown.message


# --- 위치·회신번호는 상태로만, 나이는 나이 조건 질문이 있을 때만 ---


def hide_engine(real_engine):
    engine = RagEngine(Settings(_env_file=None, rag_hide_intro_questions=True))
    engine._store = real_engine.store()
    return engine


def test_hidden_intro_fields_are_not_recommended(real_engine):
    engine = hide_engine(real_engine)
    turns = [turn(0, "caller", "엄마가 머리가 너무 아프대요")]
    result = engine.recommend(turns, semantic=False)
    assert {"location", "callback"}.isdisjoint(q.field for q in result._candidates or [])
    assert {"location", "callback"}.isdisjoint(q.field for q in result.questions)


def test_age_only_with_age_conditioned_question(real_engine):
    engine = hide_engine(real_engine)
    headache = [turn(0, "caller", "엄마가 머리가 너무 아프대요")]
    belly = [turn(0, "caller", "엄마가 배가 너무 아프대요")]
    pain = [Symptom(code="abdominal_pain", label="복통", score=1.0)]
    no_age = engine.recommend(headache, semantic=False)
    with_age = engine.recommend(belly, pain, semantic=False)
    assert "age" not in {q.field for q in no_age._candidates or no_age.questions}
    assert "age" in {q.field for q in with_age._candidates or with_age.questions}


# --- 규칙 + LLM 답 판정(비교 버전) ---


def test_answer_check_targets_only_rule_missed_answers():
    from app.rag.answer_check import open_answers

    turns = [
        turn(0, "operator", "의식은 있으세요?"),
        turn(1, "caller", "부르니까 고개를 끄덕여요"),
        turn(2, "operator", "토하셨어요?"),
        turn(3, "caller", "네 두 번 토했어요"),
    ]
    state = update_state(turns, [])
    targets = {field for field, _, _ in open_answers(turns, state)}
    assert targets == {"consciousness"}


def test_answer_check_requires_real_caller_turn():
    from app.rag.answer_check import to_observation

    replies = [turn(1, "caller", "부르니까 고개를 끄덕여요")]
    good = to_observation("consciousness", {"answer": "yes", "turn": 1}, replies)
    assert good.value == "alert" and good.turn_id == "1"
    assert to_observation("consciousness", {"answer": "yes", "turn": 2}, replies) is None
    assert to_observation("consciousness", {"answer": "unknown", "turn": 1}, replies) is None
    assert to_observation("consciousness", None, replies) is None
    question = [turn(1, "caller", "의식이요?")]
    assert to_observation("consciousness", {"answer": "yes", "turn": 1}, question) is None


def test_answer_check_is_local_only():
    from app.rag.answer_check import AnswerChecker

    remote = Settings(
        _env_file=None,
        rag_llm_provider="openai_compatible",
        rag_llm_model="m",
        rag_llm_base_url="https://example.com/v1",
    )
    assert not AnswerChecker(remote).usable()


# --- 증상 연계 질문 + 상황 태그 모드 ---


def symptom_engine(**update):
    return RagEngine(Settings(_env_file=None, rag_symptom_questions=True, **update))


def sym(code, label="x"):
    return Symptom(code=code, label=label, score=1.0)


def test_symptom_mode_uses_linked_questions_without_manual_store():
    engine = symptom_engine()
    engine._store = None
    engine.store = lambda: (_ for _ in ()).throw(AssertionError("매뉴얼 경로를 쓰면 안 된다"))
    turns = [turn(0, "caller", "아이가 열이 나요")]
    result = engine.recommend(turns, [sym("fever", "고열")]).for_client()
    assert result.question_source == "symptom"
    assert result.retrieval["mode"] == "symptom_sheet"
    assert [q.field for q in result.questions][:2] == ["fever_temp", "fever_danger"]
    assert {"location", "callback", "consciousness", "breathing"}.isdisjoint(
        q.field for q in result.questions
    )


def test_symptom_mode_skips_answered_and_asked_fields():
    engine = symptom_engine()
    turns = [
        turn(0, "caller", "아이가 열이 39도까지 나요"),
        turn(1, "operator", "언제부터요?"),
        turn(2, "caller", "어제부터요"),
    ]
    fields = [q.field for q in engine.recommend(turns, [sym("fever")]).questions]
    assert "fever_temp" not in fields and "onset" not in fields
    assert "fever_danger" in fields


def test_symptom_mode_b_confirm_then_linked_questions():
    engine = symptom_engine()
    est = [sym("abdominal_pain")]
    first = engine.recommend([turn(0, "caller", "엄마가 토하세요")], [], estimates=est)
    assert [q.field for q in first.questions] == ["confirm:abdominal_pain"]
    turns = [
        turn(0, "caller", "엄마가 토하세요"),
        turn(1, "operator", "혹시 배도 아프세요?"),
        turn(2, "caller", "네 배가 아프대요"),
    ]
    after = engine.recommend(turns, [], estimates=est)
    assert "gi_bleeding" in {q.field for q in after.questions}
    denied = [turn(1, "operator", "혹시 배도 아프세요?"), turn(2, "caller", "아니요")]
    assert not engine.recommend([turn(0, "caller", "토해요"), *denied], [], estimates=est).questions


def test_symptom_mode_tags_off_by_default():
    caller = [turn(0, "caller", "차에 치였어요")]
    assert not symptom_engine().recommend(caller, []).questions


def test_symptom_mode_tags_only_from_caller_words():
    engine = symptom_engine(rag_symptom_tag_questions=True)
    caller = [turn(0, "caller", "차에 치였어요")]
    assert "trapped" in {q.field for q in engine.recommend(caller, []).questions}
    operator = [turn(0, "operator", "교통사고예요?"), turn(1, "caller", "아니요 그냥 아파요")]
    assert not engine.recommend(operator, []).questions
    apartment = [turn(0, "caller", "여기 해양수산부 건물 앞이에요")]
    assert not engine.recommend(apartment, []).questions


def test_symptom_mode_conditional_needs_state_values():
    engine = symptom_engine()
    pain = [sym("abdominal_pain")]
    plain = [turn(0, "caller", "배가 아파요")]
    assert "pregnancy_possible" not in {q.field for q in engine.recommend(plain, pain)._candidates}
    woman = [turn(0, "caller", "제가 서른 살 여자인데 배가 아파요")]
    state = update_state(woman, [])
    state.fields["age"].status, state.fields["age"].value = "confirmed", "30"
    state.fields["sex"].status, state.fields["sex"].value = "confirmed", "female"
    fields = {q.field for q in engine.recommend(woman, pain, state=state)._candidates}
    assert "pregnancy_possible" in fields


def test_symptom_mode_urgent_keeps_alert_and_no_questions():
    engine = symptom_engine()
    turns = [turn(0, "caller", "아빠가 쓰러졌는데 의식이 없어요")]
    result = engine.recommend(turns, [])
    assert result.requires_immediate_operator_review and not result.questions


def test_summary_numbers_accept_korean_spoken_numbers():
    from app.rag.enrichment import numbers_supported

    assert numbers_supported("9세 아이", "아홉살 이요")
    assert numbers_supported("92세 어머니", "구십이 세 어머니예요")
    assert numbers_supported("50~60대 남성", "오륙십대 남자분이요")
    assert numbers_supported("119를 신고함", "아파요")
    assert not numbers_supported("40도 고열", "삼십팔 도예요")  # 지어낸 숫자는 막는다


def test_summary_drops_turn_id_notes():
    from app.rag.enrichment import EVIDENCE_NOTE

    assert EVIDENCE_NOTE.sub("", "머리가 아프다. (u5, u29, u31)") == "머리가 아프다."
    assert EVIDENCE_NOTE.sub("", "열상. (근거: u1, u3)") == "열상."
    assert EVIDENCE_NOTE.sub("", "혈압 (200) 유지") == "혈압 (200) 유지"
