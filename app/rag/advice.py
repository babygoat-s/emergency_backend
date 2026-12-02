"""Select confirmation topics and retrieve examples by their catalog field."""

import re

from app.rag.dialogue import normalized
from app.rag.enrichment import reported_text
from app.rag.question_bank import (
    SYMPTOM_PRESENCE,
    SYMPTOM_WORDS,
    estimate_question_is_open,
    reported_protocol,
)
from app.rag.rules import SYMPTOM_PROTOCOLS
from app.rag.schemas import Advice, Observation

CONFIRMATION_TOPICS = {
    "consciousness": "환자의 현재 의식 상태를 확인하세요.",
    "breathing": "환자의 현재 호흡 상태를 확인하세요.",
    "scene_safety": "신고자가 있는 곳의 안전 여부를 확인하세요.",
    "location": "환자의 정확한 위치를 확인하세요.",
    "callback": "신고자에게 다시 연락할 수 있는 전화번호를 확인하세요.",
    "chief_complaint": "환자에게 무슨 일이 있었는지 확인하세요.",
    "age": "환자의 나이를 확인하세요.",
    "with_patient": "신고자가 환자 곁에 있는지 확인하세요.",
    "symptom_onset": "증상이 처음 시작된 시점을 확인하세요.",
    "speech_difficulty": "환자의 말이나 발음에 변화가 있는지 확인하세요.",
    "paralysis": "환자의 얼굴이나 팔다리에 마비가 있는지 확인하세요.",
    "sensory_change": "환자의 팔다리에 저림이나 감각 변화가 있는지 확인하세요.",
    "seizure": "환자에게 경련이 있었는지 확인하세요.",
    "syncope": "환자가 의식을 잃고 쓰러진 적이 있는지 확인하세요.",
    "repeated_syncope": "환자가 의식을 잃고 쓰러진 횟수를 확인하세요.",
    "vomiting": "환자가 구토했는지 확인하세요.",
    "chest_pain": "환자에게 가슴 통증이 있는지 확인하세요.",
    "severe_bleeding": "환자의 출혈 정도를 확인하세요.",
    "trauma": "환자에게 외상이 있는지 확인하세요.",
    "patient_count": "환자 수를 확인하세요.",
}

SAFETY_FIELDS = {"consciousness", "breathing", "scene_safety"}
INTAKE_FIELDS = ("consciousness", "breathing", "location", "callback", "chief_complaint", "age")
SYMPTOM_TOPICS = {
    "fever": "환자에게 발열이 있는지 확인하세요.",
    "nausea_vomiting": "환자에게 오심이나 구토가 있었는지 확인하세요.",
    "headache": "환자에게 두통이 동반되는지 확인하세요.",
    "abdominal_pain": "환자에게 복통이 동반되는지 확인하세요.",
    "dizziness": "환자에게 어지럼이 동반되는지 확인하세요.",
    "laceration": "환자에게 찢어진 상처가 있는지 확인하세요.",
    "general_weakness": "환자에게 기력이 떨어지는 변화가 있었는지 확인하세요.",
    "breathing_difficulty": "환자가 숨쉬기 힘들어하는지 확인하세요.",
}


SYMPTOM_DETAIL = "symptom_detail:"
DETAIL_TOPICS = {
    "fever": ("seizure", "발열과 함께 경련이 있었는지 확인하세요."),
    "nausea_vomiting": ("P10-P021-Q05", "구토에 피가 섞였는지 확인하세요."),
    "headache": ("P03-P013-Q04", "두통이 갑자기 시작됐는지 확인하세요."),
    "abdominal_pain": ("trauma", "복통이 생기기 전에 배를 다친 일이 있었는지 확인하세요."),
    "dizziness": ("syncope", "어지럼과 함께 의식을 잃은 적이 있는지 확인하세요."),
    "laceration": ("severe_bleeding", "찢어진 상처에서 출혈이 심한지 확인하세요."),
    "general_weakness": ("symptom_onset", "기력이 떨어지기 시작한 시점을 확인하세요."),
    "breathing_difficulty": ("P15-P027-Q02", "숨이 찬 환자가 말을 이어갈 수 있는지 확인하세요."),
}


def is_open(field, state):
    fact = state.fields.get(field, Observation())
    return fact.status != "confirmed" and (
        (field, "presence") not in state._asked_facets or fact.status == "uncertain"
    )


def reported_symptom_codes(state):
    codes = set()
    for code, protocol in SYMPTOM_PROTOCOLS.items():
        if not reported_protocol(state, protocol):
            continue
        # P18 covers two symptoms. P29 also covers bleeding without a laceration.
        if protocol in {"P18", "P29"} and not re.search(
            SYMPTOM_WORDS[code], state.fields[f"protocol:{protocol}"].evidence or ""
        ):
            continue
        codes.add(code)
    return codes


def advice_options(turns, result, candidates, estimates):
    state = result.state
    if not reported_text(turns) and not state._answer_pairs:
        return {}, ()
    urgent = result.requires_immediate_operator_review
    candidate_fields = {entry.field for entry in candidates}
    intake = ("location", "callback") if urgent else INTAKE_FIELDS
    general = {
        field: CONFIRMATION_TOPICS[field]
        for field in intake
        if field in candidate_fields or is_open(field, state)
    }
    related = {}
    if not urgent:
        reported = reported_symptom_codes(state)
        for code in sorted(reported):
            field, text = DETAIL_TOPICS[code]
            if is_open(field, state):
                related[f"{SYMPTOM_DETAIL}{code}"] = text
        for estimate in estimates:
            code = estimate.code
            field = f"{SYMPTOM_PRESENCE}{code}"
            if code in SYMPTOM_TOPICS and estimate_question_is_open(field, turns, reported):
                related[field] = SYMPTOM_TOPICS[code]

    for entry in candidates:
        if text := CONFIRMATION_TOPICS.get(entry.field):
            target = (
                related
                if entry.source.protocol_id != "INTRO" and entry.field not in SAFETY_FIELDS
                else general
            )
            target.setdefault(entry.field, text)
    if not urgent and reported and is_open("symptom_onset", state):
        if f"{SYMPTOM_DETAIL}general_weakness" not in related:
            related.setdefault("symptom_onset", CONFIRMATION_TOPICS["symptom_onset"])

    options = dict(list({**related, **general}.items())[:14])
    preferred = tuple(index for index, field in enumerate(options) if field in related)
    return options, preferred


def advice_with_examples(options, checks, candidates, *, estimates=()):
    topics = list(options.items())
    suspected = {f"{SYMPTOM_PRESENCE}{estimate.code}": estimate.label for estimate in estimates}
    advice = []
    used_checks = set()
    for index in dict.fromkeys(checks):
        if not 0 <= index < len(topics):
            continue
        field, text = topics[index]
        protocol = None
        if field.startswith(SYMPTOM_DETAIL):
            code = field.removeprefix(SYMPTOM_DETAIL)
            search_field = DETAIL_TOPICS[code][0]
            protocol = SYMPTOM_PROTOCOLS[code]
        else:
            search_field = "vomiting" if field == f"{SYMPTOM_PRESENCE}nausea_vomiting" else field
        if search_field in used_checks:
            continue
        used_checks.add(search_field)
        examples = {}
        for entry in candidates:
            if entry.field == search_field and (
                protocol is None or entry.source.protocol_id == protocol
            ):
                examples.setdefault(normalized(entry.question), entry.question)
            if len(examples) == 2:
                break
        advice.append(
            Advice(
                field=field,
                text=text,
                examples=list(examples.values()),
                suspected_symptom=suspected.get(field),
            )
        )
        if len(advice) == 2:
            break
    return advice
