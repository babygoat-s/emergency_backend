import re

from app.rag.extract import compact
from app.rag.question_bank import QUESTION_FOCUS, local_question
from app.rag.rules import PROTOCOL_ALIASES, field_for
from app.rag.schemas import ConsultationState, ManualChunk, Observation, Turn

BASE_FIELDS = [
    "location",
    "callback",
    "chief_complaint",
    "age",
    "sex",
    "consciousness",
    "breathing",
    "scene_safety",
    "with_patient",
    "patient_count",
    "seizure",
    "syncope",
    "vomiting",
    "chest_pain",
    "severe_bleeding",
    "pregnancy",
    "trauma",
    "speech_difficulty",
    "paralysis",
    "sensory_change",
    "symptom_onset",
    "controlled_laceration",
    "medication_exposure",
    "alcohol_exposure",
    "repeated_syncope",
]
FACT_PATTERNS = {
    "speech_difficulty": [
        ("no", r"말.*(?:문제 없|잘 하)|발음.*정확"),
        ("yes", r"말을?\s*(?:못하|못해)|발음.*(?:이상|부정확|안 되|어눌)"),
    ],
    "paralysis": [
        ("no", r"마비.*(?:없|아니|않)"),
        ("yes", r"(?:얼굴|팔|다리|사지).{0,12}마비|마비(?:가|는|이)?\s*(?:왔|생|있|됐|되|온)"),
    ],
    "sensory_change": [
        ("no", r"저리.*않|저린.*없|감각.*정상"),
        ("yes", r"(?:팔|다리|사지|손|발).*(?:저리|저린)|감각.*이상"),
    ],
    "consciousness": [
        ("absent", r"(?:의식|반응)(?:이|은|가)?\s*없|깨워도.*(?:안|못).*일어"),
        ("altered", r"의식.*(?:흐리|혼미|명료하지|또렷하지)"),
        ("alert", r"의식(?:이|은)?\s*(?:있|또렷|명료)|정신(?:이|은)?\s*또렷"),
    ],
    "breathing": [
        (
            "absent",
            r"숨(?:을|은|도)?\s*(?:안|못)\s*쉬|호흡(?:이|은)?\s*없"
            r"|숨(?:을|은|도)?\s*(?:전혀\s*)?쉬지 않",
        ),
        (
            "abnormal",
            r"호흡(?:이|은)?\s*비정상|숨(?:이|은)?\s*차|숨.*쉬기.*(?:어려|힘들)"
            r"|숨.*(?:못\s*쉬겠|잘\s*못\s*쉬)|호흡곤란",
        ),
        ("normal", r"호흡(?:이|은)?\s*정상|숨(?:을|은)?\s*(?:잘|정상적으로)\s*쉬"),
        ("present", r"숨(?:을|은)?\s*쉬|호흡(?:이|은)?\s*있"),
    ],
    "scene_safety": [
        ("no", r"(?:주변|현장|저는|저도).*(?:위험|안전하지)"),
        ("yes", r"(?:주변|현장|저는|저도).*안전(?:해|합|한)"),
    ],
    "with_patient": [
        ("no", r"환자.*(?:함께|옆에).*없|환자.*떨어져"),
        ("yes", r"환자.*(?:함께|옆에).*있"),
    ],
    "vomiting": [
        ("no", r"구토.*없|토하지 않|토는 안|안 토"),
        ("yes", r"구토.*있|토하고|토해|토했|토한다고|토하는|구역질"),
    ],
    "seizure": [("no", r"경련.*없|경련.*안 해"), ("yes", r"경련.*(?:하|했|있)|발작.*(?:하|했|있)")],
    "syncope": [("no", r"실신.*없|실신.*안 했"), ("yes", r"실신.*(?:했|있)")],
    "chest_pain": [
        ("no", r"가슴.{0,25}(?:안 아|아프지(?:는)?\s*않)|흉통.*없|가슴 통증.*없"),
        ("yes", r"가슴.*아프|가슴이 아|흉통.*있|가슴 통증.*있"),
    ],
    "severe_bleeding": [("yes", r"피가.*(?:많이|계속)|출혈.*심"), ("no", r"출혈.*없|피.*안 나")],
    "pregnancy": [("no", r"임신.*아니|임신.*안 했"), ("yes", r"임신.*(?:중|했|맞)")],
    "controlled_laceration": [
        ("no", r"(?:열상|찢어진).*(?:지혈.*(?:안|못|되지 않)|피.*계속)"),
        ("yes", r"(?:열상|찢어진 상처).*(?:지혈됐|지혈되었|피가 멈췄)"),
    ],
    "medication_exposure": [
        ("no", r"약.{0,14}(?:안 먹|먹지 않|복용하지 않)"),
        ("yes", r"약(?:물)?(?:을|은)?\s*(?:(?:너무|많이|과량)\s*)?(?:먹었|먹고|복용했|복용한)"),
    ],
    "alcohol_exposure": [
        ("no", r"술.{0,14}(?:안 마|마시지 않|먹지 않)"),
        ("yes", r"술을?\s*(?:(?:많이|너무)\s*)?(?:마셨|마시고|먹었|먹고)"),
    ],
    "repeated_syncope": [
        ("no", r"실신.*없|실신하지 않"),
        ("yes", r"(?:[2-9]|두|세|네|여러)\s*(?:번|차례).{0,12}(?:실신|의식을 잃)"),
    ],
}
# [실험] 네/아니요로 시작하는 답 ("네, 말은 하세요", "아뇨 안 토했어요")
ANSWER_PREFIX = re.compile(
    r"^(?:(?P<yes>네|예|응|어|맞아요|맞습니다|그래요)|(?P<no>아니요|아니오|아뇨|아니|아닙니다))"
    r"(?=[\s.,!~]|$)"
)
# [실험] 현장 위험 단서. 이런 말이 있을 때만 현장 안전을 신고자에게 묻는다 (docs/RAG.md 106행).
SCENE_HAZARD = re.compile(
    r"가해자|범인|때린\s*사람|찌른\s*사람|(?:칼|흉기|무기).{0,6}(?:든|들고|휘두)"
    r"|아직.{0,8}(?:근처|옆에|있어|있어요)|불이\s*(?:났|나|붙)|연기|가스|타는\s*냄새"
    r"|도로|차(?:가|들이|도)\s*(?:다니|지나|많)|감전|전선|물에\s*(?:빠|잠)|무너|붕괴|폭발|위험해"
)
QUESTION_SHAPE = re.compile(r"[?？]|습니까|나요|세요|어요\?|인가요")
UNCERTAINTY = re.compile(r"모르|불확실|같아|같습|아마|확인.*(?:안|못)|잘 안 보")
ABSENCE_EXCEPTION = re.compile(
    r"없었(?:던|지만|는데|다가)|없(?:으면|을 때)|쉬(?:면|는다면|겠)|않(?:으면|을 때|다가)"
    r"|(?:없는|쉬는|않는)\s*(?:건|것은|상태는)\s*아니"
)


def apply_observation(
    state: ConsultationState, field: str, observation: Observation, *, current=False
):
    previous = state.fields.get(field, Observation())
    if previous.status == "confirmed" and previous.value != observation.value and not current:
        observation.status = "uncertain"
    state.fields[field] = observation


def update_state(
    turns: list[Turn], questions: list[ManualChunk], previous=None
) -> ConsultationState:
    fields = set(BASE_FIELDS) | {field_for(q) for q in questions}
    state = ConsultationState(fields={key: Observation() for key in sorted(fields)})
    lookup = {turn.id: turn for turn in turns}
    if len(lookup) != len(turns):
        raise ValueError("Duplicate conversation turn IDs")
    if sum(len(t.text) for t in turns) > 20000:
        raise ValueError("Conversation exceeds 20000 characters")
    if previous:
        for key, fact in previous.fields.items():
            turn = lookup.get(fact.turn_id)
            if key in fields and turn and fact.evidence and fact.evidence in turn.text:
                state.fields[key] = fact.model_copy(deep=True)
    pending_field = None
    pending_normal_breathing = False
    pending_text_answer = False
    pending_negative = False
    pending_turns_left = 0
    protocols = set()
    for turn in turns:
        text = turn.text.strip()
        # [실험] 화자 모델이 없으면 화자가 모두 unknown이라,
        # 질문 모양의 unknown 발화도 질문으로 본다.
        is_question = turn.speaker == "operator" or (turn.speaker == "unknown" and "?" in text)
        if is_question:
            if "?" in text or re.search(r"습니까|나요|세요", text):
                pending_negative = False
                for question in questions:
                    phrase = compact(re.sub(r"^\([^)]*\)|^[a-d][.]", "", question.text))
                    phrased = compact(local_question(question))
                    if (phrase and phrase in compact(text)) or (
                        phrased and phrased in compact(text)
                    ):
                        state.asked_question_ids.append(question.source.question_id)
                        pending_field = field_for(question)
                        pending_normal_breathing = (
                            pending_field == "breathing" and "정상" in question.text
                        )
                        pending_text_answer = bool(
                            re.search(r"언제|어디|얼마|무엇|몇 |어떻게", question.text)
                        )
                # [실험] 매뉴얼 문장과 달라도 칸별 핵심어로 무엇을 물었는지 판단한다.
                if pending_field is None:
                    for field, pattern in QUESTION_FOCUS.items():
                        if field in {"repeated_syncope", "symptom_onset"}:
                            continue
                        if re.search(pattern, text):
                            pending_field = field
                            pending_normal_breathing = field == "breathing" and bool(
                                re.search(r"잘|정상|평소", text)
                            )
                            pending_text_answer = bool(
                                re.search(r"언제|어디|얼마|무엇|몇 |어떻게", text)
                            )
                            state.asked_question_ids.extend(
                                q.source.question_id for q in questions if field_for(q) == field
                            )
                            # "토하지는 않았어요?"에 "네"만 답하면 뜻이 애매하므로 확정하지 않는다.
                            pending_negative = bool(re.search(r"않|안\s|없", text))
                            break
                pending_turns_left = 2
            continue
        # Questions and quoted instructions are never treated as patient answers.
        if "?" in text or re.search(r"습니까|인가요|나요$", text):
            continue
        current = bool(re.search(r"지금|현재|이제|정정|아니고", text))

        def record(field, value, evidence=text):
            apply_observation(
                state,
                field,
                Observation(
                    status="uncertain" if UNCERTAINTY.search(evidence) else "confirmed",
                    value=value,
                    evidence=evidence[:1000],
                    turn_id=turn.id,
                ),
                current=current or field == "chief_complaint",
            )

        answer_field, answer_value = None, None
        prefix = ANSWER_PREFIX.match(text)
        if pending_field and not pending_text_answer and prefix and not pending_negative:
            value = "no" if prefix.group("no") else "yes"
            if pending_field == "consciousness":
                value = "absent" if value == "no" else "alert"
            if pending_field == "breathing":
                if pending_normal_breathing:
                    value = "abnormal" if value == "no" else "normal"
                else:
                    value = "absent" if value == "no" else "present"
            # 답 안의 구체적인 내용(예: "숨은 잘 쉬어요")이 있으면 그쪽을 먼저 따르도록
            # 뒤에서 기록한다.
            answer_field, answer_value = pending_field, value
            pending_field = None
        elif pending_field and pending_text_answer:
            record(pending_field, text[:500])
            pending_field = None
        # [실험] 질문 직후 신고자 발화 2개까지 답으로 본다.
        pending_turns_left -= 1
        if pending_turns_left <= 0:
            pending_field = None
            pending_negative = False
        clauses = [
            part.strip()
            for part in re.split(r"[.!?,\n]|(?<=고)\s+|(?<=며)\s+|(?<=는데)\s+(?=지금|현재)", text)
            if part.strip()
        ]
        for clause in clauses:
            if re.search(r"예전에|작년에|과거에|다른 환자|가족력", clause):
                continue
            hazard = SCENE_HAZARD.search(clause)
            if hazard and state.fields.get("scene_safety", Observation()).status == "unknown":
                state.fields["scene_safety"] = Observation(
                    status="uncertain", value="hazard_cue", evidence=clause[:1000], turn_id=turn.id
                )
            for field, patterns in FACT_PATTERNS.items():
                for value, pattern in patterns:
                    if value == "absent" and ABSENCE_EXCEPTION.search(clause):
                        continue
                    if re.search(pattern, clause):
                        record(field, value, clause)
                        break
            for protocol, aliases in PROTOCOL_ALIASES.items():
                if any(alias in clause for alias in aliases):
                    if protocol == "P12" and re.search(r"쓰러질|실신할|잃을\s*뻔|잃지", clause):
                        continue
                    if not re.search(r"안 아|없|아니|안 해|하지 않|아프지(?:는)?\s*않", clause):
                        protocols.add(protocol)
                        record("chief_complaint", text[:500], clause)
                        record(f"protocol:{protocol}", "yes", clause)
            if re.search(r"마비|발음|저리|증상", clause):
                onset = re.search(r"\d+\s*(?:분|시간|일)\s*전|방금|오늘\s*아침|어제", clause)
                if onset:
                    record("symptom_onset", onset[0], clause)
            paralysis = state.fields.get("paralysis", Observation())
            if paralysis.value == "yes":
                protocols.add("P02")
        if answer_field and state.fields.get(answer_field, Observation()).turn_id != turn.id:
            record(answer_field, answer_value)
        age = re.search(r"(?<!\d)(\d{1,3})\s*(?:살|세)(?!요)", text)
        if age and int(age[1]) <= 120:
            record("age", age[1], next(part for part in clauses if age[0] in part))
        phone = re.search(r"(?<!\d)0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}(?!\d)", text)
        if phone:
            record("callback", phone[0], phone[0])
        location = re.search(
            r"(?:주소는|위치는|여기는)\s*(.{3,100}?)(?:입니다|이에요|예요|에요|[.!]|$)", text
        )
        if location:
            record("location", location[1].strip(), location[0])
        if re.search(r"여자|여성", text):
            record("sex", "female")
        elif re.search(r"남자|남성", text):
            record("sex", "male")
        count = re.search(r"(?:환자(?:는|가)?\s*)?(\d+)\s*명", text)
        if count:
            record("patient_count", count[1])
    state.protocol_ids = sorted(protocols)
    relevant_fields = set(BASE_FIELDS) | {
        field_for(question)
        for question in questions
        if question.source.protocol_id in {"INTRO", *protocols}
    }
    state.fields = {
        key: value
        for key, value in state.fields.items()
        if key in relevant_fields or key.startswith("protocol:") or value.status != "unknown"
    }
    state.asked_question_ids = list(dict.fromkeys(state.asked_question_ids))
    return state
