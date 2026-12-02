import re
from dataclasses import dataclass

from app.rag.dialogue import QUESTION_END, REPORT_QUESTION, AskedQuestion, QuestionMatcher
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
        ("alert", r"의식(?:이|은)?\s*(?:또렷|명료)|정신(?:이|은)?\s*또렷"),
        ("present", r"의식(?:이|은)?\s*있|정신(?:이|은)?\s*있"),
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
            r"|숨.*(?:못\s*쉬겠|잘\s*못\s*쉬)|호흡곤란|호흡.*(?:안\s*좋|불규칙)",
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
        ("no", r"구토.*없|토하지 않|토한\s*적(?:은|이)?\s*없|토는 안|안 토"),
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
UNCERTAINTY = re.compile(
    r"모르|불확실|같아|같습|같은데|같기도|아마|확인.*(?:안|못)|잘 안 보|글쎄|"
    r"잘\s*안\s*들|애매|기억.*(?:안|못)|확실하지|업어요|안\s*쉬는지|있는지|쯤|직접.*(?:못|아니)"
)
ABSENCE_EXCEPTION = re.compile(
    r"없었(?:던|지만|는데|다가)|없(?:으면|을 때)|쉬(?:면|는다면|겠)|않(?:으면|을 때|다가)"
    r"|(?:없는|쉬는|않는)\s*(?:건|것은|상태는)\s*아니"
)
NEGATED_REPORT = re.compile(
    r"없|아니|않|(?<![가-힣])안\s*(?:아프|아파|해|했|나|토|쉬|생겨)|토는\s*안|"
    r"잃을\s*뻔|쓰러질|실신할"
)
HISTORICAL = re.compile(r"예전에|작년에|과거에|평소에|다른 환자|가족력")
POSITIVE = re.compile(r"(?:네|넵|예|예예|네네|맞아요|맞습니다|그렇습니다|그래요|응)[.!…\s]*")
NEGATIVE = re.compile(r"(?:아뇨|아니요|아니오|아니에요|아닙니다)[.!…\s]*")
ACKNOWLEDGEMENT = re.compile(r"(?:알겠습니다|잠시만요|잠깐만요|여보세요|음|어)[.!…\s]*")
CLAUSES = re.compile(r"[.!?,\n]|(?<=고)\s+|(?<=며)\s+|(?<=는데)\s+(?=지금|현재)")
AGE = re.compile(r"(?<!\d)(\d{1,3})\s*(?:살|세)(?!요)")
PHONE = re.compile(r"(?<!\d)0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}(?!\d)")
ONSET = re.compile(
    r"\d+\s*(?:분|시간|일)\s*전|(?:오전|오후)?\s*\d{1,2}\s*시(?:\s*\d{1,2}\s*분)?|"
    r"방금|오늘\s*(?:아침|점심|저녁|새벽)|어제|그제"
)
ADDRESS = re.compile(
    r"(?:주소는|위치는|여기는)\s*(.{3,100}?)(?:입니다|이에요|예요|에요|[.!]|$)|"
    r"((?:[가-힣\d]+(?:특별시|광역시|시|군|구|읍|면|동|로|길)\s*){1,6}\d+(?:-\d+)?)"
)


@dataclass(frozen=True)
class AnswerPair:
    question: AskedQuestion
    prompt: str
    reply: str
    turn_id: str


def apply_observation(state, field, observation, *, current=False):
    previous = state.fields.get(field, Observation())
    if previous.status == "confirmed" and previous.value != observation.value and not current:
        # A general proof of presence does not erase previously reported quality.
        if observation.value == "present" and previous.value in {
            "normal",
            "abnormal",
            "alert",
            "altered",
        }:
            return
        if previous.value != "present" or observation.value not in {
            "normal",
            "abnormal",
            "alert",
            "altered",
        }:
            observation.status = "uncertain"
    state.fields[field] = observation


def fact_value(field, text):
    if ABSENCE_EXCEPTION.search(text) or HISTORICAL.search(text):
        return None
    patterns = FACT_PATTERNS.get(field, ())
    values = [value for value, pattern in patterns if re.search(pattern, text)]
    if values:
        value = values[0]
        if value not in {"no", "absent", "abnormal", "altered"} and NEGATED_REPORT.search(text):
            # A positive keyword in a negative clause is not evidence of presence.
            if field not in {"scene_safety", "with_patient", "controlled_laceration"}:
                return None
        return value
    return None


def answer_value(question, text):
    field = question.field
    text = text.strip()
    if UNCERTAINTY.search(text) or ACKNOWLEDGEMENT.fullmatch(text):
        return None
    if POSITIVE.fullmatch(text) or NEGATIVE.fullmatch(text):
        if question.open_ended:
            return None
        return (question.affirmative if POSITIVE.fullmatch(text) else question.negative) or None
    if not question.open_ended and question.facet == "presence":
        if re.fullmatch(r"(?:있어요|있습니다)[.!]*", text):
            return "present" if field in {"consciousness", "breathing"} else "yes"
        if re.fullmatch(r"(?:없어요|없습니다)[.!]*", text):
            return "absent" if field in {"consciousness", "breathing"} else "no"
    if field in {"age", "callback", "location", "patient_count", "symptom_onset"}:
        if NEGATED_REPORT.search(text):
            return None
    if field == "age":
        match = AGE.search(text) or re.fullmatch(r"(\d{1,3})\s*(?:살|세)?(?:이요|요)?[.!]?", text)
        return match[1] if match and int(match[1]) <= 120 else None
    if field == "callback":
        match = PHONE.search(text)
        return match[0] if match else None
    if field == "location":
        match = ADDRESS.search(text)
        return (match[1] or match[2]).strip() if match else None
    if field == "patient_count":
        match = re.fullmatch(r"(\d+|한|두|세|네)\s*명(?:이요|이에요|입니다|요)?[.!]?", text)
        if match:
            return {"한": "1", "두": "2", "세": "3", "네": "4"}.get(match[1], match[1])
    if field == "symptom_onset":
        match = ONSET.search(text)
        if match:
            return match[0].strip()
    if field in FACT_PATTERNS:
        return fact_value(field, text)
    return None


EXTRACTABLE_FIELDS = (
    FACT_PATTERNS.keys()
    | {
        "age",
        "location",
        "callback",
        "patient_count",
        "symptom_onset",
    }
) - {"consciousness", "breathing", "scene_safety"}


def can_extract_answer(pair):
    return (
        pair.question.field in EXTRACTABLE_FIELDS
        and not UNCERTAINTY.search(pair.reply)
        and not re.search(r"(?:저|제|보호자)\s*(?:는|나이)|환자.*(?:방금|지금).*아니", pair.reply)
        and (pair.question.field != "age" or len(re.findall(r"\d+", pair.reply)) == 1)
        and not POSITIVE.fullmatch(pair.reply)
        and not NEGATIVE.fullmatch(pair.reply)
        and len(pair.reply) <= 240
    )


def verified_answer_quote(pair, evidence):
    if (
        not can_extract_answer(pair)
        or not evidence
        or evidence not in pair.reply
        or REPORT_QUESTION.search(evidence)
        or POSITIVE.fullmatch(evidence)
        or NEGATIVE.fullmatch(evidence)
        or ACKNOWLEDGEMENT.fullmatch(evidence)
    ):
        return None
    return answer_value(pair.question, evidence)


def update_state(turns: list[Turn], questions: list[ManualChunk], previous=None, *, matcher=None):
    fields = set(BASE_FIELDS) | {field_for(q) for q in questions}
    state = ConsultationState(fields={key: Observation() for key in sorted(fields)})
    lookup = {turn.id: turn for turn in turns}
    if len(lookup) != len(turns):
        raise ValueError("Duplicate conversation turn IDs")
    if sum(len(t.text) for t in turns) > 20000:
        raise ValueError("Conversation exceeds 20000 characters")
    matcher = matcher or QuestionMatcher(questions)
    pending = None
    for turn in turns:
        # Unlabelled STT can contain both sides in one segment. Preserve the original turn ID.
        utterances = [turn.text.strip()]
        if turn.speaker != "operator":
            utterances = re.split(r"(?<=[?？])\s*|\n+", turn.text.strip())
        for text in filter(None, utterances):
            if turn.speaker == "operator" or (
                turn.speaker == "unknown" and REPORT_QUESTION.search(text)
            ):
                if QUESTION_END.search(text):
                    matches = matcher.identify(text)
                    for question in matches:
                        state.asked_question_ids.extend(question.ids)
                    pending = (matches[0], text) if len(matches) == 1 else None
                    if pending:
                        state._asked_facets.add((pending[0].field, pending[0].facet))
                elif not ACKNOWLEDGEMENT.fullmatch(text) and not POSITIVE.fullmatch(text):
                    pending = None
                continue
            if REPORT_QUESTION.search(text):
                pending = None
                continue
            current = bool(re.search(r"지금|현재|이제|정정|아니고", text))

            def record(field, value, evidence=text, *, uncertain=False):
                apply_observation(
                    state,
                    field,
                    Observation(
                        status="uncertain"
                        if uncertain or UNCERTAINTY.search(evidence)
                        else "confirmed",
                        value=value,
                        evidence=evidence[:1000],
                        turn_id=turn.id,
                    ),
                    current=current or field == "chief_complaint",
                )

            if pending and not ACKNOWLEDGEMENT.fullmatch(text):
                question, prompt = pending
                pair = AnswerPair(question, prompt, text, turn.id)
                facet = (question.field, question.facet)
                state._answer_pairs[facet] = pair
                value = answer_value(question, text)
                short_polar = POSITIVE.fullmatch(text) or NEGATIVE.fullmatch(text)
                if value is not None and (turn.speaker == "caller" or not short_polar):
                    record(question.field, value)
                elif UNCERTAINTY.search(text) or short_polar or question.field != "chief_complaint":
                    # A vague or corrupted reply leaves the field open for clarification.
                    record(question.field, None, uncertain=True)
                pending = None
            clauses = [clause.strip() for clause in CLAUSES.split(text) if clause.strip()]
            for clause in clauses:
                if HISTORICAL.search(clause):
                    continue
                for field in FACT_PATTERNS:
                    if value := fact_value(field, clause):
                        record(field, value, clause)
                if UNCERTAINTY.search(clause):
                    for field, pattern in (
                        ("consciousness", r"의식|의씩|반응"),
                        ("breathing", r"숨|호흡"),
                    ):
                        if re.search(pattern, clause):
                            record(field, None, clause, uncertain=True)
                for protocol, aliases in PROTOCOL_ALIASES.items():
                    if not any(alias in clause for alias in aliases):
                        continue
                    if protocol == "P18" and re.search(r"(?:기운|힘)이?\s*없", clause):
                        record(f"protocol:{protocol}", "yes", clause)
                        record("chief_complaint", text[:500], clause)
                    elif NEGATED_REPORT.search(clause):
                        if not UNCERTAINTY.search(clause) and not ABSENCE_EXCEPTION.search(clause):
                            record(f"protocol:{protocol}", "no", clause)
                    else:
                        record(f"protocol:{protocol}", "yes", clause)
                        record("chief_complaint", text[:500], clause)
                if re.search(r"마비|발음|저리|증상", clause) and (onset := ONSET.search(clause)):
                    record("symptom_onset", onset[0], clause)

                if (
                    (age := AGE.search(clause))
                    and int(age[1]) <= 120
                    and not NEGATED_REPORT.search(clause)
                ):
                    record("age", age[1], clause)
                if (phone := PHONE.search(clause)) and not NEGATED_REPORT.search(clause):
                    record(
                        "callback", phone[0], phone[0], uncertain=bool(UNCERTAINTY.search(clause))
                    )
                if (location := ADDRESS.search(clause)) and not NEGATED_REPORT.search(clause):
                    record(
                        "location",
                        (location[1] or location[2]).strip(),
                        location[0],
                        uncertain=bool(UNCERTAINTY.search(clause)),
                    )
                if re.search(r"여자|여성", clause) and not NEGATED_REPORT.search(clause):
                    record("sex", "female", clause)
                elif re.search(r"남자|남성", clause) and not NEGATED_REPORT.search(clause):
                    record("sex", "male", clause)
                if (
                    count := re.search(r"(?:환자(?:는|가)?\s*)?(\d+)\s*명", clause)
                ) and not NEGATED_REPORT.search(clause):
                    record("patient_count", count[1], clause)

    protocols = {
        key.removeprefix("protocol:")
        for key, fact in state.fields.items()
        if key.startswith("protocol:") and fact.status == "confirmed" and fact.value == "yes"
    }
    paralysis = state.fields.get("paralysis", Observation())
    if paralysis.status == "confirmed" and paralysis.value == "yes":
        protocols.add("P02")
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
    if previous:
        for field, fact in previous.fields.items():
            if field not in state.fields or fact.origin != "llm_extraction":
                continue
            if state.fields[field].status != "confirmed" and any(
                pair.question.field == field
                and pair.turn_id == fact.turn_id
                and lookup[pair.turn_id].speaker == "caller"
                and fact.status == "confirmed"
                and fact.evidence is not None
                and fact.value is not None
                and verified_answer_quote(pair, fact.evidence) == fact.value
                for pair in state._answer_pairs.values()
            ):
                state.fields[field] = fact.model_copy(deep=True)
    return state
