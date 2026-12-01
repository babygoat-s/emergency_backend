import re

from app.rag.extract import compact
from app.rag.question_bank import local_question
from app.rag.question_sheet import SLOT_RE, SLOTS, slot_field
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


# [실험] 질문지 외 도입 칸의 물음 단서(신고 대화의 대원 질문에서 자주 쓰는 표현을 일반화).
INTRO_ASK = {
    "location": r"주소|위치|몇\s*(?:층|호|동|번지|단지)|어디\s*(?:쯤|계세요|계신|있어요|예요"
    r"|에요|세요|로\s*가면|십니까)"
    r"|무슨\s*아파트",
    "chief_complaint": r"무슨\s*일|어떤\s*일|무엇을\s*도와|뭘\s*도와|어떻게\s*도와"
    r"|어디(?:가)?\s*(?:제일\s*|많이\s*|좀\s*|어떻게\s*)?(?:아프|아파|편찮|안\s*좋|불편|힘드)"
    r"|어떻게\s*(?:아프|아파|편찮)|어떤\s*(?:상태|상황|증상)|무슨\s*증상|증상(?:이|은)?\s*(?:어"
    r"|뭐)",
    "age": r"몇\s*살|나이|연세|몇\s*세|생년월일|몇\s*년생",
    "with_patient": r"같이\s*(?:계|있)|옆에\s*(?:계|있)|혼자\s*(?:계|있)|함께\s*있",
    "callback": r"전화번호|연락처|연락\s*받",
}
INTRO_RE = {field: re.compile(pattern) for field, pattern in INTRO_ASK.items()}
TEXT_FIELDS = {"location", "chief_complaint", "age", "callback"}
FREE_TEXT_FIELDS = TEXT_FIELDS | {
    slot_field(slot) for slot, spec in SLOTS.items() if spec["answer"][0][0] == "text"
}
NON_ANSWER = re.compile(
    r"^(?:네|예|응|어|아|에|음)?[\s?？.,!~]*$|^(?:여보세요|잠시만|잠깐만|뭐라고)"
)
# 신고자가 스스로 말한 주호소·위치 (대화 데이터의 신고자 첫 발화 표현을 일반화)
CHIEF_WORDS = re.compile(
    r"아프|아파(?!트)|아퍼|통증|다쳤|다치|쓰러|토하|토했|토해|열이|피가|피를|숨이|숨을|어지러"
    r"|어지럽"
    r"|넘어|경련|발작|기운이|힘이\s*없|못\s*일어|못\s*움직|의식|화상|찢어|부었|설사|기침|가슴이"
    r"|배가"
    r"|머리가|호흡|마비|저려|떨어졌|사고|베였|찔렸|물렸|발진|두드러기|출혈|체했|구토|이상해|안\s*좋"
    r"|혈압이|혈당이"
)
CHIEF_NEGATION = re.compile(r"(?:안|않|없)(?:아요|어요|고|는데|습니다)?\s*$|아프지\s*않|안\s*아")
ADDRESS = re.compile(
    r"[가-힣]+(?:동|구|로|길)\s*\d|\d+\s*(?:층|호|번지|단지)|아파트|빌라|오피스텔|고시원"
    r"|[가-힣]{2,}\s*\d+\s*동(?:$|[.,\s])"
    r"|[가-힣]{2,}\d*(?:동|역|로|길|가)(?:인데|이고|이에요|예요|입니다|이요|이거든요|[.,]|$|\s*앞)"
    r"|[가-힣]{2,}역\s*\d+\s*번|\d+\s*번\s*출구|[가-힣]{1,4}구(?:인데|예요|이에요|요)"
    r"|[가-힣]{2,}(?:하우스|타워|맨션|시장|센터|학교|병원|마트|공원|빌딩|교회|호텔)"
    r"(?:인데|이에요|예요|입니다|이요|\s*앞|\s*안)"
)
# 스스로 말한 내용으로 채워도 되는 칸: (허용 값, 같은 구절에 함께 있어야 하는 단서)
SPONTANEOUS = {
    "consciousness": (None, None),
    "breathing": (None, None),
    "vomiting": (None, None),
    "syncope": (None, None),
    "seizure": (None, None),
    "gi_bleeding": ({"yes"}, None),
    "vaginal_bleeding": ({"yes"}, None),
    "chest_pain": (None, None),
    "severe_bleeding": (None, None),
    "asthma": ({"yes"}, None),
    "bleeding_tendency": ({"yes"}, None),
    "drooling": ({"yes"}, None),
    "severe_headache": ({"yes"}, None),
    "loc_history": ({"yes"}, None),
    "mechanism": (None, r"다쳤|다치|사고|넘어|떨어|부딪|찔|베"),
    "bleed_site": (None, r"피|다쳤|다치|찢어|베|부었|출혈|상처"),
    "onset": (None, r"아프|아파(?!트)|토|열|쓰러|다쳤|다치|넘어|어지러|숨|경련|시작|생겼"),
    "fall_height": (None, r"떨어|추락"),
}


def asked_slots(text):
    """대원 발화가 물은 칸들과 그 칸을 물은 구절."""
    found = []
    for clause in re.split(r"(?<=[?？.])\s+", text):
        for slot, (ask, _) in SLOT_RE.items():
            if ask.search(clause):
                found.append((slot_field(slot), clause))
        for field, ask in INTRO_RE.items():
            if ask.search(clause):
                found.append((field, clause))
    return list(dict(found).items())


def prefix_value(field, question, yes):
    """네/아니요만 한 답을 값으로 바꾼다.

    부정형 질문("~없죠?", "~않았어요?")은 뜻이 애매해 정하지 않는다.
    """
    if re.search(r"없|않|안\s|못", question):
        return None
    if field == "consciousness":
        if re.search(r"처지|저하|흐리|멍|이상", question):
            return "altered" if yes else "alert"
        return "alert" if yes else "absent"
    if field == "breathing":
        if re.search(r"곤란|힘들|힘드|차(?:요|세요|시|신|다)|가빠|가쁘|이상|헐떡|불편", question):
            return "abnormal" if yes else "normal"
        if re.search(r"잘|정상|괜찮|평소|편하", question):
            return "normal" if yes else "abnormal"
        return "present" if yes else "absent"
    return "yes" if yes else "no"


def slot_replies(pending, text):
    """대원이 물은 칸들에 대한 신고자 답."""
    if "?" in text or NON_ANSWER.match(text):
        return {}
    answers = {}
    prefix = ANSWER_PREFIX.match(text)
    for field, question in pending.items():
        slot = next((s for s in SLOTS if slot_field(s) == field), None)
        rules = SLOT_RE[slot][1] if slot else []
        value = next((v for v, pattern in rules if v != "text" and pattern.search(text)), None)
        if value is None and (field in TEXT_FIELDS or (rules and rules[0][0] == "text")):
            value = text[:500]
        if value is None and prefix and field not in TEXT_FIELDS:
            value = prefix_value(field, question, not prefix.group("no"))
        if value is not None:
            answers[field] = value
    return answers


def spontaneous_slots(clause):
    for slot, (values, cue) in SPONTANEOUS.items():
        if cue and not re.search(cue, clause):
            continue
        for value, pattern in SLOT_RE[slot][1]:
            match = pattern.search(clause)
            if not match:
                continue
            if value == "text":
                value = match[0]
            if values is None or value in values:
                yield slot_field(slot), value
            break


def apply_observation(
    state: ConsultationState, field: str, observation: Observation, *, current=False
):
    previous = state.fields.get(field, Observation())
    # [실험] 글로 된 답(주소, 경위 등)은 표현이 달라도 모순으로 보지 않는다.
    free_text = field in FREE_TEXT_FIELDS
    if (
        previous.status == "confirmed"
        and previous.value != observation.value
        and not current
        and not free_text
    ):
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
    pending_slots = {}
    protocols = set()
    for turn in turns:
        text = turn.text.strip()
        # [실험] 화자 모델이 없으면 화자가 모두 unknown이라,
        # 질문 모양의 unknown 발화도 질문으로 본다.
        is_question = turn.speaker == "operator" or (turn.speaker == "unknown" and "?" in text)
        if is_question:
            if "?" in text or re.search(r"습니까|나요|세요", text):
                pending_negative = False
                pending_slots = {}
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
                # [실험] 질문지 칸별 '물음 단서'로 무엇을 물었는지 판단한다(한 발화에 여러 칸 가능).
                for field, clause in asked_slots(text):
                    if field == pending_field:
                        continue
                    pending_slots[field] = clause
                    state.asked_question_ids.extend(
                        q.source.question_id for q in questions if field_for(q) == field
                    )
                if pending_field in pending_slots:
                    pending_field = None
                pending_turns_left = 2
            continue
        # Questions and quoted instructions are never treated as patient answers.
        if turn.speaker == "caller":
            # [실험] 신고자 발화는 끝에 붙은 요청("와주시겠어요?")만 빼고 나머지는 읽는다.
            text = " ".join(
                part
                for part in re.split(r"(?<=[.?!？])\s+", text)
                if not re.search(r"[?？]|습니까|인가요|나요$", part)
                # "어지러워서 ... 와주실 수 있을까요?"처럼 이유를 말한 요청은 읽는다.
                or re.search(r"(?:는데|어서|아서|해서|워서|가지고|갖고|그런데)\s", part)
            ).strip()
            if not text:
                continue
        elif "?" in text or re.search(r"습니까|인가요|나요$", text):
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
        slot_answers = slot_replies(pending_slots, text) if pending_slots else {}
        if slot_answers or not NON_ANSWER.match(text):
            pending_slots = {}
        pending_turns_left -= 1
        if pending_turns_left <= 0:
            pending_field = None
            pending_negative = False
            pending_slots = {}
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
            for field, value in spontaneous_slots(clause):
                if state.fields.get(field, Observation()).status == "unknown":
                    record(field, value, clause)
            if CHIEF_WORDS.search(clause) and not CHIEF_NEGATION.search(clause):
                if state.fields.get("chief_complaint", Observation()).status == "unknown":
                    record("chief_complaint", text[:500], clause)
            for protocol, aliases in PROTOCOL_ALIASES.items():
                if any(alias in clause for alias in aliases):
                    if protocol == "P12" and re.search(r"쓰러질|실신할|잃을\s*뻔|잃지", clause):
                        continue
                    # [실험] 위경련·근육 경련은 경련/발작(P05)이 아니다.
                    if protocol == "P05" and not re.search(
                        r"(?<!위)(?<!근육)(?<!근육\s)(?<!다리)(?<!다리\s)경련|발작", clause
                    ):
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
        for field, value in slot_answers.items():
            if state.fields.get(field, Observation()).turn_id != turn.id:
                record(field, value)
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
        elif state.fields.get("location", Observation()).status == "unknown":
            # [실험] 주소처럼 보이는 말(동·로·길+번지, 층·호, 아파트 등)도 위치 답으로 본다.
            place = next((part for part in clauses if ADDRESS.search(part)), None)
            if place:
                record("location", place[:500], place)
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
