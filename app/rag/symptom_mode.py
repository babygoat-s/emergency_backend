"""[실험] 증상 연계 질문 + 상황 태그 모드(RAG_SYMPTOM_QUESTIONS).

구조
1) 고정 체크(질문 아님): 위치·회신번호·의식·호흡 -> 화면 맨 위 상태로만.
2) A가 잡은 증상 -> SYMPTOM_QUESTIONS[증상] 순서대로(위험 신호 먼저).
3) B 추정 증상 -> B_CONFIRM 증상만 확인 질문. '예'(또는 A로 확정)면 2)의 연계 질문.
4) 상황 태그: 신고자 말에 TAG_RE가 잡힐 때만 TAG_QUESTIONS를 덧붙인다.
   나이·성별 조건 질문은 상태표 값이 있을 때만.
범주(P코드) 고르기·Chroma 검색·매뉴얼 질문 경로는 쓰지 않는다.

문장은 초안이다. 의학적 타당성은 전문가 검토 전이다.
"""

import re

from app.rag.question_sheet import SLOT_GUIDELINE, SLOT_NEED, SLOTS, slot_field
from app.rag.schemas import Observation
from app.rag.state import ANSWER_PREFIX, NON_ANSWER

SYMPTOM_QUESTIONS = {
    "fever": [
        ("fever_temp", "열이 몇 도까지 올랐어요?"),
        ("fever_danger", "경련하거나 축 처지진 않아요?"),
        ("onset", "언제부터 열이 났어요?"),
    ],
    "nausea_vomiting": [
        ("gi_bleeding", "토한 것에 피나 커피색 같은 게 섞여 있어요?"),
        ("vomit_count", "몇 번이나 토했어요?"),
        ("ingestion", "의심 가는 음식이나 드신 약이 있어요?"),
    ],
    "headache": [
        ("severe_headache", "갑자기 시작됐어요? 이렇게 심한 건 처음이에요?"),
        ("stroke_sign", "말이 어눌하거나 한쪽 팔다리에 힘이 빠져요?"),
        ("head_injury", "머리를 부딪친 적 있어요?"),
    ],
    "abdominal_pain": [
        ("gi_bleeding", "피를 토하거나 까만 변을 봤어요?"),
        ("abd_site", "배 어디가 제일 아파요?"),
        ("course", "언제부터 아팠고, 점점 심해져요?"),
    ],
    "dizziness": [
        ("loc_history", "쓰러지거나 정신을 잃은 적 있어요?"),
        ("stroke_sign", "말이 어눌하거나 한쪽 팔다리에 힘이 빠져요?"),
        ("circulation", "가슴이 아프거나 두근거려요?"),
    ],
    "general_weakness": [
        ("consciousness_slow", "평소보다 축 처지거나 대답이 느려요?"),
        ("history", "당뇨 같은 앓는 병이 있어요?"),
        ("intake", "식사는 하셨어요?"),
    ],
    "laceration": [
        ("bleeding_control", "피가 계속 나요? 눌러도 안 멈춰요?"),
        ("site", "어디를 다쳤어요?"),
        ("mechanism", "무엇에 다쳤어요?"),
    ],
    "breathing_difficulty": [
        ("speech_breath", "말을 한 문장 이어서 할 수 있어요?"),
        ("cyanosis", "입술이나 얼굴이 파래졌어요?"),
        ("chest_pain", "가슴도 아파요?"),
        ("history", "천식이나 심장병이 있어요?"),
    ],
}
SYMPTOM_LABEL = {
    "fever": "고열",
    "nausea_vomiting": "구토·오심",
    "headache": "두통",
    "abdominal_pain": "복통",
    "dizziness": "어지러움",
    "general_weakness": "전신쇠약",
    "laceration": "열상",
    "breathing_difficulty": "호흡곤란",
}
# B 추정으로 먼저 확인 질문을 낼 증상: (질문, 신고자가 '예'라고 볼 단서)
B_CONFIRM = {
    "laceration": (
        "혹시 찢어지거나 피 나는 상처가 있어요?",
        r"찢어|베였|베인|상처|피(?:가|도)?\s*(?:나|흘|났)",
    ),
    "abdominal_pain": ("혹시 배도 아프세요?", r"배(?:가|도|는)?\s*(?:아프|아파|아팠)|복통"),
    "fever": ("혹시 열도 나세요?", r"열(?:이|도|은)?\s*(?:나|났|있|올라)|고열|\d+\s*도"),
}
CONFIRM_ASK = {
    "laceration": r"상처|찢어|피\s*(?:나|났)|베",
    "abdominal_pain": r"배(?:가|도|는)?\s*(?:아프|아파)|복통",
    "fever": r"열(?:이|도|은)?\s*(?:나|있|올)|체온|몇\s*도",
}
TIME_CUE = (
    r"(?:어제|아까|오늘|그저께|며칠|\d+\s*(?:시간|일|분|주))\s*(?:전|째|부터)"
    r"|부터\s*(?:아프|그러|열|토)"
)
NEGATIVE = re.compile(r"없|안\s*(?:나|아|났|해)|아니|않")

# 상황 태그: 신고자 발화에서만 찾는다(메인 세션 손확인 후 단어를 좁힌 판).
TAG_RE = {
    "traffic": r"차(?:에|가|랑|하고)\s*(?:치|박|부딪)|교통\s*사고|사고(?:가)?\s*났|오토바이"
    r"|자전거(?:에|가|를)?\s*(?:치|타|넘어)|추돌",
    "fall": r"(?:에서|위에서|데서)\s*(?:\S+\s*)?(?:떨어졌|떨어져|떨어지|추락)|추락|굴러\s*떨어"
    r"|계단에서\s*(?:넘어|굴러)|사다리|지붕",
    "poisoning": r"약을?\s*(?:많이|한\s*움큼|통째로|다)\s*(?:먹|삼)"
    r"|(?:농약|락스|세제|수면제)(?:를|을)?\s*(?:먹|마셨|삼)|삼켰",
    "assault": r"찔렸|칼에|흉기|때렸|폭행|맞았(?:어요|는데|다고)?.*(?:사람|남자|여자|애들|한테)",
    "pregnancy": r"임신|임산부|양수(?:가|도)?\s*(?:터|나|흘)|진통이?\s*(?:와|있|시작)|출산",
}
TAG_LABEL = {
    "traffic": "교통사고",
    "fall": "추락",
    "poisoning": "약·독극물",
    "assault": "폭행",
    "pregnancy": "임신",
}
TAG_QUESTIONS = {
    "traffic": [
        ("trapped", "차 안에 갇혀 있거나 밖으로 튕겨 나갔어요?"),
        ("speed", "속도가 빨랐어요?"),
    ],
    "fall": [
        ("fall_height", "몇 층, 몇 미터 높이에서 떨어졌어요?"),
        ("loc_history", "떨어진 뒤 정신을 잃은 적 있어요?"),
    ],
    "poisoning": [
        ("ingestion", "무엇을 얼마나 드셨어요? 통이나 봉지가 있으면 보여 주세요."),
        ("ingest_time", "언제 드셨어요?"),
    ],
    "assault": [
        ("scene_hazard", "그 사람이 아직 근처에 있어요? 지금 안전한 곳이에요?"),
    ],
    "pregnancy": [
        ("gest_weeks", "임신 몇 주예요?"),
        ("vaginal_bleeding", "아래로 피나 물이 나와요?"),
    ],
}
# 상태표 조건 질문: (조건 종류, 칸, 문장). 나이 범위 숫자는 config에 있다.
CONDITIONAL_QUESTIONS = {
    "fever": [("child", "febrile_seizure", "전에도 열 날 때 경련한 적 있어요?")],
    "abdominal_pain": [
        (
            "fertile_female",
            "pregnancy_possible",
            "임신 가능성이 있어요? 아래로 피가 나와요?",
        )
    ],
}
CONDITION_LABEL = {"child": "아이", "fertile_female": "가임기 여성"}

# 질문지(question_sheet)에 같은 칸이 있으면 그 칸의 단서·근거를 쓴다.
SHEET_ALIAS = {
    "bleeding_control": "severe_bleeding",
    "speech_breath": "speech_sentence",
    "history": "cardiac_history",
    "scene_hazard": "assailant_near",
}
# 새 칸의 (물음 단서, 신고자가 스스로 말한 답 단서)
NEW_CUES = {
    "fever_temp": (
        r"몇\s*도|체온|열(?:이|은)?\s*(?:몇|얼마)",
        r"\d+(?:\.\d+)?\s*도|삼십\s*\S*\s*도",
    ),
    "fever_danger": (
        r"경련|축\s*처지|처지(?:진|거나|지|세)",
        r"경련|경기(?!도)|축\s*처져|처져\s*(?:있|계)",
    ),
    "vomit_count": (
        r"몇\s*(?:번|차례)",
        r"(?:한|두|세|네|다섯|여러|몇|\d+)\s*(?:번|차례)\s*(?:정도\s*)?(?:토|구토|게워)",
    ),
    "ingestion": (
        r"(?:뭘|무엇을|뭐|어떤\s*(?:약|음식)).*(?:드셨|먹었|드신)|의심\s*가는|드신\s*약|복용",
        r"(?:농약|락스|세제|수면제)|약을?\s*(?:많이|먹|드셨)|(?:먹은|드신)\s*(?:게|거|음식)",
    ),
    "stroke_sign": (
        r"어눌|마비|힘이\s*(?:빠|없)|한쪽\s*(?:\S+\s*)?(?:힘|마비)|입이?\s*돌|발음",
        r"어눌|마비|한쪽(?:이|으로)?\s*(?:힘|마비|못)|입이?\s*돌아|발음이?\s*(?:이상|안)",
    ),
    "head_injury": (
        r"머리(?:를|에|가)?\s*(?:부딪|박|다치|맞|찧)",
        r"머리(?:를|에|가)?\s*(?:부딪|박|다쳤|맞았|찧)",
    ),
    "site": (
        r"어디(?:가|를)?\s*(?:제일\s*)?(?:아프|아파|다치|다쳤)|어느\s*쪽|어디\s*(?:쪽|부위)",
        r"(?:머리|이마|얼굴|눈|코|입|턱|목|어깨|팔|손|손가락|가슴|배|등|허리|옆구리|엉덩이|다리"
        r"|무릎|발|발목|눈썹|명치|아랫배|윗배)(?:에서|를|가|이|쪽|에|도|는)?\s*(?:\S+\s*){0,2}"
        r"(?:다쳤|다치|피|아프|아파|찢|베|부었|부러)",
    ),
    "abd_site": (
        r"어디(?:가|를)?\s*(?:제일\s*)?(?:아프|아파)|어느\s*쪽|어디\s*(?:쪽|부위)",
        r"명치|윗배|아랫배|배꼽|(?:오른|왼)\s*쪽\s*(?:배|아래|위)|옆구리",
    ),
    "course": (r"언제부터|점점|심해", r"점점|계속\s*(?:아프|심해)|" + TIME_CUE),
    "circulation": (r"두근|가슴(?:이)?\s*(?:아프|답답)", r"두근|가슴(?:이)?\s*(?:아프|아파|답답)"),
    "consciousness_slow": (
        r"처지|대답(?:이|을)?\s*(?:느|잘)|멍(?:하|해)",
        r"축\s*처져|처져\s*(?:있|계)|멍(?:하|해)|대답(?:이|을)?\s*(?:느|잘\s*못|못)",
    ),
    "intake": (
        r"식사|밥(?:은|을)?\s*(?:드|먹)|뭐\s*(?:좀\s*)?드셨",
        r"식사|밥(?:을|은|도)?\s*(?:드|먹|못|안)|(?:못|안)\s*드셨",
    ),
    "cyanosis": (r"파래|파랗|창백|입술", r"파래|파랗|창백|입술(?:이)?\s*(?:파|보라)"),
    "speed": (r"속도|과속|빨리\s*달", r"과속|속도(?:가)?\s*(?:빨|높)|빨리\s*달"),
    "ingest_time": (
        r"언제\s*(?:드|먹)|몇\s*시(?:에|쯤)?\s*(?:드|먹)",
        r"\d+\s*(?:시간|분)\s*전(?:에)?\s*(?:먹|드)",
    ),
    "gest_weeks": (r"몇\s*주|임신\s*(?:몇|주)|몇\s*개월", r"\d+\s*주|\d+\s*개월|(?:막달|만삭)"),
    "febrile_seizure": (r"전에도.*경련|열성\s*경련", r"열성\s*경련|전에도\s*(?:경련|경기)"),
    "pregnancy_possible": (r"임신\s*(?:가능|하셨|중|하신)|생리", r"임신\s*(?:했|중|가능)|생리"),
}


# 질문지 칸을 재사용할 때 덧붙이는 답 단서(신고자가 스스로 말한 경우).
EXTRA_ANSWER = {
    "onset": TIME_CUE + r"|갑자기",
    "mechanism": r"넘어|미끄러|부딪|떨어|찔|베였|칼|유리|맞았|치였|박았",
    "history": r"당뇨|고혈압|혈압\s*약|지병|천식|투석|치매|파킨슨|뇌경색|중풍|심장",
}


def sheet_slot(field):
    field = SHEET_ALIAS.get(field, field)
    return next((slot for slot in SLOTS if slot_field(slot) == field or slot == field), None)


def state_field(field):
    if field == "consciousness_slow":
        return "consciousness"  # 의식 상태가 이미 상태표에 있으면 다시 묻지 않는다.
    slot = sheet_slot(field)
    return slot_field(slot) if slot else field


def cues(field):
    slot = sheet_slot(field)
    if slot:
        spec = SLOTS[slot]
        answers = [p for value, p in spec["answer"] if value != "text"]
        if field in EXTRA_ANSWER:
            answers.append(EXTRA_ANSWER[field])
        return spec["ask"], "|".join(f"(?:{p})" for p in answers) or None
    return NEW_CUES.get(field, (None, None))


def is_question_turn(turn):
    return turn.speaker == "operator" or (turn.speaker == "unknown" and "?" in turn.text)


def caller_turns(turns):
    return [t for t in turns if not is_question_turn(t)]


def asked_or_answered(field, turns, state):
    """(물었나, 답했나). 상태표 값이 있거나 신고자가 스스로 말했으면 답한 것으로 본다."""
    fact = state.fields.get(state_field(field), Observation())
    answered = fact.status != "unknown"
    ask, answer = cues(field)
    asked = bool(ask) and any(is_question_turn(t) and re.search(ask, t.text) for t in turns)
    if not answered and answer:
        answered = any(re.search(answer, t.text) for t in caller_turns(turns))
    return asked, answered


def tags(turns):
    text = " ".join(t.text for t in caller_turns(turns))
    return [tag for tag, pattern in TAG_RE.items() if re.search(pattern, text)]


def confirm_status(code, turns):
    """B 확인 질문 상태: 'open'(아직 안 물음), 'yes', 'no', 'asked'(답 없음)."""
    ask = CONFIRM_ASK[code]
    yes_cue = B_CONFIRM[code][1]
    for i, turn in enumerate(turns):
        if not (is_question_turn(turn) and re.search(ask, turn.text)):
            continue
        for reply in turns[i + 1 : i + 3]:
            if is_question_turn(reply):
                break
            text = reply.text.strip()
            if NON_ANSWER.match(text):
                continue
            prefix = ANSWER_PREFIX.match(text)
            if (prefix and prefix.group("no")) or (
                re.search(yes_cue, text) and NEGATIVE.search(text)
            ):
                return "no"
            if (prefix and prefix.group("yes")) or re.search(yes_cue, text):
                return "yes"
        return "asked"
    for turn in caller_turns(turns):
        for clause in re.split(r"[.,!?]\s*", turn.text):
            if re.search(yes_cue, clause):
                return "no" if NEGATIVE.search(clause) else "yes"
    return "open"


def age_value(state):
    fact = state.fields.get("age", Observation())
    match = re.search(r"\d+", fact.value or "") if fact.status == "confirmed" else None
    return int(match[0]) if match else None


def condition_met(kind, state, settings):
    age = age_value(state)
    if age is None:
        return False
    if kind == "child":
        return age <= settings.rag_symptom_child_max_age
    sex = state.fields.get("sex", Observation())
    return (
        sex.status == "confirmed"
        and sex.value == "female"
        and settings.rag_symptom_fertile_min_age <= age <= settings.rag_symptom_fertile_max_age
    )


def reason_text(field, group):
    slot = sheet_slot(field)
    need = SLOT_NEED.get(slot) if slot else None
    guide = SLOT_GUIDELINE.get(slot) if slot else None
    parts = [f"{group} 연계 질문."]
    parts.append(f"왜 필요한가: {need}" if need else "왜 필요한가: 확인 못 함")
    if guide:
        parts.append("출처: " + "; ".join(f"{t} ({src})" for t, src in guide))
    return " ".join(parts)


def plan(turns, state, symptoms, estimates, settings):
    """추천 후보 [(그룹, 칸, 문장, 이유)]. 그룹끼리 번갈아 위험 신호(앞 순서)부터 고른다."""
    a_codes = [s.code for s in symptoms if s.code in SYMPTOM_QUESTIONS]
    confirmed = list(dict.fromkeys(a_codes))
    confirm_groups = []
    for symptom in estimates:
        code = symptom.code
        if code not in B_CONFIRM or code in confirmed:
            continue
        status = confirm_status(code, turns)
        if status == "yes":
            confirmed.append(code)
        elif status == "open":
            label = SYMPTOM_LABEL[code]
            reason = f"{label} 추정 확인 질문. B 모델 추정이라 신고자에게 확인이 필요합니다."
            confirm_groups.append(
                (f"{label} 추정", [(f"confirm:{code}", B_CONFIRM[code][0])], reason)
            )
    groups = [(SYMPTOM_LABEL[code], SYMPTOM_QUESTIONS[code], None) for code in confirmed]
    groups += confirm_groups
    for code in confirmed:
        for kind, field, text in CONDITIONAL_QUESTIONS.get(code, []):
            if condition_met(kind, state, settings):
                label = f"{SYMPTOM_LABEL[code]}·{CONDITION_LABEL[kind]}"
                groups.append((label, [(field, text)], None))
    if settings.rag_symptom_tag_questions:
        groups += [(TAG_LABEL[tag], TAG_QUESTIONS[tag], None) for tag in tags(turns)]
    picked, used = [], set()
    depth = max((len(g[1]) for g in groups), default=0)
    for i in range(depth):
        for group, questions, fixed_reason in groups:
            if i >= len(questions):
                continue
            field, text = questions[i]
            if field in used:
                continue
            used.add(field)
            if not field.startswith("confirm:"):
                asked, answered = asked_or_answered(field, turns, state)
                if asked or answered:
                    continue
            picked.append((group, field, text, fixed_reason or reason_text(field, group)))
    return picked
