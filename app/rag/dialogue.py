import re
from collections import defaultdict
from dataclasses import dataclass

from app.rag.question_bank import local_question
from app.rag.rules import field_for

QUESTION_END = re.compile(
    r"[?？]|(?:습니까|신가요|인가요|는가요|나요|까요|세요|셔요|있어요|없어요|쉬어요|쉬나요|맞죠|거죠)[.!\s]*$"
)
REPORT_QUESTION = re.compile(
    r"[?？]|(?:습니까|인가요|까요|있나요|없나요|했나요|하나요|쉬나요|거죠)[.。!\s]*$"
)
QUESTION_START = re.compile(
    r"^(?:먼저\s*|지금\s*|혹시\s*|환자분[은이가]?\s*|신고자분[은이가]?\s*)*"
)
OPEN = re.compile(r"언제|어디|얼마|무엇|무슨|어떤|뭐|몇\s*(?:살|명|시|분|시간|번지)|어떻게")
QUESTION_FIELDS = {
    "location": r"주소|위치|계신\s*곳|어디",
    "callback": r"전화\s*번호|연락처|번호로.*연락|연락.*번호",
    "chief_complaint": r"(?:무슨|어떤)\s*(?:일|증상)|무엇을\s*도와",
    "age": r"나이|연세|몇\s*살",
    "patient_count": r"몇\s*명|환자\s*수",
    "consciousness": r"의식|의씩|깨어|깨워|정신|반응|또렷",
    "breathing": r"숨|호흡",
    "scene_safety": r"안전|위험한\s*곳",
    "with_patient": r"환자.*(?:옆|같이|함께)|(?:옆|같이|함께).*계",
    "speech_difficulty": r"발음|말[을이]?\s*(?:못|안|잘|어눌)",
    "paralysis": r"마비",
    "sensory_change": r"감각|저리|저린",
    "vomiting": r"구토|토했|토하|토해|토한",
    "seizure": r"경련|발작",
    "repeated_syncope": r"(?=.*(?:실신|의식을?\s*잃))(?=.*(?:두|2|여러)\s*번)",
    "syncope": r"실신|쓰러졌|의식을?\s*잃",
    "chest_pain": r"흉통|가슴.*(?:아프|아파|통증)",
    "symptom_onset": r"(?:증상|아프|시작|생겼).*(?:언제|몇\s*시)|언제.*(?:증상|시작|생겼)",
}
QUESTION_FIELDS = {field: re.compile(pattern) for field, pattern in QUESTION_FIELDS.items()}


@dataclass(frozen=True)
class AskedQuestion:
    field: str
    facet: str
    open_ended: bool
    affirmative: str
    negative: str
    ids: tuple[str, ...]


def facet_for(field, text):
    if field == "breathing" and re.search(r"정상|평소처럼|숨.*잘\s*쉬|호흡.*괜찮", text):
        return "quality"
    if field == "consciousness" and re.search(r"또렷|명료|대답", text):
        return "quality"
    return "presence"


def make_question(field, text, ids=()):
    facet = facet_for(field, text)
    negative_question = bool(
        re.search(
            r"(?:의식|의씩|반응|숨|호흡|마비|구토|경련|통증).*없"
            r"|숨.*(?:안|못)\s*쉬|(?:마비|구토|경련|통증).*안\s*(?:하|했|해)"
            r"|비정상|정상.*아니|평소와\s*다르|불규칙|의식.*(?:흐리|혼미)",
            text,
        )
    )
    yes, no = {
        "consciousness": ("alert", "altered") if facet == "quality" else ("present", "absent"),
        "breathing": ("normal", "abnormal") if facet == "quality" else ("present", "absent"),
    }.get(field, ("yes", "no"))
    # A short reply to a negative question can agree with the premise or correct it.
    if negative_question or re.search(r"않나요|없습니까|아닌가요|없죠|안전하지|위험한\s*곳", text):
        yes = no = ""
    return AskedQuestion(
        field,
        facet,
        field
        in {"location", "callback", "age", "patient_count", "chief_complaint", "symptom_onset"}
        or bool(OPEN.search(text)),
        yes,
        no,
        tuple(dict.fromkeys(ids)),
    )


def normalized(text):
    text = re.sub(r"^(?:\([^)]*\)\.?\s*|[a-z]\.\s*)+", "", text.strip())
    return re.sub(r"[\W_]", "", QUESTION_START.sub("", text))


class QuestionMatcher:
    def __init__(self, questions):
        self.phrases = defaultdict(dict)
        self.ids = defaultdict(list)
        for question in questions:
            field = field_for(question)
            self.ids[(field, facet_for(field, question.text))].append(question.source.question_id)
            for text in (question.text, local_question(question)):
                if phrase := normalized(text):
                    matches = self.phrases[phrase]
                    matches.setdefault(field, []).append(question.source.question_id)

    def identify(self, text):
        parts = re.split(r"(?<=[?？])\s*", text)
        return [
            question
            for part in parts
            if QUESTION_END.search(part)
            for question in self._identify_one(part)
        ]

    def _identify_one(self, text):
        fields = defaultdict(list)
        normalized_text = normalized(text)
        # Match catalog wording first. The small alias set covers spoken paraphrases and STT.
        for field, ids in self.phrases.get(normalized_text, {}).items():
            fields[field].extend(ids)
        if not fields:
            for phrase, matches in self.phrases.items():
                if phrase in normalized_text:
                    for field, ids in matches.items():
                        fields[field].extend(ids)
        if not fields:
            for field, pattern in QUESTION_FIELDS.items():
                if pattern.search(text):
                    fields[field] = self.ids[(field, facet_for(field, text))]
        if "repeated_syncope" in fields:
            fields.pop("syncope", None)
            if "실신" in text or "의식을 잃" in text:
                fields.pop("consciousness", None)
        if "symptom_onset" in fields:
            return [make_question("symptom_onset", text, fields["symptom_onset"])]
        if "location" in fields and re.search(r"어디가\s*아프|어디를\s*다", text):
            fields.pop("location")
        if "syncope" in fields and "의식을 잃" in text:
            fields.pop("consciousness", None)
        return [
            make_question(field, text, (key for key in ids if key)) for field, ids in fields.items()
        ]
