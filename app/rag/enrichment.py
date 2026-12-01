import re

from pydantic import Field

from app.rag.schemas import ConsultationState, Quote, RagModel


class FactPatch(RagModel):
    field: str
    value: str = Field(max_length=500)
    status: str
    evidence: str = Field(min_length=1, max_length=1000)
    turn_id: str


class QuestionDraft(RagModel):
    candidate_id: str
    context: str = Field(default="", max_length=300)
    question: str = Field(min_length=1, max_length=650)
    reason: str = Field(min_length=1, max_length=500)
    source_ids: list[str] = Field(min_length=1, max_length=4)


class Extraction(RagModel):
    facts: list[FactPatch] = Field(default_factory=list, max_length=50)
    protocol_order: list[str] = Field(default_factory=list, max_length=33)
    summary: str = Field(default="", max_length=1500)
    summary_evidence: list[Quote] = Field(default_factory=list, max_length=10)
    questions: list[QuestionDraft] = Field(default_factory=list, max_length=3)


class Enrichment(RagModel):
    state: ConsultationState
    ranking: list[str] = Field(default_factory=list)
    summary: str | None = None
    questions: list[QuestionDraft] = Field(default_factory=list)
    status: str
    error_code: str | None = None
    retry_after_seconds: float = 0
    model: str | None = None


def question_text(text: str) -> str:
    """Keep read-aloud questions; older model outputs can include a preamble."""
    sentences = re.split(r"(?<=[.!?。！？])(?!\d)\s*|\n+", text.strip())
    return " ".join(
        sentence.strip()
        for sentence in sentences
        if re.search(r"[?？]|(?:나요|습니까|인가요|까요|인지요)[.。]?$", sentence.strip())
    )


def numbers_supported(text: str, evidence: str) -> bool:
    def values(value):
        # 119 in a service name is not a newly asserted patient measurement.
        value = re.sub(
            r"(?<!\d)119(?=\s*(?:신고|상담|구급|센터|상황|통화|"
            r"에\s*(?:신고|연락|전화)|로\s*(?:신고|연락|전화)"
            # [실험] 작은 모델이 "119를 신고함"처럼 써서 요약이 버려졌다(Dev 20건 중 1건).
            r"|를\s*(?:신고|호출|부르|불러|불렀|요청)))",
            "",
            value,
        )
        value = re.sub(r"코로나\s*-?\s*19", "코로나", value)  # [실험] 병명 속 숫자
        return set(re.findall(r"\d+(?:[.]\d+)?", value))

    return values(text) <= values(evidence) | korean_numbers(evidence)


# [실험] 신고자가 "아홉살", "구십이 세", "삼십팔 도"처럼 한글로 말한 숫자를 근거로 인정한다.
# 요약의 "9세"가 근거 없는 숫자로 막혀 요약 전체가 버려졌다(Dev). 근거 쪽에만 더하므로
# 요약에 지어낸 숫자는 여전히 막힌다. 짧아서 다른 뜻과 헷갈리는 말은 단위가 붙을 때만 읽는다.
NATIVE_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
               "예순": 60, "일흔": 70, "여든": 80, "아흔": 90}
NATIVE_ONES = {"하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "석": 3, "넷": 4,
               "네": 4, "넉": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
SINO = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "륙": 6, "칠": 7, "팔": 8, "구": 9}
COUNTER = r"\s*(?:살|세|시간|시|분|번|명|개|층|도|달|개월|주|일|년|대|알|병|미터|키로|킬로)"
NATIVE_RE = re.compile(
    "(" + "|".join(sorted(NATIVE_TENS, key=len, reverse=True)) + ")?\\s*("
    + "|".join(sorted(NATIVE_ONES, key=len, reverse=True)) + ")?(?=" + COUNTER + ")"
)
SINO_RE = re.compile(r"([일이삼사오육륙칠팔구]?)십([일이삼사오육륙칠팔구]?)(?=" + COUNTER + ")")
# "오륙십대"처럼 두 십의 자리를 붙여 말한 경우
SINO_PAIR_RE = re.compile(r"([일이삼사오육륙칠팔구])([일이삼사오육륙칠팔구])십(?=" + COUNTER + ")")


def korean_numbers(text: str) -> set[str]:
    found = set()
    for tens, ones in NATIVE_RE.findall(text):
        if tens or ones:
            found.add(str(NATIVE_TENS.get(tens, 0) + NATIVE_ONES.get(ones, 0)))
    for head, tail in SINO_RE.findall(text):
        found.add(str(SINO.get(head, 1) * 10 + SINO.get(tail, 0)))
    for first, second in SINO_PAIR_RE.findall(text):
        found.update({str(SINO[first] * 10), str(SINO[second] * 10)})
    return found


def report_statements(text: str, speaker: str) -> list[str]:
    if speaker == "operator":
        return []
    statements = []
    for part in re.split(r"(?<=[.!?。！？])(?!\d)\s*|\n+", text):
        part = part.strip()
        if not part or re.search(r"[?？]|(?:습니까|인가요|나요|까요)[.。]?$", part):
            continue
        if re.fullmatch(r"(?:네|예|아니요|아니오|알겠습니다|119입니다)[.!。！\s]*", part):
            continue
        statements.append(part)
    return statements


def reported_text(turns) -> str:
    return " ".join(part for turn in turns for part in report_statements(turn.text, turn.speaker))


def valid_quotes(quotes, turns) -> bool:
    lookup = {turn.id: turn for turn in turns}
    if not quotes:
        return False
    for item in quotes:
        turn = lookup.get(item.turn_id)
        if not turn or item.quote not in turn.text:
            return False
        if turn.speaker == "operator" or re.search(r"[?？]|습니까|인가요|나요$", item.quote):
            return False
    return True


# [실험] 작은 모델이 요약 끝에 "(근거: u1, u3)"처럼 발화 ID를 적어, 그 숫자 때문에
# 요약이 버려졌다(Dev 20건 중 1건). 화면에도 필요 없는 부분이라 검사 전에 지운다.
EVIDENCE_NOTE = re.compile(
    r"\s*[(\[]\s*(?:(?:근거|출처|발화|참고)\s*[:：]?[^)\]]*|u\d+(?:\s*,\s*u\d+)*)\s*[)\]]"
)


def supported_summary(patch: Extraction, turns) -> str | None:
    summary = EVIDENCE_NOTE.sub("", patch.summary).strip()
    if not summary or not valid_quotes(patch.summary_evidence, turns):
        return None
    evidence = reported_text(turns)
    role_claim = re.search(
        r"(?:상담원|접수\s*담당자)(?:은|는|이|가)[^.!?]{0,60}"
        r"(?:현장에|환자와\s*함께|환자\s*옆|안전한\s*장소)",
        summary,
    )
    if role_claim and not re.search(r"상담원|접수\s*담당자", evidence):
        return None
    return summary if numbers_supported(summary, evidence) else None
