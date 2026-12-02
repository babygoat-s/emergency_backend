import re

from app.rag.dialogue import REPORT_QUESTION


def numbers_supported(text: str, evidence: str) -> bool:
    def values(value):
        # 119 in a service name is not a newly asserted patient measurement.
        value = re.sub(
            r"(?<!\d)119(?=\s*(?:신고|상담|구급|센터|상황|통화|"
            r"에\s*(?:신고|연락|전화)|로\s*(?:신고|연락|전화)))",
            "",
            value,
        )
        return set(re.findall(r"\d+(?:[.]\d+)?", value))

    return values(text) <= values(evidence)


def report_statements(text: str, speaker: str) -> list[str]:
    if speaker == "operator":
        return []
    statements = []
    for part in re.split(r"(?<=[.!?。！？])(?!\d)\s*|\n+", text):
        part = part.strip()
        if not part or REPORT_QUESTION.search(part):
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
        if turn.speaker == "operator" or REPORT_QUESTION.search(item.quote):
            return False
    return True


def supported_summary(summary, quotes, turns) -> str | None:
    if not summary.strip() or not valid_quotes(quotes, turns):
        return None
    evidence = reported_text(turns)
    role_claim = re.search(
        r"(?:상담원|접수\s*담당자)(?:은|는|이|가)[^.!?]{0,60}"
        r"(?:현장에|환자와\s*함께|환자\s*옆|안전한\s*장소)",
        summary,
    )
    if role_claim and not re.search(r"상담원|접수\s*담당자", evidence):
        return None
    return summary.strip() if numbers_supported(summary, evidence) else None
