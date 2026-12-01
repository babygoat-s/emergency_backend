"""[실험] 규칙이 못 읽은 답만 작은 LLM에게 예/아니오/모름으로 묻는다.

- 대상: 대원이 질문지 칸을 물었고, 그 뒤 신고자 발화 1~2개가 있는데 규칙이 칸을 못 채운 경우.
- 입력: 칸의 표준 질문 1개, 대원이 실제로 한 질문 1개, 신고자 답 1~2개(번호 포함).
- 출력: {"answer": "yes|no|unknown", "turn": 번호}. temperature 0, 짧은 JSON.
- 근거 번호가 실제 신고자 발화일 때만 쓴다. 모름·실패·시간 초과면 규칙 결과를 그대로 둔다.
- 로컬(루프백) 주소의 모델만 쓴다. 대화가 밖으로 나가지 않게 한다.
"""

import asyncio
import json
import logging
import re
from time import monotonic

import httpx

from app.privacy import is_loopback_endpoint
from app.rag.question_sheet import SLOTS, slot_field
from app.rag.schemas import Observation
from app.rag.state import asked_slots, prefix_value

logger = logging.getLogger(__name__)

# 예/아니오로 답이 갈리는 칸만(글로 답하는 칸·도입 칸은 제외).
CHECK_FIELDS = {
    slot_field(slot): slot
    for slot, spec in SLOTS.items()
    if slot in ("consciousness", "breathing")
    or {"yes", "no"} <= {value for value, _ in spec["answer"]}
}
SYSTEM = (
    "119 신고 대화에서 신고자의 답만 읽는다. 표준 질문에 대해 신고자 답이 분명히 '예'면 yes, "
    "분명히 '아니오'면 no, 답이 없거나 애매하면 unknown. 추측하지 않는다. "
    "turn은 근거가 된 신고자 발화 번호(unknown이면 0)."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": ["yes", "no", "unknown"]},
        "turn": {"type": "integer"},
    },
    "required": ["answer", "turn"],
    "additionalProperties": False,
}


def is_question_turn(turn):
    return turn.speaker == "operator" or (turn.speaker == "unknown" and "?" in turn.text)


def is_reply_turn(turn):
    text = turn.text.strip()
    return turn.speaker != "operator" and not re.search(r"[?？]|습니까$|인가요$|나요$", text)


def open_answers(turns, state):
    """규칙이 못 채운 (칸, 대원 질문, 신고자 답 1~2개). 같은 칸은 마지막 질문만."""
    found = {}
    for i, turn in enumerate(turns):
        if not is_question_turn(turn):
            continue
        asked = [
            (field, clause)
            for field, clause in asked_slots(turn.text)
            if field in CHECK_FIELDS and state.fields.get(field, Observation()).status == "unknown"
        ]
        if not asked:
            continue
        replies = []
        for later in turns[i + 1 :]:
            if is_question_turn(later):
                break
            if is_reply_turn(later):
                replies.append(later)
            if len(replies) == 2:
                break
        if not replies:
            continue
        for field, clause in asked:
            found[field] = (clause, replies)
    return [(field, clause, replies) for field, (clause, replies) in found.items()]


def standard_question(field):
    return SLOTS[CHECK_FIELDS[field]]["template"].format(who="환자분", symptom="그 증상")


def to_observation(field, answer, replies):
    """LLM 답을 상태표 값으로. 근거 발화 검증을 통과해야 한다."""
    if not isinstance(answer, dict) or answer.get("answer") not in ("yes", "no"):
        return None
    numbered = {n: turn for n, turn in enumerate(replies, 1)}
    turn = numbered.get(answer.get("turn"))
    if turn is None or not is_reply_turn(turn):
        return None
    yes = answer["answer"] == "yes"
    if field in ("consciousness", "breathing"):
        value = prefix_value(field, standard_question(field), yes)
    else:
        value = "yes" if yes else "no"
    if value is None:
        return None
    return Observation(
        status="confirmed",
        value=value,
        evidence=turn.text[:1000],
        turn_id=turn.id,
        origin="llm_answer_check",
    )


class AnswerChecker:
    def __init__(self, settings):
        self.settings = settings
        self.calls = 0
        self.seconds = []

    def usable(self):
        s = self.settings
        return (
            s.rag_llm_provider == "openai_compatible"
            and bool(s.rag_llm_model)
            and is_loopback_endpoint(s.rag_llm_base_url)
        )

    async def ask(self, client, field, clause, replies):
        body = {
            "model": self.settings.rag_llm_model,
            "temperature": 0,
            "max_tokens": 40,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer_check", "schema": SCHEMA},
            },
            "messages": [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "표준 질문": standard_question(field),
                            "대원 질문": clause[:200],
                            "신고자 답": [
                                {"번호": n, "말": t.text[:300]} for n, t in enumerate(replies, 1)
                            ],
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            ],
        }
        if self.settings.rag_llm_reasoning_effort:
            body["reasoning_effort"] = self.settings.rag_llm_reasoning_effort
        start = monotonic()
        try:
            response = await client.post(
                self.settings.rag_llm_base_url.rstrip("/") + "/chat/completions", json=body
            )
            response.raise_for_status()
            return json.loads(response.json()["choices"][0]["message"]["content"])
        except Exception as exc:
            logger.warning("answer check unavailable (%s)", type(exc).__name__)
            return None
        finally:
            self.calls += 1
            self.seconds.append(monotonic() - start)

    async def corrections(self, turns, state, timeout=None):
        """{칸: Observation}. 실패하면 빈 dict(규칙 결과 유지)."""
        if not self.usable():
            return {}
        targets = open_answers(turns, state)
        if not targets:
            return {}
        timeout = timeout or self.settings.rag_llm_attempt_timeout_seconds
        out = {}
        try:
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                answers = await asyncio.wait_for(
                    asyncio.gather(*(self.ask(client, f, c, r) for f, c, r in targets)),
                    timeout=timeout,
                )
        except Exception as exc:
            logger.warning("answer check timed out (%s)", type(exc).__name__)
            return {}
        for (field, _, replies), answer in zip(targets, answers):
            observation = to_observation(field, answer, replies)
            if observation is not None:
                out[field] = observation
        return out
