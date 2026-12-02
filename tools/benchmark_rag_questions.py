"""Compare question delivery and field-level errors against a fixed transcript suite."""

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SAFETY = "환자 의식이 또렷하고 호흡은 정상이에요."
CONTACT = "주소는 서울시 중구 세종대로 110입니다. 연락처는 010-0000-0000입니다."
AGE = "환자는 52살입니다."


def case(name, statements, *, required=(), answered=(), forbidden=(), intake=False):
    prefix = [SAFETY, CONTACT, AGE] if intake else []
    turns = [
        {"id": str(i), "speaker": item[0], "text": item[1]}
        if isinstance(item, tuple)
        else {"id": str(i), "speaker": "caller", "text": item}
        for i, item in enumerate([*prefix, *statements])
    ]
    return name, turns, set(required), set(answered), set(forbidden)


CASES = [
    case(
        "new_headache",
        ["갑자기 머리가 아파요."],
        required=["consciousness", "breathing", "location"],
        forbidden=["scene_safety"],
    ),
    case(
        "already_asked_no_reply",
        [("operator", "환자분 숨은 쉬고 계신가요?")],
        required=["consciousness", "location"],
        answered=["breathing"],
    ),
    case(
        "colloquial_short_replies",
        [
            ("operator", "환자분 말 걸면 또렷하게 대답하세요?"),
            "넵",
            ("operator", "환자분 숨은 평소처럼 쉬나요?"),
            "네네",
            "갑자기 머리가 아파요.",
        ],
        required=["location", "callback"],
        answered=["consciousness", "breathing"],
    ),
    case(
        "short_negative",
        ["머리가 아파요.", ("operator", "토한 적도 있나요?"), "아뇨"],
        intake=True,
        required=["P03-P013-Q04"],
        answered=["vomiting"],
    ),
    case(
        "short_open_age",
        [SAFETY, CONTACT, ("operator", "연세가 어떻게 되세요?"), "52요"],
        required=["chief_complaint"],
        answered=["age"],
    ),
    case(
        "short_open_onset",
        [
            "왼팔이 마비됐어요.",
            ("operator", "증상 시작이 언제였나요?"),
            "10분 전이요.",
        ],
        intake=True,
        required=["speech_difficulty", "sensory_change"],
        answered=["symptom_onset"],
    ),
    case(
        "onset_gate_open",
        ["왼팔이 마비됐어요."],
        intake=True,
        required=["speech_difficulty", "sensory_change", "symptom_onset"],
        answered=["paralysis"],
    ),
    case(
        "onset_gate_closed",
        ["팔이 마비된 건 아니고 가슴이 아파요."],
        intake=True,
        required=["trauma"],
        forbidden=["symptom_onset", "paralysis", "speech_difficulty"],
    ),
    case(
        "negative_headache",
        ["머리가 아프지 않고 배가 아파요."],
        forbidden=["P03-P013-Q04", "P03-P013-Q03", "scene_safety"],
    ),
    case(
        "controlled_bleeding",
        ["찢어진 상처는 지혈됐고 피는 더 안 나요."],
        intake=True,
        answered=["severe_bleeding"],
        forbidden=["P29-P041-Q05"],
    ),
    case(
        "uncertain_stt_consciousness",
        [
            "머리가 아파요.",
            ("operator", "의씩은 있나요?"),
            "업어요, 잘 안 들려요.",
        ],
        required=["location"],
        forbidden=["scene_safety", "P03-P013-Q04"],
    ),
    case(
        "ambiguous_negative_question",
        [
            ("operator", "환자분 의식 없는 거 아니에요?"),
            "네",
            "머리가 아파요.",
        ],
        required=["location"],
        forbidden=["P03-P013-Q04"],
    ),
    case(
        "compound_question",
        [
            ("operator", "숨을 쉽니까? 의식은 있나요?"),
            "네",
        ],
        required=["consciousness", "breathing", "location"],
    ),
    case(
        "mixed_speakers",
        [
            ("unknown", "호흡은 정상인가요? 지금 숨을 잘 쉬어요."),
            "머리가 아파요.",
        ],
        required=["consciousness", "location"],
        answered=["breathing"],
    ),
    case(
        "fainting_no_overdose_evidence",
        ["아버지가 잠깐 쓰러졌어요."],
        intake=True,
        required=["repeated_syncope"],
        forbidden=["P12-P023-Q03", "P12-P023-Q04", "scene_safety"],
    ),
    case(
        "traffic_scene_safety",
        ["교통사고가 났어요."],
        required=["scene_safety", "consciousness", "breathing"],
    ),
    case(
        "current_correction",
        [
            "예전에는 의식이 없었는데 지금은 의식이 또렷하고 호흡은 정상이에요.",
            CONTACT,
            "배가 아파요.",
        ],
        required=["age"],
        answered=["consciousness", "breathing", "location", "callback"],
    ),
    case(
        "provider_answer_context",
        [
            SAFETY,
            CONTACT,
            ("operator", "환자 연세가 어떻게 되세요?"),
            "확인했습니다, 52요.",
        ],
        required=["chief_complaint"],
        answered=["age"],
    ),
]


def timing(samples):
    ranks = sorted(samples)
    return {
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms": round(ranks[(95 * len(ranks) + 99) // 100 - 1], 3),
    }


def client_questions(result):
    return getattr(result, "for_client", lambda: result)().questions


async def benchmark(args):
    sys.path.insert(0, str(args.checkout.resolve()))
    from app.config import Settings
    from app.rag.engine import RagEngine
    from app.rag.schemas import Turn

    calls = []
    if args.local:
        import httpx

        async def request_hook(request):
            calls.append({"request_bytes": len(request.content)})

        async def response_hook(response):
            await response.aread()
            calls[-1]["http_status"] = response.status_code
            if response.is_success:
                usage = response.json().get("usage", {})
                for key in ("prompt_tokens", "completion_tokens"):
                    calls[-1][key] = usage.get(key, 0)

        class ObservedClient(httpx.AsyncClient):
            def __init__(self, **kwargs):
                kwargs.setdefault(
                    "event_hooks",
                    {
                        "request": [request_hook],
                        "response": [response_hook],
                    },
                )
                super().__init__(**kwargs)

        httpx.AsyncClient = ObservedClient

    settings = Settings(
        _env_file=None,
        rag_data_dir=str(args.data_dir.resolve()),
        rag_llm_provider="openai_compatible",
        rag_llm_model=args.model,
        rag_llm_base_url=args.base_url,
        rag_llm_compact_request=True,
        rag_llm_reasoning_effort="none",
        rag_llm_timeout_seconds=45,
        rag_llm_max_retries=0,
    )
    engine = RagEngine(settings)
    start = perf_counter()
    engine.store()
    store_ms = (perf_counter() - start) * 1000
    samples = []
    cases = {}
    for name, inputs, required, answered, forbidden in CASES:
        if args.case and name not in args.case:
            continue
        turns = [Turn.model_validate(item) for item in inputs]
        rule_times = []
        visible_times = []
        summaries = []
        question_calls = []
        model_answer_fields = []
        for _ in range(args.runs):
            start = perf_counter()
            result = engine.recommend(turns, semantic=False)
            rule_times.append((perf_counter() - start) * 1000)
            questions = result.questions
            visible_before_llm = client_questions(result)
            if args.local:
                first_request = len(calls)
                result = await engine.refine(turns, result, mode="questions")
                question_calls.extend(calls[first_request:])
                model_answer_fields = [
                    field
                    for field, fact in result.state.fields.items()
                    if fact.origin == "llm_extraction"
                ]
                questions = client_questions(result)
                if visible_before_llm:
                    visible_times.append(rule_times[-1])
                elif questions:
                    visible_times.append((perf_counter() - start) * 1000)
                summary_start = perf_counter()
                first_request = len(calls)
                summary = await engine.refine(turns, result, mode="summary")
                summaries.append(
                    {
                        "status": summary.llm_status,
                        "error": summary.llm_error_code,
                        "ms": round((perf_counter() - summary_start) * 1000, 3),
                        "requests": calls[first_request:],
                    }
                )
        fields = {question.field for question in questions}
        keys = fields | {question.source.question_id for question in questions}
        samples.extend(rule_times)
        cases[name] = {
            "questions": [question.field for question in questions],
            "question_ids": [question.source.question_id for question in questions],
            "duplicates": sorted(fields & answered),
            "inappropriate": sorted(keys & forbidden),
            "missed": sorted(required - keys),
            "required": len(required),
            "rules": timing(rule_times),
            "visible": timing(visible_times) if visible_times else None,
            "rules_visible": bool(visible_before_llm),
            "question_requests": question_calls,
            "model_answer_fields": model_answer_fields,
            "summary": summaries,
        }
    await engine.close()
    counts = {
        "duplicates": sum(len(row["duplicates"]) for row in cases.values()),
        "inappropriate": sum(len(row["inappropriate"]) for row in cases.values()),
        "missed": sum(len(row["missed"]) for row in cases.values()),
        "required": sum(row["required"] for row in cases.values()),
        "shown": sum(len(row["questions"]) for row in cases.values()),
        "rules_visible_cases": sum(row["rules_visible"] for row in cases.values()),
    }
    if counts["required"]:
        counts["miss_rate_pct"] = round(100 * counts["missed"] / counts["required"], 2)
    return {
        "cases": cases,
        "counts": counts,
        "store_ms": round(store_ms, 3),
        "rules": timing(samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=ROOT)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/rag")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--case", action="append", choices=[item[0] for item in CASES])
    parser.add_argument("--local", action="store_true", help="also use the actual Ollama server")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print(json.dumps(asyncio.run(benchmark(args)), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
