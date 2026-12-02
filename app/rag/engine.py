from threading import Lock

from starlette.concurrency import run_in_threadpool

from app.rag.advice import advice_options, advice_with_examples
from app.rag.catalog import QuestionCatalog, build_catalog
from app.rag.dialogue import facet_for
from app.rag.question_bank import (
    SYMPTOM_PRESENCE,
    contextual_question,
    estimate_question_is_open,
    relevant_question,
)
from app.rag.rules import SYMPTOM_PROTOCOLS
from app.rag.schemas import Observation, RagResult, Recommendation, Reference
from app.rag.state import update_state
from app.rag.store import ManualStore


def conditions_met(binding, state):
    for condition in binding["conditions"]:
        if "any_fields" in condition:
            if not any(
                state.fields.get(field, Observation()).status == "confirmed"
                and state.fields[field].value in condition["values"]
                for field in condition["any_fields"]
            ):
                return False
            continue
        fact = state.fields.get(condition["field"], Observation())
        if fact.status != "confirmed":
            return False
        if "values" in condition and fact.value not in condition["values"]:
            return False
        if "min" in condition:
            if not fact.value or not fact.value.isdigit():
                return False
            if not condition["min"] <= int(fact.value) <= condition["max"]:
                return False
    return True


def field_answered(field, source_text, state):
    fact = state.fields.get(field, Observation())
    if fact.status != "confirmed":
        return False
    return fact.value != "present" or facet_for(field, source_text) != "quality"


def estimated_questions(store, turns, symptoms, confirmed_codes):
    protocols = {c.source.protocol_id: c for c in store.chunks if c.kind == "protocol"}
    questions = []
    for symptom in sorted(symptoms, key=lambda item: item.score or 0, reverse=True):
        code = symptom.code
        anchor = protocols.get(SYMPTOM_PROTOCOLS.get(code))
        field = f"{SYMPTOM_PRESENCE}{code}"
        if not anchor or not estimate_question_is_open(field, turns, confirmed_codes):
            continue
        excerpt = next(
            (line.strip() for line in anchor.text.splitlines() if anchor.protocol_name in line),
            anchor.protocol_name,
        )[:220]
        questions.append(
            Recommendation(
                question=f"환자분에게 {symptom.label} 증상이 있나요?",
                reason="추정 모델이 감지한 미확인 증상의 동반 여부를 확인합니다.",
                related_symptom=symptom.label,
                priority=3,
                source=anchor.source.model_copy(update={"question_id": f"{anchor.id}:{code}"}),
                source_excerpt=excerpt,
                field=field,
            )
        )
    return questions


class RagEngine:
    def __init__(self, settings):
        self.settings = settings
        self._store = None
        self._lock = Lock()
        self._llm = None

    def store(self):
        with self._lock:
            if self._store is None:
                self._store = ManualStore(self.settings)
            return self._store

    def warmup(self):
        self.store()

    def recommend(
        self,
        turns,
        symptoms=(),
        previous=None,
        *,
        semantic=True,
        state=None,
        estimates=(),
        include_questions=True,
    ):
        try:
            store = self.store()
        except (OSError, ValueError, ImportError, KeyError):
            return RagResult(
                status="index_unavailable",
                state=update_state(turns, [], previous),
                questions_status="unavailable",
                message=(
                    "매뉴얼 인덱스를 사용할 수 없습니다. PDF 인덱싱을 완료하고 서버를 재시작하세요."
                ),
            )
        if state is None:
            state = update_state(
                turns, store.questions, previous, matcher=getattr(store, "question_matcher", None)
            )
        protocols = set(state.protocol_ids)
        urgent = any(
            state.fields.get(field, Observation()).status == "uncertain"
            or state.fields.get(field, Observation()).value == "absent"
            for field in ("consciousness", "breathing")
        )
        if urgent:
            protocols.add("P08")
        state.protocol_ids = sorted(protocols)
        candidates = self.question_candidates(store, state, urgent) if include_questions else []
        selected = []
        used_fields = set()
        for entry in candidates:
            field = entry.field
            if field in used_fields:
                continue
            used_fields.add(field)
            uncertain = state.fields[field].status == "uncertain"
            protocol_name = entry.protocol_name
            reason = (
                "응답이 불확실하여 상담원 확인이 필요합니다."
                if uncertain
                else "아직 확인되지 않은 필수 정보입니다."
                if entry.priority <= 2
                else f"{protocol_name} 프로토콜에서 확인할 항목입니다."
            )
            selected.append(
                Recommendation(
                    question=contextual_question(entry.question, field, state),
                    reason=reason,
                    related_symptom=protocol_name,
                    priority=entry.priority,
                    source=entry.source,
                    source_excerpt=entry.source_excerpt,
                    field=field,
                    condition_text=entry.condition_text,
                    supporting_sources=[
                        reference.source for reference in entry.supporting_evidence
                    ],
                )
            )
            if len(selected) == (1 if urgent else 3):
                break
        if include_questions and not urgent:
            confirmed_codes = {s.code for s in symptoms}
            screening = estimated_questions(store, turns, estimates, confirmed_codes)
            # Keep the existing model hypotheses as optional confirmation, below required items.
            for question in screening:
                if len(selected) == 3:
                    break
                if (
                    question.field == f"{SYMPTOM_PRESENCE}nausea_vomiting"
                    and "vomiting" in used_fields
                ):
                    continue
                selected.append(question)

        instructions = [
            Reference(text=c.text, source=c.source)
            for c in store.chunks
            if c.kind == "instruction" and c.source.protocol_id in protocols
        ][:3]
        alerts = []
        if urgent:
            intro = next(
                c for c in store.chunks if c.kind == "procedure" and c.source.protocol_id == "INTRO"
            )
            excerpt = next(line for line in intro.text.splitlines() if line.startswith("의식이 없"))
            alerts.append(Reference(text=excerpt, source=intro.source))
            directive = next(
                (
                    c
                    for c in store.chunks
                    if c.source.document_id == "sop501"
                    and "지령(예비지령)은 수보 후 즉시" in c.text
                ),
                None,
            )
            if directive:
                alerts.append(Reference(text=directive.text, source=directive.source))

        message = (
            "원문에 근거한 다음 질문입니다. 상담원이 원문과 환자 상태를 확인해 주세요."
            if selected
            else "추가로 확인할 후속 질문이 없거나 분기 근거가 부족합니다."
        )
        if urgent:
            message = (
                "즉시 상담원 확인이 필요한 원문 위험 조건입니다. "
                "질문 응답이나 AI 처리를 기다리며 출동지령·응급처치 안내 절차를 지연시키지 마세요."
            )
        disabled = self.settings.rag_llm_provider == "disabled"
        return RagResult(
            status="ready" if selected else "insufficient_evidence",
            state=state,
            questions=selected,
            questions_status="completed" if selected else "not_needed",
            safety_alerts=alerts,
            instruction_references=instructions,
            requires_immediate_operator_review=urgent,
            message=message,
            retrieval={
                "mode": "question_catalog",
                "protocol_filter": ["INTRO", *state.protocol_ids],
                "index_release": store.manifest["release"],
            },
            review_count=store.manifest["review_items"],
            advice_status="disabled" if disabled else "pending",
            llm_status="disabled" if disabled else "not_requested",
            summary_provider="disabled" if disabled else "pending",
        )

    @staticmethod
    def question_candidates(store, state, urgent):
        catalog = getattr(store, "catalog", None)
        if catalog is None:
            catalog = QuestionCatalog(build_catalog(store.questions, store.bindings, []))
        candidates = []
        for protocol in ["INTRO", *state.protocol_ids]:
            for entry in catalog.by_protocol.get(protocol, []):
                field = entry.field
                state.fields.setdefault(field, Observation())
                if (
                    entry.review_reasons
                    or (urgent and field not in {"location", "callback"})
                    or not relevant_question(entry, state)
                    or not conditions_met({"conditions": entry.conditions}, state)
                    or field_answered(field, entry.source_excerpt, state)
                ):
                    continue
                fact = state.fields[field]
                facet = (field, facet_for(field, entry.source_excerpt))
                if facet in state._asked_facets and fact.status != "uncertain":
                    continue
                candidates.append(entry)

        def rank(entry):
            protocol = entry.source.protocol_id
            if entry.priority == 1:
                group = 0
            elif entry.field in {"location", "callback"}:
                group = 1
            elif protocol != "INTRO" and entry.priority < 4:
                group = 2
            elif protocol == "INTRO":
                group = 3
            else:
                group = 4
            return group, entry.priority

        candidates.sort(key=rank)
        return candidates

    async def refine(
        self, turns, result, symptoms=(), *, mode="combined", estimates=(), include_advice=False
    ):
        if self.settings.rag_llm_provider == "disabled":
            result.advice_status = "disabled"
            return result
        if self._llm is None:
            from app.rag.llm import RagLLM

            self._llm = RagLLM(self.settings)

        if mode != "summary" and result.status != "index_unavailable":
            if not result.requires_immediate_operator_review:
                state = await self._llm.extract_answers(result.state, turns)
                if state is not result.state:
                    result = await run_in_threadpool(
                        self.recommend,
                        turns,
                        symptoms,
                        state=state,
                        estimates=() if include_advice else estimates,
                    )
        if mode != "summary" and include_advice:
            await self.advise(turns, result, estimates)
        if mode != "questions":
            summary = await self._llm.summarize(turns, result)
            result = result.model_copy(update=summary)
        return result

    def plan_advice(self, turns, result, estimates=()):
        candidates = []
        if result.status != "index_unavailable":
            candidates = self.question_candidates(
                self.store(),
                result.state,
                result.requires_immediate_operator_review,
            )
        options, preferred = advice_options(turns, result, candidates, estimates)
        return options, preferred, candidates

    def preview_advice(self, turns, result):
        options, preferred, candidates = self.plan_advice(turns, result)
        return advice_with_examples(options, preferred, candidates)

    async def advise(self, turns, result, estimates):
        if result.advice_status != "pending":
            return
        options, preferred, candidates = await run_in_threadpool(
            self.plan_advice,
            turns,
            result,
            estimates,
        )
        if not options:
            result.advice_status = "completed"
            return
        checks = await self._llm.generate_advice(turns, result.state, estimates, options)
        if checks is None and not preferred:
            result.advice_status = "unavailable"
            return
        preferred_set = set(preferred)
        selected = checks or []
        prioritized = [
            *(index for index in selected if index in preferred_set),
            *preferred,
            *(index for index in selected if index not in preferred_set),
        ]
        result.advice = advice_with_examples(options, prioritized, candidates, estimates=estimates)
        result.advice_status = "completed"

    async def close(self):
        if self._llm is not None:
            await self._llm.close()
