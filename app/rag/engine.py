import asyncio
import logging
import re
from threading import Lock
from time import monotonic

from app.rag.enrichment import numbers_supported, question_text, reported_text
from app.rag.question_bank import (
    SYMPTOM_PRESENCE,
    active_binding,
    contextual_question,
    estimate_question_is_open,
    local_question,
    matches_question_focus,
    relevant_question,
    reported_protocol,
)
from app.rag.question_sheet import SLOTS, criteria_text, fill, patient_word
from app.rag.rules import SYMPTOM_PROTOCOLS, field_for
from app.rag.schemas import (
    Observation,
    RagResult,
    Recommendation,
    Reference,
    Source,
)
from app.rag.state import update_state
from app.rag.store import ManualStore

logger = logging.getLogger(__name__)


def age_conditioned(store, protocols, bindings, state):
    """나이 조건(예: 12세 이상)이 붙은 질문이 활성 프로토콜에 있는지."""
    for chunk in store.questions:
        if chunk.source.protocol_id not in protocols:
            continue
        binding = active_binding(
            chunk, store.questions, bindings.get(chunk.source.question_id), state
        )
        if any(c.get("field") == "age" for c in binding["conditions"]):
            return True
    return False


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


def answered(question, state):
    return field_answered(field_for(question), question.text, state)


def field_answered(field, source_text, state):
    fact = state.fields.get(field, Observation())
    if fact.status != "confirmed":
        return False
    return not (field == "breathing" and "정상" in source_text and fact.value == "present")


# [실험] B(추정 모델) 질문은 열상·복통·고열만 낸다. 근거는 신고자 발화의 단서표로 찾고,
# 없으면 "근거 문장 없음"으로 표시한다. 진단이 아니라 동반 여부를 묻는 질문이다.
ESTIMATE_CUES = {
    "laceration": (
        r"교통사고|사고|다쳤|다치|칼|찔|베였|베어|추락|떨어졌|떨어져|넘어|부딪|찢어|맞았|유리|피가|피를",
        "{who} 다치거나 찢어진 곳이 있어요?",
    ),
    "abdominal_pain": (
        r"배(?:가|를|도)?\s*(?:아|쥐|뒤틀)|복통|명치|속이\s*(?:안\s*좋|아프|쓰리)|체했|소화|윗배|아랫배",
        "{who} 배가 아프다고 하세요?",
    ),
    "fever": (
        r"열(?:이|도|나)|뜨거|체온|오한|몸살|감기|\d+(?:\.\d)?\s*도",
        "{who} 열이 나세요?",
    ),
}


def estimate_evidence(code, turns):
    pattern = re.compile(ESTIMATE_CUES[code][0])
    for turn in turns:
        if turn.speaker == "operator":
            continue
        for clause in re.split(r"[.!?,\n]", turn.text):
            if pattern.search(clause):
                return clause.strip()[:80]
    return None


def estimated_questions(store, turns, symptoms, confirmed_codes):
    protocols = {c.source.protocol_id: c for c in store.chunks if c.kind == "protocol"}
    questions = []
    for symptom in sorted(symptoms, key=lambda item: item.score or 0, reverse=True):
        code = symptom.code
        anchor = protocols.get(SYMPTOM_PROTOCOLS.get(code))
        field = f"{SYMPTOM_PRESENCE}{code}"
        if code not in ESTIMATE_CUES:
            continue
        if not anchor or not estimate_question_is_open(field, turns, confirmed_codes):
            continue
        excerpt = next(
            (line.strip() for line in anchor.text.splitlines() if anchor.protocol_name in line),
            anchor.protocol_name,
        )[:220]
        evidence = estimate_evidence(code, turns)
        questions.append(
            Recommendation(
                question=ESTIMATE_CUES[code][1]
                .format(who=patient_word(turns))
                .replace("환자분 ", "환자분, ", 1),
                reason=(f'추정 근거: "{evidence}"' if evidence else "추정 근거: 근거 문장 없음"),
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
        self.store()._load()

    def recommend(
        self, turns, symptoms=(), previous=None, *, semantic=True, state=None, estimates=()
    ):
        if self.settings.rag_symptom_questions:
            return self.symptom_recommend(turns, symptoms, previous, state, estimates)
        try:
            store = self.store()
        except (OSError, ValueError, ImportError, KeyError):
            return RagResult(
                status="index_unavailable",
                state=update_state(turns, [], previous),
                message=(
                    "매뉴얼 인덱스를 사용할 수 없습니다. PDF 인덱싱을 완료하고 서버를 재시작하세요."
                ),
            )
        rule_state = update_state(turns, store.questions) if state is not None or previous else None
        state = state or update_state(turns, store.questions, previous)
        protocols = set(state.protocol_ids)
        confirmed_codes = {symptom.code for symptom in symptoms}
        duplicates = confirmed_codes.intersection(symptom.code for symptom in estimates)
        reported_symptoms = list(symptoms)
        symptoms = [symptom for symptom in symptoms if symptom.code not in duplicates]
        for symptom in symptoms:
            protocol = SYMPTOM_PROTOCOLS.get(symptom.code)
            if protocol:
                # Classifier output remains an uncertain retrieval hypothesis.
                key = f"protocol:{protocol}"
                if key not in state.fields:
                    state.fields[key] = Observation(
                        status="uncertain", value="yes", origin="symptom_model"
                    )
                protocols.add(protocol)
        # [실험] 증상 분류 결과를 상태표의 빈 칸에 채운다. 대화에서 이미 정해진 값은 덮지 않는다.
        model_fields = {"nausea_vomiting": ("vomiting", "yes"), "laceration": ("trauma", "yes")}
        for symptom in reported_symptoms:
            target = model_fields.get(symptom.code)
            if target and state.fields.get(target[0], Observation()).status == "unknown":
                state.fields[target[0]] = Observation(
                    status="confirmed", value=target[1], origin="symptom_model"
                )
        if reported_symptoms and (
            state.fields.get("chief_complaint", Observation()).status == "unknown"
        ):
            state.fields["chief_complaint"] = Observation(
                status="confirmed",
                value=", ".join(symptom.label for symptom in reported_symptoms),
                origin="symptom_model",
            )
        current = rule_state or state
        urgent = any(
            current.fields.get(field, Observation()).status == "uncertain"
            or current.fields.get(field, Observation()).value == "absent"
            for field in ("consciousness", "breathing")
        )
        if urgent:
            protocols.add("P08")
        state.protocol_ids = sorted(protocols)
        scores = {}
        retrieval = {
            "mode": "structural",
            "protocol_filter": ["INTRO", *state.protocol_ids],
            "index_release": store.manifest["release"],
        }
        if self.settings.rag_llm_compact_request and not getattr(store, "semantic_ready", True):
            semantic = False
        if semantic and not urgent and reported_text(turns):
            query = " ".join([c.label for c in symptoms] + [t.text for t in turns[-3:]])
            try:
                if not protocols:
                    routes = store.search(
                        query, [f"P{i:02}" for i in range(1, 34)], kind="protocol"
                    )
                    for chunk, distance in routes[:2]:
                        if distance <= self.settings.rag_route_max_distance:
                            protocol = chunk.source.protocol_id
                            protocols.add(protocol)
                            state.fields[f"protocol:{protocol}"] = Observation(
                                status="uncertain", value="yes", origin="semantic_retrieval"
                            )
                    state.protocol_ids = sorted(protocols)
                    retrieval["protocol_filter"] = ["INTRO", *state.protocol_ids]
                hits = store.search(query, ["INTRO", *state.protocol_ids])
                scores = {chunk.id: distance for chunk, distance in hits}
                retrieval.update(mode="chroma_semantic_and_metadata", hit_count=len(hits))
            except Exception as exc:
                # No transcript, credentials, or upstream exception messages enter logs.
                logger.warning("RAG semantic retrieval unavailable (%s)", type(exc).__name__)
                retrieval["warning"] = "의미 검색 지연/오류로 원문 프로토콜 순서를 사용했습니다."
        for question in store.questions:
            if question.source.protocol_id in protocols:
                state.fields.setdefault(field_for(question), Observation())
        bindings = store.bindings
        hide_intro = self.settings.rag_hide_intro_questions
        hidden = {"location", "callback"} if hide_intro else set()
        if hide_intro and not age_conditioned(store, protocols, bindings, state):
            hidden.add("age")
        candidates = []
        for chunk in store.questions:
            if chunk.source.protocol_id not in {"INTRO", *protocols}:
                continue
            binding = active_binding(
                chunk, store.questions, bindings.get(chunk.source.question_id), state
            )
            if (
                binding["review_reasons"]
                or binding["field"] in hidden
                or (urgent and binding["field"] not in {"location", "callback"})
                or not relevant_question(chunk, binding, state)
                or not conditions_met(binding, state)
                or answered(chunk, state)
            ):
                continue
            fact = state.fields.get(binding["field"], Observation())
            if chunk.source.question_id in state.asked_question_ids and fact.status == "unknown":
                continue
            candidates.append((chunk, binding))
        protocol_scores = {
            protocol: min(
                (
                    scores[c.id]
                    for c, _ in candidates
                    if c.source.protocol_id == protocol and c.id in scores
                ),
                default=2.0,
            )
            for protocol in protocols
        }

        def rank(item):
            chunk, binding = item
            protocol = chunk.source.protocol_id
            if binding["priority"] == 1:
                group = 0
            elif reported_protocol(state, protocol) and binding["priority"] < 4:
                group = 1
            elif protocol == "INTRO":
                group = 2
            else:
                group = 3
            return (
                group,
                binding["priority"],
                0 if protocol == "P02" else 1 if protocol != "INTRO" else 2,
                protocol_scores.get(protocol, 2.0),
                protocol,
                chunk.order,
            )

        candidates.sort(key=rank)
        selected = []
        used_fields = set()
        screening = [] if urgent else estimated_questions(store, turns, estimates, confirmed_codes)
        if "nausea_vomiting" in duplicates or any(
            q.field == f"{SYMPTOM_PRESENCE}nausea_vomiting" for q in screening
        ):
            used_fields.add("vomiting")
        for chunk, binding in candidates:
            if binding["field"] in used_fields:
                continue
            used_fields.add(binding["field"])
            fact = state.fields.get(binding["field"], Observation())
            reason = (
                "응답이 불확실하여 상담원 확인이 필요합니다."
                if fact.status == "uncertain"
                else "아직 확인되지 않은 필수 정보입니다."
                if binding["priority"] <= 2
                else f"{chunk.protocol_name} 프로토콜에서 아직 확인되지 않은 원문 질문입니다."
            )
            slot = binding["field"] if binding["field"] in SLOTS else None
            text = fill(slot, turns, reported_symptoms) if slot else local_question(chunk)
            selected.append(
                Recommendation(
                    question=contextual_question(text, binding["field"], state),
                    criteria=criteria_text(slot, protocols) if slot else [],
                    reason=reason,
                    related_symptom=chunk.protocol_name,
                    priority=binding["priority"],
                    source=chunk.source,
                    source_excerpt=chunk.text,
                    field=binding["field"],
                    condition_text=chunk.condition_text,
                )
            )
            if len(selected) >= 18:
                break
        selected[2:2] = screening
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
        message = "원문에 근거한 다음 질문입니다. 상담원이 원문과 환자 상태를 확인해 주세요."
        if not selected:
            message = (
                "현재 상태에서 추천할 수 있는 미확인 원문 질문이 없거나 분기 근거가 부족합니다. "
                "원문·검토 항목을 확인하세요."
            )
        if urgent:
            message = (
                "즉시 상담원 확인이 필요한 원문 위험 조건입니다. "
                "질문 응답이나 AI 처리를 기다리며 출동지령·응급처치 안내 절차를 지연시키지 마세요."
            )
        result = RagResult(
            status="ready" if selected else "insufficient_evidence",
            state=state,
            questions=selected[: 1 if urgent else 3],
            safety_alerts=alerts,
            instruction_references=instructions,
            requires_immediate_operator_review=urgent,
            message=message,
            retrieval=retrieval,
            review_count=store.manifest["review_items"],
        )
        result._candidates = selected
        if self.settings.rag_rule_questions:
            result.question_source = "rule"
        if self.settings.rag_llm_provider == "disabled":
            result.llm_status = "disabled"
            result.summary_provider = "disabled"
        return result

    def symptom_recommend(self, turns, symptoms, previous, state, estimates):
        """[실험] 증상 연계 질문 + 상황 태그. 매뉴얼 범주·검색·질문 경로는 쓰지 않는다."""
        from app.rag.symptom_mode import SYMPTOM_LABEL, plan

        rule_state = update_state(turns, [])
        state = state or update_state(turns, [], previous)
        if symptoms and state.fields.get("chief_complaint", Observation()).status == "unknown":
            state.fields["chief_complaint"] = Observation(
                status="confirmed",
                value=", ".join(symptom.label for symptom in symptoms),
                origin="symptom_model",
            )
        urgent = any(
            rule_state.fields.get(field, Observation()).status == "uncertain"
            or rule_state.fields.get(field, Observation()).value == "absent"
            for field in ("consciousness", "breathing")
        )
        alerts = []
        if urgent:
            try:
                intro = next(
                    c
                    for c in self.store().chunks
                    if c.kind == "procedure" and c.source.protocol_id == "INTRO"
                )
                line = next(x for x in intro.text.splitlines() if x.startswith("의식이 없"))
                alerts.append(Reference(text=line, source=intro.source))
            except (OSError, ValueError, ImportError, KeyError, StopIteration):
                pass
        picked = [] if urgent else plan(turns, state, symptoms, estimates, self.settings)
        sheet = Source(
            document_id="symptom_sheet",
            document_name="증상 연계 질문 세트(실험 초안)",
            sha256="-",
            pdf_page=1,
            protocol_id="SHEET",
        )
        questions = [
            Recommendation(
                question=text,
                reason=reason,
                related_symptom=group,
                priority=3,
                source=sheet.model_copy(update={"question_id": f"SHEET:{group}:{field}"}),
                source_excerpt=text,
                field=field,
            )
            for group, field, text, reason in picked
        ]
        limit = self.settings.rag_symptom_max_questions
        if urgent:
            message = (
                "즉시 상담원 확인이 필요한 원문 위험 조건입니다. "
                "질문 응답이나 AI 처리를 기다리며 출동지령·응급처치 안내 절차를 지연시키지 마세요."
            )
        elif questions:
            message = "증상과 상황으로 고른 질문입니다. 판정이 아니며 상담원이 확인해 주세요."
        else:
            message = "지금 증상·상황으로 더 물을 질문이 없습니다."
        result = RagResult(
            status="ready" if questions else "insufficient_evidence",
            state=state,
            questions=questions[:limit],
            safety_alerts=alerts,
            requires_immediate_operator_review=urgent,
            message=message,
            retrieval={
                "mode": "symptom_sheet",
                "symptoms": [SYMPTOM_LABEL.get(s.code, s.label) for s in symptoms],
            },
            question_source="symptom",
        )
        result._candidates = questions
        if self.settings.rag_llm_provider == "disabled":
            result.llm_status = "disabled"
            result.summary_provider = "disabled"
        return result

    def question_context(self, result):
        candidates = result._candidates or result.questions
        fields = {q.field for q in candidates}
        primaries = {q.source.question_id for q in candidates}
        context = {}
        sources = {}
        for candidate in candidates:
            if candidate.field.startswith(SYMPTOM_PRESENCE):
                key = candidate.source.question_id
                context[key] = {"text": candidate.source_excerpt, "field": candidate.field}
                sources[key] = candidate.source
        for chunk in self.store().questions:
            if chunk.source.protocol_id not in {"INTRO", *result.state.protocol_ids}:
                continue
            binding = active_binding(
                chunk,
                self.store().questions,
                self.store().bindings.get(chunk.source.question_id),
                result.state,
            )
            if binding["field"] not in fields or binding["review_reasons"]:
                continue
            if (
                not relevant_question(chunk, binding, result.state)
                or not conditions_met(binding, result.state)
                or answered(chunk, result.state)
            ):
                continue
            # Primary candidates plus a bounded number of same-field source details.
            field_count = sum(c["field"] == binding["field"] for c in context.values())
            if chunk.source.question_id not in primaries and field_count >= 3:
                continue
            context[chunk.source.question_id] = {"text": chunk.text, "field": binding["field"]}
            sources[chunk.source.question_id] = chunk.source
        return context, sources

    async def refine(self, turns, result, symptoms=(), *, mode="combined", estimates=()):
        if (
            self.settings.rag_rule_questions or self.settings.rag_symptom_questions
        ) and mode != "summary":
            return await self.rule_questions(turns, result, symptoms, mode, estimates)
        if self.settings.rag_llm_provider == "disabled":
            from starlette.concurrency import run_in_threadpool

            if (
                result.status != "index_unavailable"
                and not result.requires_immediate_operator_review
                and result.retrieval.get("mode") != "chroma_semantic_and_metadata"
            ):
                return await run_in_threadpool(
                    self.recommend,
                    turns,
                    symptoms,
                    state=result.state.model_copy(deep=True),
                    estimates=estimates,
                )
            result.llm_status = "disabled"
            result.summary_provider = "disabled"
            return result
        deadline = monotonic() + self.settings.rag_llm_timeout_seconds
        from starlette.concurrency import run_in_threadpool

        from app.rag.llm import RagLLM

        if self._llm is None:
            self._llm = RagLLM(self.settings)

        context, sources = {}, {}
        filled = False
        fill = getattr(self._llm, "fill_state", None)
        if (
            self.settings.rag_llm_state_fill
            and fill
            and result.status != "index_unavailable"
            and mode != "summary"
            and not result.requires_immediate_operator_review
        ):
            # [실험] 후보 질문의 칸 + 의식·호흡 중 미확인 칸만 LLM에 묻는다.
            asked = ["consciousness", "breathing"] + [
                q.field for q in (result._candidates or result.questions)
            ]
            unknown = [
                f
                for f in dict.fromkeys(asked)
                if result.state.fields.get(f, Observation()).status != "confirmed"
            ]
            try:
                state = await asyncio.wait_for(
                    fill(turns, result.state, unknown),
                    timeout=max(1, min(30, deadline - monotonic() - 5)),
                )
            except TimeoutError:
                state = None
            if state is not None:
                result = await run_in_threadpool(
                    self.recommend, turns, symptoms, state=state, estimates=estimates
                )
                filled = True
        if result.status != "index_unavailable" and mode != "summary":
            if (
                not filled
                and mode == "combined"
                and not result.requires_immediate_operator_review
                and result.retrieval.get("mode") != "chroma_semantic_and_metadata"
            ):
                result = await run_in_threadpool(
                    self.recommend,
                    turns,
                    symptoms,
                    state=result.state.model_copy(deep=True),
                    estimates=estimates,
                )
            if mode == "questions" and (
                result.requires_immediate_operator_review or not result.questions
            ):
                return result.model_copy(update={"questions": [], "questions_status": "not_needed"})
            context, sources = await run_in_threadpool(self.question_context, result)
        if mode == "questions" and not result.questions:
            return result.model_copy(update={"questions_status": "not_needed"})
        options = (
            {"questions_only": True}
            if mode == "questions"
            else {"summary_only": True}
            if mode == "summary"
            else {}
        )
        enriched = await self._llm.enrich(turns, result, context, **options)
        compact = (
            self.settings.rag_llm_provider == "openai_compatible"
            and self.settings.rag_llm_compact_request
        )
        refined = (
            result.model_copy(deep=True)
            if compact or result.status == "index_unavailable"
            else self.recommend(
                turns, symptoms, semantic=False, state=enriched.state, estimates=estimates
            )
        )
        refined.retrieval = result.retrieval
        refined.llm_status = enriched.status
        refined.llm_error_code = enriched.error_code
        refined.retry_after_seconds = enriched.retry_after_seconds
        refined.llm_model = enriched.model
        refined.summary_provider = (
            "disabled"
            if enriched.status == "disabled"
            else "unavailable"
            if enriched.status in ("unavailable", "not_configured", "partial")
            else "pending"
        )
        if enriched.summary:
            refined.summary = enriched.summary
            refined.summary_provider = "llm"
        if mode == "summary":
            refined.questions = []
            return refined
        if mode == "questions":
            refined.questions_status = (
                "completed" if enriched.status == "completed" else "unavailable"
            )
            refined.summary_provider = "pending"
        if result.requires_immediate_operator_review:
            refined.requires_immediate_operator_review = True
            refined.safety_alerts = result.safety_alerts
            refined.message = result.message
            refined.questions = refined.questions[:1]
        if refined.requires_immediate_operator_review:
            return refined
        if ranking := enriched.ranking:
            order = {key: i for i, key in enumerate(ranking)}
            refined.questions.sort(key=lambda q: (q.priority, order.get(q.source.protocol_id, 999)))
            for question in refined.questions:
                question.selection_origin = "llm_ranking"
        # Re-selection above removes newly confirmed fields before any rewrite is accepted.
        conversation = " ".join(t.text for t in turns)

        def apply_drafts(drafts, candidates, context, sources):
            drafts = {q.candidate_id: q for q in drafts}
            candidates = {q.source.question_id for q in candidates}
            for question in refined.questions:
                key = question.source.question_id
                draft = drafts.get(key)
                if not draft or key not in candidates or key not in draft.source_ids:
                    continue
                ids = list(dict.fromkeys(draft.source_ids))
                if any(i not in context or context[i]["field"] != question.field for i in ids):
                    continue
                evidence = conversation + " " + " ".join(context[i]["text"] for i in ids)
                if not numbers_supported(draft.question, evidence):
                    continue
                text = question_text(draft.question)
                if (
                    not text
                    or text == question.source_excerpt
                    or not matches_question_focus(question.field, text)
                ):
                    continue
                question.question = contextual_question(text, question.field, refined.state)
                # Keep the source/state-based local rationale. The model may
                # paraphrase a question, but cannot add medical causal claims.
                question.supporting_sources = [sources[i] for i in ids if i != key]
                question.selection_origin = "llm_rewrite"

        apply_drafts(enriched.questions, result._candidates or result.questions, context, sources)
        missing = [q for q in refined.questions if q.selection_origin != "llm_rewrite"]
        rewrite = getattr(self._llm, "rewrite_missing", None)
        remaining = deadline - monotonic()
        if (
            missing
            and enriched.status == "completed"
            and rewrite
            and remaining > 1
            and not self.settings.rag_llm_compact_request
        ):
            repair_context, repair_sources = self.question_context(refined)
            try:
                repaired = await asyncio.wait_for(
                    rewrite(turns, refined, missing, repair_context), timeout=remaining
                )
            except TimeoutError:
                pass  # Keep the summary and the grounded source question.
            else:
                apply_drafts(repaired.questions, missing, repair_context, repair_sources)
        return refined

    async def rule_questions(self, turns, result, symptoms, mode, estimates):
        """[실험] 실시간 질문은 LLM 없이 규칙으로. combined면 요약만 LLM에 따로 요청한다."""
        from starlette.concurrency import run_in_threadpool

        rule = result
        if result.status != "index_unavailable" and not result.requires_immediate_operator_review:
            state = result.state.model_copy(deep=True)
            if self.settings.rag_llm_answer_check and mode != "summary":
                # 규칙 질문은 이미 화면에 나갔다. LLM은 못 읽은 답만 뒤에서 고친다.
                from app.rag.answer_check import AnswerChecker

                fixes = await AnswerChecker(self.settings).corrections(turns, state)
                state.fields.update(fixes)
            rule = await run_in_threadpool(
                self.recommend,
                turns,
                symptoms,
                state=state,
                estimates=estimates,
            )
        if rule.question_source != "symptom":
            rule.question_source = "rule"
        rule.questions_status = "completed" if rule.questions else "not_needed"
        if mode == "questions":
            rule.summary_provider = "pending"
            return rule
        summary = await self.refine(turns, rule, symptoms, mode="summary")
        rule.summary = summary.summary
        rule.summary_provider = summary.summary_provider
        rule.llm_status = summary.llm_status
        rule.llm_error_code = summary.llm_error_code
        rule.llm_model = summary.llm_model
        rule.retry_after_seconds = summary.retry_after_seconds
        return rule

    async def close(self):
        if self._llm is not None:
            await self._llm.close()
