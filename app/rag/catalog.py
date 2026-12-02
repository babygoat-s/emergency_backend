"""Build and load the source-bound questions used by the recommender."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field

from app.rag.question_bank import active_binding, local_question
from app.rag.rules import binding_for
from app.rag.schemas import RagModel, Reference, Source

CATALOG_NAME = "recommendation_questions.json"


class QuestionEntry(RagModel):
    question: str
    protocol_name: str
    field: str
    priority: int = Field(ge=1, le=4)
    conditions: list[dict]
    condition_text: str | None
    review_reasons: list[str]
    applicability: Literal["intake", "reported_protocol", "scene_risk", "unclear_companion"]
    source: Source
    source_excerpt: str
    supporting_evidence: list[Reference]


def build_catalog(chunks, bindings, documents):
    questions = [chunk for chunk in chunks if chunk.kind == "question"]
    sop = {chunk.id: chunk for chunk in chunks if chunk.source.document_id == "sop501"}
    entries = []
    previous = None
    for question in questions:
        protocol = question.source.protocol_id
        if previous and previous.source.protocol_id != protocol:
            previous = None
        binding = active_binding(
            question,
            questions,
            bindings.get(question.source.question_id) or binding_for(question, previous),
        )
        previous = question
        field = binding["field"]
        evidence = []
        if protocol == "INTRO" and field in {"location", "callback"}:
            keys = ("011", "012") if field == "callback" else ("014", "015")
            passages = [sop.get(f"sop501-SOP501-p004-procedure-{key}") for key in keys]
            if all(passages) and "전화번호" in "".join(c.text for c in passages).replace(" ", ""):
                evidence.append(
                    Reference(text="".join(c.text for c in passages), source=passages[0].source)
                )
        applicability = "intake" if protocol == "INTRO" else "reported_protocol"
        if field == "scene_safety":
            applicability = "scene_risk"
        elif protocol == "INTRO" and field == "with_patient":
            applicability = "unclear_companion"
        entries.append(
            QuestionEntry(
                question=local_question(question),
                protocol_name=question.protocol_name,
                field=field,
                priority=binding["priority"],
                conditions=binding["conditions"],
                condition_text=question.condition_text,
                review_reasons=binding["review_reasons"],
                applicability=applicability,
                source=question.source,
                source_excerpt=question.text,
                supporting_evidence=evidence,
            )
        )
    return {
        "schema_version": 1,
        "documents": {doc["id"]: doc["sha256"] for doc in documents},
        "questions": [entry.model_dump(mode="json") for entry in entries],
    }


def write_catalog(path, chunks, bindings, documents):
    catalog = build_catalog(chunks, bindings, documents)
    rows = [json.dumps(entry, ensure_ascii=False) for entry in catalog.pop("questions")]
    header = json.dumps(catalog, ensure_ascii=False, indent=2).removesuffix("\n}")
    questions = ",\n    ".join(rows)
    path.write_text(f'{header},\n  "questions": [\n    {questions}\n  ]\n}}\n', encoding="utf-8")


class QuestionCatalog:
    def __init__(self, data):
        self.entries = [QuestionEntry.model_validate(row) for row in data["questions"]]
        self.by_protocol = defaultdict(list)
        for entry in self.entries:
            self.by_protocol[entry.source.protocol_id].append(entry)

    @classmethod
    def load(cls, store):
        documents = store.manifest.get("documents", [])
        hashes = {doc["id"]: doc["sha256"] for doc in documents}
        for path in (store.path / CATALOG_NAME, Path(__file__).with_name(CATALOG_NAME)):
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["schema_version"] == 1 and data["documents"] == hashes:
                    return cls(data)
        return cls(build_catalog(store.chunks, store.bindings, documents))
