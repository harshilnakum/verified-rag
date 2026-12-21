from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from verified_rag.llm import LlmError

KIND_SIMPLE = "SIMPLE"
KIND_MULTI_HOP = "MULTI_HOP"
MAX_SUB_QUERIES = 4
MIN_MULTI_HOP = 2
MAX_QUERY_CHARS = 300

SYSTEM_PROMPT = (
    "You prepare questions for a document search system. "
    "Decide if the question needs one search or several. "
    "A SIMPLE question can be answered from one passage. "
    "A MULTI_HOP question needs facts from different passages, "
    "for example a comparison, a sum over several items, or a fact "
    "that depends on another fact. "
    "For MULTI_HOP, write 2 to 4 short search queries, each one "
    "asking for a single fact. "
    "For SIMPLE, write one query. "
    "Reply with only JSON in this shape: "
    '{"kind": "SIMPLE" or "MULTI_HOP", "sub_queries": ["..."]}'
)


class Plan(BaseModel):
    kind: Literal["SIMPLE", "MULTI_HOP"]
    sub_queries: list[str]


@dataclass
class Decomposition:
    kind: str
    sub_queries: list
    failed: bool = False
    error: str = ""


def decompose(client, question):
    question = question.strip()
    if question == "":
        raise ValueError("question is empty")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        plan = client.complete_json(messages, Plan)
    except LlmError as error:
        return Decomposition(KIND_SIMPLE, [question], True, str(error))
    return plan_to_decomposition(plan, question)


def plan_to_decomposition(plan, question):
    if plan.kind == KIND_SIMPLE:
        return Decomposition(KIND_SIMPLE, [question])
    queries = clean_queries(plan.sub_queries)
    if len(queries) < MIN_MULTI_HOP:
        return Decomposition(KIND_SIMPLE, [question])
    return Decomposition(KIND_MULTI_HOP, queries)


def clean_queries(queries):
    result = []
    seen = set()
    for query in queries:
        text = " ".join(query.split())
        text = text[:MAX_QUERY_CHARS].strip()
        key = text.lower()
        if text == "" or key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) == MAX_SUB_QUERIES:
            break
    return result
