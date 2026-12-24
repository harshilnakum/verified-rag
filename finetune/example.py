import json
from dataclasses import dataclass, field

from verified_rag.verify import SYSTEM_PROMPT, build_prompt

LABELS = ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")


class ExampleError(ValueError):
    pass


@dataclass
class Passage:
    chunk_id: str
    filename: str
    section_path: str
    content: str


@dataclass
class ClaimText:
    text: str


@dataclass
class Example:
    example_id: str
    source: str
    group: str
    label: str
    claim: str
    reason: str
    passages: list = field(default_factory=list)

    def check(self):
        if self.label not in LABELS:
            raise ExampleError("bad label: " + str(self.label))
        if self.claim.strip() == "":
            raise ExampleError("empty claim in " + self.example_id)
        if "\n" in self.claim:
            raise ExampleError("claim has a line break in " + self.example_id)
        if len(self.passages) == 0:
            raise ExampleError("no passages in " + self.example_id)


def to_messages(example):
    prompt = build_prompt(ClaimText(example.claim), example.passages)
    answer = json.dumps({"label": example.label, "reason": example.reason})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]


def to_row(example):
    example.check()
    return {
        "id": example.example_id,
        "source": example.source,
        "group": example.group,
        "label": example.label,
        "messages": to_messages(example),
    }


def claim_of_row(row):
    prompt = row["messages"][1]["content"]
    marker = "\nClaim: "
    at = prompt.rfind(marker)
    if at < 0:
        raise ExampleError("prompt has no claim line")
    return prompt[at + len(marker) :]


def passages_of_row(row):
    prompt = row["messages"][1]["content"]
    marker = "\nClaim: "
    at = prompt.rfind(marker)
    if at < 0:
        raise ExampleError("prompt has no claim line")
    return prompt[:at]
