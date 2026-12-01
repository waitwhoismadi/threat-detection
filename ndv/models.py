from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SensitiveHit:
    category: str
    api: str
    line: int
    snippet: str
    weight: float = 0.0


@dataclass
class FunctionInfo:
    id: str
    name: str
    file: str
    start_line: int
    end_line: int
    code: str
    calls: list[str] = field(default_factory=list)
    string_literals: list[str] = field(default_factory=list)
    numeric_literals: list[str] = field(default_factory=list)
    sensitive: list[SensitiveHit] = field(default_factory=list)
    callers: list[str] = field(default_factory=list)


@dataclass
class DocItem:
    id: str
    section: str
    text: str
    kind: str = "list"


@dataclass
class FunctionResult:
    func: FunctionInfo
    rule_score: float
    p_ml: float | None
    undoc_score: float | None
    llm_summary: str | None
    matched_doc: str | None
    match_similarity: float | None
    risk: float
    reasons: list[str] = field(default_factory=list)
    llm_suspicious: bool | None = None
    llm_suspicious_reason: str | None = None
    llm_capabilities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
