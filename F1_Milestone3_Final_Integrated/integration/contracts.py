from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass
class RetrievalResult:
    template: str
    cypher: str
    parameters: dict[str, Any]
    rows: list[dict[str, Any]]
    scope_note: str = ""
    graphical: bool = False
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    answerable: bool = True
    refusal_reason: str | None = None
    needs_clarification: bool = False
    clarification_message: str | None = None

    @property
    def empty(self) -> bool:
        return len(self.rows) == 0

@dataclass
class PredictionResult:
    probability: float
    predicted_class: str
    threshold: float
    actual_finish: int | None = None
    explanation_text: str | None = None
    local_contributions: list[dict[str, Any]] = field(default_factory=list)
    plot: Any = None
