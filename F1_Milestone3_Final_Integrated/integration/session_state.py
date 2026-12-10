from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SessionContext:
    intent: str | None = None
    entities: dict[str, Any] = field(default_factory=dict)       # IDs / years used by Cypher
    entity_labels: dict[str, str] = field(default_factory=dict) # human-readable cache labels
    pending_clarification: dict[str, Any] | None = None
    pending_user_message: str | None = None
    pending_nlu: dict[str, Any] | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    prediction_prefill: dict[str, Any] = field(default_factory=dict)
    prediction_context: dict[str, Any] = field(default_factory=dict)
    requested_view: str = "Chat"

    def _clear_conflicts(self, new_entities: dict[str, Any]) -> None:
        # A single-year follow-up replaces a previous range and vice versa.
        if new_entities.get("year") is not None:
            self.entities.pop("year_range", None)
            self.entity_labels.pop("year_range", None)
        if new_entities.get("year_range") is not None:
            self.entities.pop("year", None)
            self.entity_labels.pop("year", None)

    def update_entities(self, new_entities: dict[str, Any], labels: dict[str, str] | None = None) -> None:
        clean = {k: v for k, v in new_entities.items() if v is not None}
        self._clear_conflicts(clean)
        self.entities.update(clean)
        if labels:
            self.entity_labels.update({k: v for k, v in labels.items() if v})

    def replace_entities(self, new_entities: dict[str, Any], labels: dict[str, str] | None = None) -> None:
        """Start a fresh in-domain question without leaking slots from an older one."""
        self.entities = {k: v for k, v in new_entities.items() if v is not None}
        self.entity_labels = {k: v for k, v in (labels or {}).items() if v and k in self.entities}

    def add_message(self, role: str, content: str, **meta: Any) -> None:
        self.messages.append({"role": role, "content": content, **meta})

    def clear_clarification(self) -> None:
        self.pending_clarification = None
        self.pending_user_message = None
        self.pending_nlu = None

    def cache_snapshot(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "entities": dict(self.entities),
            "labels": dict(self.entity_labels),
            "pending_clarification": self.pending_clarification,
        }


def get_context() -> SessionContext:
    import streamlit as st
    if "context" not in st.session_state:
        st.session_state.context = SessionContext()
    return st.session_state.context


def reset_context() -> None:
    import streamlit as st
    st.session_state.context = SessionContext()
    # Prediction output is UI state rather than conversational cache; clear it too.
    for key in ("prediction_result_state", "prediction_explanation_state"):
        st.session_state.pop(key, None)
