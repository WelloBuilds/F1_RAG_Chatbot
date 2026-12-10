"""How retrieved rows, entities and values are turned into text. ONE place, so that the prompt, the fallback wording and the
evaluation metrics all see exactly the same text (the faithfulness check compares the answer with this text)."""
import datetime
from typing import Any, Dict, List

MAX_ROWS = 15            # keeps the prompt small (the milestone wants templates to end with LIMIT / an aggregation anyway)


def fmt_value(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "iso_format"):                                    # neo4j Date / DateTime
        return value.iso_format()
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")                    # 395.0 -> 395, 0.923077 -> 0.9231
    if isinstance(value, (list, tuple)):
        return ", ".join(fmt_value(v) for v in value)
    return str(value).replace("\n", " ").strip()


def row_line(row: Dict[str, Any]) -> str:
    return " | ".join(f"{key}={fmt_value(value)}" for key, value in row.items() if fmt_value(value) != "")


def entities_text(entities: Dict[str, Any]) -> str:
    parts = [f"{key}={fmt_value(value)}" for key, value in (entities or {}).items() if fmt_value(value) != ""]
    return "; ".join(parts) if parts else "none"


def rows_block(rows: List[Dict[str, Any]], limit: int = MAX_ROWS) -> str:
    """'Retrieved results (N rows):' followed by numbered rows. (The offline mock models parse exactly this layout.)"""
    n = len(rows)
    if n == 0:
        return "Retrieved results (0 rows):\n(no rows were returned)"
    shown = rows[:limit]
    note = "" if n <= limit else f", showing the first {limit}"
    header = f"Retrieved results ({n} row{'s' if n != 1 else ''}{note}):"
    return "\n".join([header] + [f"{i}. {row_line(r)}" for i, r in enumerate(shown, start=1)])


def context_text_blob(question: str, entities: Dict[str, Any], rows: List[Dict[str, Any]], scope_note: str = "") -> str:
    """Everything the model may legitimately quote. metrics.py checks the answer against this text."""
    parts = [f"Question: {question}", f"Extracted entities: {entities_text(entities)}", rows_block(rows)]
    if scope_note:
        parts.append(f"Scope of the data: {scope_note}")
    return "\n".join(parts)


def select_contributions(features: List[Dict[str, Any]], k: int = 3):
    """(raising, lowering): the top-k positive and top-k negative SHAP contributions among the 2k largest in absolute value.
    MUST stay identical to metrics.listed_features (the fidelity metric uses that rule); tests/test_llm_layer.py checks it."""
    ranked = sorted(features, key=lambda f: -abs(f["shap"]))[: max(k, 1) * 2]
    return [f for f in ranked if f["shap"] > 0][:k], [f for f in ranked if f["shap"] < 0][:k]
