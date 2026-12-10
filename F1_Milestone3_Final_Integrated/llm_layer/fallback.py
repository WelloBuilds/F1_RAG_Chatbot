"""What the user sees when the model cannot (or must not) answer. The facts always stay visible."""
from typing import Any, Dict, List

from .context import fmt_value, select_contributions

API_ERROR_MESSAGE = "API connection error"                    # the ONLY thing shown about a failed call (milestone 3.a)
NO_DATA_MESSAGE = "The knowledge graph has no data for that question."
OUT_OF_SCOPE_MESSAGE = ("I don't have the knowledge to answer that. I can only answer Formula 1 questions that the "
                        "Formula 1 knowledge graph covers.")
MAX_FALLBACK_ROWS = 5


def direct_reading(rows: List[Dict[str, Any]], scope: str = "") -> str:
    """The retrieved rows written as plain text, no language model involved."""
    if not rows:
        return NO_DATA_MESSAGE
    lines = ["Here is what the knowledge graph returned:"]
    for i, row in enumerate(rows[:MAX_FALLBACK_ROWS], start=1):
        lines.append(f"{i}. " + ", ".join(f"{key.replace('_', ' ')}: {fmt_value(value)}" for key, value in row.items() if fmt_value(value) != ""))
    if len(rows) > MAX_FALLBACK_ROWS:
        lines.append(f"(and {len(rows) - MAX_FALLBACK_ROWS} more rows, see the retrieval trace)")
    if scope:
        lines.append(f"Scope: {scope}")
    return "\n".join(lines)


def direct_reading_explanation(ctx: Dict[str, Any]) -> str:
    """The prediction and its strongest SHAP contributions as plain text, no language model involved."""
    prob, thr = ctx["probability"], ctx.get("threshold")
    cls = ctx.get("predicted_class") or ("podium" if thr is not None and prob >= thr else "not podium")
    lines = [f"The model gives {ctx.get('driver', 'the driver')} a podium probability of {prob:.3f}"
             + (f" (decision threshold {thr:.3f})" if thr is not None else "") + f", so the predicted class is: {cls}."]
    up, down = select_contributions(ctx["features"], ctx.get("top_k", 3))
    if up:
        lines.append("Pushed the probability up: " + "; ".join(f"{f['label']} ({f['shap']:+.3f})" for f in up) + ".")
    if down:
        lines.append("Pulled it down: " + "; ".join(f"{f['label']} ({f['shap']:+.3f})" for f in down) + ".")
    if ctx.get("actual"):
        lines.append(f"Actual finish: {ctx['actual']}.")
    lines.append("These contributions show what the model relies on; they are not causes of a podium.")
    return "\n".join(lines)
