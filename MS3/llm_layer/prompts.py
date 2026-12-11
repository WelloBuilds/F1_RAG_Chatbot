"""The prompts (milestone 3.a): PERSONA (system message) + CONTEXT + TASK (user message), for
  1. grounded answers (retrieved Cypher rows -> a sentence) and
  2. prediction explanations (SHAP contributions + graph facts -> a fan-friendly explanation).
Two prompting styles: "zero_shot" (rules only) and "few_shot" (rules + worked examples with invented names).
Optional 'improvement' rules are the extra instructions used in the before-and-after experiment.
The base prompts deliberately do NOT contain the improvement phrases; the offline mock models react to them."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .context import entities_text, fmt_value, row_line, rows_block, select_contributions
from .mock_models import REFUSAL_EXACT
from .templates_info import glossary_lines, scope_for

STYLES = ("zero_shot", "few_shot")

PERSONA = ("You are an F1 data analyst who answers fans' questions strictly from a Formula 1 knowledge graph. You write in a friendly, "
           "clear and concise way, like a good race-weekend commentator, but you never use your own memory of real races, drivers or "
           "seasons: if a fact is not in the context you were given, you do not know it.")


@dataclass
class PromptBundle:
    system: str            # the PERSONA
    user: str              # CONTEXT, then TASK
    kind: str = "grounded"

    @property
    def text(self) -> str:                      # the whole prompt, as stored in the log
        return f"[SYSTEM]\n{self.system}\n\n[USER]\n{self.user}"

    def messages(self, supports_system_role: bool = True) -> List[Dict[str, str]]:
        if supports_system_role:
            return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]
        return [{"role": "user", "content": self.system + "\n\n" + self.user}]      # models without a system role (some free ones)


# ------------------------------------------------------------------------------------------------ grounded answers
GROUNDED_TASK = """TASK
Answer the user's question using ONLY the retrieved results in the context above.
- Quote every number, name and time exactly as it appears in the results. Do not calculate new numbers.
- Do not add any count, name, date or fact that is not in the context, and do not use what you remember about Formula 1.
- Start with the answer, then add at most one sentence of detail. Keep it conversational, in plain English, at most four sentences.
- Finish with one short sentence that states the scope of the figures (what the data covers and excludes), based on the scope line in the context.
- If the results are empty or do not contain what is needed, say that the context is insufficient and that you do not have the knowledge to answer from the knowledge graph. Do not guess.
- These are descriptive statistics: never say that one thing caused or explains another."""

GROUNDED_EXAMPLES = """EXAMPLES (worked answers in the required style; every name and number in them is invented for illustration and must never be reused in your answer)
Example 1
Question: How many points and wins did Marco Bellini have in 2015?
Entities: driver=Marco Bellini; season=2015
Results: 1. Driver=Marco Bellini | Points=212 | Wins=3
Scope: Grand Prix results only; sprint races are not included.
Answer: Marco Bellini scored 212 points and won 3 races in 2015. Scope: Grand Prix results only, sprint races excluded.

Example 2
Question: Which constructors were most reliable?
Entities: constructor=none; years=2018 to 2021
Results: 1. Constructor=Falcon Racing | Entries=200 | Classified=180 | Reliability=0.9   2. Constructor=Harbor GP | Entries=190 | Classified=161 | Reliability=0.8474
Scope: Reliability counts race entries in Grand Prix races only.
Answer: Falcon Racing was the most reliable, with 180 classified finishes from 200 entries (0.9). Harbor GP followed with 161 from 190 entries (0.8474). Scope: Grand Prix race entries only.

Example 3
Question: How many wins did Anna Keller have in 1952?
Entities: driver=Anna Keller; season=1952
Results: 0 rows (nothing returned)
Answer: I don't have the knowledge to answer that: the retrieved results are empty, so the context is insufficient."""

# ------------------------------------------------------------------------------------------------ explanations
EXPLANATION_TASK = """TASK
Explain the model's podium prediction to a non-technical Formula 1 fan, using ONLY the context above.
- Say whether the model predicts a podium, and give the probability and the decision threshold exactly as shown.
- Say which features pushed the probability up and which pulled it down, by name, and roughly how much (use the numbers or the strength words exactly as shown).
- You may mention the supporting graph facts as background about past results, but only the ones listed, and never as a cause.
- A contribution shows what the model relies on, it is not a cause of a podium: never say a feature caused, decided or explains the result.
- Do not invent a feature, a value or a fact that is not in the context. If the actual finish is shown, state it; if it is not available, do not guess it.
- At most six sentences, in plain language."""

EXPLANATION_EXAMPLES = """EXAMPLES (worked explanations in the required style; the names and numbers are invented for illustration and must never be reused)
Example context: Anna Keller at the 2023 Silverlake Grand Prix; probability 0.71; threshold 0.40; predicted class podium; the starting grid position (+0.52) and the team's recent form (+0.31) raised it; the qualifying position (-0.12) lowered it; the actual result is not available.
Example explanation: The model gives Anna Keller a podium probability of 0.71, above its threshold of 0.40, so it predicts a podium. Her starting grid position (+0.52) and her team's recent form (+0.31) pushed the probability up, while her qualifying position (-0.12) pulled it down a little. These are the things the model relies on for this estimate, not causes of a podium, and the actual finish is not available."""

SILENT_CHECK = "check silently that every name and every number in your answer appears in the context above; delete anything that does not."
GROUNDED_IMPROVEMENTS = {
    "correctness": "EXTRA RULE (correctness): Put the direct answer first, using the exact names and numbers of the first rows of the results, then give the scope.",
    "faithfulness": "EXTRA RULE (faithfulness): Before you answer, " + SILENT_CHECK,
    "refusal": f"EXTRA RULE (refusal): If the results are empty or do not answer the question, reply exactly: \"{REFUSAL_EXACT}\"",
}
EXPLANATION_IMPROVEMENTS = {
    "faithfulness": "EXTRA RULE (faithfulness): Before you answer, " + SILENT_CHECK,
    "fidelity": ("EXTRA RULE (fidelity): Mention the strongest positive contribution first, then the strongest negative one, then every other feature "
                 "in the two contribution lists, strongest first. Say for each one whether it pushed the probability up or pulled it down, "
                 "and mention no feature that is not in those lists."),
}
KNOWN_IMPROVEMENTS = set(GROUNDED_IMPROVEMENTS) | set(EXPLANATION_IMPROVEMENTS)


def _check(style: str, improvement: Optional[str]) -> None:
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got '{style}'")
    if improvement and improvement not in KNOWN_IMPROVEMENTS:
        raise ValueError(f"unknown improvement '{improvement}' (known: {sorted(KNOWN_IMPROVEMENTS)})")


def build_grounded_prompt(question: str, intent: str, entities: Dict[str, Any], rows: List[Dict[str, Any]], scope_note: str = "",
                          style: str = "zero_shot", improvement: Optional[str] = None, template: Optional[str] = None) -> PromptBundle:
    _check(style, improvement)
    scope = scope_for(template or intent, scope_note)
    columns = list(rows[0].keys()) if rows else []
    glossary = glossary_lines(template or intent, columns)
    context = ["CONTEXT", f"Question: {question}", f"Detected intent: {intent}", f"Extracted entities: {entities_text(entities)}", rows_block(rows), "",
               f"Scope of the data: {scope}"]
    if glossary:
        context.append("Column meanings: " + "; ".join(glossary))
    task = [GROUNDED_TASK]
    if improvement in GROUNDED_IMPROVEMENTS:
        task.append(GROUNDED_IMPROVEMENTS[improvement])
    if style == "few_shot":
        task.append(GROUNDED_EXAMPLES)
    return PromptBundle(PERSONA, "\n".join(context) + "\n\n" + "\n\n".join(task), "grounded")


def _strength(shap: float, biggest: float) -> str:
    ratio = abs(shap) / biggest if biggest else 0.0
    return "strong" if ratio >= 0.66 else "moderate" if ratio >= 0.33 else "small"


def build_explanation_prompt(ctx: Dict[str, Any], style: str = "zero_shot", improvement: Optional[str] = None) -> PromptBundle:
    """ctx keys: driver, race, probability, threshold, predicted_class (optional), actual (optional, e.g. 'P2'), top_k (default 3),
    features [{name, label, value, shap, aliases?}], global_importance [str | {label, importance}] (optional), graph_facts [str | row dict] (optional)."""
    _check(style, improvement)
    features, k = ctx["features"], ctx.get("top_k", 3)
    prob, thr = ctx["probability"], ctx["threshold"]
    cls = ctx.get("predicted_class") or ("podium" if prob >= thr else "not podium")
    biggest = max((abs(f["shap"]) for f in features), default=0.0)
    up, down = select_contributions(features, k)

    def contribution(f):
        return f"- {f['label']} ({f['name']} = {fmt_value(f.get('value'))}): {f['shap']:+.3f} ({_strength(f['shap'], biggest)})"

    lines = ["CONTEXT",
             f"Scored driver and race: {ctx['driver']} at {ctx['race']}",
             f"Model output: podium probability = {prob:.3f}; decision threshold = {thr:.3f}; predicted class = {cls}",
             f"Actual finish: {ctx.get('actual') or 'not available'}",
             "Feature values (what the model was given):"]
    lines += [f"- {f['label']} ({f['name']}) = {fmt_value(f.get('value'))}" for f in features]
    if ctx.get("shap_units"):
        lines += [f"Contribution units: {ctx['shap_units']} (a positive number raised the podium probability, a negative number lowered it)"]
    lines += ["Strongest contributions that RAISED the probability:"] + ([contribution(f) for f in up] or ["(none)"])
    lines += ["Strongest contributions that LOWERED the probability:"] + ([contribution(f) for f in down] or ["(none)"])
    lines += ["Global importance (whole-model SHAP findings from the training analysis, not about this row):"]
    glob = ctx.get("global_importance") or []
    lines += [f"- {g['label']}: {fmt_value(g.get('importance'))}" if isinstance(g, dict) else f"- {g}" for g in glob] or ["(not provided)"]
    lines += ["Supporting graph facts (only races strictly before this one):"]
    facts = ctx.get("graph_facts") or []
    lines += [f"- {row_line(f) if isinstance(f, dict) else f}" for f in facts] or ["(none available)"]
    task = [EXPLANATION_TASK]
    if improvement in EXPLANATION_IMPROVEMENTS:
        task.append(EXPLANATION_IMPROVEMENTS[improvement])
    if style == "few_shot":
        task.append(EXPLANATION_EXAMPLES)
    return PromptBundle(PERSONA, "\n".join(lines) + "\n\n" + "\n\n".join(task), "explanation")
