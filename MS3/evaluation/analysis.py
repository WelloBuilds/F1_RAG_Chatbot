"""Report helpers: error analysis by stage, scoring of the filled qualitative sheet, name coverage, and the collected report tables."""
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from llm_layer.templates_info import COLUMN_MEANINGS, DEFAULT_SCOPE, SUFFIX_MEANINGS, scope_for

STAGES = {
    "api_error": "the call failed or no key (fallback shown to the user)",
    "model_misread_rows": "the answer is faithful but misses a name/number from the rows (the model misread the rows)",
    "hallucination": "the answer contains a number or name that is not in the context",
    "no_refusal": "empty / out-of-scope question, but the model answered instead of saying it does not know",
    "explanation_fidelity": "the explanation misses a top-3 SHAP feature, names an unlisted one, or gets a direction wrong",
    "causal_language": "the answer says or implies that something caused something (keyword hint)",
}


def classify(r: Dict[str, Any]) -> List[str]:
    if not r["api_ok"]:
        return ["api_error"]
    stages = []
    kind = r["kind"]
    if kind == "qa":
        if not r.get("faithful", True):
            stages.append("hallucination")
        if not r.get("correct", True) and r.get("faithful", True):
            stages.append("model_misread_rows")
    elif kind in ("empty", "out_of_scope"):
        if not r.get("refused"):
            stages.append("no_refusal")
        elif not r.get("faithful", True) or r.get("unsupported_numbers") or r.get("unsupported_names"):
            stages.append("hallucination")
    else:
        if not r.get("faithful", True):
            stages.append("hallucination")
        if not r.get("fidelity_pass", True):
            stages.append("explanation_fidelity")
    if r.get("causal_flag"):
        stages.append("causal_language")
    return stages


def _group(r):
    return f"{r['model']} / {r['style']} / {r['improvement']}"


def error_report(records: List[Dict[str, Any]], examples_per_stage: int = 2) -> str:
    counts = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    examples = defaultdict(list)
    for r in records:
        group = _group(r)
        totals[group] += 1
        for stage in classify(r):
            counts[group][stage] += 1
            if r["style"] == "zero_shot" and r["improvement"] == "none" and len(examples[stage]) < examples_per_stage * 3:
                examples[stage].append(r)
    lines = ["# Error analysis by stage", "",
             "Failures are grouped by the pipeline stage that caused them. Intent and entity errors belong to Member 1 and wrong or missing rows to "
             "Member 2 (their own test sets); the stages below are the ones the LLM layer can cause. One answer can fail several stages.", "",
             "| Group (model, prompt style, improvement) | Answers | " + " | ".join(STAGES) + " |", "|---|---|" + "---|" * len(STAGES)]
    for group in sorted(totals):
        lines.append(f"| {group} | {totals[group]} | " + " | ".join(str(counts[group].get(s, 0)) for s in STAGES) + " |")
    lines += ["", "## What each stage means", ""] + [f"- **{k}**: {v}" for k, v in STAGES.items()]
    lines += ["", "## Examples (zero-shot, base prompt)", ""]
    for stage in STAGES:
        for r in examples[stage][:examples_per_stage * 2]:
            detail = {k: r[k] for k in ("missing_facts", "unsupported_numbers", "unsupported_names", "recall_top3", "precision_listed", "direction_accuracy", "causal_hits", "error") if k in r and r[k] not in (None, [], "")}
            lines += [f"**{stage}** - {r['model']} - item {r['item_id']} ({r['intent']})", f"- Question: {r['question']}", f"- Answer: {r['answer'] or '(none)'}", f"- Flags: {detail}", ""]
    if not any(examples.values()):
        lines.append("No failures in the base zero-shot runs.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- qualitative sheet
def quadratic_kappa(a: List[int], b: List[int], levels=(1, 2, 3, 4, 5)) -> float:
    """Quadratic-weighted Cohen's kappa between two raters (1 = perfect, 0 = chance)."""
    n = len(a)
    if n == 0:
        return float("nan")
    k = len(levels)
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[x - levels[0]][y - levels[0]] += 1
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * observed[i][j]
            den += w * row[i] * col[j] / n
    return 1.0 - num / den if den else 1.0


def score_sheet(path) -> str:
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    problems, by_model = [], defaultdict(list)
    for i, r in enumerate(rows, start=2):
        try:
            a, b = int(r["fluency_rater1"]), int(r["fluency_rater2"])
            if not (1 <= a <= 5 and 1 <= b <= 5):
                raise ValueError
        except (ValueError, TypeError):
            problems.append(f"line {i} ({r['item_id']} / {r['model']}): fluency must be 1-5 for both raters")
            continue
        by_model[r["model"]].append((a, b, (r.get("causal_language_rater") or "").strip().lower().startswith("y"), r.get("causal_language_auto") == "yes"))
    lines = ["# Qualitative sheet scores", ""]
    if problems:
        lines += ["**Incomplete rows (not counted):**"] + [f"- {p}" for p in problems[:15]] + [""]
    lines += ["| Model | Rated answers | Fluency rater 1 | Fluency rater 2 | Mean | Exact agreement | Within 1 point | Quadratic kappa | Causal language (raters) | Causal (keyword hint) |", "|---|---|---|---|---|---|---|---|---|---|"]
    allA, allB = [], []
    for model, vals in sorted(by_model.items()):
        a, b = [v[0] for v in vals], [v[1] for v in vals]
        allA += a
        allB += b
        n = len(vals)
        lines.append(f"| {model} | {n} | {sum(a)/n:.2f} | {sum(b)/n:.2f} | {(sum(a)+sum(b))/(2*n):.2f} | {sum(x == y for x, y in zip(a, b))/n:.2f} | "
                     f"{sum(abs(x-y) <= 1 for x, y in zip(a, b))/n:.2f} | {quadratic_kappa(a, b):.2f} | {sum(v[2] for v in vals)} | {sum(v[3] for v in vals)} |")
    if allA:
        lines += ["", f"All models together: {len(allA)} ratings, quadratic kappa between the two raters = {quadratic_kappa(allA, allB):.2f}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- name coverage
def coverage_report(items) -> str:
    seen, columns = {}, defaultdict(set)
    for it in items:
        key = (it.template or "-", it.intent)
        seen.setdefault(key, bool(it.scope_note) or scope_for(it.template or it.intent) != DEFAULT_SCOPE)
        for row in it.rows[:1]:
            columns[key].update(row.keys())
    lines = ["Name coverage of the items against llm_layer/templates_info.py", "",
             "| template | intent | scope sentence | columns without a plain-language meaning |", "|---|---|---|---|"]
    gaps = 0
    for key in sorted(seen):
        unknown = sorted(c for c in columns[key] if c.lower() not in COLUMN_MEANINGS and not c.lower().endswith(tuple(s for s, _ in SUFFIX_MEANINGS)) and
                         c.lower() not in ("year", "season", "round", "date"))
        gaps += (not seen[key]) + bool(unknown)
        lines.append(f"| {key[0]} | {key[1]} | {'own/specific' if seen[key] else 'GENERIC default'} | {', '.join(unknown) or '-'} |")
    lines += ["", "Nothing breaks when a row says 'GENERIC' or lists columns: the prompt just uses the generic scope sentence and omits that column's meaning. "
              "Better wording = give the template a `scope_note`, or add the column to COLUMN_MEANINGS." if gaps else "All templates and columns are covered."]
    return "\n".join(lines)


def collect_report(out: Path) -> str:
    parts = [("LLM comparison (zero-shot, same prompts, same retrieved rows)", "compare_summary.md"), ("Zero-shot vs few-shot", "shots_summary.md"),
             ("Items that flipped between zero-shot and few-shot", "shots_flips.md"), ("Before-and-after improvement", "before_after.md"),
             ("Error analysis", "error_analysis.md"), ("Qualitative sheet scores", "qualitative_scores.md")]
    lines = ["# Tables for the report (generated; copy into the written report)", ""]
    for title, name in parts:
        file = out / name
        lines += [f"## {title}", "", file.read_text(encoding="utf-8") if file.is_file() else f"(not generated yet: {name})", ""]
    return "\n".join(lines)
