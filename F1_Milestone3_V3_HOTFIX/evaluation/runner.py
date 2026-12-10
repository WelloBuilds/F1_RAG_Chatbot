"""Run models over evaluation items, score every answer, and summarise. All models see IDENTICAL prompts and identical retrieved rows."""
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_layer.metrics import score_explanation, score_qa, score_refusal
from llm_layer.prompts import build_explanation_prompt, build_grounded_prompt
from llm_layer.service import LLMService
from llm_layer.templates_info import glossary_lines

from .items import EvalItem
from .gold_specs import gold_spec_for

QUALITY_METRICS = ["correctness_rate", "faithfulness_rate", "refusal_rate", "fidelity_pass_rate"]
IMPROVEMENT_FOR = {"correctness_rate": "correctness", "faithfulness_rate": "faithfulness", "refusal_rate": "refusal", "fidelity_pass_rate": "fidelity"}


def build_bundle(item: EvalItem, style: str, improvement: Optional[str]):
    if item.kind == "explanation":
        return build_explanation_prompt(item.ctx, style, improvement)
    rows = item.rows if item.kind == "qa" else []              # empty / out-of-scope items: the model is shown NO rows
    return build_grounded_prompt(item.question, item.intent, item.entities, rows, item.scope_note, style, improvement, template=item.template or None)


def evaluate_item(service: LLMService, item: EvalItem, model_id: str, style: str, improvement: Optional[str]) -> Dict[str, Any]:
    bundle = build_bundle(item, style, improvement)
    response = service.generate(bundle, model_id)
    record = dict(item_id=item.id, kind=item.kind, intent=item.intent, question=item.question, model=model_id, style=style,
                  improvement=improvement or "none", api_ok=response.ok, call_status=response.kind, answer=response.text if response.ok else "",
                  prompt=bundle.text, latency_s=round(response.latency_s, 4), input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                  tokens_estimated=response.tokens_estimated, error=response.error, fixture=item.fixture)
    if not response.ok:
        return record
    answer = response.text
    if item.kind == "qa":
        glossary = " ".join(glossary_lines(item.template or item.intent, list(item.rows[0].keys()) if item.rows else []))
        spec = gold_spec_for(item.id) or {}
        gold_rows = item.gold_rows
        gold_fields = item.gold_fields
        gold_row_count = item.gold_row_count
        # Backward compatibility: previously generated items_real.jsonl files do
        # not contain the new metadata. The mapping supplies only field *names*;
        # factual values still come from the item's runtime retrieved rows.
        if item.gold_fields is None and "fields" in spec:
            gold_fields = list(spec.get("fields", []))
        if item.gold_rows == 3 and "rows" in spec:
            gold_rows = int(spec["rows"])
        if not item.gold_row_count and spec.get("row_count"):
            gold_row_count = True
        scores = score_qa(
            answer, item.question, item.entities, item.rows, item.scope_note, glossary,
            gold_rows, item.gold, gold_fields, gold_row_count,
        )
    elif item.kind in ("empty", "out_of_scope"):
        scores = score_refusal(answer, item.question, item.entities, item.scope_note)
    else:
        scores = score_explanation(answer, item.ctx, bundle.user, item.ctx.get("top_k", 3))
    record.update(scores)
    record["causal_flag"] = bool(scores.get("causal_hits"))
    return record


def rescore_records(records: List[Dict[str, Any]], items: List[EvalItem]) -> List[Dict[str, Any]]:
    """Recompute metrics from saved model answers without making any API calls.

    This is useful when an evaluation heuristic is improved after a real run: latency,
    tokens, prompts and model outputs stay untouched, while only derived metric fields
    are refreshed.
    """
    index = {item.id: item for item in items}
    metric_keys = {
        "gold_size", "missing_facts", "correctness_fraction", "correct",
        "unsupported_numbers", "unsupported_names", "faithful", "causal_hits",
        "refused", "refusal_ok", "recall_top3", "precision_listed",
        "direction_accuracy", "fidelity_score", "fidelity_pass",
        "named_features", "top_features", "causal_flag",
    }
    rescored = []
    for original in records:
        r = dict(original)
        for key in metric_keys:
            r.pop(key, None)
        r["metric_version"] = "question-focused-v2"
        item = index.get(r.get("item_id"))
        if not item or not r.get("api_ok", False):
            rescored.append(r)
            continue
        answer = r.get("answer", "")
        if item.kind == "qa":
            glossary = " ".join(glossary_lines(item.template or item.intent, list(item.rows[0].keys()) if item.rows else []))
            spec = gold_spec_for(item.id) or {}
            gold_fields = item.gold_fields if item.gold_fields is not None else spec.get("fields")
            gold_rows = int(spec.get("rows", item.gold_rows)) if item.gold_rows == 3 else item.gold_rows
            gold_row_count = bool(item.gold_row_count or spec.get("row_count", False))
            scores = score_qa(
                answer, item.question, item.entities, item.rows, item.scope_note, glossary,
                gold_rows, item.gold, list(gold_fields) if gold_fields is not None else None, gold_row_count,
            )
        elif item.kind in ("empty", "out_of_scope"):
            scores = score_refusal(answer, item.question, item.entities, item.scope_note)
        else:
            bundle = build_bundle(item, r.get("style", "zero_shot"), None if r.get("improvement") in (None, "none") else r.get("improvement"))
            scores = score_explanation(answer, item.ctx, bundle.user, item.ctx.get("top_k", 3))
        r.update(scores)
        r["causal_flag"] = bool(scores.get("causal_hits"))
        rescored.append(r)
    return rescored


def run_matrix(service: LLMService, items: List[EvalItem], model_ids: List[str], styles=("zero_shot",), improvements=(None,),
               progress=print) -> List[Dict[str, Any]]:
    records = []
    for model_id in model_ids:
        for style in styles:
            for improvement in improvements:
                for number, item in enumerate(items, start=1):
                    records.append(evaluate_item(service, item, model_id, style, improvement))
                if progress:
                    progress(f"  finished {model_id} | {style} | {improvement or 'base prompt'} ({len(items)} items)")
    return records


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(f"{r['model']} | {r['style']} | {r['improvement']}", []).append(r)
    summary = {}
    for key, rs in groups.items():
        ok = [r for r in rs if r["api_ok"]]
        qa = [r for r in ok if r["kind"] == "qa"]
        refusal = [r for r in ok if r["kind"] in ("empty", "out_of_scope")]
        expl = [r for r in ok if r["kind"] == "explanation"]
        summary[key] = dict(
            model=rs[0]["model"], style=rs[0]["style"], improvement=rs[0]["improvement"], calls=len(rs),
            api_error_rate=round(1 - len(ok) / len(rs), 4),
            correctness_rate=_mean([r["correct"] for r in qa]), correctness_fraction=_mean([r["correctness_fraction"] for r in qa]),
            faithfulness_rate=_mean([r["faithful"] for r in qa + expl]),
            refusal_rate=_mean([r["refusal_ok"] for r in refusal]),
            fidelity_pass_rate=_mean([r["fidelity_pass"] for r in expl]), fidelity_score=_mean([r["fidelity_score"] for r in expl]),
            causal_language_rate=_mean([r["causal_flag"] for r in ok]),
            latency_mean_s=_mean([r["latency_s"] for r in ok]), input_tokens_mean=_mean([r["input_tokens"] for r in ok]),
            output_tokens_mean=_mean([r["output_tokens"] for r in ok]))
    return summary


COLUMNS = [("correctness_rate", "Correct"), ("faithfulness_rate", "Faithful"), ("refusal_rate", "Refusal"), ("fidelity_pass_rate", "Fidelity"),
           ("causal_language_rate", "Causal lang."), ("latency_mean_s", "Latency (s)"), ("input_tokens_mean", "Tokens in"),
           ("output_tokens_mean", "Tokens out"), ("api_error_rate", "API errors")]


def _fmt(value):
    return "n/a" if value is None else (f"{value:.2f}" if isinstance(value, float) else str(value))


def summary_markdown(summary: Dict[str, Dict[str, Any]]) -> str:
    lines = ["| Model | Prompt | " + " | ".join(label for _, label in COLUMNS) + " |", "|---|---|" + "---|" * len(COLUMNS)]
    for s in summary.values():
        prompt = s["style"] + ("" if s["improvement"] == "none" else f" + {s['improvement']} rule")
        lines.append(f"| {s['model']} | {prompt} | " + " | ".join(_fmt(s[key]) for key, _ in COLUMNS) + " |")
    return "\n".join(lines)


def weakest_metric(summary: Dict[str, Dict[str, Any]], style: str, improvement: str = "none"):
    """Mean of each quality metric over the compared models (first run) -> the weakest one."""
    rows = [s for s in summary.values() if s["style"] == style and s["improvement"] == improvement]
    means = {}
    for metric in QUALITY_METRICS:
        value = _mean([s[metric] for s in rows])
        if value is not None:
            means[metric] = value
    return (min(means, key=means.get), means) if means else (None, means)


def flip_counts(records: List[Dict[str, Any]], model: str, metric_key: str, a=("zero_shot", "none"), b=("few_shot", "none")):
    """How many items changed from fail to pass (improved) or pass to fail (worsened) between two prompt settings of the same model."""
    index = {}
    for r in records:
        if r["model"] == model and r["api_ok"] and metric_key in r:
            index[(r["item_id"], r["style"], r["improvement"])] = bool(r[metric_key])
    improved = worsened = 0
    for (item_id, style, imp), value in index.items():
        if (style, imp) == a and (item_id, b[0], b[1]) in index:
            other = index[(item_id, b[0], b[1])]
            improved += (not value) and other
            worsened += value and (not other)
    return improved, worsened


def write_records(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for r in records:
            handle.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def read_records(path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
