"""Builds the REAL evaluation items from Member 1/2's pipeline and the prediction module (no invented numbers).

  python -m evaluation.build_real_items --pipeline my_app.pipeline:run_question --explain my_app.prediction:explain_case

* --pipeline  callable(text) -> {"intent", "template", "entities", "rows", "scope_note"}   (classifier + extraction + Cypher template; rows = list of dicts)
* --explain   callable({"driver","race"}) -> ctx dict (format in README_MEMBER3.md): the saved model's probability/class, the LIVE SHAP contributions,
              the global importance findings and the pre-race graph facts (races strictly before the scored race).
Both are plain Python functions living in Member 2's / Member 4's code; module paths are imported from the current directory.
Optional: --questions FILE (default evaluation/data/questions_real_template.json), --out FILE (default evaluation/data/items_real.jsonl).
Then:  python -m evaluation.run_eval all --items evaluation/data/items_real.jsonl"""
import argparse
import importlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path.cwd()))
from evaluation.items import EvalItem, jsonable, save_items                       # noqa: E402


def load_callable(spec: str):
    module, _, name = spec.partition(":")
    if not name:
        sys.exit(f"'{spec}' must look like package.module:function")
    return getattr(importlib.import_module(module), name)


def build(questions, explanations, pipeline, explain):
    import json
    items, skipped = [], []
    for q in questions:
        out = pipeline(q["text"])
        rows = jsonable(out.get("rows", []))
        kind = q.get("kind") or ("qa" if rows else "empty")
        if kind == "qa" and not rows:
            skipped.append(f"{q['id']}: no rows returned (labelled as a normal question) - fix the question or label it 'empty'")
            continue
        if kind in ("empty", "out_of_scope"):
            rows = []                                                # the model must be shown NO rows for these
        items.append(EvalItem(id=q["id"], kind=kind, intent=out.get("intent") or ("out_of_scope" if kind == "out_of_scope" else "unknown"),
                              question=q["text"], template=out.get("template", ""), entities=jsonable(out.get("entities", {})), rows=rows,
                              scope_note=out.get("scope_note", ""), qualitative=(kind != "empty")))
    for e in explanations:
        ctx = jsonable(explain({"driver": e["driver"], "race": e["race"]}))
        for key in ("driver", "race", "probability", "threshold", "features"):
            if key not in ctx:
                sys.exit(f"explain() result for {e['id']} lacks '{key}' (see the ctx format in README_MEMBER3.md)")
        items.append(EvalItem(id=e["id"], kind="explanation", intent="podium_prediction", question=f"Predict {e['driver']} at the {e['race']}",
                              template="podium_explanation", ctx=ctx))
    return items, skipped


def check(items, skipped):
    kinds, problems = Counter(i.kind for i in items), list(skipped)
    qa_like = kinds["qa"] + kinds["empty"] + kinds["out_of_scope"]
    if qa_like < 30:
        problems.append(f"only {qa_like} question-answering items (the milestone wants >= 30, incl. empty results and out-of-scope)")
    if kinds["explanation"] < 5:
        problems.append(f"only {kinds['explanation']} explanation cases (>= 5 needed)")
    classes = {i.ctx.get("predicted_class") or ("podium" if i.ctx["probability"] >= i.ctx["threshold"] else "not podium") for i in items if i.kind == "explanation"}
    if classes != {"podium", "not podium"}:
        problems.append(f"explanation cases must include one predicted podium AND one predicted non-podium (found: {sorted(classes) or 'none'}) - change a driver/race")
    per_intent = Counter(i.intent for i in items if i.qualitative)
    problems += [f"intent '{k}' has {v} sheet items (4 needed; the real intent comes from the classifier, check the labels)" for k, v in per_intent.items() if v < 4]
    if not any(i.kind == "out_of_scope" for i in items):
        problems.append("no out-of-scope item")
    return kinds, per_intent, problems


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--explain", required=True)
    parser.add_argument("--questions", default=str(ROOT / "evaluation" / "data" / "questions_real_template.json"))
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "data" / "items_real.jsonl"))
    args = parser.parse_args()
    data = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    items, skipped = build(data["questions"], data["explanations"], load_callable(args.pipeline), load_callable(args.explain))
    save_items(args.out, items)
    kinds, per_intent, problems = check(items, skipped)
    print(f"wrote {len(items)} items to {args.out}: {dict(kinds)}; sheet items per intent: {dict(per_intent)}")
    print("CHECKS: " + ("all passed" if not problems else ""))
    for p in problems:
        print("  -", p)


if __name__ == "__main__":
    main()
