"""Build the *real* evaluation items from the integrated pipeline.

Requires:
- F1_DATA pointing to the attached Formula 1 CSV directory
- a reachable Neo4j database containing the unchanged Milestone 2 graph
- bundled Member 2 prediction artifacts

The gold rows are the rows returned by the correct parameterized Cypher template
at build time, as required by the milestone. No factual answer is hand-written.
"""
from __future__ import annotations

import os
from pathlib import Path

from adapters.member1_bridge import Member1NLUBridge
from adapters.member2_bridge import Member2RetrievalBridge
from adapters.member2_prediction_bridge import Member2PredictionBridge
from adapters.neo4j_graph_client import Neo4jGraphClient
from evaluation.items import EvalItem, save_items
from evaluation.gold_specs import gold_spec_for
from evaluation.questions_real import GRAPH_QUESTIONS, OOS_QUESTIONS, PREDICTION_CASES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation" / "data" / "items_real.jsonl"
ARTIFACTS = ROOT / "member2" / "milestone3_artifacts"


def clean_json_value(v):
    if hasattr(v, "iso_format"):
        return v.iso_format()
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v


def build_prediction_ctx(predictor, graph, nlu, question):
    a = nlu.analyze(question)
    if a["intent"] != "podium_prediction" or a["status"] not in {"predict", "ok"}:
        raise RuntimeError(f"Prediction NLU failed for {question!r}: {a}")
    driver_id = a["slots"].get("driver")
    race_id = a["slots"].get("race")
    year = a["slots"].get("year")
    if driver_id is None or race_id is None or year is None:
        raise RuntimeError(f"Prediction case did not resolve driver/race/year: {question!r} -> {a['slots']}")

    race_info = graph.race_info(int(race_id))
    driver_info = graph.driver_info(int(driver_id))
    if not race_info or not driver_info:
        raise RuntimeError(f"Graph could not resolve prediction case: {question!r}")

    features = predictor.build_features_for_driver_race(int(driver_id), race_info["Race"], int(year))
    prediction = predictor.predict(features)
    finish = graph.actual_finish(race_id=int(race_id), driver_id=int(driver_id))
    actual = None
    if finish:
        p = finish.get("Position")
        po = finish.get("PositionOrder")
        actual = f"P{p if p is not None else po}" if (p is not None or po is not None) else None
    race_date = clean_json_value(race_info.get("Race_Date"))
    graph_facts = graph.pre_race_driver_summary(driver_id=int(driver_id), before_date=str(race_date), limit=5) if race_date else []

    specs = {x["feature"]: x for x in prediction.local_contributions}
    feature_rows = [{
        "name": f,
        "label": f.replace("_", " ").title(),
        "value": features[f],
        "shap": float(specs[f]["contribution"]),
        "aliases": [f.replace("_", " ")],
    } for f in predictor.features]
    global_importance = [{
        "label": str(row["feature"]).replace("_", " ").title(),
        "importance": float(row["mean_abs_shap"]),
    } for _, row in predictor.global_shap.head(15).iterrows()]

    return {
        "driver": driver_info["Driver"],
        "race": f"{race_info['Season']} {race_info['Race']}",
        "probability": float(prediction.probability),
        "threshold": float(prediction.threshold),
        "predicted_class": prediction.predicted_class.lower().replace("non-podium", "not podium"),
        "actual": actual,
        "top_k": 3,
        "features": feature_rows,
        "global_importance": global_importance,
        "graph_facts": graph_facts,
    }


def main():
    nlu = Member1NLUBridge()
    graph = Neo4jGraphClient()
    retrieval = Member2RetrievalBridge(graph)
    predictor = Member2PredictionBridge(ARTIFACTS, ROOT / "logs" / "evaluation_shap")
    items = []

    for item_id, expected_intent, question in GRAPH_QUESTIONS:
        a = nlu.analyze(question)
        if a["intent"] != expected_intent:
            raise RuntimeError(f"{item_id}: expected NLU intent {expected_intent}, got {a['intent']} ({a['status']})")
        if a["ambiguous"]:
            raise RuntimeError(f"{item_id}: evaluation question is unexpectedly ambiguous: {a['ambiguous']}")
        r = retrieval.retrieve(intent=expected_intent, entities=a["slots"], question=question)
        if not r.answerable:
            raise RuntimeError(f"{item_id}: graph says unanswerable: {r.refusal_reason}")
        kind = "qa" if r.rows else "empty"
        gold_spec = gold_spec_for(item_id) or {}
        items.append(EvalItem(
            id=item_id, kind=kind, intent=expected_intent, question=question,
            template=r.template, entities=a["slots"], rows=r.rows, scope_note=r.scope_note,
            gold_rows=int(gold_spec.get("rows", 3)),
            gold_fields=list(gold_spec.get("fields", [])) if "fields" in gold_spec else None,
            gold_row_count=bool(gold_spec.get("row_count", False)),
            qualitative=True, fixture=False,
        ))

    for item_id, question in OOS_QUESTIONS:
        a = nlu.analyze(question)
        if a["status"] != "out_of_scope":
            raise RuntimeError(f"{item_id}: expected OOS, got {a}")
        items.append(EvalItem(
            id=item_id, kind="out_of_scope", intent="out_of_scope", question=question,
            entities={}, rows=[], scope_note="Outside the supported Formula 1 knowledge graph.",
            qualitative=True, fixture=False,
        ))

    prediction_classes = []
    for i, (item_id, question) in enumerate(PREDICTION_CASES):
        ctx = build_prediction_ctx(predictor, graph, nlu, question)
        prediction_classes.append(ctx["predicted_class"])
        items.append(EvalItem(
            id=item_id, kind="explanation", intent="podium_prediction", question=question,
            ctx=ctx, qualitative=i < 4, fixture=False,
        ))

    if not any("not podium" in x for x in prediction_classes) or not any(x == "podium" for x in prediction_classes):
        raise RuntimeError(f"Prediction evaluation must contain at least one podium and one non-podium case: {prediction_classes}")

    save_items(OUT, items)
    qualitative = [x for x in items if x.qualitative]
    print(f"Wrote {len(items)} real items to {OUT}")
    print(f"Qualitative items: {len(qualitative)} (expected 40 = 4 per intent)")
    print("Prediction classes:", prediction_classes)
    if len(qualitative) != 40:
        raise RuntimeError(f"Expected exactly 40 qualitative items, got {len(qualitative)}")


if __name__ == "__main__":
    main()
