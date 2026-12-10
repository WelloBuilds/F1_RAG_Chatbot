import os
os.environ.setdefault("F1_DATA", "/mnt/data")

from integration.contracts import RetrievalResult
from integration.controller import process_chat_turn
from integration.session_state import SessionContext
from adapters.member1_bridge import Member1NLUBridge
from adapters.member3_bridge import Member3LLMBridge


class StubRetrieval:
    def retrieve(self, *, intent, entities, question):
        driver_id = entities.get("driver")
        name = {1: "Lewis Hamilton", 30: "Michael Schumacher", 22: "Ralf Schumacher", 830: "Max Verstappen", 50: "Jos Verstappen"}.get(driver_id, "Driver")
        year = entities.get("year")
        rows = [{"Driver": name, "Season": year, "Podiums": 3}]
        return RetrievalResult(
            template="driver_podiums",
            cypher="MATCH ... WHERE d.driverId=$driver AND race.year=$year RETURN ...",
            parameters={"driver": driver_id, "year": year},
            rows=rows,
            scope_note="Grand Prix results only.",
        )


def services(tmp_path):
    return (
        Member1NLUBridge(),
        StubRetrieval(),
        Member3LLMBridge("models_mock.json", tmp_path / "turns.jsonl"),
    )


def call(ctx, text, tmp_path):
    nlu, retrieval, llm = services(tmp_path)
    return process_chat_turn(
        user_message=text,
        context=ctx,
        model_a="mock/faithful",
        model_b="mock/terse",
        nlu=nlu,
        retrieval_service=retrieval,
        llm=llm,
    )


def test_real_member1_followup_keeps_driver(tmp_path):
    ctx = SessionContext()
    r1 = call(ctx, "How many podiums did Hamilton get in 2021?", tmp_path)
    assert r1["type"] == "answer"
    assert ctx.entities["driver"] == 1
    assert ctx.entities["year"] == 2021

    r2 = call(ctx, "And in 2020?", tmp_path)
    assert r2["type"] == "answer"
    assert ctx.entities["driver"] == 1
    assert ctx.entities["year"] == 2020


def test_real_member1_ambiguity_then_resolution(tmp_path):
    ctx = SessionContext()
    r1 = call(ctx, "How many podiums did Schumacher get in 2002?", tmp_path)
    assert r1["type"] == "clarification"
    assert ctx.pending_clarification is not None

    r2 = call(ctx, "Michael", tmp_path)
    assert r2["type"] == "answer"
    assert ctx.entities["driver"] == 30
    assert ctx.entity_labels["driver"] == "Michael Schumacher"


def test_oos_does_not_clear_cache(tmp_path):
    ctx = SessionContext()
    call(ctx, "How many podiums did Hamilton get in 2021?", tmp_path)
    old_intent = ctx.intent
    old_entities = dict(ctx.entities)
    r = call(ctx, "What is the weather tomorrow?", tmp_path)
    assert r["type"] == "out_of_scope"
    assert ctx.intent == old_intent
    assert ctx.entities == old_entities


def test_prediction_chat_routes_and_prefills_grid(tmp_path):
    ctx = SessionContext()
    r = call(ctx, "Predict Norris at the 2024 Miami Grand Prix from P3", tmp_path)
    assert r["type"] == "prediction_redirect"
    assert ctx.requested_view == "Prediction"
    assert ctx.prediction_context["driver_id"] == 846
    assert ctx.prediction_context["race_id"] == 1126
    assert ctx.prediction_prefill["grid_eff"]["value"] == 3


def test_fresh_question_replaces_stale_slots(tmp_path):
    ctx = SessionContext()
    r1 = call(ctx, "Show Fernando Alonso's points and wins from 2010 to 2015.", tmp_path)
    assert r1["type"] == "answer"
    assert "year_range" in ctx.entities

    r2 = call(ctx, "How many podiums did Hamilton get in 2021?", tmp_path)
    assert r2["type"] == "answer"
    assert ctx.entities["driver"] == 1
    assert ctx.entities["year"] == 2021
    assert "year_range" not in ctx.entities


def test_short_first_name_resolves_pending_ambiguity(tmp_path):
    ctx = SessionContext()
    r1 = call(ctx, "How many podiums did Schumacher get in 2002?", tmp_path)
    assert r1["type"] == "clarification"
    r2 = call(ctx, "Michael", tmp_path)
    assert r2["type"] == "answer"
    assert ctx.entities["driver"] == 30


def test_oos_question_does_not_get_trapped_by_pending_clarification(tmp_path):
    ctx = SessionContext()
    r1 = call(ctx, "How many podiums did Schumacher get in 2002?", tmp_path)
    assert r1["type"] == "clarification"
    pending = ctx.pending_clarification

    r2 = call(ctx, "Who won the 2022 FIFA World Cup?", tmp_path)
    assert r2["type"] == "out_of_scope"
    assert ctx.pending_clarification == pending

    r3 = call(ctx, "Michael", tmp_path)
    assert r3["type"] == "answer"
    assert ctx.entities["driver"] == 30


def test_new_full_f1_question_abandons_old_clarification(tmp_path):
    ctx = SessionContext()
    r1 = call(ctx, "How many podiums did Schumacher get in 2002?", tmp_path)
    assert r1["type"] == "clarification"

    r2 = call(ctx, "How many podiums did Hamilton get in 2021?", tmp_path)
    assert r2["type"] == "answer"
    assert ctx.pending_clarification is None
    assert ctx.entities["driver"] == 1
    assert ctx.entities["year"] == 2021


def test_verstappen_first_name_clarification_resolves(tmp_path):
    ctx = SessionContext()
    r1 = call(ctx, "How many wins did Verstappen have?", tmp_path)
    assert r1["type"] == "clarification"
    r2 = call(ctx, "max", tmp_path)
    assert r2["type"] == "answer"
    assert ctx.entities["driver"] == 830
    assert ctx.entity_labels["driver"] == "Max Verstappen"
