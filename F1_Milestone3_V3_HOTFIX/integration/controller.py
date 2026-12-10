from __future__ import annotations
from copy import deepcopy
from typing import Any

from .clarification import resolve_clarification
from .session_state import SessionContext


def _display_entities(context: SessionContext) -> dict[str, Any]:
    return {k: context.entity_labels.get(k, v) for k, v in context.entities.items()}


def _candidate_label(candidate: dict[str, Any]) -> str | None:
    for key in ("name", "full_name", "constructor_name", "circuit_name", "city"):
        if candidate.get(key):
            return str(candidate[key])
    return None


def _candidate_value(candidate: dict[str, Any]):
    for key in ("id", "driverId", "constructorId", "circuitId", "raceId"):
        if candidate.get(key) is not None:
            return candidate[key]
    return candidate


def _log_simple(llm, *, user_message, intent, entities, answer, status):
    try:
        llm.log_turn(
            user_message=user_message,
            intent=intent,
            entities=entities,
            template=None,
            cypher=None,
            params=None,
            retrieved_results=[],
            prompt="",
            answer=answer,
            model="",
            latency_s=None,
            input_tokens=None,
            output_tokens=None,
            status=status,
        )
    except Exception:
        # Logging must never crash the application.
        pass


def _prediction_prefill(question: str, prediction_fields: dict[str, Any]) -> dict[str, Any]:
    """Map Member 1's chat fields into the final M1 feature names when safe."""
    out = {}
    grid = prediction_fields.get("grid")
    if grid is not None:
        q = question.lower()
        if "qualif" in q:
            out["quali_pos"] = {"value": int(grid), "source": "user"}
        else:
            out["grid_eff"] = {"value": int(grid), "source": "user"}
    return out


def _is_followup(analysis: dict[str, Any]) -> bool:
    return bool(
        analysis.get("status") == "followup"
        or analysis.get("followup_candidate")
        or analysis.get("pronoun")
    )


def _out_of_scope(*, user_message: str, context: SessionContext, llm, preserve_pending: bool = True) -> dict:
    # The assignment explicitly says OOD does not clear the entity cache. When a
    # clarification is pending we also leave it available so the user can answer it later.
    r = llm.refuse(user_message)
    context.add_message("assistant", r.text, status="out_of_scope")
    _log_simple(
        llm,
        user_message=user_message,
        intent="out_of_scope",
        entities=_display_entities(context),
        answer=r.text,
        status="out_of_scope",
    )
    return {"type": "out_of_scope", "message": r.text, "show_trace": False}


def process_chat_turn(
    *,
    user_message: str,
    context: SessionContext,
    model_a: str,
    model_b: str,
    nlu,
    retrieval_service,
    llm,
    style: str = "few_shot",
    improvement: str | None = None,
) -> dict:
    """Integrated orchestration with safe session-cache and clarification semantics.

    Important cache rule:
      * a fresh in-domain question replaces old entity slots;
      * a true follow-up merges only the slots named by the new turn;
      * an out-of-domain turn changes neither the cache nor a pending clarification.
    """
    context.add_message("user", user_message)

    prior = {
        "intent": context.intent,
        "entities": deepcopy(context.entities),
        "entity_labels": deepcopy(context.entity_labels),
    }

    # Analyze once. If this is a clarification reply, resolution gets first chance.
    analysis = nlu.analyze(user_message)
    clarified = False

    # ---------------------------------------------------------------- clarification state
    if context.pending_clarification:
        resolved = resolve_clarification(user_message, context.pending_clarification)
        if resolved is not None:
            slot = context.pending_clarification["slot"]
            context.entities[slot] = _candidate_value(resolved)
            label = _candidate_label(resolved)
            if label:
                context.entity_labels[slot] = label

            pending_analysis = context.pending_nlu or {}
            effective_question = context.pending_user_message or user_message
            intent = context.intent or pending_analysis.get("intent")
            context.clear_clarification()
            clarified = True

            if not intent:
                message = "Please repeat the full Formula 1 question."
                context.add_message("assistant", message, status="clarification")
                return {"type": "clarification", "message": message}

            required = nlu.check_required(intent, context.entities, pending_analysis, ignore_ambiguity=True)
            if required:
                context.add_message("assistant", required, status="missing_entity")
                _log_simple(
                    llm, user_message=user_message, intent=intent,
                    entities=_display_entities(context), answer=required, status="missing_entity",
                )
                return {"type": "clarification", "message": required}
            prediction_fields = pending_analysis.get("prediction_fields", {})

        else:
            # An unrelated OOD question is a new turn, not a failed answer to the
            # clarification. Preserve the pending clarification for a later reply.
            if analysis.get("status") == "out_of_scope":
                return _out_of_scope(user_message=user_message, context=context, llm=llm)

            # A complete new F1 question abandons the old clarification and is
            # processed normally. Short/rephrase-like text remains a clarification reply.
            recognisable_new_question = (
                analysis.get("intent") is not None
                and analysis.get("status") in {"ok", "predict", "clarify"}
                and not analysis.get("followup_candidate")
            )
            if recognisable_new_question:
                context.clear_clarification()
            else:
                message = "I still need you to choose one of the listed options. Please give the name or option number."
                context.add_message("assistant", message, status="clarification")
                _log_simple(
                    llm, user_message=user_message, intent=context.intent,
                    entities=_display_entities(context), answer=message, status="clarification_unresolved",
                )
                return {"type": "clarification", "message": message}

    # ---------------------------------------------------------------- normal turn
    if not clarified:
        status = analysis["status"]

        if status == "out_of_scope":
            return _out_of_scope(user_message=user_message, context=context, llm=llm)

        if status == "rephrase" and not analysis.get("followup_candidate"):
            message = analysis.get("message") or "I'm not sure what you are asking. Please rephrase it."
            context.add_message("assistant", message, status="rephrase")
            _log_simple(
                llm, user_message=user_message, intent=context.intent,
                entities=_display_entities(context), answer=message, status="rephrase",
            )
            return {"type": "clarification", "message": message}

        followup = _is_followup(analysis)
        intent = analysis.get("intent") or (context.intent if followup else None)
        if not intent:
            message = "I need the original Formula 1 question before I can interpret that follow-up."
            context.add_message("assistant", message, status="rephrase")
            return {"type": "clarification", "message": message}

        if followup:
            # The new message only replaces slots it explicitly names.
            context.intent = intent
            context.update_entities(analysis.get("slots", {}), analysis.get("labels", {}))
        else:
            # Fresh question: never leak race/year-range/constructor/etc. from an old turn.
            context.intent = intent
            context.replace_entities(analysis.get("slots", {}), analysis.get("labels", {}))

        if analysis.get("ambiguous"):
            slot = next(iter(analysis["ambiguous"]))
            candidates = analysis["ambiguous"][slot]
            context.pending_clarification = {"slot": slot, "candidates": candidates}
            context.pending_user_message = user_message
            context.pending_nlu = analysis
            message = analysis.get("message") or f"Which {slot} do you mean?"
            context.add_message("assistant", message, status="clarification")
            _log_simple(
                llm, user_message=user_message, intent=intent,
                entities=_display_entities(context), answer=message, status="clarification_requested",
            )
            return {"type": "clarification", "message": message, "candidates": candidates}

        required = nlu.check_required(intent, context.entities, analysis)
        if required:
            context.add_message("assistant", required, status="missing_entity")
            _log_simple(
                llm, user_message=user_message, intent=intent,
                entities=_display_entities(context), answer=required, status="missing_entity",
            )
            return {"type": "clarification", "message": required}

        effective_question = user_message
        prediction_fields = analysis.get("prediction_fields", {})

    # ---------------------------------------------------------------- prediction route
    if intent == "podium_prediction":
        context.prediction_prefill = _prediction_prefill(effective_question, prediction_fields)
        context.prediction_context = {
            "driver_id": context.entities.get("driver"),
            "race_id": context.entities.get("race"),
            "circuit_id": context.entities.get("circuit"),
            "constructor_id": context.entities.get("constructor"),
            "year": context.entities.get("year"),
            "driver": context.entity_labels.get("driver"),
            "race": context.entity_labels.get("race"),
        }
        context.requested_view = "Prediction"
        message = "Prediction request detected. I transferred the available details to the Prediction view."
        context.add_message("assistant", message, status="prediction_redirect")
        _log_simple(
            llm, user_message=user_message, intent=intent,
            entities=_display_entities(context), answer=message, status="prediction_redirect",
        )
        return {"type": "prediction_redirect", "message": message}

    # ---------------------------------------------------------------- graph retrieval
    retrieval = retrieval_service.retrieve(intent=intent, entities=context.entities, question=effective_question)

    if getattr(retrieval, "needs_clarification", False):
        message = retrieval.clarification_message or "Please provide the missing Formula 1 details."
        context.add_message("assistant", message, status="missing_entity")
        _log_simple(
            llm, user_message=user_message, intent=intent,
            entities=_display_entities(context), answer=message, status="retrieval_clarification",
        )
        return {"type": "clarification", "message": message}

    if not retrieval.answerable:
        # Graph-unanswerable/OOD-like turns must not destroy a previously useful cache.
        context.intent = prior["intent"]
        context.entities = prior["entities"]
        context.entity_labels = prior["entity_labels"]
        r = llm.refuse(user_message)
        context.add_message("assistant", r.text, status="out_of_scope")
        _log_simple(
            llm, user_message=user_message, intent=intent,
            entities=_display_entities(context), answer=r.text, status="graph_unanswerable",
        )
        return {"type": "out_of_scope", "message": r.text, "show_trace": False}

    trace_entities = {"ids": deepcopy(context.entities), "labels": deepcopy(context.entity_labels)}
    context.traces.append({
        "intent": intent,
        "entities": trace_entities,
        "template": retrieval.template,
        "cypher": retrieval.cypher,
        "parameters": retrieval.parameters,
        "results": retrieval.rows,
    })

    a, b = llm.compare(
        question=effective_question,
        intent=intent,
        entities=_display_entities(context),
        retrieval=retrieval,
        model_a=model_a,
        model_b=model_b,
        style=style,
        improvement=improvement,
        raw_user_message=user_message,
    )

    meta = dict(
        status="answer" if retrieval.rows else "empty_result",
        model_a=a.model_id,
        model_b=b.model_id,
        model_a_label=llm.model_label(a.model_id),
        model_b_label=llm.model_label(b.model_id),
        answer_a=a.text,
        answer_b=b.text,
        ui_message_a=a.ui_message,
        ui_message_b=b.ui_message,
        retrieval=retrieval,
        intent=intent,
        entities=trace_entities,
    )
    context.add_message("assistant", "", **meta)
    return {"type": meta["status"], **meta}
