from __future__ import annotations
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from integration.controller import process_chat_turn
from integration.prediction_ui import render_prediction_form
from integration.prediction_validation import load_feature_schema, normalize_validated_row
from integration.session_state import get_context, reset_context
from integration.trace_ui import render_retrieval_trace
from adapters.member3_bridge import Member3LLMBridge
from adapters.neo4j_graph_client import Neo4jGraphClient
from adapters.member2_bridge import Member2RetrievalBridge
from adapters.member2_prediction_bridge import Member2PredictionBridge

st.set_page_config(page_title="F1 Graph-RAG Assistant", layout="wide")

ROOT = Path(__file__).resolve().parent
REAL_SCHEMA = ROOT / "config" / "feature_schema.json"
MOCK_SCHEMA = ROOT / "config" / "feature_schema.mock.json"
M2_ARTIFACTS_DIR = Path(os.getenv("M3_ARTIFACTS_DIR", ROOT / "member2" / "milestone3_artifacts"))


@st.cache_resource
def load_llm():
    return Member3LLMBridge(ROOT / "models.json", ROOT / "logs" / "turns.jsonl", ROOT / ".env")


@st.cache_resource
def load_graph():
    return Neo4jGraphClient()


@st.cache_resource
def load_nlu():
    # Import here so a missing F1_DATA configuration becomes a visible UI error, not a hard app import crash.
    from adapters.member1_bridge import Member1NLUBridge
    return Member1NLUBridge()


@st.cache_resource
def load_predictor():
    return Member2PredictionBridge(
        M2_ARTIFACTS_DIR,
        ROOT / "logs" / "shap",
    )


def safe_resource(loader):
    try:
        return loader(), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def iso_date(value):
    if value is None:
        return None
    if hasattr(value, "iso_format"):
        return value.iso_format()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def schema_maps(schema):
    specs = {x["name"]: x for x in schema["features"]}
    return specs, {k: v.get("label", k) for k, v in specs.items()}


def explanation_context(prediction, values, schema, graph, pred_context):
    specs, labels = schema_maps(schema)
    driver_id = pred_context.get("driver_id")
    race_id = pred_context.get("race_id")

    driver_name = pred_context.get("driver") or "the selected driver"
    race_name = pred_context.get("race") or "the selected race"
    actual = None
    graph_facts = []

    if graph is not None and driver_id:
        info = graph.driver_info(int(driver_id))
        if info:
            driver_name = info["Driver"]

    if graph is not None and race_id:
        race = graph.race_info(int(race_id))
        if race:
            race_name = f"{race['Season']} {race['Race']}"
            race_date = iso_date(race.get("Race_Date"))
            if driver_id:
                finish = graph.actual_finish(race_id=int(race_id), driver_id=int(driver_id))
                if finish:
                    p = finish.get("Position")
                    po = finish.get("PositionOrder")
                    actual = f"P{p if p is not None else po}" if (p is not None or po is not None) else None
                if race_date:
                    graph_facts = graph.pre_race_driver_summary(
                        driver_id=int(driver_id),
                        before_date=race_date,
                        limit=5,
                    )

    contrib_by_feature = {x["feature"]: x for x in prediction.local_contributions}
    feature_rows = []
    for name in prediction.local_contributions:
        f = name["feature"]
        spec = specs.get(f, {})
        feature_rows.append({
            "name": f,
            "label": spec.get("label", f.replace("_", " ").title()),
            "value": values[f],
            "shap": float(name["contribution"]),
            "aliases": [f.replace("_", " ")],
        })

    global_importance = []
    predictor = st.session_state.get("_predictor_for_ctx")
    if predictor is not None and predictor.global_shap is not None:
        tbl = predictor.global_shap.head(15)
        for _, row in tbl.iterrows():
            f = row.get("feature")
            global_importance.append({
                "label": labels.get(f, str(f)),
                "importance": float(row.get("mean_abs_shap", 0.0)),
            })

    return {
        "driver": driver_name,
        "race": race_name,
        "probability": float(prediction.probability),
        "threshold": float(prediction.threshold),
        "predicted_class": prediction.predicted_class.lower().replace("non-podium", "not podium"),
        "actual": actual,
        "top_k": 3,
        "features": feature_rows,
        "global_importance": global_importance,
        "graph_facts": graph_facts,
    }


# --------------------------- resources
context = get_context()
llm, llm_error = safe_resource(load_llm)
graph, graph_error = safe_resource(load_graph)
nlu, nlu_error = safe_resource(load_nlu)
retrieval = Member2RetrievalBridge(graph) if graph else None

# --------------------------- sidebar
st.sidebar.title("F1 Graph-RAG")
view = st.sidebar.radio(
    "View",
    ["Chat", "Prediction"],
    index=0 if context.requested_view == "Chat" else 1,
)
context.requested_view = view

if st.sidebar.button("Reset session"):
    reset_context()
    st.rerun()

st.sidebar.markdown("### Entity cache")
st.sidebar.json(context.cache_snapshot())

st.sidebar.markdown("### Integration status")
st.sidebar.write("Member 1 NLU:", "✅" if nlu else "❌")
st.sidebar.write("Milestone 2 Neo4j:", "✅" if graph else "❌")
st.sidebar.write("Member 3 LLM:", "✅" if llm else "❌")
prediction_files = [M2_ARTIFACTS_DIR / "metadata.json", M2_ARTIFACTS_DIR / "podium_xgboost.json", M2_ARTIFACTS_DIR / "global_shap_importance.csv"]
st.sidebar.write("Member 2 prediction/XAI:", "✅" if all(p.exists() for p in prediction_files) else "⚠️ artifacts needed")

with st.sidebar.expander("Connection details"):
    if nlu_error: st.error(nlu_error)
    if graph_error: st.error(graph_error)
    if llm_error: st.error(llm_error)
    if graph:
        try:
            st.json(graph.health_check())
        except Exception as exc:
            st.error(f"Neo4j health check failed: {exc}")

# --------------------------- chat
if view == "Chat":
    st.title("Formula 1 Graph-RAG Assistant")

    if not (nlu and retrieval and llm):
        st.error("Chat requires Member 1 NLU, a reachable Milestone 2 Neo4j graph, and the Member 3 LLM layer. Check the sidebar status.")
        st.stop()

    model_ids = llm.model_ids()
    if not model_ids:
        st.error("No LLM models are configured in models.json.")
        st.stop()

    left, right = st.columns(2)
    preferred_a = "groq/qwen-27b" if "groq/qwen-27b" in model_ids else model_ids[0]
    preferred_b = "groq/gpt-oss-120b" if "groq/gpt-oss-120b" in model_ids else model_ids[min(1, len(model_ids)-1)]
    if preferred_b == preferred_a and len(model_ids) > 1:
        preferred_b = next(x for x in model_ids if x != preferred_a)
    with left:
        model_a = st.selectbox("Language model A", model_ids, index=model_ids.index(preferred_a), format_func=llm.model_label)
    with right:
        model_b = st.selectbox("Language model B", model_ids, index=model_ids.index(preferred_b), format_func=llm.model_label)

    for msg in context.messages:
        with st.chat_message(msg["role"]):
            status = msg.get("status")
            if status in {"answer", "empty_result"}:
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader(msg.get("model_a_label", msg.get("model_a", "Model A")))
                    if msg.get("model_a"):
                        st.caption(f"Model ID: `{msg['model_a']}`")
                    if msg.get("ui_message_a"):
                        st.warning(msg["ui_message_a"])
                    st.write(msg.get("answer_a", ""))
                with c2:
                    st.subheader(msg.get("model_b_label", msg.get("model_b", "Model B")))
                    if msg.get("model_b"):
                        st.caption(f"Model ID: `{msg['model_b']}`")
                    if msg.get("ui_message_b"):
                        st.warning(msg["ui_message_b"])
                    st.write(msg.get("answer_b", ""))
                if msg.get("retrieval"):
                    render_retrieval_trace(
                        intent=msg["intent"],
                        entities=msg["entities"],
                        retrieval=msg["retrieval"],
                    )
            elif status == "out_of_scope":
                st.info(msg["content"])
            elif status in {"clarification", "missing_entity", "rephrase"}:
                st.warning(msg["content"])
            elif status == "prediction_redirect":
                st.success(msg["content"])
            else:
                st.markdown(msg["content"])

    message = st.chat_input("Ask a Formula 1 question...")
    if message:
        result = process_chat_turn(
            user_message=message,
            context=context,
            model_a=model_a,
            model_b=model_b,
            nlu=nlu,
            retrieval_service=retrieval,
            llm=llm,
            style="few_shot",
        )
        if result["type"] == "prediction_redirect":
            context.requested_view = "Prediction"
        st.rerun()

# --------------------------- prediction
else:
    st.title("Podium Prediction")

    # A new chat-routed prediction must never display an older prediction result.
    context_signature = json.dumps(context.prediction_context or {}, sort_keys=True, default=str)
    if st.session_state.get("_prediction_context_signature") != context_signature:
        st.session_state["_prediction_context_signature"] = context_signature
        st.session_state.pop("prediction_result_state", None)
        st.session_state.pop("prediction_explanation_state", None)

    schema_path = REAL_SCHEMA if REAL_SCHEMA.exists() else MOCK_SCHEMA
    schema = load_feature_schema(schema_path)
    using_mock_schema = not REAL_SCHEMA.exists()

    if using_mock_schema:
        st.warning(
            "The final Milestone 1 feature schema has not been exported yet. "
            "Run setup/F1_Milestone1_With_M3_Export.ipynb and copy feature_schema.json into config/. "
            "The mock schema is shown only to test Member 4's form mechanics."
        )

    predictor, predictor_error = (None, None)
    prediction_files = [M2_ARTIFACTS_DIR / "metadata.json", M2_ARTIFACTS_DIR / "podium_xgboost.json", M2_ARTIFACTS_DIR / "global_shap_importance.csv"]
    if all(p.exists() for p in prediction_files):
        predictor, predictor_error = safe_resource(load_predictor)
        if predictor is not None:
            st.session_state["_predictor_for_ctx"] = predictor

    if predictor_error:
        st.error(predictor_error)

    if predictor and not using_mock_schema:
        schema_features = [x["name"] for x in schema["features"]]
        if schema_features != predictor.features:
            st.error("The exported feature schema order does not match the saved Milestone 1 model. Re-export both artifacts from the same notebook run.")
            st.stop()

    # If chat identified a historical driver/race, Member 2 can reconstruct the
    # exact leakage-safe 26-feature row. User-supplied fields already in
    # prediction_prefill win; derived values fill only the remaining slots.
    if predictor and graph and context.prediction_context:
        pc = context.prediction_context
        driver_id, race_id, year = pc.get("driver_id"), pc.get("race_id"), pc.get("year")
        if driver_id is not None and race_id is not None and year is not None:
            try:
                race_info = graph.race_info(int(race_id))
                if race_info and race_info.get("Race"):
                    derived = predictor.build_features_for_driver_race(
                        int(driver_id), race_info["Race"], int(year)
                    )
                    for feature, value in derived.items():
                        # Preserve historical missingness exactly. The final schema
                        # explicitly allows NaN/None for features whose M1 construction
                        # can be missing; automatic reconstruction must not replace those
                        # values with chat defaults.
                        try:
                            clean_value = None if pd.isna(value) else value
                        except Exception:
                            clean_value = value
                        context.prediction_prefill.setdefault(
                            feature, {"value": clean_value, "source": "derived"}
                        )
            except Exception as exc:
                st.caption(f"Automatic historical feature reconstruction unavailable: {exc}")

    st.markdown("### Prediction context from chat")
    st.json(context.prediction_context or {"mode": "manual"})

    if context.prediction_context:
        mode_label = st.radio(
            "Input mode",
            ["Chat-prefilled", "Manual"],
            horizontal=True,
            help="Chat-prefilled mode uses extracted/derived values plus gray training-derived defaults. Manual mode starts with blank fields.",
        )
    else:
        mode_label = "Manual"
        st.caption("No prediction request was routed from chat, so the form starts in manual-entry mode.")
    form_mode = "chat" if mode_label == "Chat-prefilled" else "manual"

    explanation_model = None
    if llm and llm.model_ids():
        explanation_ids = llm.model_ids()
        preferred_explainer = "groq/gpt-oss-120b" if "groq/gpt-oss-120b" in explanation_ids else (
            "groq/qwen-27b" if "groq/qwen-27b" in explanation_ids else explanation_ids[0]
        )
        explanation_model = st.selectbox(
            "Explanation model", explanation_ids, index=explanation_ids.index(preferred_explainer), format_func=llm.model_label
        )

    values, errors = render_prediction_form(
        schema,
        context.prediction_prefill if form_mode == "chat" else {},
        mode=form_mode,
    )

    if values:
        if errors:
            st.error("Prediction refused. Fix the invalid input first.")
            for err in errors:
                st.error(err)
        elif using_mock_schema:
            st.error("Prediction is disabled until the real 26-feature schema is exported from Milestone 1.")
        elif predictor is None:
            st.error("Prediction is disabled until Member 2's metadata.json, podium_xgboost.json and global_shap_importance.csv are exported from Milestone 1.")
        else:
            normalized = normalize_validated_row(schema, values)
            try:
                prediction = predictor.predict(normalized)
            except Exception as exc:
                st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
                st.stop()

            ctx = explanation_context(prediction, normalized, schema, graph, context.prediction_context)
            # Persist the result across Streamlit reruns. This makes the SHAP plot and
            # explanation stable instead of disappearing immediately after form submit.
            st.session_state["prediction_result_state"] = {
                "prediction": prediction,
                "ctx": ctx,
                "normalized": normalized,
            }
            st.session_state.pop("prediction_explanation_state", None)
            st.rerun()

    state = st.session_state.get("prediction_result_state")
    if state:
        prediction = state["prediction"]
        ctx = state["ctx"]

        st.markdown("### Prediction result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Podium probability", f"{prediction.probability:.3f}")
        m2.metric("Predicted class", prediction.predicted_class)
        m3.metric("Decision threshold", f"{prediction.threshold:.3f}")
        if ctx.get("actual"):
            st.metric("Actual finish", ctx["actual"])

        plot_col, explanation_col = st.columns(2)
        with plot_col:
            st.markdown("### Local SHAP explanation")
            top = sorted(ctx["features"], key=lambda x: abs(x["shap"]), reverse=True)[:12]
            # Always show a readable table first so the explanation is visible even
            # while an external LLM call is still running.
            shap_table = pd.DataFrame({
                "Feature": [x["label"] for x in top],
                "Value": [x["value"] for x in top],
                "SHAP contribution": [x["shap"] for x in top],
                "Direction": ["toward podium" if x["shap"] > 0 else "away from podium" for x in top],
            })
            st.dataframe(shap_table, use_container_width=True, hide_index=True)
            if prediction.plot and Path(prediction.plot).exists():
                st.image(str(prediction.plot), use_container_width=True)
            else:
                chart_df = shap_table[["Feature", "SHAP contribution"]].set_index("Feature")
                st.bar_chart(chart_df)
            st.caption(
                "Positive contributions push the model score toward podium; negative contributions pull it away. "
                "These are model contributions, not causal effects."
            )

        with explanation_col:
            st.markdown("### Language-model explanation")
            if llm and explanation_model:
                saved = st.session_state.get("prediction_explanation_state")
                if not saved or saved.get("model") != explanation_model:
                    with st.spinner("Generating a grounded explanation from the saved prediction and SHAP context..."):
                        result = llm.explain(
                            ctx,
                            explanation_model,
                            style="few_shot",
                            log_context={"user_message": "Prediction explanation from Streamlit"},
                        )
                    saved = {
                        "model": explanation_model,
                        "text": result.text,
                        "ui_message": result.ui_message,
                    }
                    st.session_state["prediction_explanation_state"] = saved
                if saved.get("ui_message"):
                    st.warning(saved["ui_message"])
                st.write(saved.get("text", ""))
            else:
                st.info("Configure a Member 3 language model to generate the grounded explanation.")

        with st.expander("Prediction explanation context"):
            st.json(ctx)

