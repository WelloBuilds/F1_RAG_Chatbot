from __future__ import annotations
from typing import Any

import streamlit as st

from .prediction_validation import validate_feature_row


def _default_value(spec: dict[str, Any]) -> Any:
    return spec.get("default")


def render_prediction_form(
    schema: dict[str, Any],
    prefill: dict[str, Any] | None = None,
    *,
    mode: str = "chat",
) -> tuple[dict[str, Any], list[str]]:
    """Render the 26-feature form.

    mode='chat': missing fields receive training-derived defaults and are marked gray.
    mode='manual': fields start empty (except there is no implicit default); server-side
                   validation rejects missing non-nullable values.
    """
    if mode not in {"chat", "manual"}:
        raise ValueError("mode must be 'chat' or 'manual'")

    prefill = prefill or {}
    values: dict[str, Any] = {}

    if mode == "chat":
        st.caption("Chat-prefilled mode: unspecified features use training-derived defaults shown in gray. All fields remain editable.")
    else:
        st.caption("Manual mode: enter the model features directly. Missing non-nullable or out-of-range values are refused; no probability is produced.")

    last_group = None
    with st.form(f"prediction_form_{mode}"):
        for spec in schema["features"]:
            group = spec.get("group") or "Features"
            if group != last_group:
                st.markdown(f"#### {group}")
                last_group = group

            name = spec["name"]
            label = spec.get("label", name)
            help_text = spec.get("help", "")
            unit = spec.get("unit")
            raw_prefill = prefill.get(name)

            if isinstance(raw_prefill, dict):
                start_value = raw_prefill.get("value")
                source = raw_prefill.get("source", "user")
            elif raw_prefill is not None:
                start_value = raw_prefill
                source = "user"
            elif mode == "chat":
                start_value = _default_value(spec)
                source = "default"
            else:
                start_value = None
                source = "manual"

            # Convert NaN -> None so Streamlit can render a truly empty numeric field.
            try:
                if start_value is not None and start_value != start_value:
                    start_value = None
            except Exception:
                pass

            base_label = f"{label} ({unit})" if unit else label
            suffix = "  ·  default" if source == "default" else ("  ·  derived" if source == "derived" else "")
            display_label = base_label + suffix

            if source == "default":
                st.markdown(
                    f"<span style='color:#8a8a8a;font-size:0.85rem'>Training-derived default: {start_value}</span>",
                    unsafe_allow_html=True,
                )
            elif source == "derived":
                if start_value is None:
                    st.caption("Derived historical value: missing by definition for this race/driver context.")
                else:
                    st.caption(f"Derived from leakage-safe historical pre-race data: {start_value}")

            kind = spec["type"]
            lo, hi = spec.get("min"), spec.get("max")
            placeholder = "Enter a value" if not spec.get("nullable") else "Optional / historically missing"

            if kind == "integer" and spec.get("options"):
                options = ([None] if start_value is None else []) + list(spec["options"])
                if start_value is not None and start_value not in options:
                    options = [start_value] + options
                values[name] = st.selectbox(
                    display_label,
                    options,
                    index=options.index(start_value) if start_value in options else 0,
                    format_func=lambda x: "— select —" if x is None else str(x),
                    help=help_text,
                    key=f"pred_{mode}_{name}",
                )
            elif kind == "integer":
                values[name] = st.number_input(
                    display_label,
                    min_value=int(lo) if lo is not None else None,
                    max_value=int(hi) if hi is not None else None,
                    value=int(start_value) if start_value is not None else None,
                    step=int(spec.get("step", 1)),
                    placeholder=placeholder,
                    help=help_text,
                    key=f"pred_{mode}_{name}",
                )
            elif kind == "float":
                values[name] = st.number_input(
                    display_label,
                    min_value=float(lo) if lo is not None else None,
                    max_value=float(hi) if hi is not None else None,
                    value=float(start_value) if start_value is not None else None,
                    step=float(spec.get("step", 0.01)),
                    format="%.4f",
                    placeholder=placeholder,
                    help=help_text,
                    key=f"pred_{mode}_{name}",
                )
            elif kind == "boolean":
                if mode == "manual" and start_value is None:
                    options = [None, False, True]
                    values[name] = st.selectbox(
                        display_label, options, index=0,
                        format_func=lambda x: "— select —" if x is None else ("Yes" if x else "No"),
                        help=help_text, key=f"pred_{mode}_{name}",
                    )
                else:
                    values[name] = st.checkbox(
                        display_label, value=bool(start_value), help=help_text, key=f"pred_{mode}_{name}",
                    )
            elif kind == "choice":
                options = ([None] if start_value is None else []) + list(spec["options"])
                values[name] = st.selectbox(
                    display_label, options,
                    index=options.index(start_value) if start_value in options else 0,
                    format_func=lambda x: "— select —" if x is None else str(x),
                    help=help_text, key=f"pred_{mode}_{name}",
                )

            tr_min, tr_max = spec.get("training_min"), spec.get("training_max")
            if tr_min is not None or tr_max is not None:
                st.caption(f"Observed M1 training range: {tr_min} to {tr_max}")

        submitted = st.form_submit_button("Predict")

    if not submitted:
        return {}, []
    return values, validate_feature_row(schema, values)
