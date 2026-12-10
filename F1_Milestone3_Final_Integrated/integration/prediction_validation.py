from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


class FeatureSchemaError(ValueError):
    pass


def _normalise_json_schema(data: dict[str, Any]) -> dict[str, Any]:
    """Convert the final JSON-Schema artifact into the compact UI contract.

    The team-supplied feature_schema.json uses JSON Schema + x-ui metadata.
    Older Member 4 tests used a {features:[...]} structure.  Supporting both
    keeps the integration backward compatible while making the final artifact
    authoritative.
    """
    if "features" in data and isinstance(data["features"], list):
        return data

    order = data.get("x-feature-order") or data.get("required")
    properties = data.get("properties")
    if not order or not isinstance(properties, dict):
        raise FeatureSchemaError(
            "Feature schema must contain either a 'features' list or JSON-Schema 'properties' + 'x-feature-order'."
        )

    specs = []
    for name in order:
        if name not in properties:
            raise FeatureSchemaError(f"Feature {name!r} is listed in x-feature-order but missing from properties.")
        prop = properties[name]
        raw_type = prop.get("type")
        types = raw_type if isinstance(raw_type, list) else [raw_type]
        nullable = "null" in types
        non_null = [t for t in types if t != "null"]
        if len(non_null) != 1 or non_null[0] not in {"integer", "number", "boolean", "string"}:
            raise FeatureSchemaError(f"{name}: unsupported JSON Schema type {raw_type!r}.")

        kind_map = {"integer": "integer", "number": "float", "boolean": "boolean", "string": "choice"}
        kind = kind_map[non_null[0]]
        ui = prop.get("x-ui", {}) or {}
        enum = prop.get("enum")
        if enum is not None:
            options = list(enum)
        else:
            options = [x.get("value") for x in ui.get("options", []) if isinstance(x, dict) and "value" in x]

        spec = {
            "name": name,
            "label": prop.get("title", name.replace("_", " ").title()),
            "type": kind,
            "nullable": bool(nullable or ui.get("allow_null", False)),
            "required": name in set(data.get("required", [])),
            "min": prop.get("minimum"),
            "max": prop.get("maximum"),
            "default": prop.get("x-training-default", prop.get("default")),
            "step": ui.get("step", 1 if kind == "integer" else 0.01),
            "unit": ui.get("unit"),
            "help": ui.get("help_text", prop.get("description", "")),
            "group": ui.get("group", "Features"),
            "options": options,
            "training_min": prop.get("x-training-observed-min"),
            "training_max": prop.get("x-training-observed-max"),
            "historical_min": prop.get("x-historical-observed-min"),
            "historical_max": prop.get("x-historical-observed-max"),
        }
        specs.append(spec)

    return {
        "schema_name": data.get("title", "F1 Podium Prediction Feature Schema"),
        "model": data.get("model", {}),
        "features": specs,
        "raw_schema": data,
    }


def load_feature_schema(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data = _normalise_json_schema(data)

    seen = set()
    for spec in data["features"]:
        name = spec.get("name")
        if not name:
            raise FeatureSchemaError("Every feature needs a name.")
        if name in seen:
            raise FeatureSchemaError(f"Duplicate feature in schema: {name}")
        seen.add(name)
        if spec.get("type") not in {"integer", "float", "boolean", "choice"}:
            raise FeatureSchemaError(f"{name}: unsupported type.")
        lo, hi = spec.get("min"), spec.get("max")
        if lo is not None and hi is not None and lo > hi:
            raise FeatureSchemaError(f"{name}: min > max.")
        if spec.get("type") == "choice" and not spec.get("options"):
            raise FeatureSchemaError(f"{name}: choice feature needs options.")
    return data


def _is_blank(value: Any) -> bool:
    return value is None or value == ""


def validate_feature_value(spec: dict[str, Any], value: Any) -> str | None:
    name = spec["name"]
    label = spec.get("label", name)
    if _is_blank(value):
        return None if spec.get("nullable") else f"{label} is required."

    kind = spec["type"]
    numeric = None
    if kind == "integer":
        if isinstance(value, bool):
            return f"{label} must be an integer."
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return f"{label} must be an integer."
        if not math.isfinite(numeric) or not numeric.is_integer():
            return f"{label} must be an integer."
        numeric = int(numeric)
        if spec.get("options") and numeric not in spec["options"]:
            return f"{label} must be one of: {', '.join(map(str, spec['options']))}."
    elif kind == "float":
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return f"{label} must be a number."
        if not math.isfinite(numeric):
            return f"{label} must be a finite value."
    elif kind == "boolean":
        return None if isinstance(value, bool) else f"{label} must be true or false."
    elif kind == "choice":
        return None if value in spec["options"] else f"{label} must be one of: {', '.join(map(str, spec['options']))}."
    else:
        return f"{label} has an unsupported type."

    if numeric is not None:
        lo, hi = spec.get("min"), spec.get("max")
        if lo is not None and hi is not None and (numeric < lo or numeric > hi):
            return f"{label} must be between {lo} and {hi}."
        if lo is not None and numeric < lo:
            return f"{label} must be at least {lo}."
        if hi is not None and numeric > hi:
            return f"{label} must be at most {hi}."
    return None


def validate_feature_row(schema: dict[str, Any], values: dict[str, Any]) -> list[str]:
    errors = []
    specs = {x["name"]: x for x in schema["features"]}
    for name, spec in specs.items():
        error = validate_feature_value(spec, values.get(name))
        if error:
            errors.append(error)

    extras = sorted(set(values) - set(specs))
    if extras:
        errors.append(f"Unexpected feature(s): {', '.join(extras)}.")

    # Cross-field semantics from the final M1 schema.
    qm, qp = values.get("quali_missing"), values.get("quali_pos")
    if qm is not None:
        try:
            qm_int = int(qm)
            if qm_int == 1 and qp not in (None, ""):
                errors.append("Qualifying position must be empty when 'Qualifying position missing' is 1.")
            if qm_int == 0 and qp in (None, ""):
                errors.append("Qualifying position is required when 'Qualifying position missing' is 0.")
        except (TypeError, ValueError):
            pass

    debut, n_prior = values.get("form_is_debut"), values.get("n_prior_races")
    if debut is not None and n_prior not in (None, ""):
        try:
            if int(debut) != int(float(n_prior) == 0):
                errors.append("Driver debut flag must agree with Driver prior race count.")
        except (TypeError, ValueError):
            pass

    return errors


def normalize_validated_row(schema: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    errors = validate_feature_row(schema, values)
    if errors:
        raise ValueError("; ".join(errors))
    out = {}
    for spec in schema["features"]:
        value = values.get(spec["name"])
        if value in (None, ""):
            out[spec["name"]] = None
        elif spec["type"] == "integer":
            out[spec["name"]] = int(float(value))
        elif spec["type"] == "float":
            out[spec["name"]] = float(value)
        elif spec["type"] == "boolean":
            out[spec["name"]] = bool(value)
        else:
            out[spec["name"]] = value
    return out
