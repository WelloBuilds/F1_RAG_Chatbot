from pathlib import Path

from integration.prediction_validation import load_feature_schema, validate_feature_row

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = load_feature_schema(ROOT / "config" / "feature_schema.json")


def test_final_schema_has_exact_26_features_and_defaults():
    assert len(SCHEMA["features"]) == 26
    assert all("default" in f for f in SCHEMA["features"])


def test_manual_blank_non_nullable_is_rejected():
    row = {f["name"]: f["default"] for f in SCHEMA["features"]}
    row["n_entrants"] = None
    assert any("Number of entrants is required" in e for e in validate_feature_row(SCHEMA, row))


def test_nullable_qualifying_is_allowed_when_flagged_missing():
    row = {f["name"]: f["default"] for f in SCHEMA["features"]}
    row["quali_missing"] = 1
    row["quali_pos"] = None
    errors = validate_feature_row(SCHEMA, row)
    assert not any("Qualifying position" in e for e in errors)


def test_cross_field_qualifying_inconsistency_is_rejected():
    row = {f["name"]: f["default"] for f in SCHEMA["features"]}
    row["quali_missing"] = 1
    row["quali_pos"] = 5
    assert any("must be empty" in e for e in validate_feature_row(SCHEMA, row))
