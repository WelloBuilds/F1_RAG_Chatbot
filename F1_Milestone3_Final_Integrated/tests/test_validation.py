
from integration.prediction_validation import validate_feature_row

SCHEMA = {
    "features": [
        {"name":"grid_eff","label":"Grid","type":"integer","min":1,"max":40,"default":10},
        {"name":"rate","label":"Rate","type":"float","min":0.0,"max":1.0,"default":0.2},
    ]
}

def test_valid_row_passes():
    assert validate_feature_row(SCHEMA, {"grid_eff":2,"rate":0.5}) == []

def test_out_of_range_refused():
    errors = validate_feature_row(SCHEMA, {"grid_eff":0,"rate":0.5})
    assert any("between 1 and 40" in x for x in errors)

def test_missing_refused():
    errors = validate_feature_row(SCHEMA, {"grid_eff":2})
    assert any("Rate is required" in x for x in errors)

def test_unknown_feature_refused():
    errors = validate_feature_row(
        SCHEMA,
        {"grid_eff":2,"rate":0.5,"future_leak":1}
    )
    assert any("Unexpected feature" in x for x in errors)
