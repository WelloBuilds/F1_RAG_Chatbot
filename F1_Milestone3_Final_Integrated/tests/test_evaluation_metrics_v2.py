from llm_layer.metrics import score_qa
from llm_layer.textmatch import unsupported_names, vocabulary
from evaluation.gold_specs import gold_spec_for


def test_question_focused_gold_does_not_require_unasked_columns():
    rows = [{
        "driver": "Lewis Hamilton", "year": 2019, "races": 21,
        "points": 413.0, "wins": 11, "podiums": 17, "average_finish": 2.38,
    }]
    spec = gold_spec_for("DP01")
    scored = score_qa(
        "Lewis Hamilton scored 413 points in the 2019 season.",
        "How many points did Lewis Hamilton score in the 2019 season?",
        {"driver": 1, "year": 2019}, rows, "Grand Prix results only.", "",
        spec["rows"], None, spec["fields"], spec.get("row_count", False),
    )
    assert scored["correct"]
    assert scored["missing_facts"] == []


def test_row_count_gold_is_runtime_derived():
    rows = [
        {"driver": "George Russell"},
        {"driver": "Valtteri Bottas"},
    ]
    spec = gold_spec_for("SH04")
    scored = score_qa(
        "2 drivers switched constructors.",
        "How many drivers switched constructors from 2021 to 2022?",
        {}, rows, "", "", spec["rows"], None, spec["fields"], True,
    )
    assert scored["correct"]


def test_sentence_opening_metric_words_are_not_hallucinated_names():
    blob = "Season figures count Grand Prix races only. Lewis Hamilton points 413."
    assert unsupported_names("Season figures count Grand Prix races only.", vocabulary(blob)) == []
    assert unsupported_names("Earlier results were similar.", vocabulary(blob)) == []


def test_unsupported_multiword_person_name_is_still_detected():
    blob = "Lewis Hamilton points 413."
    bad = unsupported_names("Fernando Alonso scored 413 points.", vocabulary(blob))
    assert "Fernando" in bad or "Alonso" in bad
