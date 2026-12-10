"""Database-backed smoke tests for Member 2's F1 Cypher templates.

This tests Member 2's work only. It contains 19 test cases for 18 unique
Cypher templates (season points and season wins deliberately exercise the
same template with two different drivers/years).

This tests:
- no Member 1 NLU/analyze() calls;
- no Member 4 session cache or Streamlit code;
- no Member 3 LLM calls.

Place this file beside queries.py, retrieval.py, and graph.py, then run:
    python test_queries.py

The tests call retrieve() with explicit, hand-written intent/entity inputs. They
check which Cypher template was selected, execute it against Neo4j, print the
returned records, and verify a few known facts / expected result shapes.
"""

from __future__ import annotations

from collections.abc import Mapping
from pprint import pprint
from typing import Any, Callable
import argparse
import re

from member2.retrieval import INTENT_QUERY_MAP, QUERIES, retrieve
from member2.queries import QUERY_PARAMETER_NAMES


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def as_records(value: Any) -> list[dict[str, Any]]:
    """Convert common Neo4j/result-container shapes into a list of dictionaries."""
    if value is None:
        return []

    if isinstance(value, Mapping):
        return [dict(value)]

    if hasattr(value, "data") and callable(value.data):
        try:
            data = value.data()
            if isinstance(data, list):
                return [dict(row) if isinstance(row, Mapping) else {"value": row} for row in data]
        except Exception:
            pass

    try:
        rows = list(value)
    except TypeError:
        rows = [value]

    records: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, Mapping):
            records.append(dict(row))
        elif hasattr(row, "data") and callable(row.data):
            records.append(row.data())
        else:
            try:
                records.append(dict(row))
            except (TypeError, ValueError):
                records.append({"value": row})
    return records


def approx_equal(actual: Any, expected: Any) -> bool:
    """Compare numbers with a small tolerance; compare other values directly."""
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)):
            return False
        return abs(float(actual) - float(expected)) < 0.01
    return actual == expected


def row_matches(row: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """True when one row contains all expected key/value pairs."""
    return all(
        key in row and approx_equal(row[key], value)
        for key, value in expected.items()
    )


def has_row(rows: list[dict[str, Any]], expected: Mapping[str, Any]) -> bool:
    return any(row_matches(row, expected) for row in rows)


def has_values(rows: list[dict[str, Any]], field: str, expected_values: set[Any]) -> bool:
    return expected_values.issubset({row.get(field) for row in rows})


def check_team_change(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        previous = set(row.get("previous_teams") or [])
        current = set(row.get("current_teams") or [])
        if (
            row.get("driver") == "Lewis Hamilton"
            and "McLaren" in previous
            and "Mercedes" in current
            and row.get("previous_year") == 2012
            and row.get("current_year") == 2013
        ):
            return True
    return False


def check_reliability(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    row = rows[0]
    rate = row.get("reliability_percentage")
    return (
        row.get("constructor") == "McLaren"
        and isinstance(rate, (int, float))
        and 0 <= rate <= 100
        and row.get("total_entries", 0) > 0
    )


def check_pit_stops(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    row = rows[0]
    return (
        row.get("driver") == "Lewis Hamilton"
        and row.get("race") == "British Grand Prix"
        and row.get("year") == 2021
        and row.get("total_stops", 0) > 0
        and isinstance(row.get("stops"), list)
        and len(row["stops"]) == row["total_stops"]
    )


# ---------------------------------------------------------------------------
# Test cases — one test for every Cypher template currently in QUERIES.
# Values are intentionally passed directly; this file does not depend on NLU.
# ---------------------------------------------------------------------------

TESTS: list[dict[str, Any]] = [
    {
        "name": "01. Driver season statistics — Hamilton 2019",
        "intent": "driver_performance",
        "entities": {"driver": "Lewis Hamilton", "year": 2019},
        "template": "driver_season_statistics",
        "check": lambda rows: has_row(rows, {
            "driver": "Lewis Hamilton", "year": 2019, "points": 413.0, "wins": 11,
        }),
        "check_note": "Hamilton should have 413 points and 11 wins in 2019.",
    },
    {
        "name": "02. Driver season statistics — Verstappen 2020",
        "intent": "driver_performance",
        "entities": {"driver": "Max Verstappen", "year": 2020},
        "template": "driver_season_statistics",
        "check": lambda rows: has_row(rows, {
            "driver": "Max Verstappen", "year": 2020, "points": 214.0, "wins": 2,
        }),
        "check_note": "Verstappen should have 214 points and 2 wins in 2020.",
    },
    {
        "name": "03. Driver career statistics — Vettel",
        "intent": "driver_performance",
        "entities": {"driver": "Sebastian Vettel"},
        "template": "driver_career_statistics",
        "check": lambda rows: has_row(rows, {
            "driver": "Sebastian Vettel", "first_season": 2007,
            "last_season": 2022, "wins": 53,
        }),
        "check_note": "Vettel's career should span 2007–2022 and include 53 wins.",
    },
    {
        "name": "04. Driver career progression — Alonso 2010–2015",
        "intent": "driver_performance",
        "entities": {"driver": "Fernando Alonso", "start_year": 2010, "end_year": 2015},
        "template": "driver_career_progression",
        "check": lambda rows: (
            len(rows) == 6
            and {row.get("year") for row in rows} == set(range(2010, 2016))
            and all(row.get("driver") == "Fernando Alonso" for row in rows)
        ),
        "check_note": "Should return one Alonso row for each season from 2010 through 2015.",
    },
    {
        "name": "05. Driver circuit record — Hamilton at Silverstone",
        "intent": "driver_circuit_performance",
        "entities": {
            "driver_names": ["Lewis Hamilton"], "circuit": "Silverstone",
            "year": None, "start_year": None, "end_year": None,
        },
        "template": "driver_circuit_record",
        "check": lambda rows: any(
            row.get("driver") == "Lewis Hamilton"
            and row.get("circuit")
            and row.get("races", 0) > 0
            for row in rows
        ),
        "check_note": "Should return Hamilton's historical record at Silverstone.",
    },
    {
        "name": "06. Constructor season standings — Mercedes 2019",
        "intent": "constructor_performance",
        "entities": {"constructor": "Mercedes", "year": 2019},
        "template": "constructor_season_standings",
        "check": lambda rows: has_row(rows, {
            "constructor": "Mercedes", "year": 2019, "points": 739.0, "wins": 15,
        }),
        "check_note": "Mercedes should have 739 points and 15 wins in 2019.",
    },
    {
        "name": "07. Constructor season progression — Ferrari 2018–2023",
        "intent": "constructor_performance",
        "entities": {
            "constructor": "Ferrari", "start_year": 2018, "end_year": 2023,
            "metric": "progression",
        },
        "template": "constructor_season_progression",
        "check": lambda rows: (
            len(rows) == 6
            and {row.get("year") for row in rows} == set(range(2018, 2024))
            and all(row.get("constructor") == "Ferrari" for row in rows)
        ),
        "check_note": "Should return Ferrari's yearly statistics for all six seasons.",
    },
    {
        "name": "08. Constructor reliability — McLaren 2015–2020",
        "intent": "constructor_performance",
        "entities": {
            "constructor": "McLaren", "start_year": 2015, "end_year": 2020,
            "metric": "reliability",
        },
        "template": "constructor_reliability",
        "check": check_reliability,
        "check_note": "Should return a non-zero entry count and a percentage from 0 to 100.",
    },
    {
        "name": "09. Teammate comparison — Hamilton vs Bottas at Mercedes",
        "intent": "teammate_head_to_head",
        "entities": {
            "driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas",
            "constructor": "Mercedes", "start_year": None, "end_year": None,
        },
        "template": "teammate_head_to_head",
        "check": lambda rows: (
            bool(rows)
            and rows[0].get("constructor") == "Mercedes"
            and rows[0].get("shared_races", 0) > 0
            and rows[0].get("driver1") == "Lewis Hamilton"
            and rows[0].get("driver2") == "Valtteri Bottas"
        ),
        "check_note": "Should return shared races and head-to-head totals for both drivers.",
    },
    {
        "name": "10. Teammate season comparison — Hamilton vs Bottas 2019",
        "intent": "teammate_head_to_head",
        "entities": {
            "driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas",
            "constructor": "Mercedes", "year": 2019,
        },
        "template": "head_to_head_season",
        "check": lambda rows: (
            len(rows) == 2
            and has_values(rows, "driver", {"Lewis Hamilton", "Valtteri Bottas"})
            and has_row(rows, {"driver": "Lewis Hamilton", "points": 413.0})
            and has_row(rows, {"driver": "Valtteri Bottas", "points": 326.0})
        ),
        "check_note": "Should return both teammates; Hamilton 413 points and Bottas 326 in 2019.",
    },
    {
        "name": "11. Teammate period comparison — Hamilton vs Bottas 2017–2021",
        "intent": "teammate_head_to_head",
        "entities": {
            "driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas",
            "constructor": "Mercedes", "start_year": 2017, "end_year": 2021,
        },
        "template": "head_to_head_career",
        "check": lambda rows: (
            len(rows) == 2
            and has_values(rows, "driver", {"Lewis Hamilton", "Valtteri Bottas"})
            and all(row.get("constructor") == "Mercedes" for row in rows)
        ),
        "check_note": "Should return both drivers' Mercedes statistics over 2017–2021.",
    },
    {
        "name": "12. Driver race result — Hamilton at British GP 2021",
        "intent": "race_results",
        "entities": {
            "driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021,
        },
        "template": "driver_race_result",
        "check": lambda rows: has_row(rows, {
            "driver": "Lewis Hamilton", "race": "British Grand Prix",
            "year": 2021, "positionOrder": 1,
        }),
        "check_note": "Hamilton won the 2021 British Grand Prix.",
    },
    {
        "name": "13. Race winner — British GP 2021",
        "intent": "race_results",
        "entities": {
            "race": "British Grand Prix", "year": 2021, "question_type": "winner",
        },
        "template": "race_winner",
        "check": lambda rows: has_row(rows, {
            "race": "British Grand Prix", "year": 2021, "winner": "Lewis Hamilton",
        }),
        "check_note": "The winner should be Lewis Hamilton.",
    },
    {
        "name": "14. Constructor race comparison — Mercedes vs Ferrari, British GP 2021",
        "intent": "race_results",
        "entities": {
            "constructor1": "Mercedes", "constructor2": "Ferrari",
            "race": "British Grand Prix", "year": 2021,
        },
        "template": "constructor_race_comparison",
        "check": lambda rows: (
            len(rows) == 2
            and has_values(rows, "constructor", {"Mercedes", "Ferrari"})
        ),
        "check_note": "Should return one record for Mercedes and one for Ferrari.",
    },
    {
        "name": "15. Race circuit details — Italian GP 2023",
        "intent": "race_results",
        "entities": {
            "race": "Italian Grand Prix", "year": 2023,
            "question_type": "circuit_details",
        },
        "template": "race_circuit_details",
        "check": lambda rows: has_row(rows, {
            "race": "Italian Grand Prix", "year": 2023,
            "circuit": "Autodromo Nazionale di Monza", "country": "Italy",
        }),
        "check_note": "Should identify Monza, Italy as the host circuit.",
    },
    {
        "name": "16. Qualifying vs race — Hamilton, British GP 2021",
        "intent": "qualifying_performance",
        "entities": {
            "driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021,
        },
        "template": "qualifying_vs_race",
        "check": lambda rows: (
            bool(rows)
            and rows[0].get("driver") == "Lewis Hamilton"
            and rows[0].get("qualifying_position") is not None
            and rows[0].get("race_positionOrder") == 1
        ),
        "check_note": "Should return qualifying position and the race result for Hamilton.",
    },
    {
        "name": "17. Fastest lap — British GP 2021",
        "intent": "qualifying_performance",
        "entities": {"race": "British Grand Prix", "year": 2021},
        "template": "fastest_lap_details",
        "check": lambda rows: (
            bool(rows)
            and rows[0].get("race") == "British Grand Prix"
            and rows[0].get("year") == 2021
            and bool(rows[0].get("driver"))
            and bool(rows[0].get("fastest_lap_time"))
        ),
        "check_note": "Should return the fastest-lap driver, time, lap number, and speed.",
    },
    {
        "name": "18. Pit stop analysis — Hamilton, British GP 2021",
        "intent": "pit_stop_analysis",
        "entities": {
            "driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021,
        },
        "template": "pit_stop_analysis",
        "check": check_pit_stops,
        "check_note": "Should return Hamilton's stop count, fastest stop, average, and stop list.",
    },
    {
        "name": "19. Driver team change — Hamilton, 2012 to 2013",
        "intent": "team_changes",
        "entities": {
            "driver": "Lewis Hamilton", "start_year": 2012, "end_year": 2013,
            "constructor": None, "from_constructor": None,
        },
        "template": "driver_team_changes",
        "check": check_team_change,
        "check_note": "Should show Hamilton moving from McLaren in 2012 to Mercedes in 2013.",
    },
]


def validate_static_structure() -> None:
    """Check that the intent map points to existing Cypher templates."""
    missing = {
        intent: [name for name in names if name not in QUERIES]
        for intent, names in INTENT_QUERY_MAP.items()
        if any(name not in QUERIES for name in names)
    }
    if missing:
        raise AssertionError(f"Intent map contains unknown query names: {missing}")

    non_string = [name for name, query in QUERIES.items() if not isinstance(query, str)]
    if non_string:
        raise AssertionError(f"Non-Cypher values found in QUERIES: {non_string}")

    mapped_templates = {
        template
        for templates in INTENT_QUERY_MAP.values()
        for template in templates
    }
    unmapped = sorted(set(QUERIES) - mapped_templates)
    if unmapped:
        raise AssertionError(f"Cypher templates missing from INTENT_QUERY_MAP: {unmapped}")

    # Check that each query's declared Python parameter contract matches the
    # actual $parameters referenced in its Cypher text.
    for name, query in QUERIES.items():
        cypher_parameters = set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", query))
        declared_parameters = set(QUERY_PARAMETER_NAMES.get(name, ()))
        if cypher_parameters != declared_parameters:
            raise AssertionError(
                f"Parameter contract mismatch for {name}: "
                f"Cypher uses {sorted(cypher_parameters)}, "
                f"but QUERY_PARAMETER_NAMES declares {sorted(declared_parameters)}."
            )

    print(
        f"Static check: {len(QUERIES)} Cypher templates; all intent-map references "
        "and Cypher parameter contracts are valid."
    )


def run_one(test: dict[str, Any]) -> tuple[bool, str]:
    print("\n" + "-" * 88)
    print(test["name"])
    print("Intent:", test["intent"])
    print("Input parameters:")
    pprint(test["entities"], sort_dicts=False, width=100)

    response = retrieve(test["intent"], test["entities"])

    actual_template = response.get("template")
    status = response.get("status")
    print("Selected template:", actual_template)
    print("Expected template:", test["template"])
    print("Retrieval status:", status)
    print("Neo4j parameters:")
    pprint(response.get("parameters"), sort_dicts=False, width=100)

    if actual_template != test["template"]:
        return False, (
            f"Expected template {test['template']!r}, got {actual_template!r}. "
            f"Message: {response.get('message')}"
        )

    if status != "success":
        return False, (
            f"Expected status 'success', got {status!r}. "
            f"Message: {response.get('message')}"
        )

    rows = as_records(response.get("results"))
    print(f"Rows returned: {len(rows)}")
    print("Returned records (up to 5):")
    pprint(rows[:5], sort_dicts=False, width=110)

    if not rows:
        return False, "Neo4j returned no records for this test input."

    check: Callable[[list[dict[str, Any]]], bool] = test["check"]
    if not check(rows):
        return False, (
            "The query returned records, but the expected output check failed. "
            + test["check_note"]
        )

    return True, test["check_note"]


def main() -> None:
    graph_intents = sorted({test["intent"] for test in TESTS})
    parser = argparse.ArgumentParser(description="Run Member 2's Cypher query tests.")
    parser.add_argument(
        "--intent",
        choices=graph_intents,
        help="Run only the tests belonging to one graph-based intent.",
    )
    args = parser.parse_args()
    selected_tests = [
        test for test in TESTS
        if args.intent is None or test["intent"] == args.intent
    ]

    print("=" * 88)
    print("F1 GRAPH-RAG — MEMBER 2 CYPHER QUERY TESTS")
    print("These tests call retrieve() directly with explicit parameters.")
    print("They do not call Member 1's NLU or Member 4's integration code.")
    print(f"Running {len(selected_tests)} test cases for {len(QUERIES)} unique templates.")
    print("=" * 88)

    try:
        validate_static_structure()
    except Exception as error:
        print(f"STATIC CHECK FAILED: {type(error).__name__}: {error}")
        raise

    passed = 0
    failed = 0

    for test in selected_tests:
        try:
            ok, message = run_one(test)
        except Exception as error:
            ok = False
            message = f"{type(error).__name__}: {error}"

        if ok:
            passed += 1
            print("RESULT: PASS —", message)
        else:
            failed += 1
            print("RESULT: FAIL —", message)

    print("\n" + "=" * 88)
    print(f"SUMMARY: {passed} passed | {failed} failed | {len(selected_tests)} total")
    print("=" * 88)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
