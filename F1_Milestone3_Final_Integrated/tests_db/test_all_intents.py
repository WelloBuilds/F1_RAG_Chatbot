"""Run the 40 documented F1 question patterns in one organized test run.

Scope:
- 8 graph intents: execute all 32 cases against Neo4j through retrieve().
- out_of_scope: check that all 4 cases bypass Neo4j.
- podium_prediction: list the 4 cases, but skip execution because they use
  the separate saved-ML prediction pipeline, not Cypher.

Place this file beside queries.py, retrieval.py, and graph.py.
Run from the activated project virtual environment:
    python test_all_intents.py

This file only tests the existing retrieval code. It does not change queries,
write to Neo4j, call Member 1's NLU, or call the LLM.
"""

from collections.abc import Mapping
from pprint import pprint
import re

from member2.retrieval import INTENT_QUERY_MAP, QUERIES, retrieve
from member2.queries import QUERY_PARAMETER_NAMES


# ---------------------------------------------------------------------------
# Test cases: four per intent, matching the team's 10-intent design.
# `expected_template` is None only for the two non-Cypher special intents.
# `expected_fields` are columns that should appear in at least one result row.
# `expected_row` checks a few stable identity values, not every numeric result.
# ---------------------------------------------------------------------------

TESTS = [
    # ================================================================
    # INTENT 1: driver_performance
    # ================================================================
    {
        "intent": "driver_performance",
        "question_type": "Season points",
        "input": {"driver": "Lewis Hamilton", "year": 2021},
        "expected_template": "driver_season_statistics",
        "expected_fields": ["driver", "year", "points", "wins"],
        "expected_row": {"driver": "Lewis Hamilton", "year": 2021},
    },
    {
        "intent": "driver_performance",
        "question_type": "Season wins",
        "input": {"driver": "Max Verstappen", "year": 2023},
        "expected_template": "driver_season_statistics",
        "expected_fields": ["driver", "year", "points", "wins"],
        "expected_row": {"driver": "Max Verstappen", "year": 2023},
    },
    {
        "intent": "driver_performance",
        "question_type": "Career statistics",
        "input": {"driver": "Sebastian Vettel"},
        "expected_template": "driver_career_statistics",
        "expected_fields": ["driver", "first_season", "last_season", "wins", "podiums"],
        "expected_row": {"driver": "Sebastian Vettel", "first_season": 2007, "last_season": 2022},
    },
    {
        "intent": "driver_performance",
        "question_type": "Season-by-season progression",
        "input": {"driver": "Fernando Alonso", "start_year": 2010, "end_year": 2015},
        "expected_template": "driver_career_progression",
        "expected_fields": ["driver", "year", "points", "wins", "podiums"],
        "expected_years": set(range(2010, 2016)),
        "expected_driver": "Fernando Alonso",
    },

    # ================================================================
    # INTENT 2: driver_circuit_performance
    # ================================================================
    {
        "intent": "driver_circuit_performance",
        "question_type": "Driver wins at a circuit",
        "input": {"driver_names": ["Lewis Hamilton"], "circuit": "Silverstone"},
        "expected_template": "driver_circuit_record",
        "expected_fields": ["driver", "circuit", "wins", "podiums", "average_finish"],
        "expected_driver_names": {"Lewis Hamilton"},
    },
    {
        "intent": "driver_circuit_performance",
        "question_type": "Driver podiums at a circuit",
        "input": {"driver_names": ["Max Verstappen"], "circuit": "Monaco"},
        "expected_template": "driver_circuit_record",
        "expected_fields": ["driver", "circuit", "wins", "podiums"],
        "expected_driver_names": {"Max Verstappen"},
    },
    {
        "intent": "driver_circuit_performance",
        "question_type": "Average finish at a circuit",
        "input": {"driver_names": ["Charles Leclerc"], "circuit": "Monza"},
        "expected_template": "driver_circuit_record",
        "expected_fields": ["driver", "circuit", "average_finish"],
        "expected_driver_names": {"Charles Leclerc"},
    },
    {
        "intent": "driver_circuit_performance",
        "question_type": "Compare two drivers at a circuit",
        "input": {"driver_names": ["Lewis Hamilton", "Max Verstappen"], "circuit": "Silverstone"},
        "expected_template": "driver_circuit_record",
        "expected_fields": ["driver", "circuit", "wins", "podiums"],
        "expected_driver_names": {"Lewis Hamilton", "Max Verstappen"},
    },

    # ================================================================
    # INTENT 3: constructor_performance
    # ================================================================
    {
        "intent": "constructor_performance",
        "question_type": "Constructor season points",
        "input": {"constructor": "Mercedes", "year": 2021},
        "expected_template": "constructor_season_standings",
        "expected_fields": ["constructor", "year", "points", "wins"],
        "expected_row": {"constructor": "Mercedes", "year": 2021},
    },
    {
        "intent": "constructor_performance",
        "question_type": "Constructor season wins",
        "input": {"constructor": "Red Bull", "year": 2023},
        "expected_template": "constructor_season_standings",
        "expected_fields": ["constructor", "year", "points", "wins"],
        "expected_row": {"constructor": "Red Bull", "year": 2023},
    },
    {
        "intent": "constructor_performance",
        "question_type": "Constructor year-by-year progression",
        "input": {"constructor": "Ferrari", "start_year": 2018, "end_year": 2023, "metric": "progression"},
        "expected_template": "constructor_season_progression",
        "expected_fields": ["constructor", "year", "points", "wins", "podiums"],
        "expected_years": set(range(2018, 2024)),
        "expected_constructor": "Ferrari",
    },
    {
        "intent": "constructor_performance",
        "question_type": "Constructor reliability over a period",
        "input": {"constructor": "McLaren", "start_year": 2015, "end_year": 2020, "metric": "reliability"},
        "expected_template": "constructor_reliability",
        "expected_fields": ["constructor", "total_entries", "classified_finishes", "reliability_percentage"],
        "expected_row": {"constructor": "McLaren"},
        "reliability_check": True,
    },

    # ================================================================
    # INTENT 4: teammate_head_to_head
    # ================================================================
    {
        "intent": "teammate_head_to_head",
        "question_type": "Overall teammate comparison",
        "input": {"driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas", "constructor": "Mercedes"},
        "expected_template": "teammate_head_to_head",
        "expected_fields": ["driver1", "driver2", "constructor", "shared_races", "driver1_finished_ahead", "driver2_finished_ahead"],
        "expected_row": {"driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas", "constructor": "Mercedes"},
    },
    {
        "intent": "teammate_head_to_head",
        "question_type": "Teammate season points comparison",
        "input": {"driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas", "constructor": "Mercedes", "year": 2021},
        "expected_template": "head_to_head_season",
        "expected_fields": ["driver", "constructor", "year", "points", "wins", "podiums"],
        "expected_driver_names": {"Lewis Hamilton", "Valtteri Bottas"},
    },
    {
        "intent": "teammate_head_to_head",
        "question_type": "Count races each teammate finished ahead",
        "input": {"driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas", "constructor": "Mercedes"},
        "expected_template": "teammate_head_to_head",
        "expected_fields": ["driver1_finished_ahead", "driver2_finished_ahead", "shared_races"],
        "expected_row": {"driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas"},
    },
    {
        "intent": "teammate_head_to_head",
        "question_type": "Teammate comparison over multiple seasons",
        "input": {"driver1": "Lewis Hamilton", "driver2": "Valtteri Bottas", "constructor": "Mercedes", "start_year": 2017, "end_year": 2021},
        "expected_template": "head_to_head_career",
        "expected_fields": ["driver", "constructor", "first_season", "last_season", "points", "wins"],
        "expected_driver_names": {"Lewis Hamilton", "Valtteri Bottas"},
    },

    # ================================================================
    # INTENT 5: race_results
    # ================================================================
    {
        "intent": "race_results",
        "question_type": "Race winner",
        "input": {"race": "British Grand Prix", "year": 2021, "question_type": "winner"},
        "expected_template": "race_winner",
        "expected_fields": ["race", "year", "winner", "constructor"],
        "expected_row": {"race": "British Grand Prix", "year": 2021, "winner": "Lewis Hamilton"},
    },
    {
        "intent": "race_results",
        "question_type": "One driver's race result",
        "input": {"driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021},
        "expected_template": "driver_race_result",
        "expected_fields": ["driver", "race", "year", "constructor", "grid", "positionOrder", "points"],
        "expected_row": {"driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021},
    },
    {
        "intent": "race_results",
        "question_type": "Compare two constructors in a race",
        "input": {"constructor1": "Mercedes", "constructor2": "Ferrari", "race": "British Grand Prix", "year": 2021},
        "expected_template": "constructor_race_comparison",
        "expected_fields": ["constructor", "race", "year", "entries", "points", "wins"],
        "expected_constructor_names": {"Mercedes", "Ferrari"},
    },
    {
        "intent": "race_results",
        "question_type": "Race hosting circuit and location",
        "input": {"race": "Italian Grand Prix", "year": 2023, "question_type": "circuit_details"},
        "expected_template": "race_circuit_details",
        "expected_fields": ["race", "year", "date", "circuit", "location", "country"],
        "expected_row": {"race": "Italian Grand Prix", "year": 2023, "country": "Italy"},
    },

    # ================================================================
    # INTENT 6: qualifying_performance
    # ================================================================
    {
        "intent": "qualifying_performance",
        "question_type": "Driver qualifying position",
        "input": {"driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021},
        "expected_template": "qualifying_vs_race",
        "expected_fields": ["driver", "race", "year", "qualifying_position"],
        "expected_row": {"driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021, "qualifying_position": 1},
    },
    {
        "intent": "qualifying_performance",
        "question_type": "Compare qualifying position with race finish",
        "input": {"driver": "Max Verstappen", "race": "Monaco Grand Prix", "year": 2022},
        "expected_template": "qualifying_vs_race",
        "expected_fields": ["driver", "qualifying_position", "race_positionOrder", "grid_gain"],
        "expected_row": {"driver": "Max Verstappen", "year": 2022},
    },
    {
        "intent": "qualifying_performance",
        "question_type": "Fastest lap in a race",
        "input": {"race": "Bahrain Grand Prix", "year": 2023},
        "expected_template": "fastest_lap_details",
        "expected_fields": ["driver", "constructor", "race", "year", "fastest_lap_number", "fastest_lap_time", "fastest_lap_speed"],
        "expected_row": {"race": "Bahrain Grand Prix", "year": 2023},
    },
    {
        "intent": "qualifying_performance",
        "question_type": "Grid positions gained or lost",
        "input": {"driver": "Charles Leclerc", "race": "Italian Grand Prix", "year": 2022},
        "expected_template": "qualifying_vs_race",
        "expected_fields": ["driver", "qualifying_position", "race_positionOrder", "grid_gain"],
        "expected_row": {"driver": "Charles Leclerc", "race": "Italian Grand Prix", "year": 2022},
    },

    # ================================================================
    # INTENT 7: pit_stop_analysis
    # ================================================================
    {
        "intent": "pit_stop_analysis",
        "question_type": "Count driver's pit stops",
        "input": {"driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021},
        "expected_template": "pit_stop_analysis",
        "expected_fields": ["driver", "race", "year", "total_stops", "stops"],
        "expected_row": {"driver": "Lewis Hamilton", "race": "British Grand Prix", "year": 2021},
        "pit_stop_check": True,
    },
    {
        "intent": "pit_stop_analysis",
        "question_type": "Find driver's fastest pit stop",
        "input": {"driver": "Max Verstappen", "race": "Dutch Grand Prix", "year": 2022},
        "expected_template": "pit_stop_analysis",
        "expected_fields": ["driver", "race", "year", "total_stops", "fastest_stop"],
        "expected_row": {"driver": "Max Verstappen", "race": "Dutch Grand Prix", "year": 2022},
        "pit_stop_check": True,
    },
    {
        "intent": "pit_stop_analysis",
        "question_type": "Average pit-stop duration",
        "input": {"driver": "Max Verstappen", "race": "Bahrain Grand Prix", "year": 2022},
        "expected_template": "pit_stop_analysis",
        "expected_fields": ["driver", "race", "year", "average_duration_ms", "average_duration_seconds"],
        "expected_row": {"driver": "Max Verstappen", "race": "Bahrain Grand Prix", "year": 2022},
        "pit_stop_check": True,
    },
    {
        "intent": "pit_stop_analysis",
        "question_type": "Pit-stop laps and details",
        "input": {"driver": "Charles Leclerc", "race": "Italian Grand Prix", "year": 2023},
        "expected_template": "pit_stop_analysis",
        "expected_fields": ["driver", "race", "year", "stops"],
        "expected_row": {"driver": "Charles Leclerc", "race": "Italian Grand Prix", "year": 2023},
        "pit_stop_check": True,
    },

    # ================================================================
    # INTENT 8: team_changes
    # ================================================================
    {
        "intent": "team_changes",
        "question_type": "Did one driver change teams between seasons?",
        "input": {"driver": "Lewis Hamilton", "start_year": 2012, "end_year": 2013},
        "expected_template": "driver_team_changes",
        "expected_fields": ["driver", "previous_teams", "current_teams", "previous_year", "current_year"],
        "expected_row": {"driver": "Lewis Hamilton", "previous_year": 2012, "current_year": 2013},
        "team_change_check": ("Lewis Hamilton", "McLaren", "Mercedes", 2012, 2013),
    },
    {
        "intent": "team_changes",
        "question_type": "List drivers who changed teams between seasons",
        "input": {"start_year": 2022, "end_year": 2023},
        "expected_template": "driver_team_changes",
        "expected_fields": ["driver", "previous_teams", "current_teams", "previous_year", "current_year"],
        "expected_year_pair": (2022, 2023),
    },
    {
        "intent": "team_changes",
        "question_type": "Identify the team a driver moved to after Ferrari",
        "input": {"driver": "Sebastian Vettel", "start_year": 2020, "end_year": 2021, "from_constructor": "Ferrari"},
        "expected_template": "driver_team_changes",
        "expected_fields": ["driver", "previous_teams", "current_teams", "previous_year", "current_year"],
        "expected_row": {"driver": "Sebastian Vettel", "previous_year": 2020, "current_year": 2021},
        "team_change_check": ("Sebastian Vettel", "Ferrari", "Aston Martin", 2020, 2021),
    },
    {
        "intent": "team_changes",
        "question_type": "Drivers who joined Red Bull during a period",
        "input": {"constructor": "Red Bull", "start_year": 2010, "end_year": 2020},
        "expected_template": "driver_team_changes",
        "expected_fields": ["driver", "previous_teams", "current_teams", "previous_year", "current_year"],
        "expected_constructor_in_current": "Red Bull",
    },

    # ================================================================
    # INTENT 9: podium_prediction — separate ML route, not Cypher.
    # These four patterns are displayed but intentionally not executed here.
    # ================================================================
    {
        "intent": "podium_prediction",
        "question_type": "Predict podium probabilities for an upcoming race",
        "input": {"race_name": "upcoming race context"},
        "skip_reason": "Uses the saved ML model and pre-race feature pipeline, not Neo4j Cypher.",
    },
    {
        "intent": "podium_prediction",
        "question_type": "Predict one driver's podium probability",
        "input": {"driver": "Lewis Hamilton", "race_name": "British Grand Prix", "year": 2021},
        "skip_reason": "Uses prediction_service.py; excluded from this Cypher-only test run.",
    },
    {
        "intent": "podium_prediction",
        "question_type": "Rank the top three drivers by podium probability",
        "input": {"race_name": "Monaco Grand Prix", "year": 2021},
        "skip_reason": "Requires batch prediction for the race grid; not a Cypher query.",
    },
    {
        "intent": "podium_prediction",
        "question_type": "Compare two drivers' podium probabilities",
        "input": {"driver1": "Max Verstappen", "driver2": "Lando Norris", "race_name": "Bahrain Grand Prix", "year": 2021},
        "skip_reason": "Uses two saved-model predictions; excluded from this Cypher-only test run.",
    },

    # ================================================================
    # INTENT 10: out_of_scope — no Neo4j or ML execution.
    # ================================================================
    {
        "intent": "out_of_scope",
        "question_type": "Unrelated sports question",
        "input": {},
        "expected_status": "out_of_scope",
    },
    {
        "intent": "out_of_scope",
        "question_type": "Unrelated real-world information request",
        "input": {},
        "expected_status": "out_of_scope",
    },
    {
        "intent": "out_of_scope",
        "question_type": "Unrelated product recommendation",
        "input": {},
        "expected_status": "out_of_scope",
    },
    {
        "intent": "out_of_scope",
        "question_type": "Unrelated general-knowledge question",
        "input": {},
        "expected_status": "out_of_scope",
    },
]


# ---------------------------------------------------------------------------
# Small output/check helpers. These do not change the retrieval logic.
# ---------------------------------------------------------------------------

def as_records(value):
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [dict(value)]
    if hasattr(value, "data") and callable(value.data):
        data = value.data()
        if isinstance(data, list):
            return [dict(row) for row in data]
    try:
        rows = list(value)
    except TypeError:
        rows = [value]
    records = []
    for row in rows:
        if isinstance(row, Mapping):
            records.append(dict(row))
        elif hasattr(row, "data") and callable(row.data):
            records.append(row.data())
        else:
            records.append(dict(row))
    return records


def row_matches(row, expected):
    return all(row.get(key) == value for key, value in expected.items())


def check_rows(test, rows):
    if not rows:
        return False, "Neo4j returned no records."

    required_fields = test.get("expected_fields", [])
    if required_fields and not any(all(field in row for field in required_fields) for row in rows):
        return False, f"No returned row contained all expected fields: {required_fields}"

    expected_row = test.get("expected_row")
    if expected_row and not any(row_matches(row, expected_row) for row in rows):
        return False, f"Expected a row containing: {expected_row}"

    expected_driver_names = test.get("expected_driver_names")
    if expected_driver_names:
        actual = {row.get("driver") for row in rows}
        if not expected_driver_names.issubset(actual):
            return False, f"Expected drivers {expected_driver_names}; got {actual}"

    expected_constructor_names = test.get("expected_constructor_names")
    if expected_constructor_names:
        actual = {row.get("constructor") for row in rows}
        if not expected_constructor_names.issubset(actual):
            return False, f"Expected constructors {expected_constructor_names}; got {actual}"

    if "expected_years" in test:
        actual_years = {row.get("year") for row in rows}
        if actual_years != test["expected_years"]:
            return False, f"Expected years {test['expected_years']}; got {actual_years}"
        expected_name = test.get("expected_driver") or test.get("expected_constructor")
        name_field = "driver" if test.get("expected_driver") else "constructor"
        if not all(row.get(name_field) == expected_name for row in rows):
            return False, f"Not all progression rows belong to {expected_name}."

    if "expected_year_pair" in test:
        pair = test["expected_year_pair"]
        if not any(row.get("previous_year") == pair[0] and row.get("current_year") == pair[1] for row in rows):
            return False, f"No driver-change row found for year pair {pair}."

    if "expected_constructor_in_current" in test:
        target = test["expected_constructor_in_current"]
        if not any(target in (row.get("current_teams") or []) for row in rows):
            return False, f"No driver was shown joining {target}."

    if "team_change_check" in test:
        driver, old_team, new_team, old_year, new_year = test["team_change_check"]
        found = any(
            row.get("driver") == driver
            and old_team in (row.get("previous_teams") or [])
            and new_team in (row.get("current_teams") or [])
            and row.get("previous_year") == old_year
            and row.get("current_year") == new_year
            for row in rows
        )
        if not found:
            return False, f"Expected {driver} to move from {old_team} to {new_team}, {old_year}–{new_year}."

    if test.get("reliability_check"):
        row = rows[0]
        rate = row.get("reliability_percentage")
        if row.get("total_entries", 0) <= 0 or not isinstance(rate, (int, float)) or not 0 <= rate <= 100:
            return False, "Reliability output should include entries > 0 and a percentage from 0 to 100."

    if test.get("pit_stop_check"):
        row = rows[0]
        stops = row.get("stops")
        if not isinstance(stops, list) or len(stops) != row.get("total_stops") or row.get("total_stops", 0) <= 0:
            return False, "Pit-stop output should contain a non-empty stop list matching total_stops."

    return True, "Returned rows contain the expected fields and identity values."


def validate_query_definitions():
    """Check that each defined Cypher template is mapped and its parameters match."""
    mapped = {name for names in INTENT_QUERY_MAP.values() for name in names}
    if mapped != set(QUERIES):
        missing = set(QUERIES) - mapped
        unknown = mapped - set(QUERIES)
        raise AssertionError(f"Intent map mismatch. Unmapped={missing}; unknown={unknown}")

    for name, cypher in QUERIES.items():
        used = set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", cypher))
        declared = set(QUERY_PARAMETER_NAMES.get(name, ()))
        if used != declared:
            raise AssertionError(
                f"Parameter declaration mismatch for {name}: "
                f"Cypher uses {sorted(used)}, declarations say {sorted(declared)}."
            )

    print(f"Static query check: {len(QUERIES)} templates; intent map and parameter declarations match.")


def run_test(test):
    intent = test["intent"]
    print("\n" + "=" * 88)
    print(intent.upper(), "—", test["question_type"])
    print("Input entities:")
    pprint(test["input"], sort_dicts=False, width=100)

    if intent == "podium_prediction":
        print("STATUS: SKIPPED (separate ML prediction path; no Cypher is executed here)")
        print("Reason:", test["skip_reason"])
        return "SKIPPED"

    response = retrieve(intent, test["input"])

    if intent == "out_of_scope":
        actual_status = response.get("status")
        print("Actual status:", actual_status)
        print("Message:", response.get("message"))
        if actual_status == test["expected_status"] and response.get("query") is None:
            print("RESULT: PASS — bypassed Neo4j and prediction.")
            return "PASS"
        print("RESULT: FAIL — expected an out_of_scope response with no query.")
        return "FAIL"

    print("Selected template:", response.get("template"))
    print("Expected template:", test["expected_template"])
    print("Neo4j parameters:")
    pprint(response.get("parameters"), sort_dicts=False, width=100)
    print("Retrieval status:", response.get("status"))

    if response.get("template") != test["expected_template"]:
        print("RESULT: FAIL — unexpected query template.")
        print("Message:", response.get("message"))
        return "FAIL"

    if response.get("status") != "success":
        print("RESULT: FAIL — query did not return success.")
        print("Message:", response.get("message"))
        return "FAIL"

    rows = as_records(response.get("results"))
    print("Returned records:")
    pprint(rows, sort_dicts=False, width=110)

    passed, note = check_rows(test, rows)
    print(("RESULT: PASS — " if passed else "RESULT: FAIL — ") + note)
    return "PASS" if passed else "FAIL"


def main():
    print("F1 GRAPH-RAG — COMPLETE 10-INTENT TEST RUN")
    print("40 question patterns: 32 live Cypher tests, 4 out-of-scope checks, 4 ML-path skips.")
    print("This tests Member 2's retrieval code only; prediction cases are not Cypher tests.")

    validate_query_definitions()

    totals = {"PASS": 0, "FAIL": 0, "SKIPPED": 0}
    intent_totals = {}

    for test in TESTS:
        result = run_test(test)
        totals[result] += 1
        intent_totals.setdefault(test["intent"], {"PASS": 0, "FAIL": 0, "SKIPPED": 0})
        intent_totals[test["intent"]][result] += 1

    print("\n" + "#" * 88)
    print("FINAL SUMMARY")
    print("#" * 88)
    for intent, counts in intent_totals.items():
        print(
            f"{intent:<32} "
            f"PASS: {counts['PASS']} | FAIL: {counts['FAIL']} | SKIPPED: {counts['SKIPPED']}"
        )
    print("-" * 88)
    print(f"TOTAL: {totals['PASS']} passed | {totals['FAIL']} failed | {totals['SKIPPED']} skipped | 40 cases")
    print("Skipped cases are the four podium_prediction patterns (separate ML pipeline).")

    if totals["FAIL"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
