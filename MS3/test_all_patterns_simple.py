from pprint import pprint

from retrieval import retrieve
from prediction_service import (
    predict_from_driver_race,
    predict_from_manual_features,
)


def show(title, output):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)
    pprint(output, sort_dicts=False)


# ================================================================
# GRAPH RETRIEVAL PATTERNS
# ================================================================

show(
    "1. Driver race result",
    retrieve("driver_race_result", {
        "driver": "Lewis Hamilton",
        "race": "British Grand Prix",
        "year": 2021,
    })["results"],
)

show(
    "2. Qualifying vs race",
    retrieve("qualifying_vs_race", {
        "driver": "Lewis Hamilton",
        "race": "British Grand Prix",
        "year": 2021,
    })["results"],
)

show(
    "3. Race winner",
    retrieve("race_winner", {
        "race": "British Grand Prix",
        "year": 2021,
    })["results"],
)

show(
    "4. Constructor season standings",
    retrieve("constructor_season_standings", {
        "constructor": "Mercedes",
        "year": 2021,
    })["results"],
)

show(
    "5. Pit stop analysis",
    retrieve("pit_stop_analysis", {
        "driver": "Lewis Hamilton",
        "race": "British Grand Prix",
        "year": 2021,
    })["results"],
)

show(
    "6. Fastest lap details",
    retrieve("fastest_lap_details", {
        "race": "British Grand Prix",
        "year": 2021,
    })["results"],
)

show(
    "7. Driver career progression",
    retrieve("driver_career_progression", {
        "driver": "Lewis Hamilton",
        "start_year": 2020,
        "end_year": 2021,
    })["results"],
)

show(
    "8. Constructor race comparison",
    retrieve("constructor_race_comparison", {
        "constructor1": "Mercedes",
        "constructor2": "Ferrari",
        "race": "British Grand Prix",
        "year": 2021,
    })["results"],
)

show(
    "9. Circuit winners history",
    retrieve("circuit_winners_history", {
        "circuit": "Silverstone",
    })["results"],
)

show(
    "10. Teammate head-to-head",
    retrieve("teammate_head_to_head", {
        "driver1": "Lewis Hamilton",
        "driver2": "Valtteri Bottas",
        "constructor": "Mercedes",
        "start_year": 2021,
        "end_year": 2021,
    })["results"],
)

show(
    "11. Driver team changes",
    retrieve("driver_team_changes", {
        "start_year": 2020,
        "end_year": 2021,
    })["results"],
)

show(
    "12. Constructor reliability",
    retrieve("constructor_reliability", {
        "constructor": "Mercedes",
        "start_year": 2020,
        "end_year": 2021,
    })["results"],
)


# ================================================================
# PREDICTION PATTERN
# ================================================================

automatic_prediction = predict_from_driver_race(
    "Lewis Hamilton",
    "British Grand Prix",
    2021,
)

show("13. Automatic prediction", automatic_prediction)

manual_prediction = predict_from_manual_features(
    automatic_prediction["features"]
)

show("14. Manual prediction", manual_prediction)
