"""Simple direct tests for the driver_performance retrieval queries.

This file does not contain application logic. It only calls retrieve() with
hand-written inputs and prints the selected template and actual Neo4j output.

Run from the project folder:
    python test_driver_performance_direct.py
"""

from pprint import pprint

from member2.retrieval import retrieve


TESTS = [
    {
        "name": "Season statistics — Lewis Hamilton, 2019",
        "intent": "driver_performance",
        "entities": {"driver": "Lewis Hamilton", "year": 2019},
        "expected_template": "driver_season_statistics",
        "expected_output": "Lewis Hamilton | 2019 | 413 points | 11 wins",
    },
    {
        "name": "Season statistics — Max Verstappen, 2020",
        "intent": "driver_performance",
        "entities": {"driver": "Max Verstappen", "year": 2020},
        "expected_template": "driver_season_statistics",
        "expected_output": "Max Verstappen | 2020 | 214 points | 2 wins",
    },
    {
        "name": "Career statistics — Sebastian Vettel",
        "intent": "driver_performance",
        "entities": {"driver": "Sebastian Vettel"},
        "expected_template": "driver_career_statistics",
        "expected_output": "Career totals; expected 53 wins, seasons 2007–2022",
    },
    {
        "name": "Career progression — Fernando Alonso, 2010–2015",
        "intent": "driver_performance",
        "entities": {
            "driver": "Fernando Alonso",
            "start_year": 2010,
            "end_year": 2015,
        },
        "expected_template": "driver_career_progression",
        "expected_output": "One season-by-season row for each year 2010 through 2015",
    },
]


def main() -> None:
    for test in TESTS:
        print("\n" + "=" * 72)
        print(test["name"])
        print("Input intent:", test["intent"])
        print("Input entities:")
        pprint(test["entities"])
        print("Expected query:", test["expected_template"])
        print("Expected output (reference):", test["expected_output"])

        response = retrieve(test["intent"], test["entities"])

        print("\nActual retrieval status:", response["status"])
        print("Actual selected query:", response["template"])
        print("Actual Neo4j parameters:")
        pprint(response["parameters"])
        print("Actual Neo4j results:")
        pprint(response["results"])
        print("Message:", response["message"])


if __name__ == "__main__":
    main()
