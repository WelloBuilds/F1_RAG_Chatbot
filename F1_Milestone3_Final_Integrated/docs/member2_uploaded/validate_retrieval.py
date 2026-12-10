# da bas ma3mool 3alashan 2a test el retrieval file


from retrieval import retrieve

TEST_CASES = {
    "driver_race_result": {
        "driver": "Hamilton",
        "race": "British Grand Prix",
        "year": 2021
    },

    "qualifying_vs_race": {
        "driver": "Hamilton",
        "race": "British Grand Prix",
        "year": 2021
    },

    "race_winner": {
        "race": "British Grand Prix",
        "year": 2021
    },

    "constructor_season_standings": {
        "constructor": "Mercedes",
        "year": 2021
    },

    "pit_stop_analysis": {
        "driver": "Hamilton",
        "race": "British Grand Prix",
        "year": 2021
    },

    "fastest_lap_details": {
        "race": "British Grand Prix",
        "year": 2021
    },

    "driver_career_progression": {
        "driver": "Hamilton",
        "start_year": 2018,
        "end_year": 2021
    },

    "constructor_race_comparison": {
        "constructor1": "Mercedes",
        "constructor2": "Red Bull",
        "race": "British Grand Prix",
        "year": 2021
    },

    "circuit_winners_history": {
        "circuit": "Silverstone"
    },

    "teammate_head_to_head": {
        "driver1": "Hamilton",
        "driver2": "Bottas",
        "constructor": "Mercedes",
        "start_year": 2017,
        "end_year": 2021
    },

    "driver_team_changes": {
        "start_year": 2020,
        "end_year": 2021
    },

    "constructor_reliability": {
        "constructor": "Mercedes",
        "start_year": 2014,
        "end_year": 2021
    }
}


def main():
    passed = 0
    failed = 0

    for intent, entities in TEST_CASES.items():
        print(f"\nTesting: {intent}")

        try:
            response = retrieve(intent, entities)

            print("Status:", response["status"])
            print("Results:", len(response["results"]))

            if response["results"]:
                print("Sample:", response["results"][0])

            passed += 1

        except Exception as error:
            failed += 1
            print("FAILED:", error)

    print("\n========== VALIDATION SUMMARY ==========")
    print("Passed:", passed)
    print("Failed:", failed)
    print("Total:", len(TEST_CASES))


if __name__ == "__main__":
    main()
