from .graph import execute_query


# ============================================================
# F1 GRAPH-RAG — 10 INTENTS, 4 QUESTION TYPES EACH
#
# The eight graph-based intents use the parameterized Cypher
# templates in QUERIES. The remaining two intents are handled by
# the prediction pipeline and out-of-scope gate, respectively.
#
# QUERIES remains a flat dictionary so existing code can continue
# using QUERIES[query_name] without changing the execution layer.
# ============================================================


QUERIES = {
    # ============================================================
    # INTENT 1 : driver_performance
    # ============================================================
    # Purpose: Individual driver performance in one season, across a
    # career, or year-by-year over a selected period.
    #
    # Question 1: Season points for a driver.
    # Inputs: driver, year
    # Query: driver_season_statistics
    #
    # Question 2: Season wins for a driver.
    # Inputs: driver, year
    # Query: driver_season_statistics
    #
    # Question 3: Career statistics for a driver.
    # Inputs: driver
    # Query: driver_career_statistics
    #
    # Question 4: Season-by-season performance over a period.
    # Inputs: driver, start_year, end_year
    # Query: driver_career_progression
    # ============================================================

    # Season points, wins, podiums, race count, and average finish.
    "driver_season_statistics": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)

        WHERE (
            toString(d.driverId) = toString($driver)
            OR toLower(d.surname) = toLower(toString($driver))
            OR toLower(d.forename + ' ' + d.surname) = toLower(toString($driver))
        )
        AND race.year = $year

        RETURN
            d.forename + ' ' + d.surname AS driver,
            race.year AS year,
            count(DISTINCT race) AS races,
            sum(r.points) AS points,
            count(DISTINCT CASE WHEN r.positionOrder = 1
                THEN race.raceId END) AS wins,
            count(DISTINCT CASE WHEN r.positionOrder <= 3
                THEN race.raceId END) AS podiums,
            avg(r.positionOrder) AS average_finish

        LIMIT 1
    """,

    # Career totals and career span for one driver.
    "driver_career_statistics": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)

        WHERE (
            toString(d.driverId) = toString($driver)
            OR toLower(d.surname) = toLower(toString($driver))
            OR toLower(d.forename + ' ' + d.surname) = toLower(toString($driver))
        )

        RETURN
            d.forename + ' ' + d.surname AS driver,
            min(race.year) AS first_season,
            max(race.year) AS last_season,
            count(DISTINCT race) AS races,
            sum(r.points) AS points,
            count(DISTINCT CASE WHEN r.positionOrder = 1
                THEN race.raceId END) AS wins,
            count(DISTINCT CASE WHEN r.positionOrder <= 3
                THEN race.raceId END) AS podiums,
            avg(r.positionOrder) AS average_finish

        LIMIT 1
    """,

    # Driver points, wins, and podiums broken down year by year.
    "driver_career_progression": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)

        WHERE (
            toString(d.driverId) = toString($driver)
            OR toLower(d.surname) = toLower(toString($driver))
            OR toLower(d.forename + ' ' + d.surname) = toLower(toString($driver))
        )
        AND race.year >= $start_year
        AND race.year <= $end_year

        WITH d, race.year AS year,
             sum(r.points) AS points,
             sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
             sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums

        RETURN
            d.forename + ' ' + d.surname AS driver,
            year,
            points,
            wins,
            podiums

        ORDER BY year
        LIMIT 100
    """,

    # ============================================================
    # INTENT 2 : driver_circuit_performance
    # ============================================================
    # Purpose: Analyze one or two drivers' records at a particular circuit.
    #
    # Question 1: Number of wins at a circuit.
    # Inputs: driver, circuit
    # Query: driver_circuit_record
    #
    # Question 2: Number of podiums at a circuit.
    # Inputs: driver, circuit
    # Query: driver_circuit_record
    #
    # Question 3: Average finishing position at a circuit.
    # Inputs: driver, circuit
    # Query: driver_circuit_record
    #
    # Question 4: Compare two drivers at a circuit.
    # Inputs: driver_names, circuit
    # Query: driver_circuit_record
    # ============================================================

    # Circuit record: races, points, wins, podiums, average finish, and years.
    # Pass driver_names as a list containing one or two lowercase names/surnames.
    # Pass year/start_year/end_year as None when no time restriction is requested.
    "driver_circuit_record": """
        MATCH (race:Race)-[:AT_CIRCUIT]->(c:Circuit)
        MATCH (r:Result)-[:FOR_RACE]->(race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)

        WHERE (
            toString(d.driverId) IN [name IN $driver_names | toString(name)]
            OR toLower(d.surname) IN [name IN $driver_names | toLower(toString(name))]
            OR toLower(d.forename + ' ' + d.surname)
                IN [name IN $driver_names | toLower(toString(name))]
        )
        AND (
            toString(c.circuitId) = toString($circuit)
            OR toLower(c.circuit_name) CONTAINS toLower(toString($circuit))
            OR toLower(c.circuit_loc) CONTAINS toLower(toString($circuit))
        )
        AND ($year IS NULL OR race.year = $year)
        AND ($start_year IS NULL OR race.year >= $start_year)
        AND ($end_year IS NULL OR race.year <= $end_year)

        RETURN
            d.forename + ' ' + d.surname AS driver,
            c.circuit_name AS circuit,
            count(DISTINCT race) AS races,
            sum(r.points) AS points,
            count(DISTINCT CASE WHEN r.positionOrder = 1
                THEN race.raceId END) AS wins,
            count(DISTINCT CASE WHEN r.positionOrder <= 3
                THEN race.raceId END) AS podiums,
            avg(r.positionOrder) AS average_finish,
            min(race.year) AS first_year,
            max(race.year) AS last_year

        ORDER BY wins DESC, podiums DESC
        LIMIT 10
    """,

    # ============================================================
    # INTENT 3 : constructor_performance
    # ============================================================
    # Purpose: Retrieve constructor season statistics, progression, and reliability.
    #
    # Question 1: Constructor points in one season.
    # Inputs: constructor, year
    # Query: constructor_season_standings
    #
    # Question 2: Constructor wins in one season.
    # Inputs: constructor, year
    # Query: constructor_season_standings
    #
    # Question 3: Constructor year-by-year performance over a period.
    # Inputs: constructor, start_year, end_year
    # Query: constructor_season_progression
    #
    # Question 4: Constructor classified finishes and reliability over a period.
    # Inputs: constructor, start_year, end_year
    # Query: constructor_reliability
    # ============================================================

    # Constructor points, wins, podiums, and entries in one season.
    "constructor_season_standings": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE (
            toString(c.constructorId) = toString($constructor)
            OR toLower(c.constructor_name) = toLower(toString($constructor))
        )
          AND race.year = $year

        RETURN
            c.constructor_name AS constructor,
            race.year AS year,
            sum(r.points) AS points,
            sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
            sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
            count(r) AS total_entries

        LIMIT 1
    """,

    # Constructor points, wins, podiums, and entries year by year.
    "constructor_season_progression": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE (
            toString(c.constructorId) = toString($constructor)
            OR toLower(c.constructor_name) = toLower(toString($constructor))
        )
          AND race.year >= $start_year
          AND race.year <= $end_year

        RETURN
            c.constructor_name AS constructor,
            race.year AS year,
            sum(r.points) AS points,
            sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
            sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
            count(r) AS entries

        ORDER BY year
        LIMIT 100
    """,

    # Classified finishes and reliability percentage over a year range.
    # Ergast statuses equal to "Finished" or beginning with "+" count as classified.
    "constructor_reliability": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
        MATCH (r)-[:HAS_STATUS]->(s:Status)

        WHERE (
            toString(c.constructorId) = toString($constructor)
            OR toLower(c.constructor_name) = toLower(toString($constructor))
        )
          AND race.year >= $start_year
          AND race.year <= $end_year

        WITH c,
             count(r) AS total_entries,
             sum(
                 CASE
                     WHEN toLower(s.status) = 'finished'
                       OR s.status STARTS WITH '+'
                     THEN 1 ELSE 0
                 END
             ) AS classified_finishes

        RETURN
            c.constructor_name AS constructor,
            $start_year AS start_year,
            $end_year AS end_year,
            total_entries,
            classified_finishes,
            total_entries - classified_finishes AS other_statuses,
            round(
                100.0 * classified_finishes / total_entries,
                2
            ) AS reliability_percentage

        LIMIT 1
    """,

    # ============================================================
    # INTENT 4 : teammate_head_to_head
    # ============================================================
    # Purpose: Compare two drivers who raced for the same constructor.
    #
    # Question 1: Overall teammate comparison across shared races.
    # Inputs: driver1, driver2, constructor
    # Query: teammate_head_to_head
    #
    # Question 2: Compare teammate season points.
    # Inputs: driver1, driver2, constructor, year
    # Query: head_to_head_season
    #
    # Question 3: Count how often each teammate finished ahead.
    # Inputs: driver1, driver2, constructor
    # Query: teammate_head_to_head
    #
    # Question 4: Compare teammates over a specified multi-season period.
    # Inputs: driver1, driver2, constructor, start_year, end_year
    # Query: head_to_head_career
    # ============================================================

    # Shared-race comparison: points, wins, podiums, and times finished ahead.
    # Set start_year/end_year to None for the full period together.
    "teammate_head_to_head": """
        MATCH (r1:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r1)-[:BY_DRIVER]->(d1:Driver)
        MATCH (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        MATCH (r2:Result)-[:FOR_RACE]->(race)
        MATCH (r2)-[:BY_DRIVER]->(d2:Driver)
        MATCH (r2)-[:FOR_CONSTRUCTOR]->(c)

        WHERE (
            toString(d1.driverId) = toString($driver1)
            OR toLower(d1.surname) = toLower(toString($driver1))
            OR toLower(d1.forename + ' ' + d1.surname) = toLower(toString($driver1))
        )
        AND (
            toString(d2.driverId) = toString($driver2)
            OR toLower(d2.surname) = toLower(toString($driver2))
            OR toLower(d2.forename + ' ' + d2.surname) = toLower(toString($driver2))
        )
        AND (
            toString(c.constructorId) = toString($constructor)
            OR toLower(c.constructor_name) = toLower(toString($constructor))
        )
        AND d1.driverId <> d2.driverId
        AND ($start_year IS NULL OR race.year >= $start_year)
        AND ($end_year IS NULL OR race.year <= $end_year)

        WITH race, d1, d2, c,
             min(r1.positionOrder) AS position1,
             min(r2.positionOrder) AS position2,
             sum(r1.points) AS points1,
             sum(r2.points) AS points2

        RETURN
            d1.forename + ' ' + d1.surname AS driver1,
            d2.forename + ' ' + d2.surname AS driver2,
            c.constructor_name AS constructor,
            count(race) AS shared_races,
            sum(points1) AS driver1_points,
            sum(points2) AS driver2_points,
            sum(CASE WHEN position1 = 1 THEN 1 ELSE 0 END) AS driver1_wins,
            sum(CASE WHEN position2 = 1 THEN 1 ELSE 0 END) AS driver2_wins,
            sum(CASE WHEN position1 <= 3 THEN 1 ELSE 0 END) AS driver1_podiums,
            sum(CASE WHEN position2 <= 3 THEN 1 ELSE 0 END) AS driver2_podiums,
            sum(CASE WHEN position1 IS NOT NULL AND position2 IS NOT NULL
                      AND position1 < position2 THEN 1 ELSE 0 END)
                AS driver1_finished_ahead,
            sum(CASE WHEN position1 IS NOT NULL AND position2 IS NOT NULL
                      AND position2 < position1 THEN 1 ELSE 0 END)
                AS driver2_finished_ahead

        LIMIT 1
    """,

    # Compare two teammates' points, wins, podiums, and average finish in one season.
    "head_to_head_season": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE (
            toString(d.driverId) IN [toString($driver1), toString($driver2)]
            OR toLower(d.surname) IN [toLower(toString($driver1)), toLower(toString($driver2))]
            OR toLower(d.forename + ' ' + d.surname)
                IN [toLower(toString($driver1)), toLower(toString($driver2))]
        )
        AND (
            toString(c.constructorId) = toString($constructor)
            OR toLower(c.constructor_name) = toLower(toString($constructor))
        )
        AND race.year = $year

        RETURN
            d.forename + ' ' + d.surname AS driver,
            c.constructor_name AS constructor,
            race.year AS year,
            count(DISTINCT race) AS races,
            sum(r.points) AS points,
            count(DISTINCT CASE WHEN r.positionOrder = 1
                THEN race.raceId END) AS wins,
            count(DISTINCT CASE WHEN r.positionOrder <= 3
                THEN race.raceId END) AS podiums,
            avg(r.positionOrder) AS average_finish

        ORDER BY points DESC
        LIMIT 2
    """,

    # Compare two teammates' statistics for a constructor across a selected period.
    "head_to_head_career": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE (
            toString(d.driverId) IN [toString($driver1), toString($driver2)]
            OR toLower(d.surname) IN [toLower(toString($driver1)), toLower(toString($driver2))]
            OR toLower(d.forename + ' ' + d.surname)
                IN [toLower(toString($driver1)), toLower(toString($driver2))]
        )
        AND (
            toString(c.constructorId) = toString($constructor)
            OR toLower(c.constructor_name) = toLower(toString($constructor))
        )
        AND race.year >= $start_year
        AND race.year <= $end_year

        RETURN
            d.forename + ' ' + d.surname AS driver,
            c.constructor_name AS constructor,
            min(race.year) AS first_season,
            max(race.year) AS last_season,
            count(DISTINCT race) AS races,
            sum(r.points) AS points,
            count(DISTINCT CASE WHEN r.positionOrder = 1
                THEN race.raceId END) AS wins,
            count(DISTINCT CASE WHEN r.positionOrder <= 3
                THEN race.raceId END) AS podiums,
            avg(r.positionOrder) AS average_finish

        ORDER BY points DESC
        LIMIT 2
    """,

    # ============================================================
    # INTENT 5 : race_results
    # ============================================================
    # Purpose: Retrieve factual results and details for a specific Grand Prix.
    #
    # Question 1: Winner and constructor of a race.
    # Inputs: race, year
    # Query: race_winner
    #
    # Question 2: One driver's finishing result in a race.
    # Inputs: driver, race, year
    # Query: driver_race_result
    #
    # Question 3: Compare two constructors in a race.
    # Inputs: constructor1, constructor2, race, year
    # Query: constructor_race_comparison
    #
    # Question 4: Circuit, location, and country hosting a race.
    # Inputs: race, year
    # Query: race_circuit_details
    # ============================================================

    # Driver's grid, finishing position, points, laps, and constructor in a race.
    "driver_race_result": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE (
            toString(d.driverId) = toString($driver)
            OR toLower(d.surname) = toLower(toString($driver))
            OR toLower(d.forename + ' ' + d.surname) = toLower(toString($driver))
        )
        AND (
            toString(race.raceId) = toString($race)
            OR toLower(race.name) = toLower(toString($race))
          )
        AND race.year = $year

        RETURN
            d.forename + ' ' + d.surname AS driver,
            race.name AS race,
            race.year AS year,
            c.constructor_name AS constructor,
            r.grid AS grid,
            r.position AS position,
            r.positionOrder AS positionOrder,
            r.points AS points,
            r.laps AS laps

        LIMIT 1
    """,

    # Winner and constructor for a specific Grand Prix.
    "race_winner": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE (
            toString(race.raceId) = toString($race)
            OR toLower(race.name) = toLower(toString($race))
          )
          AND race.year = $year
          AND r.positionOrder = 1

        RETURN
            race.name AS race,
            race.year AS year,
            d.forename + ' ' + d.surname AS winner,
            c.constructor_name AS constructor,
            r.points AS points

        LIMIT 1
    """,

    # Compare two selected constructors' entries and results in one race.
    "constructor_race_comparison": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE race.year = $year
          AND (
            toString(race.raceId) = toString($race)
            OR toLower(race.name) = toLower(toString($race))
          )
          AND (
              toString(c.constructorId) IN [toString($constructor1), toString($constructor2)]
              OR toLower(c.constructor_name) IN [
                  toLower(toString($constructor1)),
                  toLower(toString($constructor2))
              ]
          )

        RETURN
            c.constructor_name AS constructor,
            race.name AS race,
            race.year AS year,
            count(r) AS entries,
            sum(r.points) AS points,
            sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
            sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
            collect(r.position) AS finishes

        ORDER BY points DESC
        LIMIT 2
    """,

    # Circuit, location, country, and date for a specific Grand Prix.
    "race_circuit_details": """
        MATCH (race:Race)-[:AT_CIRCUIT]->(c:Circuit)

        WHERE (
            toString(race.raceId) = toString($race)
            OR toLower(race.name) = toLower(toString($race))
          )
          AND race.year = $year

        RETURN
            race.name AS race,
            race.year AS year,
            race.date AS date,
            c.circuit_name AS circuit,
            c.circuit_loc AS location,
            c.circuit_country AS country

        LIMIT 1
    """,

    # ============================================================
    # INTENT 6 : qualifying_performance
    # ============================================================
    # Purpose: Retrieve qualifying position, compare qualifying with the race,
    # and identify fastest-lap performance.
    #
    # Question 1: Driver's qualifying position in a race.
    # Inputs: driver, race, year
    # Query: qualifying_vs_race
    #
    # Question 2: Compare qualifying position with race finish.
    # Inputs: driver, race, year
    # Query: qualifying_vs_race
    #
    # Question 3: Fastest-lap driver, time, and speed in a race.
    # Inputs: race, year
    # Query: fastest_lap_details
    #
    # Question 4: Grid positions gained or lost by a driver.
    # Inputs: driver, race, year
    # Query: qualifying_vs_race
    # ============================================================

    # Qualifying position, race finish, and grid gain/loss for one driver.
    "qualifying_vs_race": """
        MATCH (race:Race)
        WHERE (
            toString(race.raceId) = toString($race)
            OR toLower(race.name) = toLower(toString($race))
          )
          AND race.year = $year

        MATCH (q:Qualifying)-[:FOR_RACE]->(race)
        MATCH (q)-[:BY_DRIVER]->(d:Driver)

        WHERE (
            toString(d.driverId) = toString($driver)
            OR toLower(d.surname) = toLower(toString($driver))
            OR toLower(d.forename + ' ' + d.surname) = toLower(toString($driver))
        )

        OPTIONAL MATCH (r:Result)-[:FOR_RACE]->(race),
               (r)-[:BY_DRIVER]->(d)

        RETURN
            d.forename + ' ' + d.surname AS driver,
            race.name AS race,
            race.year AS year,
            q.position AS qualifying_position,
            r.position AS race_position,
            r.positionOrder AS race_positionOrder,
            CASE
                WHEN r.grid IS NOT NULL
                 AND r.positionOrder IS NOT NULL
                THEN r.grid - r.positionOrder
                ELSE null
            END AS grid_gain

        LIMIT 1
    """,

    # Fastest-lap holder, constructor, time, lap number, and speed in a race.
    "fastest_lap_details": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE (
            toString(race.raceId) = toString($race)
            OR toLower(race.name) = toLower(toString($race))
          )
          AND race.year = $year
          AND toInteger(r.rank) = 1

        RETURN
            d.forename + ' ' + d.surname AS driver,
            c.constructor_name AS constructor,
            race.name AS race,
            race.year AS year,
            r.fastestLap AS fastest_lap_number,
            r.fastestLapTime AS fastest_lap_time,
            r.fastestLapSpeed AS fastest_lap_speed

        LIMIT 1
    """,

    # ============================================================
    # INTENT 7 : pit_stop_analysis
    # ============================================================
    # Purpose: Analyze all pit stops made by one driver in one race.
    #
    # Question 1: Count the driver's pit stops.
    # Inputs: driver, race, year
    # Query: pit_stop_analysis
    #
    # Question 2: Find the driver's fastest pit stop.
    # Inputs: driver, race, year
    # Query: pit_stop_analysis
    #
    # Question 3: Calculate the driver's average pit-stop duration.
    # Inputs: driver, race, year
    # Query: pit_stop_analysis
    #
    # Question 4: List the laps on which the driver pitted.
    # Inputs: driver, race, year
    # Query: pit_stop_analysis
    # ============================================================

    # Returns stop count, fastest stop, average duration, and each stop's lap/details.
    "pit_stop_analysis": """
        MATCH (p:PitStop)-[:FOR_RACE]->(race:Race)
        MATCH (p)-[:BY_DRIVER]->(d:Driver)

        WHERE (
            toString(d.driverId) = toString($driver)
            OR toLower(d.surname) = toLower(toString($driver))
            OR toLower(d.forename + ' ' + d.surname) = toLower(toString($driver))
        )
        AND (
            toString(race.raceId) = toString($race)
            OR toLower(race.name) = toLower(toString($race))
          )
        AND race.year = $year

        WITH d, race,
             collect({
                 stop_number: p.stop,
                 lap: p.lap,
                 time: p.time,
                 duration: p.duration,
                 milliseconds: p.milliseconds
             }) AS stops,
             count(p) AS total_stops,
             min(toFloat(p.milliseconds)) AS fastest_ms,
             avg(toFloat(p.milliseconds)) AS average_ms

        WITH d, race, stops, total_stops, fastest_ms, average_ms,
             [stop IN stops
                 WHERE toFloat(stop.milliseconds) = fastest_ms] AS fastest_stops

        RETURN
            d.forename + ' ' + d.surname AS driver,
            race.name AS race,
            race.year AS year,
            total_stops,
            head(fastest_stops) AS fastest_stop,
            average_ms AS average_duration_ms,
            average_ms / 1000.0 AS average_duration_seconds,
            stops

        LIMIT 1
    """,

    # ============================================================
    # INTENT 8 : team_changes
    # ============================================================
    # Purpose: Identify drivers changing constructors from one season to another.
    #
    # Question 1: Check whether one driver changed teams between two seasons.
    # Inputs: driver, start_year, end_year
    # Query: driver_team_changes
    #
    # Question 2: List all drivers who changed teams between two seasons.
    # Inputs: start_year, end_year
    # Query: driver_team_changes
    #
    # Question 3: Identify the team a driver moved to/from.
    # Inputs: driver, start_year, end_year
    # Query: driver_team_changes
    #
    # Question 4: Find drivers who joined a specified constructor during a period.
    # Inputs: constructor, start_year, end_year
    # Query: driver_team_changes
    # ============================================================

    # Finds constructor changes between consecutive seasons in the selected range.
    # Optional filters:
    #   driver          -> one driver's ID, full name, or surname
    #   constructor     -> destination constructor ID/name
    #   from_constructor -> source constructor ID/name
    "driver_team_changes": """
        MATCH (r:Result)-[:FOR_RACE]->(race:Race)
        MATCH (r)-[:BY_DRIVER]->(d:Driver)
        MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)

        WHERE ($start_year IS NULL OR race.year >= $start_year)
          AND ($end_year IS NULL OR race.year <= $end_year)
          AND (
              $driver IS NULL
              OR toString(d.driverId) = toString($driver)
              OR toLower(d.surname) = toLower(toString($driver))
              OR toLower(d.forename + ' ' + d.surname) = toLower(toString($driver))
          )

        WITH d, race.year AS year,
             collect(DISTINCT {constructor_id: c.constructorId, constructor_name: c.constructor_name}) AS teams
        ORDER BY d.driverId, year

        WITH d, collect({year: year, teams: teams}) AS seasons
        WHERE size(seasons) >= 2

        UNWIND range(0, size(seasons) - 2) AS idx

        WITH d, seasons[idx] AS previous, seasons[idx + 1] AS current
        WHERE current.year = previous.year + 1
          AND (
              any(team IN previous.teams
                  WHERE NOT any(current_team IN current.teams
                                WHERE current_team.constructor_id = team.constructor_id))
              OR any(team IN current.teams
                     WHERE NOT any(previous_team IN previous.teams
                                   WHERE previous_team.constructor_id = team.constructor_id))
          )
          AND (
              $constructor IS NULL
              OR (
                  any(team IN current.teams
                      WHERE toString(team.constructor_id) = toString($constructor)
                         OR toLower(team.constructor_name) = toLower(toString($constructor)))
                  AND NOT any(team IN previous.teams
                      WHERE toString(team.constructor_id) = toString($constructor)
                         OR toLower(team.constructor_name) = toLower(toString($constructor)))
              )
          )
          AND (
              $from_constructor IS NULL
              OR any(team IN previous.teams
                     WHERE toString(team.constructor_id) = toString($from_constructor)
                        OR toLower(team.constructor_name) = toLower(toString($from_constructor)))
          )

        RETURN
            d.forename + ' ' + d.surname AS driver,
            [team IN previous.teams | team.constructor_name] AS previous_teams,
            [team IN current.teams | team.constructor_name] AS current_teams,
            previous.year AS previous_year,
            current.year AS current_year

        ORDER BY current_year, driver
        LIMIT 100
    """,

    # ============================================================
    # INTENT 9 : podium_prediction
    # ============================================================
    # ML prediction — no Cypher template belongs here.
    #
    # Question 1: Predict podium probabilities for an upcoming race.
    # Inputs: race or upcoming-race context
    # Action: saved podium model + pre-race feature preparation
    #
    # Question 2: Predict one driver's podium probability.
    # Inputs: driver, race, year
    # Action: saved podium model + pre-race feature preparation
    #
    # Question 3: Rank the top three drivers by predicted probability.
    # Inputs: race, year
    # Action: run model for eligible drivers and rank probabilities
    #
    # Question 4: Compare two drivers' podium probabilities.
    # Inputs: driver1, driver2, race, year
    # Action: run model for both drivers and compare probabilities
    #
    # Uses the saved Milestone 1 model. Do not retrain it or change the graph schema.
    # ============================================================

    # ============================================================
    # INTENT 10 : out_of_scope
    # ============================================================
    # No Cypher template and no prediction action.
    #
    # Question 1: Unrelated sports or non-F1 questions.
    # Inputs: None
    # Action: return a polite out-of-scope response
    #
    # Question 2: Unrelated real-world information, such as weather.
    # Inputs: None
    # Action: return a polite out-of-scope response
    #
    # Question 3: Unrelated product recommendations.
    # Inputs: None
    # Action: return a polite out-of-scope response
    #
    # Question 4: Unrelated general-knowledge questions.
    # Inputs: None
    # Action: return a polite out-of-scope response
    # ============================================================
}


# ============================================================
# INTENT -> CYPHER TEMPLATE MAPPING
#
# This documents the routing targets for the graph-based intents.
# podium_prediction and out_of_scope are intentionally absent from
# QUERIES because they do not use Neo4j retrieval.
# ============================================================

INTENT_QUERY_MAP = {
    "driver_performance": [
        "driver_season_statistics",
        "driver_career_statistics",
        "driver_career_progression",
    ],
    "driver_circuit_performance": [
        "driver_circuit_record",
    ],
    "constructor_performance": [
        "constructor_season_standings",
        "constructor_season_progression",
        "constructor_reliability",
    ],
    "teammate_head_to_head": [
        "teammate_head_to_head",
        "head_to_head_season",
        "head_to_head_career",
    ],
    "race_results": [
        "race_winner",
        "driver_race_result",
        "constructor_race_comparison",
        "race_circuit_details",
    ],
    "qualifying_performance": [
        "qualifying_vs_race",
        "fastest_lap_details",
    ],
    "pit_stop_analysis": [
        "pit_stop_analysis",
    ],
    "team_changes": [
        "driver_team_changes",
    ],
    "podium_prediction": [],
    "out_of_scope": [],
}


# ============================================================
# QUERY SELECTION AND RETRIEVAL
# ============================================================

from collections.abc import Mapping


# Every graph intent maps only to templates that exist in QUERIES.
# podium_prediction and out_of_scope are special paths and intentionally
# have no Cypher templates.
for _intent_name, _template_names in INTENT_QUERY_MAP.items():
    _missing_templates = [name for name in _template_names if name not in QUERIES]
    if _missing_templates:
        raise RuntimeError(
            f"INTENT_QUERY_MAP[{_intent_name!r}] references missing templates: "
            f"{_missing_templates}"
        )


# Cypher parameter contract for each template. Optional parameters are still
# passed explicitly as None because Neo4j raises an error for an undefined
# parameter even when the query checks `$parameter IS NULL`.
QUERY_PARAMETER_NAMES = {
    "driver_season_statistics": ("driver", "year"),
    "driver_career_statistics": ("driver",),
    "driver_career_progression": ("driver", "start_year", "end_year"),
    "driver_circuit_record": (
        "driver_names", "circuit", "year", "start_year", "end_year"
    ),
    "constructor_season_standings": ("constructor", "year"),
    "constructor_season_progression": ("constructor", "start_year", "end_year"),
    "constructor_reliability": ("constructor", "start_year", "end_year"),
    "teammate_head_to_head": (
        "driver1", "driver2", "constructor", "start_year", "end_year"
    ),
    "head_to_head_season": ("driver1", "driver2", "constructor", "year"),
    "head_to_head_career": (
        "driver1", "driver2", "constructor", "start_year", "end_year"
    ),
    "driver_race_result": ("driver", "race", "year"),
    "race_winner": ("race", "year"),
    "constructor_race_comparison": (
        "constructor1", "constructor2", "race", "year"
    ),
    "race_circuit_details": ("race", "year"),
    "qualifying_vs_race": ("driver", "race", "year"),
    "fastest_lap_details": ("race", "year"),
    "pit_stop_analysis": ("driver", "race", "year"),
    "driver_team_changes": (
        "start_year", "end_year", "driver", "constructor", "from_constructor"
    ),
}


QUERY_REQUIRED_PARAMETERS = {
    "driver_season_statistics": ("driver", "year"),
    "driver_career_statistics": ("driver",),
    "driver_career_progression": ("driver", "start_year", "end_year"),
    "driver_circuit_record": ("driver_names", "circuit"),
    "constructor_season_standings": ("constructor", "year"),
    "constructor_season_progression": ("constructor", "start_year", "end_year"),
    "constructor_reliability": ("constructor", "start_year", "end_year"),
    "teammate_head_to_head": ("driver1", "driver2", "constructor"),
    "head_to_head_season": ("driver1", "driver2", "constructor", "year"),
    "head_to_head_career": (
        "driver1", "driver2", "constructor", "start_year", "end_year"
    ),
    "driver_race_result": ("driver", "race", "year"),
    "race_winner": ("race", "year"),
    "constructor_race_comparison": (
        "constructor1", "constructor2", "race", "year"
    ),
    "race_circuit_details": ("race", "year"),
    "qualifying_vs_race": ("driver", "race", "year"),
    "fastest_lap_details": ("race", "year"),
    "pit_stop_analysis": ("driver", "race", "year"),
    "driver_team_changes": (),
}


class QuerySelectionError(ValueError):
    """Raised when the intent/entities do not identify one supported template."""


def _has_value(entities: Mapping, key: str) -> bool:
    value = entities.get(key)
    return value is not None and value != "" and value != []


def _require_entities(entities: Mapping, *keys: str) -> None:
    missing = [key for key in keys if not _has_value(entities, key)]
    if missing:
        raise QuerySelectionError(
            "Missing required extracted field(s): " + ", ".join(missing)
        )


def _normalise_metric(value) -> str | None:
    if value is None:
        return None
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _normalise_entities(entities: Mapping) -> dict:
    """Adapt Member 1's `to_slots()` output to the query parameter names.

    Member 1 emits `year_range` as {"start": ..., "end": ...}; the Cypher
    templates use `start_year` and `end_year`. Explicit fields take priority.
    """
    normalised = dict(entities)

    # Accept either flattened slots or the entity lists returned by the NLU.
    drivers = normalised.get("drivers")
    if isinstance(drivers, (list, tuple)):
        driver_ids = [item.get("id") if isinstance(item, Mapping) else item for item in drivers]
        driver_ids = [value for value in driver_ids if value is not None]
        if driver_ids and normalised.get("driver") is None:
            normalised["driver"] = driver_ids[0]
        if len(driver_ids) > 1 and normalised.get("driver2") is None:
            normalised["driver2"] = driver_ids[1]

    # Member 1's current to_slots() names the first driver `driver`, while the
    # head-to-head queries use the clearer `driver1` / `driver2` parameter names.
    if normalised.get("driver1") is None and normalised.get("driver") is not None and normalised.get("driver2") is not None:
        normalised["driver1"] = normalised["driver"]

    circuits = normalised.get("circuits")
    if isinstance(circuits, (list, tuple)) and normalised.get("circuit") is None and circuits:
        first_circuit = circuits[0]
        normalised["circuit"] = (
            first_circuit.get("id") if isinstance(first_circuit, Mapping) else first_circuit
        )

    constructors = normalised.get("constructors")
    if isinstance(constructors, (list, tuple)):
        constructor_ids = [
            item.get("id") if isinstance(item, Mapping) else item
            for item in constructors
        ]
        constructor_ids = [value for value in constructor_ids if value is not None]
        if constructor_ids and normalised.get("constructor") is None:
            normalised["constructor"] = constructor_ids[0]
        if constructor_ids and normalised.get("constructor1") is None:
            normalised["constructor1"] = constructor_ids[0]
        if len(constructor_ids) > 1 and normalised.get("constructor2") is None:
            normalised["constructor2"] = constructor_ids[1]

    # Also accept the nested race object returned by extract_entities(), not
    # only the flattened slots returned by to_slots().
    race_entity = normalised.get("race")
    if isinstance(race_entity, Mapping):
        if race_entity.get("raceId") is not None:
            normalised["race"] = race_entity["raceId"]
        elif race_entity.get("gp") or race_entity.get("name"):
            normalised["race"] = race_entity.get("gp") or race_entity.get("name")
        if not normalised.get("race_name"):
            normalised["race_name"] = race_entity.get("gp") or race_entity.get("name")
        if normalised.get("year") is None and race_entity.get("year") is not None:
            normalised["year"] = race_entity["year"]

    year_range = normalised.get("year_range")
    if isinstance(year_range, Mapping):
        if normalised.get("start_year") is None:
            normalised["start_year"] = year_range.get("start")
        if normalised.get("end_year") is None:
            normalised["end_year"] = year_range.get("end")
    elif isinstance(year_range, (list, tuple)) and len(year_range) == 2:
        normalised.setdefault("start_year", year_range[0])
        normalised.setdefault("end_year", year_range[1])
    return normalised


def select_query(intent, entities):
    """Select a Cypher template using the broad intent and extracted entities.

    `metric` is required to distinguish constructor progression from reliability.
    `question_type` is required to distinguish race winner from circuit details
    when neither a driver nor two constructors identify the race-results query.
    Special intents return None because they do not use Cypher.
    """
    if not isinstance(entities, Mapping):
        raise TypeError("Entities must be provided as a mapping/dictionary.")
    entities = _normalise_entities(entities)

    if intent in ("podium_prediction", "out_of_scope"):
        return None

    if intent not in INTENT_QUERY_MAP:
        raise ValueError(f"Unknown intent: {intent}")

    if intent == "driver_performance":
        _require_entities(entities, "driver")
        has_start = _has_value(entities, "start_year")
        has_end = _has_value(entities, "end_year")
        if has_start != has_end:
            raise QuerySelectionError(
                "Both start_year and end_year are required for driver career progression."
            )
        if has_start:
            return "driver_career_progression"
        if _has_value(entities, "year"):
            return "driver_season_statistics"
        return "driver_career_statistics"

    if intent == "driver_circuit_performance":
        _require_entities(entities, "circuit")
        if not _has_value(entities, "driver_names"):
            names = []
            if _has_value(entities, "driver"):
                names.append(entities["driver"])
            if _has_value(entities, "driver2"):
                names.append(entities["driver2"])
            if names:
                # _prepare_query_parameters converts this to the query's expected list.
                return "driver_circuit_record"
            raise QuerySelectionError(
                "driver_circuit_record requires driver_names, or driver plus optional driver2."
            )
        return "driver_circuit_record"

    if intent == "constructor_performance":
        _require_entities(entities, "constructor")
        if _has_value(entities, "year"):
            return "constructor_season_standings"

        _require_entities(entities, "start_year", "end_year")
        metric = _normalise_metric(entities.get("metric"))
        if metric in ("progression", "season_progression", "points", "yearly_performance"):
            return "constructor_season_progression"
        if metric in ("reliability", "finish_rate", "reliability_percentage"):
            return "constructor_reliability"
        raise QuerySelectionError(
            "Constructor questions over a year range need the extracted field `metric`: "
            "use 'progression' for yearly points/wins/podiums or 'reliability' for finish rate."
        )

    if intent == "teammate_head_to_head":
        _require_entities(entities, "driver1", "driver2", "constructor")
        has_start = _has_value(entities, "start_year")
        has_end = _has_value(entities, "end_year")
        if has_start != has_end:
            raise QuerySelectionError(
                "Both start_year and end_year are required for a teammate period comparison."
            )
        if _has_value(entities, "year"):
            return "head_to_head_season"
        if has_start:
            return "head_to_head_career"
        return "teammate_head_to_head"

    if intent == "race_results":
        _require_entities(entities, "race", "year")
        if _has_value(entities, "driver"):
            return "driver_race_result"
        if _has_value(entities, "constructor1") and _has_value(entities, "constructor2"):
            return "constructor_race_comparison"

        question_type = _normalise_metric(entities.get("question_type"))
        if question_type in ("winner", "race_winner"):
            return "race_winner"
        if question_type in ("circuit", "circuit_details", "race_circuit_details"):
            return "race_circuit_details"
        raise QuerySelectionError(
            "For race_results with only race and year, Member 1 must also provide "
            "`question_type` ('winner' or 'circuit_details') to distinguish the race winner "
            "from the circuit/location question."
        )

    if intent == "qualifying_performance":
        _require_entities(entities, "race", "year")
        if _has_value(entities, "driver"):
            return "qualifying_vs_race"
        return "fastest_lap_details"

    if intent == "pit_stop_analysis":
        _require_entities(entities, "driver", "race", "year")
        return "pit_stop_analysis"

    if intent == "team_changes":
        has_start = _has_value(entities, "start_year")
        has_end = _has_value(entities, "end_year")
        if has_start != has_end:
            raise QuerySelectionError(
                "Provide both start_year and end_year, or omit both for a driver's full history."
            )
        if not (has_start or has_end or _has_value(entities, "driver")
                or _has_value(entities, "constructor") or _has_value(entities, "from_constructor")):
            raise QuerySelectionError(
                "team_changes requires a driver, constructor, source constructor, or year range."
            )
        return "driver_team_changes"

    # All current intent names are handled above. This guards against a new
    # graph intent being added to the map without a corresponding selector.
    raise QuerySelectionError(f"No query-selection rule is defined for intent: {intent}")


def _prepare_query_parameters(query_name: str, entities: Mapping) -> dict:
    """Build exactly the parameter set referenced by the selected Cypher query."""
    params = dict(entities)

    if query_name == "driver_circuit_record":
        names = params.get("driver_names")
        if not names:
            names = []
            if _has_value(params, "driver"):
                names.append(params["driver"])
            if _has_value(params, "driver2"):
                names.append(params["driver2"])
        elif isinstance(names, str):
            names = [names]
        else:
            names = list(names)

        if not 1 <= len(names) <= 2:
            raise QuerySelectionError(
                "driver_circuit_record accepts one or two driver names in `driver_names`."
            )
        params["driver_names"] = names

    # Team-change query parameters are optional in Cypher, but must be supplied
    # explicitly to Neo4j because the query references all five parameter names.
    optional_defaults = {
        "driver_circuit_record": ("year", "start_year", "end_year"),
        "teammate_head_to_head": ("start_year", "end_year"),
        "driver_team_changes": (
            "start_year", "end_year", "driver", "constructor", "from_constructor"
        ),
    }
    for key in optional_defaults.get(query_name, ()):
        params.setdefault(key, None)

    required = QUERY_REQUIRED_PARAMETERS[query_name]
    _require_entities(params, *required)

    # Do not leak classifier-only fields (e.g. metric/question_type) into the
    # Neo4j parameter dictionary. Pass only the names used by this template.
    return {
        key: params.get(key)
        for key in QUERY_PARAMETER_NAMES[query_name]
    }


def _prediction_response(entities: Mapping) -> dict:
    """Run the existing saved-model service for supported prediction requests."""
    # prediction_service.build_features_for_driver_race expects a readable
    # Grand Prix name, while Member 1's current `to_slots()` stores raceId.
    race = entities.get("race_name") or entities.get("race")
    year = entities.get("year")
    if not _has_value(entities, "year") or not _has_value(entities, "race_name") and not _has_value(entities, "race"):
        missing = []
        if not _has_value(entities, "race_name") and not _has_value(entities, "race"):
            missing.append("race/race_name")
        if not _has_value(entities, "year"):
            missing.append("year")
        raise QuerySelectionError("Missing required prediction field(s): " + ", ".join(missing))
    if not isinstance(race, str):
        return {
            "intent": "podium_prediction",
            "template": None,
            "query": None,
            "parameters": dict(entities),
            "results": None,
            "status": "needs_entity_mapping",
            "message": (
                "The prediction service requires the Grand Prix name, but Member 1's "
                "current to_slots() supplies only raceId. Pass `race_name` (for example, "
                "from the extracted race's `gp` field) alongside the race ID."
            ),
        }

    driver1 = entities.get("driver1")
    driver2 = entities.get("driver2")
    driver = entities.get("driver")

    if driver1 and driver2:
        from .prediction_service import predict_from_driver_race
        prediction1 = predict_from_driver_race(driver1, race, int(year))
        prediction2 = predict_from_driver_race(driver2, race, int(year))
        return {
            "intent": "podium_prediction",
            "template": None,
            "query": None,
            "parameters": dict(entities),
            "results": {
                "driver1": prediction1,
                "driver2": prediction2,
            },
            "status": "success",
            "message": "Predictions generated for both drivers.",
        }

    if driver:
        from .prediction_service import predict_from_driver_race
        prediction = predict_from_driver_race(driver, race, int(year))
        return {
            "intent": "podium_prediction",
            "template": None,
            "query": None,
            "parameters": dict(entities),
            "results": prediction,
            "status": "success",
            "message": "Podium prediction generated.",
        }

    return {
        "intent": "podium_prediction",
        "template": None,
        "query": None,
        "parameters": dict(entities),
        "results": None,
        "status": "unsupported",
        "message": (
            "The current prediction_service supports one specified driver and race, "
            "or two specified drivers for comparison. It does not yet support predicting "
            "the full upcoming-race grid or ranking the top three drivers automatically."
        ),
    }


def retrieve(intent, entities):
    """Select and execute the right retrieval action for a broad intent.

    Graph intents execute one parameterized Cypher template. `podium_prediction`
    delegates to the saved Milestone 1 model through prediction_service. `out_of_scope`
    returns without calling Neo4j or the prediction model.
    """
    if not isinstance(entities, Mapping):
        raise TypeError("Entities must be provided as a mapping/dictionary.")
    entities = _normalise_entities(entities)

    if intent == "out_of_scope":
        return {
            "intent": intent,
            "template": None,
            "query": None,
            "parameters": dict(entities),
            "results": None,
            "status": "out_of_scope",
            "message": "This question is outside the supported F1 graph and prediction scope.",
        }

    if intent == "podium_prediction":
        try:
            return _prediction_response(entities)
        except QuerySelectionError as error:
            return {
                "intent": intent,
                "template": None,
                "query": None,
                "parameters": dict(entities),
                "results": None,
                "status": "needs_clarification",
                "message": str(error),
            }

    try:
        query_name = select_query(intent, entities)
        if query_name is None:
            raise QuerySelectionError(f"No Cypher query applies to intent: {intent}")
        query = QUERIES[query_name]
        parameters = _prepare_query_parameters(query_name, entities)
    except QuerySelectionError as error:
        return {
            "intent": intent,
            "template": None,
            "query": None,
            "parameters": dict(entities),
            "results": None,
            "status": "needs_clarification",
            "message": str(error),
        }

    results = execute_query(query, parameters)

    return {
        "intent": intent,
        "template": query_name,
        "query": query,
        "parameters": parameters,
        "results": results,
        "status": "success" if results else "no_data",
        "message": (
            "Data retrieved successfully."
            if results
            else "The graph contains no matching data."
        ),
    }
