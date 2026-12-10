from __future__ import annotations
import re
from integration.contracts import RetrievalResult


def _years(entities):
    p = {}
    where = []
    if entities.get("year") is not None:
        p["year"] = int(entities["year"])
        where.append("race.year = $year")
    elif entities.get("year_range"):
        r = entities["year_range"]
        p["year_start"], p["year_end"] = int(r["start"]), int(r["end"])
        where.append("race.year >= $year_start AND race.year <= $year_end")
    return p, where


def _result(template, cypher, params, rows, scope="", **extra):
    return RetrievalResult(template=template, cypher=cypher.strip(), parameters=params, rows=rows, scope_note=scope, **extra)


class GraphRetrievalService:
    """
    Integration-compatible parameterized Cypher library over the unchanged M2 schema.

    This is deliberately isolated behind one class so Member 2's final retrieval module
    can replace it without touching Member 1, Member 3, Member 4, or the Streamlit UI.
    """

    def __init__(self, graph):
        self.graph = graph

    def retrieve(self, *, intent: str, entities: dict, question: str) -> RetrievalResult:
        fn = getattr(self, f"_{intent}", None)
        if fn is None:
            return _result(
                "unsupported_intent", "", {}, [],
                answerable=False,
                refusal_reason=f"No graph template is registered for intent {intent}.",
            )
        return fn(entities, question)

    # ---------------------------------------------------------------------------------- driver performance
    def _driver_performance(self, e, q):
        if e.get("driver") is None:
            return _result("driver_performance_missing_driver", "", {}, [])
        t = q.lower()
        params = {"driver": int(e["driver"])}
        yp, yw = _years(e); params.update(yp)
        where = ["d.driverId = $driver"] + yw
        wc = "WHERE " + " AND ".join(where)

        if re.search(r"\b(avg|average|mean).*\b(finish|position)|\bfinishing position\b", t):
            cypher = f"""
MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_RACE]->(race:Race)
{wc}
RETURN d.forename + ' ' + d.surname AS Driver,
       count(DISTINCT race) AS Entries,
       avg(r.positionOrder) AS Avg_Finish
"""
            rows = self.graph.run(cypher, params)
            return _result("driver_avg_finish", cypher, params, rows)

        if re.search(r"\b(dnf|dnfs|retire|retirement|retirements)\b", t):
            cypher = f"""
MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_RACE]->(race:Race)
MATCH (r)-[:HAS_STATUS]->(s:Status)
{wc}
WITH d, count(r) AS Entries,
     sum(CASE WHEN NOT (s.status = 'Finished' OR s.status STARTS WITH '+') THEN 1 ELSE 0 END) AS Non_Classified
RETURN d.forename + ' ' + d.surname AS Driver, Entries, Non_Classified
"""
            rows = self.graph.run(cypher, params)
            return _result("driver_non_classified", cypher, params, rows)

        if "podium" in t or "top three" in t or "top 3" in t:
            cypher = f"""
MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_RACE]->(race:Race)
{wc}
RETURN d.forename + ' ' + d.surname AS Driver,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS Podiums,
       count(r) AS Entries
"""
            rows = self.graph.run(cypher, params)
            return _result("driver_podiums", cypher, params, rows)

        if re.search(r"\b(start|starts|started|races started)\b", t):
            cypher = f"""
MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_RACE]->(race:Race)
MATCH (r)-[:HAS_STATUS]->(s:Status)
{wc} AND NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
RETURN d.forename + ' ' + d.surname AS Driver,
       count(DISTINCT race) AS Starts
"""
            rows = self.graph.run(cypher, params)
            return _result("driver_starts", cypher, params, rows)

        if re.search(r"\b(win|wins|victories|victory)\b", t) and "point" not in t:
            cypher = f"""
MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_RACE]->(race:Race)
{wc}
RETURN d.forename + ' ' + d.surname AS Driver,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins
"""
            rows = self.graph.run(cypher, params)
            return _result("driver_wins", cypher, params, rows)

        cypher = f"""
MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_RACE]->(race:Race)
{wc}
RETURN d.forename + ' ' + d.surname AS Driver,
       sum(r.points) AS Points
"""
        rows = self.graph.run(cypher, params)
        return _result("driver_points", cypher, params, rows, "Grand Prix result points only; sprint-result points are excluded.")

    # ---------------------------------------------------------------------------------- driver at circuit
    def _driver_circuit_record(self, e, q):
        if e.get("driver") is None or e.get("circuit") is None:
            return _result("driver_circuit_missing", "", {}, [])
        params = {"driver": int(e["driver"]), "circuit": int(e["circuit"])}
        yp, yw = _years(e); params.update(yp)
        where = ["d.driverId = $driver", "c.circuitId = $circuit"] + yw
        wc = "WHERE " + " AND ".join(where)
        cypher = f"""
MATCH (r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
{wc}
RETURN d.forename + ' ' + d.surname AS Driver,
       c.circuit_name AS Circuit,
       count(DISTINCT race) AS Starts,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS Podiums,
       avg(r.positionOrder) AS Avg_Finish
"""
        rows = self.graph.run(cypher, params)
        return _result("driver_circuit_record", cypher, params, rows)

    # ---------------------------------------------------------------------------------- constructor
    def _constructor_performance(self, e, q):
        if e.get("constructor") is None:
            return _result("constructor_missing", "", {}, [])
        t = q.lower()
        params = {"constructor": int(e["constructor"])}
        yp, yw = _years(e); params.update(yp)
        where = ["c.constructorId = $constructor"] + yw
        wc = "WHERE " + " AND ".join(where)

        if re.search(r"\b(reliab|classified|dnf|retire|failure|fail to finish)", t):
            cypher = f"""
MATCH (r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:FOR_RACE]->(race:Race)
MATCH (r)-[:HAS_STATUS]->(s:Status)
{wc}
WITH c, count(r) AS Entries,
     sum(CASE WHEN s.status = 'Finished' OR s.status STARTS WITH '+' THEN 1 ELSE 0 END) AS Classified
RETURN c.constructor_name AS Constructor,
       Entries,
       Classified,
       CASE WHEN Entries = 0 THEN 0.0 ELSE toFloat(Classified) / Entries END AS Reliability,
       CASE WHEN Entries = 0 THEN 0.0 ELSE 1.0 - toFloat(Classified) / Entries END AS Non_Classified_Rate
"""
            rows = self.graph.run(cypher, params)
            return _result("constructor_reliability", cypher, params, rows)

        if re.search(r"\b(win|wins|victories|victory)\b", t) and "point" not in t:
            cypher = f"""
MATCH (r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:FOR_RACE]->(race:Race)
{wc}
RETURN c.constructor_name AS Constructor,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins
"""
            rows = self.graph.run(cypher, params)
            return _result("constructor_wins", cypher, params, rows)

        cypher = f"""
MATCH (r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:FOR_RACE]->(race:Race)
{wc}
RETURN c.constructor_name AS Constructor,
       sum(r.points) AS Points
"""
        rows = self.graph.run(cypher, params)
        return _result("constructor_points", cypher, params, rows, "Grand Prix result points only; sprint-result points are excluded.")

    # ---------------------------------------------------------------------------------- H2H
    def _head_to_head(self, e, q):
        if e.get("driver") is None or e.get("driver2") is None:
            return _result("head_to_head_missing", "", {}, [])
        params = {"driver": int(e["driver"]), "driver2": int(e["driver2"])}
        if "qualif" in q.lower() or "outqualif" in q.lower():
            cypher = """
MATCH (a:Driver {driverId:$driver})<-[:BY_DRIVER]-(qa:Qualifying)-[:FOR_RACE]->(race:Race)
MATCH (qa)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (b:Driver {driverId:$driver2})<-[:BY_DRIVER]-(qb:Qualifying)-[:FOR_RACE]->(race)
MATCH (qb)-[:FOR_CONSTRUCTOR]->(c)
WITH a,b,c,race,min(qa.position) AS pa,min(qb.position) AS pb
RETURN a.forename + ' ' + a.surname AS Driver_A,
       b.forename + ' ' + b.surname AS Driver_B,
       c.constructor_name AS Constructor,
       count(DISTINCT race) AS Shared_Qualifying_Sessions,
       sum(CASE WHEN pa < pb THEN 1 ELSE 0 END) AS Driver_A_Ahead,
       sum(CASE WHEN pb < pa THEN 1 ELSE 0 END) AS Driver_B_Ahead
ORDER BY Shared_Qualifying_Sessions DESC, Constructor ASC
LIMIT 20
"""
            rows = self.graph.run(cypher, params)
            return _result("head_to_head_qualifying", cypher, params, rows)

        extra = ""
        if e.get("constructor") is not None:
            params["constructor"] = int(e["constructor"])
            extra = "WHERE c.constructorId = $constructor"
        cypher = f"""
MATCH (a:Driver {{driverId:$driver}})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race)
MATCH (ra)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (b:Driver {{driverId:$driver2}})<-[:BY_DRIVER]-(rb:Result)-[:FOR_RACE]->(race)
MATCH (rb)-[:FOR_CONSTRUCTOR]->(c)
{extra}
WITH a,b,c,race,min(ra.positionOrder) AS pa,min(rb.positionOrder) AS pb
RETURN a.forename + ' ' + a.surname AS Driver_A,
       b.forename + ' ' + b.surname AS Driver_B,
       c.constructor_name AS Constructor,
       count(DISTINCT race) AS Shared_Races,
       sum(CASE WHEN pa < pb THEN 1 ELSE 0 END) AS Driver_A_Ahead,
       sum(CASE WHEN pb < pa THEN 1 ELSE 0 END) AS Driver_B_Ahead
ORDER BY Shared_Races DESC, Constructor ASC
LIMIT 20
"""
        rows = self.graph.run(cypher, params)
        return _result("head_to_head_teammates", cypher, params, rows)

    # ---------------------------------------------------------------------------------- race / circuit
    def _race_circuit_facts(self, e, q):
        t = q.lower()
        if e.get("race") is not None:
            params = {"race": int(e["race"])}
            if re.search(r"\b(podium|top three|top 3)\b", t):
                cypher = """
MATCH (r:Result)-[:FOR_RACE]->(race:Race {raceId:$race})
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WHERE r.positionOrder <= 3
RETURN race.name AS Race, race.year AS Season, r.positionOrder AS Position,
       d.forename + ' ' + d.surname AS Driver
ORDER BY Position ASC
LIMIT 3
"""
                rows = self.graph.run(cypher, params)
                return _result("race_podium", cypher, params, rows)
            if re.search(r"\b(won|winner|win)\b", t):
                cypher = """
MATCH (r:Result)-[:FOR_RACE]->(race:Race {raceId:$race})
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WHERE r.position = 1
RETURN race.name AS Race, race.year AS Season,
       d.forename + ' ' + d.surname AS Driver
LIMIT 1
"""
                rows = self.graph.run(cypher, params)
                return _result("race_winner", cypher, params, rows)
            cypher = """
MATCH (race:Race {raceId:$race})-[:AT_CIRCUIT]->(c:Circuit)
RETURN race.name AS Race, race.year AS Season, c.circuit_name AS Circuit,
       c.circuit_loc AS Location, c.circuit_country AS Country
"""
            rows = self.graph.run(cypher, params)
            return _result("race_circuit", cypher, params, rows)

        if e.get("circuit") is not None:
            params = {"circuit": int(e["circuit"])}
            if re.search(r"\bwhich (races|grands prix)|\blist (the )?(races|grands prix)", t):
                cypher = """
MATCH (race:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId:$circuit})
RETURN c.circuit_name AS Circuit, race.year AS Season, race.name AS Race
ORDER BY Season ASC, race.round ASC
LIMIT 100
"""
                rows = self.graph.run(cypher, params)
                return _result("circuit_races", cypher, params, rows)
            cypher = """
MATCH (c:Circuit {circuitId:$circuit})
OPTIONAL MATCH (race:Race)-[:AT_CIRCUIT]->(c)
RETURN c.circuit_name AS Circuit, c.circuit_loc AS Location,
       c.circuit_country AS Country, count(race) AS Races
"""
            rows = self.graph.run(cypher, params)
            return _result("circuit_location_history", cypher, params, rows)
        return _result("race_circuit_missing", "", {}, [])

    # ---------------------------------------------------------------------------------- qualifying/grid
    def _qualifying_grid(self, e, q):
        t = q.lower()
        if re.search(r"\b(gained|made up|climb|lost).*\b(place|position)|\bfrom the grid\b", t):
            if e.get("race") is None:
                return _result("grid_gain_missing_race", "", {}, [])
            params = {"race": int(e["race"])}
            asc = bool(re.search(r"\b(lost|dropped|fell)\b", t))
            order = "Places_Gained ASC" if asc else "Places_Gained DESC"
            cypher = f"""
MATCH (r:Result)-[:FOR_RACE]->(race:Race {{raceId:$race}})
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0
WITH race,r,d,(r.grid-r.positionOrder) AS Places_Gained
RETURN race.name AS Race, race.year AS Season,
       d.forename + ' ' + d.surname AS Driver,
       r.grid AS Grid, r.positionOrder AS Finish, Places_Gained
ORDER BY {order}, Finish ASC
LIMIT 10
"""
            rows = self.graph.run(cypher, params)
            return _result("grid_gain", cypher, params, rows)

        if "q3" in t:
            if e.get("driver") is None:
                return _result("q3_missing_driver", "", {}, [])
            params = {"driver": int(e["driver"])}
            yp, yw = _years(e); params.update(yp)
            where = ["d.driverId = $driver", "q.q3 IS NOT NULL"] + yw
            wc = "WHERE " + " AND ".join(where)
            cypher = f"""
MATCH (q:Qualifying)-[:BY_DRIVER]->(d:Driver)
MATCH (q)-[:FOR_RACE]->(race:Race)
{wc}
RETURN d.forename + ' ' + d.surname AS Driver,
       count(q) AS Q3_Appearances
"""
            rows = self.graph.run(cypher, params)
            return _result("q3_appearances", cypher, params, rows)

        if "pole" in t:
            if e.get("race") is not None:
                params = {"race": int(e["race"])}
                cypher = """
MATCH (q:Qualifying)-[:FOR_RACE]->(race:Race {raceId:$race})
MATCH (q)-[:BY_DRIVER]->(d:Driver)
WHERE q.position = 1
RETURN race.name AS Race, race.year AS Season,
       d.forename + ' ' + d.surname AS Driver, q.position AS Position
LIMIT 1
"""
                rows = self.graph.run(cypher, params)
                return _result("race_pole", cypher, params, rows)
            if e.get("driver") is not None:
                params = {"driver": int(e["driver"])}
                yp, yw = _years(e); params.update(yp)
                where = ["d.driverId = $driver", "q.position = 1"] + yw
                wc = "WHERE " + " AND ".join(where)
                cypher = f"""
MATCH (q:Qualifying)-[:BY_DRIVER]->(d:Driver)
MATCH (q)-[:FOR_RACE]->(race:Race)
{wc}
RETURN d.forename + ' ' + d.surname AS Driver, count(q) AS Poles
"""
                rows = self.graph.run(cypher, params)
                return _result("driver_poles", cypher, params, rows)

        if e.get("race") is not None:
            params = {"race": int(e["race"])}
            cypher = """
MATCH (q:Qualifying)-[:FOR_RACE]->(race:Race {raceId:$race})
MATCH (q)-[:BY_DRIVER]->(d:Driver)
RETURN race.name AS Race, race.year AS Season, q.position AS Position,
       d.forename + ' ' + d.surname AS Driver, q.q1 AS Q1, q.q2 AS Q2, q.q3 AS Q3
ORDER BY Position ASC
LIMIT 20
"""
            rows = self.graph.run(cypher, params)
            return _result("qualifying_results", cypher, params, rows)
        return _result("qualifying_missing", "", {}, [])

    # ---------------------------------------------------------------------------------- pit stops
    def _pit_stops(self, e, q):
        if e.get("race") is None:
            return _result("pit_stops_missing_race", "", {}, [])
        t = q.lower(); params = {"race": int(e["race"])}
        driver_clause = ""
        if e.get("driver") is not None:
            params["driver"] = int(e["driver"])
            driver_clause = "AND d.driverId = $driver"

        if re.search(r"\b(fastest|quickest|slowest)\b", t):
            order = "DESC" if "slowest" in t else "ASC"
            if "team" in t or "constructor" in t:
                cypher = f"""
MATCH (p:PitStop)-[:FOR_RACE]->(race:Race {{raceId:$race}})
MATCH (p)-[:BY_DRIVER]->(d:Driver)
MATCH (res:Result)-[:FOR_RACE]->(race)
MATCH (res)-[:BY_DRIVER]->(d)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE true {driver_clause}
RETURN race.name AS Race, race.year AS Season,
       c.constructor_name AS Constructor,
       d.forename + ' ' + d.surname AS Driver,
       p.stop AS Stop, p.lap AS Lap, p.duration AS Duration, p.milliseconds AS Milliseconds
ORDER BY Milliseconds {order}
LIMIT 1
"""
                rows = self.graph.run(cypher, params)
                return _result("pit_stop_team_extreme", cypher, params, rows)
            cypher = f"""
MATCH (p:PitStop)-[:FOR_RACE]->(race:Race {{raceId:$race}})
MATCH (p)-[:BY_DRIVER]->(d:Driver)
WHERE true {driver_clause}
RETURN race.name AS Race, race.year AS Season,
       d.forename + ' ' + d.surname AS Driver,
       p.stop AS Stop, p.lap AS Lap, p.duration AS Duration, p.milliseconds AS Milliseconds
ORDER BY Milliseconds {order}
LIMIT 1
"""
            rows = self.graph.run(cypher, params)
            return _result("pit_stop_extreme", cypher, params, rows)

        if re.search(r"\b(mean|average|avg)\b.*\bstop", t):
            cypher = """
MATCH (p:PitStop)-[:FOR_RACE]->(race:Race {raceId:$race})
MATCH (p)-[:BY_DRIVER]->(d:Driver)
WITH race,d,count(p) AS Stops
RETURN race.name AS Race, race.year AS Season, avg(toFloat(Stops)) AS Avg_Stops
"""
            rows = self.graph.run(cypher, params)
            return _result("pit_stop_average", cypher, params, rows)

        cypher = f"""
MATCH (p:PitStop)-[:FOR_RACE]->(race:Race {{raceId:$race}})
MATCH (p)-[:BY_DRIVER]->(d:Driver)
WHERE true {driver_clause}
RETURN race.name AS Race, race.year AS Season,
       d.forename + ' ' + d.surname AS Driver, count(p) AS Stops
ORDER BY Stops DESC, Driver ASC
LIMIT 30
"""
        rows = self.graph.run(cypher, params)
        return _result("pit_stop_count", cypher, params, rows)

    # ---------------------------------------------------------------------------------- season history
    def _season_history(self, e, q):
        t = q.lower()
        if re.search(r"\b(champion|standings|leader|led the)\b", t):
            return _result(
                "standings_not_in_graph", "", {}, [],
                answerable=False,
                refusal_reason="Official standings/championship winner data is not part of the Milestone 2 graph.",
            )

        if re.search(r"\b(changed|switched|moved|move)\b.*\b(team|constructor)|\b(team|constructor).*(changed|switched|moved)", t):
            yr = e.get("year_range")
            if not yr or int(yr["start"]) == int(yr["end"]):
                return _result("team_change_missing_years", "", {}, [])
            y1, y2 = int(yr["start"]), int(yr["end"])
            params = {"y1": y1, "y2": y2}
            cypher = """
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)
WHERE race.year IN [$y1, $y2]
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, race.year AS yr, c.constructorId AS cid, count(r) AS entries
WITH d, yr, max(entries) AS best, collect({cid: cid, entries: entries}) AS candidates
UNWIND candidates AS cand
WITH d, yr, best, cand
WHERE cand.entries = best
WITH d, yr, min(cand.cid) AS main_cid
WITH d, collect({yr: yr, main_cid: main_cid}) AS seasons_list
WITH d,
     [x IN seasons_list WHERE x.yr = $y1 | x.main_cid] AS p1,
     [x IN seasons_list WHERE x.yr = $y2 | x.main_cid] AS p2
WHERE size(p1)=1 AND size(p2)=1 AND p1[0] <> p2[0]
WITH d ORDER BY d.surname, d.forename, d.driverId
RETURN count(d) AS Drivers_Changed,
       collect(d.forename + ' ' + d.surname) AS Drivers
"""
            rows = self.graph.run(cypher, params)
            return _result("team_changes", cypher, params, rows)

        params = {}; yp, yw = _years(e); params.update(yp)
        if not yw:
            return _result("season_history_missing_year", "", {}, [])
        wc = "WHERE " + " AND ".join(yw)

        if re.search(r"\b(team|teams|constructor|constructors)\b", t):
            cypher = f"""
MATCH (r:Result)-[:FOR_RACE]->(race:Race)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
{wc}
WITH DISTINCT c
RETURN count(c) AS Constructors_Count,
       collect(c.constructor_name) AS Constructors
"""
            rows = self.graph.run(cypher, params)
            return _result("season_constructors", cypher, params, rows)

        cypher = f"""
MATCH (r:Result)-[:FOR_RACE]->(race:Race)
MATCH (r)-[:BY_DRIVER]->(d:Driver)
{wc}
WITH DISTINCT d
RETURN count(d) AS Drivers_Count,
       collect(d.forename + ' ' + d.surname) AS Drivers
"""
        rows = self.graph.run(cypher, params)
        return _result("season_drivers", cypher, params, rows)
