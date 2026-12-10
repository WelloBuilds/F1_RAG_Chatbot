
from __future__ import annotations

import os
from contextlib import contextmanager

from neo4j import GraphDatabase


class Neo4jGraphClient:
    """
    Read-only connection helper for the Milestone 2 KG.

    Milestone 3 should connect to the graph that Create_kg.py built once.
    It should NOT rebuild the graph on every Streamlit request.
    """

    def __init__(
        self,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ):
        self.uri = uri or os.getenv("NEO4J_URI")
        self.username = username or os.getenv("NEO4J_USERNAME")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self.database = database or os.getenv("NEO4J_DATABASE") or None

        if not self.uri or not self.username or not self.password:
            raise ValueError(
                "Neo4j connection is incomplete. Set NEO4J_URI, "
                "NEO4J_USERNAME and NEO4J_PASSWORD."
            )

        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.username, self.password),
        )
        self.driver.verify_connectivity()

    def close(self):
        self.driver.close()

    @contextmanager
    def session(self):
        kwargs = {"database": self.database} if self.database else {}
        with self.driver.session(**kwargs) as session:
            yield session

    def run(self, cypher: str, parameters: dict | None = None) -> list[dict]:
        with self.session() as session:
            result = session.run(cypher, **(parameters or {}))
            return [record.data() for record in result]

    def health_check(self) -> dict:
        with self.session() as session:
            nodes = session.run(
                "MATCH (n) RETURN count(n) AS c"
            ).single()["c"]

            rels = session.run(
                "MATCH ()-[r]->() RETURN count(r) AS c"
            ).single()["c"]

        return {
            "nodes": int(nodes),
            "relationships": int(rels),
            "expected_nodes": 51113,
            "expected_relationships": 163510,
            "matches_milestone2": (
                int(nodes) == 51113
                and int(rels) == 163510
            ),
        }

    def actual_finish(
        self,
        *,
        race_id: int,
        driver_id: int,
    ) -> dict | None:
        rows = self.run(
            """
MATCH (res:Result)-[:FOR_RACE]->(race:Race {raceId: $race_id})
MATCH (res)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
RETURN race.raceId AS raceId,
       race.name AS Race,
       race.date AS Race_Date,
       d.driverId AS driverId,
       d.forename + ' ' + d.surname AS Driver,
       res.position AS Position,
       res.positionOrder AS PositionOrder
ORDER BY res.resultId
LIMIT 1
""".strip(),
            {
                "race_id": int(race_id),
                "driver_id": int(driver_id),
            },
        )

        return rows[0] if rows else None

    def pre_race_driver_summary(
        self,
        *,
        driver_id: int,
        before_date: str,
        limit: int = 10,
    ) -> list[dict]:
        """
        Example support facts for prediction explanations.
        Strictly excludes the scored race and every later race.
        """
        return self.run(
            """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
MATCH (res)-[:FOR_RACE]->(race:Race)
WHERE race.date < date($before_date)
RETURN race.date AS Date,
       race.name AS Race,
       res.grid AS Grid,
       res.positionOrder AS Finish_Order,
       CASE WHEN res.positionOrder <= 3 THEN true ELSE false END AS Podium
ORDER BY race.date DESC, race.round DESC
LIMIT $limit
""".strip(),
            {
                "driver_id": int(driver_id),
                "before_date": str(before_date),
                "limit": int(limit),
            },
        )

    def driver_info(self, driver_id: int) -> dict | None:
        rows = self.run(
            """
MATCH (d:Driver {driverId:$driver_id})
RETURN d.driverId AS driverId,
       d.forename + ' ' + d.surname AS Driver
""".strip(),
            {"driver_id": int(driver_id)},
        )
        return rows[0] if rows else None

    def race_info(self, race_id: int) -> dict | None:
        rows = self.run(
            """
MATCH (race:Race {raceId:$race_id})-[:AT_CIRCUIT]->(c:Circuit)
RETURN race.raceId AS raceId,
       race.name AS Race,
       race.year AS Season,
       race.date AS Race_Date,
       c.circuitId AS circuitId,
       c.circuit_name AS Circuit
""".strip(),
            {"race_id": int(race_id)},
        )
        return rows[0] if rows else None
