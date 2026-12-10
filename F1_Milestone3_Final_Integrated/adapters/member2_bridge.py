from __future__ import annotations
import re
from copy import deepcopy

from integration.contracts import RetrievalResult
from adapters.graph_retrieval_service import GraphRetrievalService as CompatibilityRetrievalService
from member2 import queries as m2q


INTENT_MAP = {
    "driver_performance": "driver_performance",
    "driver_circuit_record": "driver_circuit_performance",
    "constructor_performance": "constructor_performance",
    "head_to_head": "teammate_head_to_head",
    "race_circuit_facts": "race_results",
    "qualifying_grid": "qualifying_performance",
    "pit_stops": "pit_stop_analysis",
    "season_history": "team_changes",
    "podium_prediction": "podium_prediction",
    "out_of_scope": "out_of_scope",
}


class Member2RetrievalBridge:
    """Integrate Member 2's real retrieval module with Member 1 + Member 4 contracts.

    Member 1 and Member 2 currently use different broad intent names.  This
    bridge translates those names, derives Member 2's routing-only helper
    fields from the original question, and converts Member 2's dictionary
    result into Member 4's RetrievalResult.

    A small compatibility library is retained only for milestone-required
    question patterns that Member 2's current 18 templates do not implement
    (for example race podiums, poles/Q3, circuit-only queries, and some season
    history questions).  This lets the integrated system keep full coverage
    without altering Member 2's source files.
    """

    def __init__(self, graph):
        self.graph = graph
        self.compat = CompatibilityRetrievalService(graph)
        # Member 2's uploaded queries.py imports execute_query as a module global.
        # Inject Member 4's shared Neo4j client so QA and prediction-support facts
        # use the same database connection/credentials.
        m2q.execute_query = graph.run

    @staticmethod
    def _words(question: str) -> str:
        return (question or "").lower()

    def _should_use_compat(self, intent: str, entities: dict, question: str) -> bool:
        q = self._words(question)

        if intent == "head_to_head" and entities.get("constructor") is None:
            # Member 2 requires the shared constructor explicitly; the compatibility
            # query can discover shared constructors itself.
            return True

        if intent == "race_circuit_facts":
            # Member 2 currently covers winner + race circuit details, but not
            # podium list or circuit-only race/history questions.
            if re.search(r"\b(podium|top three|top 3)\b", q):
                return True
            if entities.get("race") is None and entities.get("circuit") is not None:
                return True

        if intent == "qualifying_grid":
            # Member 2 covers one driver's qualifying-v-race result and fastest lap.
            # The brief also requires pole/Q3/grid-gain families.
            if re.search(r"\b(pole|q3|gained|gain|lost|dropped|made up|grid gain)\b", q):
                return True

        if intent == "pit_stops":
            # Member 2's pit-stop query is driver-specific. Race-level average/
            # team-extreme questions must use the compatibility templates even if
            # Member 1 happens to fuzzy-match an unrelated token as a driver name.
            if re.search(r"\b(mean|average|avg)\b.*\bstop|\bteam\b.*\b(fastest|quickest|slowest)\b|\b(fastest|quickest|slowest)\b.*\bteam\b", q):
                return True
            if not all(entities.get(k) is not None for k in ("driver", "race", "year")):
                return True

        if intent == "season_history":
            # Member 2's current season-history equivalent is specifically team changes.
            if not re.search(r"\b(change|changed|switch|switched|move|moved|join|joined|team)\b", q):
                return True

        return False

    def _member2_entities(self, original_intent: str, entities: dict, question: str) -> dict:
        e = deepcopy(entities)
        q = self._words(question)

        # Member 2 handles year_range internally, but explicit flattened fields
        # make the trace clearer and support its tests/contracts directly.
        yr = e.get("year_range")
        if isinstance(yr, dict):
            e.setdefault("start_year", yr.get("start"))
            e.setdefault("end_year", yr.get("end"))

        if original_intent == "head_to_head":
            if e.get("driver1") is None and e.get("driver") is not None:
                e["driver1"] = e["driver"]

        if original_intent == "constructor_performance" and e.get("year") is None:
            if re.search(r"\b(reliab\w*|classified|dnf|retire\w*|failure\w*|finish rate)\b", q):
                e["metric"] = "reliability"
            else:
                e["metric"] = "progression"

        if original_intent == "race_circuit_facts":
            if re.search(r"\b(winner|won|who won|victory)\b", q):
                e["question_type"] = "winner"
            elif re.search(r"\b(where|location|country|host|circuit)\b", q):
                e["question_type"] = "circuit_details"

        return e

    def _graph_payload(self, template: str, parameters: dict):
        """Optional trace-only subgraph for a few naturally graphical templates."""
        try:
            if template == "driver_race_result":
                cypher = """
MATCH (res:Result)-[:FOR_RACE]->(race:Race)
MATCH (res)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE (toString(d.driverId)=toString($driver)
       OR toLower(d.surname)=toLower(toString($driver))
       OR toLower(d.forename+' '+d.surname)=toLower(toString($driver)))
  AND (toString(race.raceId)=toString($race)
       OR toLower(race.name)=toLower(toString($race)))
  AND race.year=$year
RETURN res.resultId AS result_id, d.driverId AS driver_id,
       race.raceId AS race_id, c.constructorId AS constructor_id,
       d.forename+' '+d.surname AS driver_name,
       race.name AS race_name, c.constructor_name AS constructor_name
LIMIT 1
""".strip()
                rows = self.graph.run(cypher, parameters)
                if not rows:
                    return False, [], []
                r = rows[0]
                nodes = [
                    {"id": f"result:{r['result_id']}", "label": "Result", "name": f"Result {r['result_id']}"},
                    {"id": f"driver:{r['driver_id']}", "label": "Driver", "name": r["driver_name"]},
                    {"id": f"race:{r['race_id']}", "label": "Race", "name": r["race_name"]},
                    {"id": f"constructor:{r['constructor_id']}", "label": "Constructor", "name": r["constructor_name"]},
                ]
                edges = [
                    {"source": f"result:{r['result_id']}", "target": f"driver:{r['driver_id']}", "source_label": "Result", "target_label": "Driver", "relationship": "BY_DRIVER"},
                    {"source": f"result:{r['result_id']}", "target": f"race:{r['race_id']}", "source_label": "Result", "target_label": "Race", "relationship": "FOR_RACE"},
                    {"source": f"result:{r['result_id']}", "target": f"constructor:{r['constructor_id']}", "source_label": "Result", "target_label": "Constructor", "relationship": "FOR_CONSTRUCTOR"},
                ]
                return True, nodes, edges

            if template == "race_circuit_details":
                cypher = """
MATCH (race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE (toString(race.raceId)=toString($race)
       OR toLower(race.name)=toLower(toString($race)))
  AND race.year=$year
RETURN race.raceId AS race_id, race.name AS race_name,
       c.circuitId AS circuit_id, c.circuit_name AS circuit_name
LIMIT 1
""".strip()
                rows = self.graph.run(cypher, parameters)
                if not rows:
                    return False, [], []
                r = rows[0]
                nodes = [
                    {"id": f"race:{r['race_id']}", "label": "Race", "name": r["race_name"]},
                    {"id": f"circuit:{r['circuit_id']}", "label": "Circuit", "name": r["circuit_name"]},
                ]
                edges = [
                    {"source": f"race:{r['race_id']}", "target": f"circuit:{r['circuit_id']}", "source_label": "Race", "target_label": "Circuit", "relationship": "AT_CIRCUIT"},
                ]
                return True, nodes, edges
        except Exception:
            # Trace enrichment should never break factual retrieval.
            pass
        return False, [], []

    def retrieve(self, *, intent: str, entities: dict, question: str) -> RetrievalResult:
        if self._should_use_compat(intent, entities, question):
            return self.compat.retrieve(intent=intent, entities=entities, question=question)

        m2_intent = INTENT_MAP.get(intent)
        if m2_intent is None:
            return RetrievalResult(
                template="unsupported_intent", cypher="", parameters={}, rows=[],
                answerable=False,
                refusal_reason=f"No Member 2 intent mapping for {intent}.",
            )

        adapted = self._member2_entities(intent, entities, question)
        response = m2q.retrieve(m2_intent, adapted)
        status = response.get("status")

        if status == "needs_clarification":
            return RetrievalResult(
                template=response.get("template") or "member2_needs_clarification",
                cypher=response.get("query") or "",
                parameters=response.get("parameters") or adapted,
                rows=[],
                needs_clarification=True,
                clarification_message=response.get("message") or "Please provide the missing Formula 1 details.",
            )

        if status == "out_of_scope":
            return RetrievalResult(
                template="out_of_scope", cypher="", parameters=adapted, rows=[],
                answerable=False, refusal_reason=response.get("message"),
            )

        # Prediction is routed before retrieval by Member 4. Keep this guard in case
        # this service is called directly from a test.
        if intent == "podium_prediction":
            return RetrievalResult(
                template="podium_prediction", cypher="", parameters=adapted, rows=[],
                answerable=False,
                refusal_reason="Prediction requests are handled by the prediction view.",
            )

        template = response.get("template") or "member2_unknown"
        cypher = response.get("query") or ""
        parameters = response.get("parameters") or {}
        rows = response.get("results") or []
        graphical, nodes, edges = self._graph_payload(template, parameters)

        return RetrievalResult(
            template=template,
            cypher=cypher,
            parameters=parameters,
            rows=rows,
            graphical=graphical,
            nodes=nodes,
            edges=edges,
            answerable=True,
        )
