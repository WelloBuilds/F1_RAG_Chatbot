
from __future__ import annotations
import re
import time

from integration.contracts import (
    EntityResult,
    IntentResult,
    LLMResult,
    PredictionResult,
    RetrievalResult,
)

DRIVERS = {
    "hamilton": {"id": 1, "name": "Lewis Hamilton"},
    "norris": {"id": 846, "name": "Lando Norris"},
    "verstappen": {"id": 830, "name": "Max Verstappen"},
}

SCHUMACHERS = [
    {"id": 30, "name": "Michael Schumacher", "forename": "Michael", "surname": "Schumacher"},
    {"id": 22, "name": "Ralf Schumacher", "forename": "Ralf", "surname": "Schumacher"},
]

class MockIntentService:
    def classify(self, text: str, cached_intent: str | None = None) -> IntentResult:
        t = text.lower()

        if any(x in t for x in ("weather", "football", "recipe", "poem")):
            return IntentResult("out_of_scope", 1.0)

        if "predict" in t or "podium chance" in t:
            return IntentResult("podium_prediction", 0.95)

        if "podium" in t:
            return IntentResult("driver_season_podiums", 0.90)

        if re.fullmatch(r"\s*(19|20)\d{2}\??\s*", text):
            return IntentResult(None, 0.0)

        if t.startswith("and in ") or t.startswith("what about "):
            return IntentResult(None, 0.0)

        return IntentResult(
            cached_intent,
            0.60 if cached_intent else 0.0,
            needs_rephrase=cached_intent is None,
        )

class MockEntityService:
    def extract(self, text: str, intent: str) -> EntityResult:
        t = text.lower()
        entities = {}
        ambiguous = {}

        years = re.findall(r"\b(?:19|20)\d{2}\b", text)
        if years:
            entities["season"] = int(years[-1])

        for key, driver in DRIVERS.items():
            if key in t:
                entities["driver"] = driver

        if "schumacher" in t and "michael" not in t and "ralf" not in t:
            ambiguous["driver"] = SCHUMACHERS
        elif "michael schumacher" in t:
            entities["driver"] = SCHUMACHERS[0]
        elif "ralf schumacher" in t:
            entities["driver"] = SCHUMACHERS[1]

        missing = []
        if intent == "driver_season_podiums":
            if "driver" not in entities:
                missing.append("driver")
            if "season" not in entities:
                missing.append("season")

        return EntityResult(
            entities=entities,
            ambiguous=ambiguous,
            missing=missing,
        )

class MockRetrievalService:
    def retrieve(self, intent: str, entities: dict) -> RetrievalResult:
        if intent == "driver_season_podiums":
            driver = entities.get("driver")
            season = entities.get("season")

            if season == 1951 and driver and driver.get("name") == "Lando Norris":
                rows = []
            else:
                rows = [{
                    "Driver": driver["name"] if driver else "Unknown Driver",
                    "Season": season,
                    "Podiums": 17 if season == 2021 else 14,
                }]

            return RetrievalResult(
                template="driver_season_podiums",
                cypher=(
                    "MATCH (r:Result)-[:BY_DRIVER]->(d:Driver) "
                    "MATCH (r)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season) "
                    "WHERE d.driverId=$driver_id AND s.year=$season "
                    "RETURN d.forename+' '+d.surname AS Driver, "
                    "s.year AS Season, "
                    "sum(CASE WHEN r.positionOrder<=3 THEN 1 ELSE 0 END) AS Podiums"
                ),
                parameters={
                    "driver_id": driver["id"] if driver else None,
                    "season": season,
                },
                rows=rows,
                graphical=False,
            )

        return RetrievalResult(
            template="demo_graphical",
            cypher="MATCH (r:Result)-[:BY_DRIVER]->(d:Driver) RETURN r,d LIMIT 2",
            parameters={},
            rows=[{"Result": 1, "Driver": "Lewis Hamilton"}],
            graphical=True,
            nodes=[
                {"id": "result-1", "label": "Result", "name": "Result 1"},
                {"id": "driver-1", "label": "Driver", "name": "Lewis Hamilton"},
            ],
            edges=[
                {
                    "source": "result-1",
                    "target": "driver-1",
                    "source_label": "Result",
                    "target_label": "Driver",
                    "relationship": "BY_DRIVER",
                }
            ],
        )

class MockLLMService:
    def answer(self, *, model, question, intent, entities, rows):
        started = time.perf_counter()

        if "fail" in model.lower():
            return LLMResult(
                model=model,
                latency_seconds=time.perf_counter() - started,
                error=True,
                prompt="mock prompt",
            )

        row = rows[0]
        answer = (
            f"{row.get('Driver', 'The driver')} recorded "
            f"{row.get('Podiums', '?')} podiums in "
            f"{row.get('Season', 'the requested season')}."
        )

        return LLMResult(
            answer=answer,
            model=model,
            latency_seconds=time.perf_counter() - started,
            input_tokens=42,
            output_tokens=16,
            prompt="MOCK grounded prompt using the same retrieved rows.",
            error=False,
        )

    def direct_fallback(self, rows):
        if not rows:
            return "The knowledge graph has no data for that question."
        return "Retrieved result: " + ", ".join(
            f"{k}={v}" for k, v in rows[0].items()
        ) + "."

class MockPredictionService:
    def predict(self, features: dict) -> PredictionResult:
        grid = features.get("grid_eff", 20)
        form = features.get("form_podium_rate_5", 0.0)

        probability = max(
            0.0,
            min(1.0, 0.85 - 0.03 * (grid - 1) + 0.10 * form),
        )
        threshold = 0.81
        cls = "PODIUM" if probability >= threshold else "NON-PODIUM"

        return PredictionResult(
            probability=probability,
            predicted_class=cls,
            threshold=threshold,
            actual_finish=None,
            explanation_text=(
                "Mock prediction only. Replace this adapter with Member 2's saved-model service."
            ),
            local_contributions=[],
        )
