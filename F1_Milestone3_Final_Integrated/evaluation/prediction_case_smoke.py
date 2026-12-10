"""Offline smoke-test of the five real prediction cases using the saved M1 model.

This does not replace the final graph-grounded evaluation. It verifies before the
live run that the chosen five cases contain both predicted classes and that local
SHAP can be produced from the exact saved model.
"""
from __future__ import annotations
import json
from pathlib import Path

from adapters.member2_prediction_bridge import Member2PredictionBridge
from evaluation.questions_real import PREDICTION_CASES

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "member2" / "milestone3_artifacts"
OUT = ROOT / "results" / "prediction_model_smoke.json"

# Explicit historical identities keep this smoke test independent of Member 1/Neo4j.
CASES = [
    ("PR01", "Lewis Hamilton", "British Grand Prix", 2021),
    ("PR02", "Max Verstappen", "Bahrain Grand Prix", 2023),
    ("PR03", "Lando Norris", "Miami Grand Prix", 2024),
    ("PR04", "Charles Leclerc", "Monaco Grand Prix", 2023),
    ("PR05", "Yuki Tsunoda", "Bahrain Grand Prix", 2023),
]


def main():
    predictor = Member2PredictionBridge(ART, ROOT / "logs" / "prediction_smoke_shap")
    rows = []
    for case_id, driver, race, year in CASES:
        features = predictor.build_features_for_driver_race(driver, race, year)
        pred = predictor.predict(features)
        rows.append({
            "id": case_id, "driver": driver, "race": race, "year": year,
            "probability": pred.probability, "threshold": pred.threshold,
            "predicted_class": pred.predicted_class,
            "top_local_contributions": pred.local_contributions[:5],
        })
    classes = {x["predicted_class"] for x in rows}
    if not {"PODIUM", "NON-PODIUM"}.issubset(classes):
        raise RuntimeError(f"Need both predicted classes; got {classes}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print("PASS: five cases include at least one PODIUM and one NON-PODIUM prediction.")


if __name__ == "__main__":
    main()
