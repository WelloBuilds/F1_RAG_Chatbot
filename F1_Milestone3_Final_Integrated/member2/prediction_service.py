"""Shared service for both Milestone 3 podium-prediction input modes."""

from pathlib import Path
import os
from typing import Any, Mapping

import pandas as pd

from .prediction import FEATURES, predict_podium
from .explainer import explain_prediction
from .feature_engineering import build_features_for_driver_race

ROOT = Path(__file__).resolve().parent
GLOBAL_SHAP_PATH = Path(os.getenv("M3_ARTIFACTS_DIR", ROOT / "milestone3_artifacts")) / "global_shap_importance.csv"
GLOBAL_SHAP_IMPORTANCE = pd.read_csv(GLOBAL_SHAP_PATH)


def _run_prediction(
    feature_values: Mapping[str, Any],
    input_mode: str,
    request_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run XGBoost and local SHAP for one already-constructed feature row."""
    # Keep exactly the model's 26 inputs, in Milestone 1 order.
    ordered_features = {name: feature_values[name] for name in FEATURES}

    prediction = predict_podium(ordered_features)
    explanation = explain_prediction(ordered_features)

    return {
        "input_mode": input_mode,
        "request": request_details or {},
        "prediction": prediction,
        "features": ordered_features,
        "local_explanation": {
            "base_value": explanation["base_value"],
            "shap_units": explanation["shap_units"],
            "positive_contributions": explanation["positive_contributions"],
            "negative_contributions": explanation["negative_contributions"],
        },
        "global_shap_importance": GLOBAL_SHAP_IMPORTANCE.head(10).to_dict(
            orient="records"
        ),
    }


def predict_from_manual_features(feature_values: Mapping[str, Any]) -> dict[str, Any]:
    """Scenario A: caller supplies the 26 model features directly."""
    return _run_prediction(
        feature_values=feature_values,
        input_mode="manual_features",
    )


def predict_from_driver_race(
    driver: str | int,
    race: str,
    year: int,
) -> dict[str, Any]:
    """Scenario B: build the 26 features from driver/race identity, then predict."""
    feature_values = build_features_for_driver_race(
        driver=driver,
        race=race,
        year=year,
    )
    return _run_prediction(
        feature_values=feature_values,
        input_mode="driver_race",
        request_details={"driver": driver, "race": race, "year": int(year)},
    )
