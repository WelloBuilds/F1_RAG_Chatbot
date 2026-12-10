
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from xgboost import XGBClassifier


# --------------------------------------------------
# Load saved model and metadata
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = Path(os.getenv("M3_ARTIFACTS_DIR", PROJECT_DIR / "milestone3_artifacts"))

with open(ARTIFACTS_DIR / "metadata.json", "r") as file:
    METADATA = json.load(file)

FEATURES = METADATA["features"]
THRESHOLD = float(METADATA["threshold"])

MODEL = XGBClassifier()
MODEL.load_model(str(ARTIFACTS_DIR / "podium_xgboost.json"))

if MODEL.get_booster().num_features() != len(FEATURES):
    raise RuntimeError("Model feature count does not match metadata.")


# --------------------------------------------------
# Podium prediction
# --------------------------------------------------

def predict_podium(feature_values: Mapping[str, Any]) -> dict:
    """
    Predict whether a driver finishes on the podium.

    Args:
        feature_values: Mapping containing the 26
                        features expected by the model.

    Returns:
        Probability, predicted class, and threshold.
    """

    missing_features = [
        feature for feature in FEATURES
        if feature not in feature_values
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # Preserve the exact feature order used in Milestone 1.
    input_df = pd.DataFrame(
        [[feature_values[f] for f in FEATURES]],
        columns=FEATURES
    ).apply(pd.to_numeric, errors="coerce").astype(float)

    probability = float(
        MODEL.predict_proba(input_df)[0, 1]
    )

    predicted_class = (
        METADATA["positive_class"]
        if probability >= THRESHOLD
        else METADATA["negative_class"]
    )

    return {
        "podium_probability": probability,
        "predicted_class": predicted_class,
        "threshold": THRESHOLD
    }
