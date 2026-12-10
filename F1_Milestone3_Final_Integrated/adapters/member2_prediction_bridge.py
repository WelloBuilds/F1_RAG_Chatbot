from __future__ import annotations
import importlib
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd

from integration.contracts import PredictionResult


class Member2PredictionBridge:
    """Adapter around Member 2's actual saved-XGBoost prediction/XAI service."""

    def __init__(self, artifacts_dir: str | Path, plot_dir: str | Path = "logs/shap"):
        self.artifacts_dir = Path(artifacts_dir).resolve()
        required = [
            self.artifacts_dir / "metadata.json",
            self.artifacts_dir / "podium_xgboost.json",
            self.artifacts_dir / "global_shap_importance.csv",
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Member 2 prediction artifacts are missing: " + ", ".join(missing)
            )

        os.environ["M3_ARTIFACTS_DIR"] = str(self.artifacts_dir)

        # Import only after setting the artifact path because Member 2 loads the
        # frozen model/metadata at module import time.
        from member2 import prediction as prediction
        from member2 import explainer as explainer
        from member2 import feature_engineering as feature_engineering
        from member2 import prediction_service as prediction_service

        # In notebooks Streamlit may have imported an older artifact path in the
        # same Python process. Reload in dependency order to make the path explicit.
        prediction = importlib.reload(prediction)
        explainer = importlib.reload(explainer)
        feature_engineering = importlib.reload(feature_engineering)
        prediction_service = importlib.reload(prediction_service)

        self.prediction = prediction
        self.explainer = explainer
        self.feature_engineering = feature_engineering
        self.prediction_service = prediction_service
        self.features = list(prediction.FEATURES)
        self.threshold = float(prediction.THRESHOLD)
        self.model_name = str(prediction.METADATA.get("model_name", "XGBoost"))
        self.global_shap = prediction_service.GLOBAL_SHAP_IMPORTANCE.copy()
        self.plot_dir = Path(plot_dir)
        self.plot_dir.mkdir(parents=True, exist_ok=True)

    def build_features_for_driver_race(self, driver, race: str, year: int) -> dict:
        return self.feature_engineering.build_features_for_driver_race(
            driver=driver,
            race=race,
            year=int(year),
        )

    def predict(self, features: dict) -> PredictionResult:
        # Member 2's service validates/order-selects the exact 26 model inputs.
        service_out = self.prediction_service.predict_from_manual_features(features)
        pred = service_out["prediction"]

        # Generate the live local SHAP waterfall as required by the milestone.
        plot_path = self.plot_dir / f"shap_{uuid4().hex}.png"
        explanation = self.explainer.explain_prediction(
            features,
            plot_path=plot_path,
            max_display=12,
        )

        local = []
        for item in explanation["all_contributions"]:
            local.append({
                "feature": item["feature"],
                "value": float(item["feature_value"]),
                "contribution": float(item["contribution"]),
            })

        return PredictionResult(
            probability=float(pred["podium_probability"]),
            predicted_class=str(pred["predicted_class"]),
            threshold=float(pred["threshold"]),
            actual_finish=None,
            explanation_text=None,
            local_contributions=local,
            plot=explanation.get("waterfall_plot"),
        )
