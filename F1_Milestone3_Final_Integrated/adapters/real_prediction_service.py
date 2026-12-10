
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from integration.contracts import PredictionResult


class Milestone1PredictionService:
    """
    Loads the already-fitted Milestone 1 model bundle.

    Expected bundle:
      {
        "estimator": fitted estimator/pipeline,
        "model_name": str,
        "threshold": float,
        "features": list[str],
        "kind": optional str,
      }

    This class NEVER calls fit().
    """

    def __init__(
        self,
        artifact_path: str | Path,
        global_shap_path: str | Path | None = None,
    ):
        artifact_path = Path(artifact_path)
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Milestone 1 model artifact not found: {artifact_path}. "
                "Run the M1 export cell after the final notebook Run All."
            )

        bundle = joblib.load(artifact_path)

        required = {"estimator", "model_name", "threshold", "features"}
        missing = required - set(bundle)
        if missing:
            raise ValueError(
                f"Invalid M1 artifact; missing keys: {sorted(missing)}"
            )

        self.estimator = bundle["estimator"]
        self.model_name = str(bundle["model_name"])
        self.threshold = float(bundle["threshold"])
        self.features = list(bundle["features"])
        self.kind = bundle.get("kind")

        self.global_shap = None
        if global_shap_path:
            p = Path(global_shap_path)
            if p.exists():
                self.global_shap = pd.read_csv(p)

    def _row(self, features: dict) -> pd.DataFrame:
        missing = [f for f in self.features if f not in features]
        extras = sorted(set(features) - set(self.features))

        if missing:
            raise ValueError(
                f"Prediction row is missing required model feature(s): {missing}"
            )
        if extras:
            raise ValueError(
                f"Prediction row contains unknown feature(s): {extras}"
            )

        row = pd.DataFrame(
            [{f: features[f] for f in self.features}],
            columns=self.features,
        )

        # Milestone 3 manual-mode contract: do not score an incomplete row.
        if row.isna().any(axis=None):
            bad = row.columns[row.isna().iloc[0]].tolist()
            raise ValueError(
                f"Prediction refused because feature value(s) are missing: {bad}"
            )

        return row

    def local_shap(self, row: pd.DataFrame) -> list[dict]:
        """
        Compute live local SHAP. The final M1 primary model is XGBoost, so
        TreeExplainer is the expected fast path. A generic fallback is included
        for portability if the artifact changes later.
        """
        import shap

        est = self.estimator

        if hasattr(est, "named_steps"):
            # Defensive support if a future saved artifact is an sklearn Pipeline.
            model = est.named_steps.get("m", est)

            transformed = row
            for step_name in ("imp", "sc"):
                if step_name in est.named_steps:
                    transformed = est.named_steps[step_name].transform(transformed)

            if hasattr(model, "get_booster"):
                explanation = shap.TreeExplainer(model)(transformed)
            else:
                explanation = shap.Explainer(model, transformed)(transformed)

        elif hasattr(est, "get_booster"):
            explanation = shap.TreeExplainer(est)(row)

        else:
            explanation = shap.Explainer(est, row)(row)

        values = np.asarray(explanation.values)

        # Some explainers return class dimension as the last axis.
        if values.ndim == 3:
            values = values[:, :, -1]

        values = values[0]

        out = [
            {
                "feature": feature,
                "value": float(row.iloc[0][feature]),
                "contribution": float(value),
            }
            for feature, value in zip(self.features, values)
        ]

        return sorted(
            out,
            key=lambda x: abs(x["contribution"]),
            reverse=True,
        )

    def predict(self, features: dict) -> PredictionResult:
        row = self._row(features)

        probability = float(
            self.estimator.predict_proba(row[self.features])[0, 1]
        )

        predicted_class = (
            "PODIUM"
            if probability >= self.threshold
            else "NON-PODIUM"
        )

        contributions = self.local_shap(row)

        return PredictionResult(
            probability=probability,
            predicted_class=predicted_class,
            threshold=self.threshold,
            actual_finish=None,
            explanation_text=None,
            local_contributions=contributions,
            plot=None,
        )
