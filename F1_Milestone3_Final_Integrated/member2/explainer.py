
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .prediction import MODEL, FEATURES, METADATA


# Initialize the same TreeExplainer approach used in Milestone 1.
EXPLAINER = shap.TreeExplainer(MODEL)

SHAP_UNITS = METADATA.get(
    "shap_units",
    "log-odds of a podium"
)


def explain_prediction(
    feature_values: Mapping[str, Any],
    plot_path: str | Path | None = None,
    max_display: int = 12
) -> dict:
    """
    Generate a local SHAP explanation for one prediction.

    Returns:
        Base value, positive and negative contributions,
        all feature contributions, and optional waterfall plot.
    """

    missing = [f for f in FEATURES if f not in feature_values]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    # Keep the exact Milestone 1 feature order.
    input_row = pd.DataFrame(
        [[feature_values[f] for f in FEATURES]],
        columns=FEATURES
    ).astype(float)

    # Calculate local SHAP values.
    raw_explanation = EXPLAINER(
        input_row,
        check_additivity=False
    )

    values = np.asarray(raw_explanation.values)
    base_values = np.asarray(raw_explanation.base_values)

    # Handle binary-class output: select class 1 (PODIUM).
    if values.ndim == 3:
        values = values[:, :, 1]

    if base_values.ndim == 2:
        base_values = base_values[:, 1]

    if base_values.ndim == 0:
        base_values = np.full(len(values), float(base_values))

    if values.shape != (1, len(FEATURES)):
        raise RuntimeError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    # Build a single-row SHAP Explanation.
    explanation = shap.Explanation(
        values=values[0],
        base_values=float(base_values[0]),
        data=input_row.iloc[0].to_numpy(),
        feature_names=FEATURES
    )

    contributions = pd.Series(
        explanation.values,
        index=FEATURES
    )

    positive = contributions[
        contributions > 0
    ].sort_values(ascending=False).head(3)

    negative = contributions[
        contributions < 0
    ].sort_values(ascending=True).head(3)

    def format_contributions(series):
        return [
            {
                "feature": feature,
                "contribution": float(value),
                "feature_value": float(input_row.iloc[0][feature])
            }
            for feature, value in series.items()
        ]

    # Generate the local waterfall plot if requested.
    saved_plot = None

    if plot_path is not None:
        path = Path(plot_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        shap.plots.waterfall(
            explanation,
            max_display=max_display,
            show=False
        )

        fig = plt.gcf()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        saved_plot = str(path)

    return {
        "base_value": float(explanation.base_values),
        "shap_units": SHAP_UNITS,
        "positive_contributions": format_contributions(positive),
        "negative_contributions": format_contributions(negative),
        "all_contributions": format_contributions(
            contributions.abs().sort_values(ascending=False)
            .rename_axis("feature")
            .reset_index(name="contribution")
            .set_index("feature")["contribution"]
            .pipe(
                lambda _: contributions[
                    contributions.abs().sort_values(ascending=False).index
                ]
            )
        ),
        "waterfall_plot": saved_plot
    }
