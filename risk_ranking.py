"""Risk-weighted ranking that separates statistical evidence from effect size."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rank_features(feature_results: pd.DataFrame) -> pd.DataFrame:
    """Score each feature: 50% significance evidence + 50% normalized magnitude."""
    if feature_results.empty:
        return feature_results.copy()

    ranked = feature_results.copy()
    significance_component = ranked["statistical_drift"].fillna(False).astype(float)
    magnitude_component = ranked["normalized_magnitude"].fillna(0.0).clip(0.0, 1.0)
    ranked["risk_score"] = (
        50.0 * significance_component + 50.0 * magnitude_component
    ).round(1)
    ranked["risk_category"] = np.select(
        [ranked["risk_score"] >= 70, ranked["risk_score"] >= 30],
        ["High", "Medium"],
        default="Low",
    )
    ranked["recommended_action"] = ranked.apply(_recommendation, axis=1)
    return ranked.sort_values(
        ["risk_score", "drift_magnitude"], ascending=[False, False], kind="stable"
    ).reset_index(drop=True)


def _recommendation(row: pd.Series) -> str:
    if bool(row["statistical_drift"]) and row["risk_category"] == "High":
        return "Investigate the production shift; assess impact and consider retraining."
    if bool(row["statistical_drift"]):
        return "Validate the change with domain owners and monitor this feature closely."
    if row["risk_category"] != "Low":
        return "Magnitude is notable without strong test evidence; gather more data and monitor."
    return "No immediate action; retain routine monitoring."
