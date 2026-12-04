"""Two-sample tests and distribution-distance calculations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from modules.risk_ranking import rank_features


SIGNIFICANCE_LEVEL = 0.05
PSI_SMALL = 0.10
PSI_LARGE = 0.20


def _test_row(
    feature: str,
    test_name: str,
    statistic: float,
    p_value: float | None,
    status: str,
    explanation: str,
    magnitude: float,
    magnitude_metric: str,
) -> dict[str, Any]:
    return {
        "feature": feature,
        "test_name": test_name,
        "statistic": float(statistic),
        "p_value": p_value,
        "drift_status": status,
        "explanation": explanation,
        "drift_magnitude": float(magnitude),
        "magnitude_metric": magnitude_metric,
    }


def _psi(
    training_values: np.ndarray, incoming_values: np.ndarray, bins: int = 10
) -> float:
    quantiles = np.quantile(training_values, np.linspace(0.0, 1.0, bins + 1))
    inner_edges = np.unique(quantiles[1:-1])
    edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
    if len(edges) < 2:
        center = float(training_values[0])
        edges = np.array([-np.inf, center, np.inf])

    train_counts = np.histogram(training_values, bins=edges)[0].astype(float)
    incoming_counts = np.histogram(incoming_values, bins=edges)[0].astype(float)
    epsilon = 1e-6
    train_proportions = (train_counts + epsilon) / (train_counts.sum() + epsilon * len(train_counts))
    incoming_proportions = (incoming_counts + epsilon) / (
        incoming_counts.sum() + epsilon * len(incoming_counts)
    )
    return float(
        np.sum(
            (incoming_proportions - train_proportions)
            * np.log(incoming_proportions / train_proportions)
        )
    )


def _category_distribution(
    training_values: pd.Series, incoming_values: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    categories = sorted(set(training_values.astype(str)) | set(incoming_values.astype(str)))
    train_counts = training_values.astype(str).value_counts().reindex(categories, fill_value=0)
    incoming_counts = incoming_values.astype(str).value_counts().reindex(categories, fill_value=0)
    return train_counts.to_numpy(dtype=float), incoming_counts.to_numpy(dtype=float)


def detect_drift(
    training: pd.DataFrame,
    incoming: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    alpha: float = SIGNIFICANCE_LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one row per test and one risk-ranked row per comparable feature."""
    test_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []

    for feature in numeric_features:
        train_values = training[feature].dropna().to_numpy(dtype=float)
        incoming_values = incoming[feature].dropna().to_numpy(dtype=float)
        if len(train_values) < 2 or len(incoming_values) < 2:
            continue
        ks_result = stats.ks_2samp(train_values, incoming_values, alternative="two-sided", method="auto")
        ks_p = float(ks_result.pvalue)
        ks_drift = ks_p < alpha
        psi = _psi(train_values, incoming_values)
        wasserstein = float(stats.wasserstein_distance(train_values, incoming_values))
        psi_label = (
            "negligible magnitude"
            if psi < PSI_SMALL
            else "moderate magnitude"
            if psi < PSI_LARGE
            else "large magnitude"
        )
        test_rows.append(
            _test_row(
                feature,
                "Kolmogorov–Smirnov (KS)",
                float(ks_result.statistic),
                ks_p,
                "Statistical drift" if ks_drift else "No significant drift",
                (
                    f"p={ks_p:.4g} is below alpha={alpha:.2f}; reject H0."
                    if ks_drift
                    else f"p={ks_p:.4g} is at least alpha={alpha:.2f}; do not reject H0."
                ),
                psi,
                "PSI",
            )
        )
        test_rows.append(
            _test_row(
                feature,
                "Population Stability Index (PSI)",
                psi,
                None,
                psi_label,
                "Magnitude indicator, not a hypothesis test. Common reference bands: <0.10 small, 0.10–0.20 moderate, >=0.20 large.",
                psi,
                "PSI",
            )
        )
        test_rows.append(
            _test_row(
                feature,
                "Wasserstein distance",
                wasserstein,
                None,
                "Distance (not a p-value)",
                "Earth-mover distance in the feature's original units; interpret alongside its scale and PSI.",
                wasserstein,
                "Original feature units",
            )
        )
        feature_rows.append(
            {
                "feature": feature,
                "feature_type": "Numerical",
                "primary_test": "Kolmogorov–Smirnov (KS)",
                "test_statistic": float(ks_result.statistic),
                "p_value": ks_p,
                "statistical_drift": ks_drift,
                "drift_magnitude": psi,
                "magnitude_metric": "PSI",
                "normalized_magnitude": 1.0 - float(np.exp(-psi)),
                "wasserstein_distance": wasserstein,
            }
        )

    for feature in categorical_features:
        train_counts, incoming_counts = _category_distribution(
            training[feature], incoming[feature]
        )
        train_total = int(train_counts.sum())
        incoming_total = int(incoming_counts.sum())
        if train_total < 2 or incoming_total < 2 or not len(train_counts):
            continue
        contingency = np.vstack((train_counts, incoming_counts))
        chi_result = stats.chi2_contingency(contingency, correction=False)
        chi_p = float(chi_result.pvalue)
        chi_statistic = float(chi_result.statistic)
        js_divergence = float(jensenshannon(train_counts, incoming_counts, base=2) ** 2)
        chi_drift = chi_p < alpha

        test_rows.append(
            _test_row(
                feature,
                "Chi-Square Test",
                chi_statistic,
                chi_p,
                "Statistical drift" if chi_drift else "No significant drift",
                (
                    f"p={chi_p:.4g} is below alpha={alpha:.2f}; reject H0."
                    if chi_drift
                    else f"p={chi_p:.4g} is at least alpha={alpha:.2f}; do not reject H0."
                )
                + " The chi-square approximation can be less reliable when expected cell counts are small.",
                js_divergence,
                "Jensen–Shannon divergence",
            )
        )
        test_rows.append(
            _test_row(
                feature,
                "Jensen–Shannon Divergence",
                js_divergence,
                None,
                "Magnitude (0 = identical, 1 = maximally different)",
                "Symmetric categorical-distribution distance on a 0–1 scale; this is not a hypothesis test.",
                js_divergence,
                "Jensen–Shannon divergence",
            )
        )
        feature_rows.append(
            {
                "feature": feature,
                "feature_type": "Categorical",
                "primary_test": "Chi-Square Test",
                "test_statistic": chi_statistic,
                "p_value": chi_p,
                "statistical_drift": chi_drift,
                "drift_magnitude": js_divergence,
                "magnitude_metric": "Jensen–Shannon divergence",
                "normalized_magnitude": js_divergence,
                "wasserstein_distance": np.nan,
            }
        )

    test_columns = [
        "feature",
        "test_name",
        "statistic",
        "p_value",
        "drift_status",
        "explanation",
        "drift_magnitude",
        "magnitude_metric",
    ]
    feature_columns = [
        "feature",
        "feature_type",
        "primary_test",
        "test_statistic",
        "p_value",
        "statistical_drift",
        "drift_magnitude",
        "magnitude_metric",
        "normalized_magnitude",
        "wasserstein_distance",
    ]
    test_results = pd.DataFrame(test_rows, columns=test_columns)
    feature_results = pd.DataFrame(feature_rows, columns=feature_columns)
    return test_results, rank_features(feature_results)
