"""Descriptive statistics and distribution diagnostics for both datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _numeric_summary(values: pd.Series) -> dict[str, Any]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0:
        return {}
    unique = np.unique(clean)
    normality_p: float | None = None
    if clean.size >= 8 and unique.size > 1:
        normality_p = float(stats.normaltest(clean).pvalue)

    poisson_applicable = bool(np.all(clean >= 0) and np.allclose(clean, np.round(clean)))
    poisson_lambda = float(clean.mean()) if poisson_applicable else None
    return {
        "count": int(clean.size),
        "mean": float(np.mean(clean)),
        "variance": float(np.var(clean, ddof=1)) if clean.size > 1 else 0.0,
        "standard_deviation": float(np.std(clean, ddof=1)) if clean.size > 1 else 0.0,
        "median": float(np.median(clean)),
        "minimum": float(np.min(clean)),
        "maximum": float(np.max(clean)),
        "skewness": float(stats.skew(clean, bias=False)) if clean.size > 2 and unique.size > 1 else 0.0,
        "normal_fit_mean": float(np.mean(clean)),
        "normal_fit_std": float(np.std(clean, ddof=0)),
        "normality_p_value": normality_p,
        "uniform_fit_minimum": float(np.min(clean)),
        "uniform_fit_maximum": float(np.max(clean)),
        "poisson_applicable": poisson_applicable,
        "poisson_lambda": poisson_lambda,
    }


def analyze_dataset(
    frame: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]
) -> dict[str, Any]:
    numeric = {feature: _numeric_summary(frame[feature]) for feature in numeric_features}
    categorical: dict[str, dict[str, Any]] = {}
    frequencies: dict[str, pd.Series] = {}
    for feature in categorical_features:
        counts = frame[feature].value_counts(dropna=False)
        frequencies[feature] = counts
        categorical[feature] = {
            "count": int(frame[feature].size),
            "unique_count": int(frame[feature].nunique(dropna=False)),
            "most_frequent": str(counts.index[0]) if not counts.empty else "—",
            "most_frequent_count": int(counts.iloc[0]) if not counts.empty else 0,
        }

    numeric_frame = frame[numeric_features].astype(float) if numeric_features else pd.DataFrame(index=frame.index)
    return {
        "numeric": numeric,
        "categorical": categorical,
        "frequencies": frequencies,
        "covariance": numeric_frame.cov() if numeric_features else pd.DataFrame(),
        "correlation": numeric_frame.corr() if numeric_features else pd.DataFrame(),
    }


def compare_statistics(
    training: pd.DataFrame,
    incoming: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature in numeric_features:
        train_stats = _numeric_summary(training[feature])
        incoming_stats = _numeric_summary(incoming[feature])
        rows.append(
            {
                "Feature": feature,
                "Type": "Numerical",
                "Training mean": train_stats["mean"],
                "Incoming mean": incoming_stats["mean"],
                "Mean change": incoming_stats["mean"] - train_stats["mean"],
                "Training variance": train_stats["variance"],
                "Incoming variance": incoming_stats["variance"],
                "Training std": train_stats["standard_deviation"],
                "Incoming std": incoming_stats["standard_deviation"],
            }
        )
    for feature in categorical_features:
        train_mode = training[feature].mode(dropna=True)
        incoming_mode = incoming[feature].mode(dropna=True)
        rows.append(
            {
                "Feature": feature,
                "Type": "Categorical",
                "Training mean": np.nan,
                "Incoming mean": np.nan,
                "Mean change": np.nan,
                "Training variance": np.nan,
                "Incoming variance": np.nan,
                "Training std": np.nan,
                "Incoming std": np.nan,
                "Training top category": str(train_mode.iloc[0]) if not train_mode.empty else "—",
                "Incoming top category": str(incoming_mode.iloc[0]) if not incoming_mode.empty else "—",
            }
        )
    return pd.DataFrame(rows)


def distribution_diagnostics(
    frame: pd.DataFrame, numeric_features: list[str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature in numeric_features:
        summary = _numeric_summary(frame[feature])
        if not summary:
            continue
        normality = summary["normality_p_value"]
        rows.append(
            {
                "Feature": feature,
                "Normal fit (mean, std)": (
                    f"{summary['normal_fit_mean']:.3g}, {summary['normal_fit_std']:.3g}"
                ),
                "Normality-test p-value": normality,
                "Normality note": (
                    "No evidence against normality at alpha=0.05"
                    if normality is not None and normality >= 0.05
                    else "Evidence against normality at alpha=0.05"
                    if normality is not None
                    else "Not tested (requires at least 8 non-constant values)"
                ),
                "Uniform fit (min, max)": (
                    f"{summary['uniform_fit_minimum']:.3g}, {summary['uniform_fit_maximum']:.3g}"
                ),
                "Poisson applicable": summary["poisson_applicable"],
                "Poisson lambda": summary["poisson_lambda"],
            }
        )
    return pd.DataFrame(rows)
