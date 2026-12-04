"""Feature alignment and train-statistic-based missing-value imputation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.impute import SimpleImputer


def preprocess_datasets(
    training: pd.DataFrame, incoming: pd.DataFrame
) -> dict[str, Any]:
    """Align compatible columns and impute using training-set statistics only."""
    if training.empty or incoming.empty:
        raise ValueError("Both datasets must contain at least one row.")

    training_columns = list(training.columns)
    incoming_columns = list(incoming.columns)
    shared_columns = [column for column in training_columns if column in incoming_columns]
    training_only = [column for column in training_columns if column not in incoming_columns]
    incoming_only = [column for column in incoming_columns if column not in training_columns]

    prepared_training = pd.DataFrame(index=training.index)
    prepared_incoming = pd.DataFrame(index=incoming.index)
    numeric_features: list[str] = []
    categorical_features: list[str] = []
    incompatible_features: list[dict[str, str]] = []
    missing_rows: list[dict[str, Any]] = []

    for feature in shared_columns:
        train_values = training[feature]
        incoming_values = incoming[feature]
        train_is_numeric = is_numeric_dtype(train_values.dtype)
        incoming_is_numeric = is_numeric_dtype(incoming_values.dtype)

        if train_is_numeric != incoming_is_numeric:
            incompatible_features.append(
                {
                    "Feature": feature,
                    "Reason": (
                        "Numeric in one dataset and categorical/text in the other; "
                        "the feature was excluded."
                    ),
                }
            )
            continue

        missing_rows.append(
            {
                "Feature": feature,
                "Training missing": int(train_values.isna().sum()),
                "Incoming missing": int(incoming_values.isna().sum()),
            }
        )

        if train_is_numeric:
            train_numeric = pd.to_numeric(train_values, errors="coerce")
            incoming_numeric = pd.to_numeric(incoming_values, errors="coerce")
            if train_numeric.notna().sum() == 0:
                incompatible_features.append(
                    {
                        "Feature": feature,
                        "Reason": "Training values are all missing; no safe imputation value exists.",
                    }
                )
                continue
            imputer = SimpleImputer(strategy="median")
            train_imputed = imputer.fit_transform(train_numeric.to_frame()).ravel()
            incoming_imputed = imputer.transform(incoming_numeric.to_frame()).ravel()
            prepared_training[feature] = train_imputed
            prepared_incoming[feature] = incoming_imputed
            numeric_features.append(feature)
        else:
            train_text = train_values.astype("string").astype(object).where(train_values.notna(), np.nan)
            incoming_text = incoming_values.astype("string").astype(object).where(
                incoming_values.notna(), np.nan
            )
            train_has_value = pd.Series(train_text).notna().any()
            if train_has_value:
                imputer = SimpleImputer(strategy="most_frequent")
                train_imputed = imputer.fit_transform(np.asarray(train_text).reshape(-1, 1)).ravel()
                incoming_imputed = imputer.transform(
                    np.asarray(incoming_text).reshape(-1, 1)
                ).ravel()
            else:
                train_imputed = np.full(len(train_text), "Unknown", dtype=object)
                incoming_imputed = np.asarray(
                    ["Unknown" if pd.isna(value) else str(value) for value in incoming_text],
                    dtype=object,
                )
            prepared_training[feature] = pd.Series(train_imputed, index=training.index).astype(str)
            prepared_incoming[feature] = pd.Series(incoming_imputed, index=incoming.index).astype(str)
            categorical_features.append(feature)

    return {
        "training": prepared_training,
        "incoming": prepared_incoming,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "incompatible_features": incompatible_features,
        "training_only": training_only,
        "incoming_only": incoming_only,
        "missing_summary": pd.DataFrame(
            missing_rows, columns=["Feature", "Training missing", "Incoming missing"]
        ),
    }
