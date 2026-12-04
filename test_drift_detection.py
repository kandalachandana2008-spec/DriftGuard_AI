import unittest

import numpy as np
import pandas as pd

from modules.data_loader import load_csv_bytes, load_sample_datasets
from modules.drift_detection import detect_drift
from modules.preprocessing import preprocess_datasets
from modules.report_generator import create_csv_report, create_pdf_report
from modules.risk_ranking import rank_features
from modules.statistical_analysis import (
    analyze_dataset,
    compare_statistics,
    distribution_diagnostics,
)
from modules.visualization import (
    correlation_heatmap,
    distribution_comparison,
    risk_bar_chart,
)


class DriftGuardTests(unittest.TestCase):
    def test_drift_detection_finds_shift_and_keeps_stable_feature(self):
        rng = np.random.default_rng(41)
        training = pd.DataFrame(
            {
                "shifted": rng.normal(0, 1, 600),
                "stable": rng.normal(0, 1, 600),
                "segment": rng.choice(["a", "b"], 600, p=[0.5, 0.5]),
            }
        )
        incoming = pd.DataFrame(
            {
                "shifted": rng.normal(1.5, 1, 600),
                "stable": rng.normal(0, 1, 600),
                "segment": rng.choice(["a", "b"], 600, p=[0.92, 0.08]),
            }
        )

        test_results, ranking = detect_drift(
            training,
            incoming,
            ["shifted", "stable"],
            ["segment"],
        )
        by_feature = ranking.set_index("feature")

        self.assertTrue(bool(by_feature.loc["shifted", "statistical_drift"]))
        self.assertTrue(bool(by_feature.loc["segment", "statistical_drift"]))
        self.assertFalse(bool(by_feature.loc["stable", "statistical_drift"]))
        self.assertTrue(
            {"Population Stability Index (PSI)", "Wasserstein distance"}.issubset(
                set(test_results["test_name"])
            )
        )

    def test_preprocessing_uses_training_imputation_and_reports_mismatches(self):
        training = pd.DataFrame(
            {"number": [1.0, np.nan, 3.0], "label": ["x", None, "x"], "mismatch": [1, 2, 3]}
        )
        incoming = pd.DataFrame(
            {
                "number": [np.nan, 100.0],
                "label": [None, "y"],
                "mismatch": ["a", "b"],
                "extra": [4, 5],
            }
        )

        result = preprocess_datasets(training, incoming)

        self.assertEqual(result["training"]["number"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(result["incoming"]["number"].tolist(), [2.0, 100.0])
        self.assertEqual(result["training"]["label"].tolist(), ["x", "x", "x"])
        self.assertEqual(result["incoming"]["label"].tolist(), ["x", "y"])
        self.assertEqual(result["incompatible_features"][0]["Feature"], "mismatch")
        self.assertEqual(result["incoming_only"], ["extra"])

    def test_risk_formula_keeps_significance_and_magnitude_separate(self):
        feature_results = pd.DataFrame(
            [
                {
                    "feature": "small_significant",
                    "statistical_drift": True,
                    "normalized_magnitude": 0.1,
                    "drift_magnitude": 0.1,
                },
                {
                    "feature": "large_not_significant",
                    "statistical_drift": False,
                    "normalized_magnitude": 0.8,
                    "drift_magnitude": 0.8,
                },
            ]
        )

        ranking = rank_features(feature_results).set_index("feature")

        self.assertEqual(ranking.loc["large_not_significant", "risk_score"], 40.0)
        self.assertEqual(ranking.loc["small_significant", "risk_score"], 55.0)
        self.assertEqual(ranking.loc["large_not_significant", "risk_category"], "Medium")

    def test_sample_datasets_and_both_report_formats(self):
        training, incoming = load_sample_datasets()
        processed = preprocess_datasets(training, incoming)
        tests, ranking = detect_drift(
            processed["training"],
            processed["incoming"],
            processed["numeric_features"],
            processed["categorical_features"],
        )

        self.assertEqual(training.shape, (1200, 7))
        self.assertEqual(incoming.shape, (1000, 7))
        by_feature = ranking.set_index("feature")
        for feature in ["Income", "Transaction_Amount", "Gender", "City", "Product_Category"]:
            self.assertTrue(bool(by_feature.loc[feature, "statistical_drift"]), feature)
        for feature in ["Age", "Purchase_Frequency"]:
            self.assertFalse(bool(by_feature.loc[feature, "statistical_drift"]), feature)
        self.assertEqual(
            set(ranking["risk_category"]), {"Low", "Medium", "High"}
        )
        self.assertIn(b"Feature", create_csv_report(ranking))
        pdf = create_pdf_report(ranking, tests, len(training), len(incoming), "Synthetic data")
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)

    def test_uploaded_csv_bytes_and_empty_file_errors(self):
        uploaded = load_csv_bytes(b"value,label\n1,a\n2,b\n", "upload.csv")
        self.assertEqual(uploaded["value"].tolist(), [1, 2])
        with self.assertRaises(ValueError):
            load_csv_bytes(b"", "empty.csv")

    def test_statistics_and_interactive_visualizations(self):
        training, incoming = load_sample_datasets()
        processed = preprocess_datasets(training, incoming)
        numeric = processed["numeric_features"]
        categorical = processed["categorical_features"]

        analysis = analyze_dataset(processed["training"], numeric, categorical)
        comparison = compare_statistics(
            processed["training"], processed["incoming"], numeric, categorical
        )
        diagnostics = distribution_diagnostics(processed["training"], numeric)
        _, ranking = detect_drift(
            processed["training"], processed["incoming"], numeric, categorical
        )

        self.assertIn("Age", analysis["numeric"])
        self.assertEqual(analysis["frequencies"]["Gender"].sum(), len(training))
        self.assertEqual(len(comparison), len(numeric) + len(categorical))
        self.assertIn("Poisson applicable", diagnostics.columns)
        self.assertGreater(len(distribution_comparison(training, incoming, "Income", "Numerical").data), 0)
        self.assertGreater(len(distribution_comparison(training, incoming, "Gender", "Categorical").data), 0)
        self.assertGreater(len(correlation_heatmap(analysis["correlation"], "Correlation").data), 0)
        self.assertGreater(len(risk_bar_chart(ranking).data), 0)

    def test_sparse_categories_and_too_small_samples_are_safe(self):
        training = pd.DataFrame({"category": ["reference", "reference"], "number": [1.0, 2.0]})
        incoming = pd.DataFrame({"category": ["new", "new"], "number": [3.0, 4.0]})
        processed = preprocess_datasets(training, incoming)
        tests, ranking = detect_drift(
            processed["training"],
            processed["incoming"],
            processed["numeric_features"],
            processed["categorical_features"],
        )
        self.assertTrue(bool(ranking.set_index("feature").loc["category", "statistical_drift"]))
        self.assertFalse(tests.empty)

        tiny = preprocess_datasets(
            pd.DataFrame({"number": [1], "category": ["a"]}),
            pd.DataFrame({"number": [2], "category": ["b"]}),
        )
        tiny_tests, tiny_ranking = detect_drift(
            tiny["training"],
            tiny["incoming"],
            tiny["numeric_features"],
            tiny["categorical_features"],
        )
        self.assertTrue(tiny_tests.empty)
        self.assertTrue(tiny_ranking.empty)
