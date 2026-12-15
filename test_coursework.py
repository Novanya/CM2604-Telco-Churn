"""Checks for data handling, leakage prevention and saved result consistency."""
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from churn_analysis import (
    DATA_SHA256, NUMERIC, build_pipeline, load_data,
    make_features, predict_churn, prepare_frame, scores, validate_data,
)

ROOT = Path(__file__).resolve().parent


class CourseworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_data(ROOT / "data" / "Telco-Customer-Churn.csv")

    def test_threshold_includes_exactly_half(self):
        probabilities = [0.49, 0.50, 0.51]
        np.testing.assert_array_equal(predict_churn(probabilities), [0, 1, 1])
        result = scores([0, 1, 0], probabilities)
        self.assertEqual((result["tn"], result["fp"], result["fn"], result["tp"]),
                         (1, 1, 0, 1))

    def test_invalid_target_and_duplicate_ids_rejected(self):
        bad = self.raw.copy()
        bad.loc[0, "Churn"] = "Unknown"
        with self.assertRaises(ValueError):
            validate_data(bad)
        bad = self.raw.copy()
        bad.loc[0, "customerID"] = bad.loc[1, "customerID"]
        with self.assertRaises(ValueError):
            validate_data(bad)

    def test_structural_missing_rule_and_no_input_mutation(self):
        frame = self.raw.iloc[:3].copy()
        frame.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
        frame.loc[1, ["tenure", "TotalCharges"]] = [10, " "]
        before = frame.copy(deep=True)
        clean = prepare_frame(frame)
        self.assertEqual(clean.loc[0, "TotalCharges"], 0)
        self.assertTrue(pd.isna(clean.loc[1, "TotalCharges"]))
        pd.testing.assert_frame_equal(frame, before)

    def test_predictors_exclude_target_identifiers_and_audit_fields(self):
        features = make_features(self.raw)
        self.assertTrue(set(["Churn", "customerID", "gender", "SeniorCitizen"])
                        .isdisjoint(features.columns))
        self.assertEqual(features.shape, (7043, 18))
        self.assertTrue(features.ServiceCount.between(0, 6).all())

    def test_preprocessing_uses_training_statistics_only(self):
        train = self.raw.iloc[:80].drop(columns="Churn").copy()
        train.loc[0, "MonthlyCharges"] = np.nan
        y = self.raw.iloc[:80].Churn.map({"No": 0, "Yes": 1})
        pipe = build_pipeline(LogisticRegression(max_iter=3000)).fit(train, y)
        numeric = pipe.named_steps["preprocess"].named_transformers_["num"]
        expected = make_features(train)[NUMERIC].median().to_numpy()
        np.testing.assert_allclose(numeric.named_steps["impute"].statistics_, expected)
        old_mean = numeric.named_steps["scale"].mean_.copy()
        future = train.iloc[:2].copy()
        future["MonthlyCharges"] = 99999.0
        future["PaymentMethod"] = "Unseen payment method"
        result = pipe.predict_proba(future)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result.sum(axis=1), 1)
        np.testing.assert_array_equal(numeric.named_steps["scale"].mean_, old_mean)

    @unittest.skipUnless(
        all((ROOT / "outputs" / name).exists() for name in [
            "split_manifest.csv", "test_predictions.csv", "models/selected_pipeline.joblib"
        ]),
        "Run python run_coursework.py first to generate local files",
    )
    def test_saved_results_and_model_reproduce(self):
        out = ROOT / "outputs"
        manifest = pd.read_csv(out / "split_manifest.csv")
        self.assertEqual(manifest.row_index.nunique(), 7043)
        self.assertEqual(manifest.split.value_counts().to_dict(), {"train": 5634, "test": 1409})
        predictions = pd.read_csv(out / "test_predictions.csv")
        self.assertEqual(set(predictions.row_index), set(manifest.loc[manifest.split.eq("test"), "row_index"]))
        comparison = pd.read_csv(out / "model_comparison.csv")
        for _, row in comparison.loc[comparison.setting.ne("Reference")].iterrows():
            actual = scores(predictions.actual, predictions[f"{row.model} | {row.setting}"])
            for metric, value in actual.items():
                self.assertAlmostEqual(row[metric], value, places=10)
        selection = json.loads((out / "selection_before_test.json").read_text())
        cv = pd.read_csv(out / "cross_validation.csv")
        tuned = cv.loc[cv.setting.eq("Tuned")]
        self.assertEqual(selection["selected_model"], tuned.loc[tuned.cv_ap_mean.idxmax(), "model"])
        model = joblib.load(out / "models/selected_pipeline.joblib")
        x = self.raw.iloc[predictions.row_index].drop(columns="Churn")
        np.testing.assert_allclose(model.predict_proba(x)[:, 1],
            predictions[f"{selection['selected_model']} | Tuned"], rtol=1e-12, atol=1e-12)
        info = json.loads((out / "run_info.json").read_text())
        self.assertEqual(info["dataset_sha256"], DATA_SHA256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
