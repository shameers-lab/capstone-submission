import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from part3_machine_learning.feature_utils import (
    MODEL_FEATURES,
    add_model_features,
    chronological_split,
    create_targets,
    impute_weather_from_training,
    load_raw_model_data,
    load_processed_data,
)


class FeatureUtilsTests(unittest.TestCase):
    def setUp(self) -> None:
        weather = ["Clear", "Rain", "Clear", "Fog"]
        self.data = pd.DataFrame(
            {
                "date_time": pd.date_range("2020-01-06", periods=4, freq="h"),
                "holiday": ["Unknown"] * 4,
                "temp": [280.0, 281.0, 282.0, 283.0],
                "rain_1h": [0.0, 1.0, 0.0, 0.0],
                "snow_1h": [0.0] * 4,
                "clouds_all": [0, 0, 80, 0],
                "weather_main": weather,
                "traffic_volume": [10, 20, 30, 40],
            }
        )

    def test_quartile_boundaries_and_proxy_definition(self) -> None:
        result, thresholds = create_targets(self.data, (10, 20, 30))

        self.assertEqual(
            result["congestion_category"].tolist(),
            ["Low", "Medium", "High", "Severe"],
        )
        self.assertEqual(result["proxy_accident_risk"].tolist(), [0, 0, 1, 1])
        self.assertEqual(thresholds, {"q1": 10, "q2": 20, "q3": 30})

    def test_supervised_predictors_exclude_volume_and_derived_targets(self) -> None:
        forbidden = {
            "traffic_volume",
            "congestion_category",
            "proxy_accident_risk",
        }
        self.assertTrue(forbidden.isdisjoint(MODEL_FEATURES))

    def test_time_features_are_cyclical_and_day_type_is_explicit(self) -> None:
        result = add_model_features(self.data)

        self.assertAlmostEqual(result.loc[0, "hour_sin"], 0.0, places=10)
        self.assertAlmostEqual(result.loc[0, "hour_cos"], 1.0, places=10)
        self.assertEqual(result.loc[0, "hour"], 0)
        self.assertEqual(result.loc[0, "day_type"], "Weekday")

    def test_source_no_holiday_label_maps_to_existing_model_category(self) -> None:
        no_holiday = self.data.iloc[[0]].copy()
        no_holiday.loc[:, "holiday"] = "None"

        model_features = add_model_features(no_holiday)

        self.assertEqual(model_features.loc[0, "holiday"], "Unknown")

    def test_physically_impossible_precipitation_is_imputed_input_not_dropped_row(self) -> None:
        invalid = self.data.iloc[[0]].copy()
        invalid.loc[:, "rain_1h"] = 9831.3
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "processed.csv"
            invalid.to_csv(path, index=False)
            result = load_processed_data(path)

        self.assertEqual(len(result), 1)
        self.assertTrue(pd.isna(result.loc[0, "rain_1h"]))
        self.assertEqual(result.attrs["part3_invalid_weather_counts"]["rain_1h"], 1)

    def test_raw_cleaning_preserves_invalid_weather_for_training_only_imputation(self) -> None:
        rows = self.data.copy()
        rows["weather_description"] = "description"
        rows.loc[0, "temp"] = 0
        rows.loc[3, "temp"] = 350
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "raw.csv"
            rows.to_csv(path, index=False)
            raw = load_raw_model_data(path)
        self.assertTrue(pd.isna(raw.loc[0, "temp"]))
        later = pd.concat([raw.iloc[3:], raw.iloc[[0]]], ignore_index=True)
        later.loc[1, "date_time"] = pd.Timestamp("2020-02-01")
        (train, test), values = impute_weather_from_training(raw.iloc[:3], later)
        self.assertEqual(train.loc[0, "temp"], 281.5)
        self.assertEqual(test.loc[0, "temp"], 350)
        self.assertEqual(test.loc[1, "temp"], 281.5)
        self.assertEqual(values["temperature_month_medians"]["1"], 281.5)

    def test_chronological_split_keeps_equal_timestamps_together(self) -> None:
        rows = pd.DataFrame({
            "date_time": pd.to_datetime([
                "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
                "2020-01-05", "2020-01-06", "2020-01-06", "2020-01-07",
                "2020-01-08", "2020-01-09",
            ])
        })
        train, validation, test = chronological_split(rows)
        self.assertLess(train.date_time.max(), validation.date_time.min())
        self.assertLess(validation.date_time.max(), test.date_time.min())
        self.assertEqual(len(train) + len(validation) + len(test), len(rows))

    def test_api_prediction_reports_loaded_model_version(self) -> None:
        from part3_machine_learning.deployment import app as deployment

        request = deployment.PredictionRequest(
            date_time="2018-04-17T15:00:00",
            temp=280,
            rain_1h=0,
            snow_1h=0,
            clouds_all=10,
            weather_main="Clear",
        )
        with patch.object(deployment, "MODEL_VERSION", "test-version"):
            result = deployment.predict(request)
        self.assertEqual(result["model_version"], "test-version")
        self.assertGreaterEqual(result["proxy_probability"], 0)
        self.assertLessEqual(result["proxy_probability"], 1)

    def test_group_errors_distinguish_undefined_from_zero_metrics(self) -> None:
        from part3_machine_learning.train_models import group_error_metrics

        rows = pd.concat([self.data.iloc[[0]]] * 120, ignore_index=True)
        rows["date_time"] = pd.to_datetime(
            ["2020-01-06 03:00:00"] * 30
            + ["2020-01-06 22:00:00"] * 30
            + ["2020-01-06 12:00:00"] * 30
            + ["2020-01-06 08:00:00"] * 30
        )
        features = add_model_features(rows)
        actual = pd.Series([0] * 30 + [1] * 2 + [0] * 28 + [1] * 10 + [0] * 50)
        probabilities = np.array([0.1] * 60 + [0.9] * 15 + [0.1] * 15 + [0.9] * 5 + [0.1] * 25)
        classifier = Mock()
        classifier.predict_proba.return_value = np.column_stack([1 - probabilities, probabilities])
        regressor = Mock()
        regressor.predict.return_value = np.zeros(120)

        result = group_error_metrics(classifier, regressor, features, actual, rows["traffic_volume"])
        overnight = result["time_band"]["Overnight"]
        self.assertEqual(overnight["proxy_actual_positives"], 0)
        self.assertEqual(overnight["proxy_predicted_positives"], 0)
        self.assertIsNone(overnight["proxy_precision"])
        self.assertIsNone(overnight["proxy_recall"])
        self.assertIsNone(overnight["proxy_f1"])
        evening = result["time_band"]["Evening"]
        self.assertEqual(evening["proxy_actual_positives"], 2)
        self.assertIsNone(evening["proxy_precision"])
        self.assertEqual(evening["proxy_recall"], 0.0)
        self.assertEqual(evening["proxy_f1"], 0.0)
        am_peak = result["time_band"]["AM peak"]
        self.assertEqual(am_peak["proxy_precision"], 0.0)
        self.assertIsNone(am_peak["proxy_recall"])
        self.assertEqual(am_peak["proxy_f1"], 0.0)
        midday = result["time_band"]["Midday"]
        self.assertEqual(midday["proxy_true_positives"], 10)
        self.assertAlmostEqual(midday["proxy_precision"], 2 / 3)
        self.assertEqual(midday["proxy_recall"], 1.0)
        self.assertAlmostEqual(midday["proxy_f1"], 0.8)


if __name__ == "__main__":
    unittest.main()
