import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

STATISTICS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STATISTICS_DIR))

from analyze_part1 import analyze, load_data


class Part1HolidayAnalysisTests(unittest.TestCase):
    def test_load_data_preserves_no_holiday_category_and_blank_as_missing(self):
        source = (
            "holiday,temp,rain_1h,snow_1h,clouds_all,weather_main,"
            "weather_description,date_time,traffic_volume\n"
            "None,,0,0,25,Clear,sky is clear,2016-01-01 00:00:00,1000\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "traffic.csv"
            path.write_text(source, encoding="utf-8")
            loaded = load_data(path)

        self.assertEqual(loaded.loc[0, "holiday"], "None")
        self.assertTrue(pd.isna(loaded.loc[0, "temp"]))

    def test_holiday_comparison_uses_calendar_dates_and_records_missing_dates(self):
        data = pd.DataFrame(
            [
                {
                    "holiday": "None",
                    "temp": 267.0,
                    "rain_1h": 0.0,
                    "snow_1h": 0.0,
                    "clouds_all": 25,
                    "weather_main": "Clear",
                    "weather_description": "sky is clear",
                    "date_time": pd.Timestamp("2016-01-01 01:00:00"),
                    "traffic_volume": 1000,
                },
                {
                    "holiday": "None",
                    "temp": 295.0,
                    "rain_1h": 0.0,
                    "snow_1h": 0.0,
                    "clouds_all": 30,
                    "weather_main": "Clear",
                    "weather_description": "sky is clear",
                    "date_time": pd.Timestamp("2016-09-05 01:00:00"),
                    "traffic_volume": 1200,
                },
            ]
        )

        result = analyze(data)
        holidays = result["holiday"].set_index(["holiday", "year"])

        self.assertEqual(len(holidays), 6)
        self.assertEqual(holidays.loc[("New Year's Day", 2015), "records"], 0)
        self.assertEqual(holidays.loc[("New Year's Day", 2016), "records"], 1)
        self.assertEqual(holidays.loc[("New Year's Day", 2016), "mean_temp_k"], 267.0)
        self.assertEqual(holidays.loc[("Labor Day", 2016), "records"], 1)


if __name__ == "__main__":
    unittest.main()
