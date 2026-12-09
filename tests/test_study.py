import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bikeforecast.data import DATA_PATH, FEATURES, TARGET, load_examples, scenario_features
from bikeforecast.model import RIDGE, TEST_START, WEEK_AGO, YESTERDAY, evaluate, predict


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(DATA_PATH, index_col="dteday", parse_dates=["dteday"])
        cls.examples = load_examples()
        cls.result = evaluate(cls.examples)

    def test_lag_features_are_read_from_prior_dates(self):
        for day, row in self.examples.iterrows():
            for days in (1, 7):
                self.assertEqual(row[f"lag_{days}"], self.raw.loc[day - pd.Timedelta(days=days), "cnt"])
        self.assertFalse({"casual", "registered", "cnt", TARGET}.intersection(FEATURES))

    def test_a_changed_target_cannot_change_its_own_features(self):
        day = TEST_START
        changed = self.raw.copy()
        changed.loc[day, "cnt"] += 2000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "changed.csv"
            changed.to_csv(path)
            new_examples = load_examples(path)
        pd.testing.assert_series_equal(new_examples.loc[day, FEATURES], self.examples.loc[day, FEATURES])
        self.assertEqual(new_examples.loc[day + pd.Timedelta(days=1), "lag_1"], changed.loc[day, "cnt"])

    def test_training_never_uses_later_target_values(self):
        modified = self.examples.copy()
        modified.loc[modified.index >= TEST_START, TARGET] *= 2
        new = evaluate(modified)
        self.assertLess(self.result.train.index.max(), self.result.test.index.min())
        self.assertEqual((len(self.result.train), len(self.result.test)), (540, 184))
        pd.testing.assert_series_equal(self.result.predictions[RIDGE], new.predictions[RIDGE])

    def test_scenario_and_batch_features_agree(self):
        day = self.result.test.index[-1]
        row = self.result.test.loc[day]
        form = scenario_features(day.date(), int(row["lag_1"]), int(row["lag_7"]), bool(row["holiday"]))
        np.testing.assert_allclose(form.iloc[0], row[FEATURES])
        self.assertAlmostEqual(predict(self.result.model, form)[0], self.result.predictions.loc[day, RIDGE])

    def test_both_baselines_are_scored(self):
        scored = self.result.metrics
        self.assertEqual(set(scored.index), {RIDGE, YESTERDAY, WEEK_AGO})
        self.assertEqual(set(scored.columns), {"MAE", "RMSE"})
        self.assertTrue(np.isfinite(scored.to_numpy()).all())

    def test_rejects_a_calendar_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gap.csv"
            self.raw.iloc[[*range(10), *range(11, len(self.raw))]].to_csv(path)
            with self.assertRaisesRegex(ValueError, "Missing calendar days"):
                load_examples(path)
