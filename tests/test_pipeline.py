import json
import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data import FEATURES, MODEL, REPORT, ROOT, load, verify
from src.evaluation import scores
from src.modeling import SEED, grouped_folds


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = load()
        cls.x, cls.y = data[FEATURES], data.churn
        cls.bundle = joblib.load(MODEL)
        cls.model = cls.bundle["model"]

    def test_source_and_contract(self):
        with self.assertRaises(ValueError):
            verify(b"changed")
        self.assertEqual(len(self.x), 3150)
        self.assertFalse(set(FEATURES) & {"status", "customer_value", "churn"})
        self.assertEqual(list(self.model.feature_names_in_), FEATURES)

    def test_split_and_saved_predictions(self):
        fit, valid = next(grouped_folds(self.x, self.y, SEED))
        ids = pd.util.hash_pandas_object(self.x, index=False)
        self.assertTrue(set(ids.iloc[fit]).isdisjoint(ids.iloc[valid]))
        actual = scores(self.y.iloc[valid], self.model.predict_proba(self.x.iloc[valid])[:, 1])
        expected = json.loads((REPORT / "test.json").read_text())
        for key, value in actual.items():
            self.assertAlmostEqual(value, expected[key])
        self.assertEqual(len(pd.read_csv(REPORT / "folds.csv")), 25)

    def test_missing_and_unknown_inputs(self):
        row = self.x.iloc[:1].copy()
        row["complains"], row["tariff_plan"], row["call_failure"] = np.nan, 99, np.nan
        probability = self.model.predict_proba(row)
        self.assertAlmostEqual(probability.sum(), 1)

    def test_streamlit_prediction(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.selectbox[0].select("Yes")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        row = {key: bounds[1] for key, bounds in self.bundle["bounds"].items()}
        row.update(complains=1, tariff_plan=1)
        score = self.model.predict_proba(pd.DataFrame([row], columns=FEATURES))[0, 1]
        self.assertEqual(app.metric[0].value, f"{score:.1%}")
