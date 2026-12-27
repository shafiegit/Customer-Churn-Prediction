import unittest

import numpy as np

from src.evaluation import scores


class MetricsTest(unittest.TestCase):
    def test_positive_class_and_boundary(self):
        result = scores([0, 0, 1, 1, 1], np.array([0.1, 0.7, 0.5, 0.9, 0.2]))
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 2])
        self.assertAlmostEqual(result["recall"], 2 / 3)

    def test_no_alerts(self):
        result = scores([0, 1], np.array([0.1, 0.2]))
        self.assertEqual(result["precision"], 0)
        self.assertEqual(result["roc_auc"], 1)
