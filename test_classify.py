import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from classify import assemble_pipeline, capture_run, engineer_signal_matrix, obtain_signal_data


class Classify(unittest.TestCase):
    def test_good_and_bad_echoes_are_labelled(self):
        frame = obtain_signal_data(Path("ionosphere.data"))
        self.assertEqual(frame.shape, (351, 35))
        self.assertEqual(frame["signal_class"].value_counts().to_dict(), {1: 225, 0: 126})

    def test_cleaning(self):
        frame = pd.DataFrame({"a": [1, 1, np.inf, 4], "flat": [7, 7, 7, 7], "signal_class": [1, 1, 0, 0]})
        x, y = engineer_signal_matrix(frame)
        self.assertEqual(list(x), ["a"])  # the constant column and the label are gone
        self.assertEqual(len(x), 3)  # the repeated row is gone
        self.assertTrue(np.isnan(x["a"][1]))
        self.assertEqual(y.tolist(), [1, 0, 0])

    def test_scores_come_from_the_test_signals(self):
        x, y = engineer_signal_matrix(obtain_signal_data(Path("ionosphere.data")))
        model, _ = assemble_pipeline("Random Forest", 27)
        model.set_params(learner__n_estimators=20)
        with tempfile.TemporaryDirectory() as folder:
            # Flipped test labels must give a poor score, or the wrong data is being scored.
            scores = []
            for labels in (y[250:], 1 - y[250:]):
                np.random.seed(0)  # the feature ranking draws from the global generator
                scores.append(capture_run(model, x[:250], x[250:], y[:250], labels, "Random Forest", "t", Path(folder)))
        good, flipped = scores
        self.assertGreater(good["accuracy"], 0.8)
        self.assertAlmostEqual(good["accuracy"] + flipped["accuracy"], 1)
        self.assertAlmostEqual(good["roc_auc"] + flipped["roc_auc"], 1)


if __name__ == "__main__":
    unittest.main()
