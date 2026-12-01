import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from M4_TriViewEnsemble.deployable_judge.judge import fit_deployable_judge
from M4_TriViewEnsemble.deployable_judge.fit_and_evaluate import main as evaluate_main


class DeployableJudgeTests(unittest.TestCase):
    def calibration_frame(self):
        rng = np.random.default_rng(42)
        labels = np.tile([0, 1], 50)
        return pd.DataFrame({
            "label": labels,
            "m1": labels + rng.normal(0, 0.5, len(labels)),
            "m2": labels + rng.normal(0, 0.8, len(labels)),
            "m3": labels + rng.normal(0, 0.7, len(labels)),
        })

    def test_single_sample_prediction_is_independent_of_inference_batch(self):
        judge, _ = fit_deployable_judge(self.calibration_frame())
        single = judge.predict_methods([0.4], [0.6], [0.5])
        batch = judge.predict_methods([0.4, 100], [0.6, -100], [0.5, 50])
        for method in single:
            self.assertEqual(single[method][0], batch[method][0])

    def test_fitting_returns_complete_methods_and_oof_selection_score(self):
        frame = self.calibration_frame()
        judge, oof = fit_deployable_judge(frame)
        methods = judge.predict_methods(frame.m1, frame.m2, frame.m3)
        self.assertEqual(set(methods), {
            "m1", "m2", "m3", "equal_m1_m2", "equal_m1_m3",
            "equal_m2_m3", "equal_all", "learned_logistic",
        })
        self.assertEqual(len(oof), len(frame))
        self.assertTrue(0 <= judge.internal_oof_auc <= 1)

    def test_end_to_end_preserves_masked_validation_predictions(self):
        rng = np.random.default_rng(7)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = {}
            for split, count, masked in (("calibration", 100, 0), ("validation", 20, 4)):
                labels = np.tile([0, 1], count // 2).astype(float)
                if masked:
                    labels[-masked:] = np.nan
                ids = [f"{split}-{index}" for index in range(count)]
                membership = [
                    ("member" if label == 1 else "non-member")
                    if np.isfinite(label) else None for label in labels
                ]
                signal = np.nan_to_num(labels, nan=0.5)
                frames = {
                    "m1": pd.DataFrame({
                        "sample_id": ids, "membership": membership,
                        "score": np.clip(signal + rng.normal(0, 0.3, count), 0, 1),
                    }),
                    "m2": pd.DataFrame({
                        "sample_id": ids, "y": labels,
                        "probe_52": np.clip(signal + rng.normal(0, 0.5, count), 0, 1),
                    }),
                    "m3": pd.DataFrame({
                        "sample_id": ids, "label_visible": labels,
                        "p_member": np.clip(signal + rng.normal(0, 0.4, count), 0, 1),
                    }),
                }
                for expert, frame in frames.items():
                    path = root / f"{split}_{expert}.csv"
                    frame.to_csv(path, index=False)
                    paths[(split, expert)] = path
            output = root / "output"
            arguments = []
            for split in ("calibration", "validation"):
                for expert in ("m1", "m2", "m3"):
                    arguments += [f"--{split}-{expert}", str(paths[(split, expert)])]
            evaluate_main(arguments + [
                "--output-dir", str(output), "--bootstrap", "10", "--seed", "42",
            ])
            predictions = pd.read_parquet(output / "validation_predictions.parquet")
            metrics = pd.read_csv(output / "validation_metrics.csv")
        self.assertEqual(len(predictions), 20)
        self.assertEqual(int(predictions.label.isna().sum()), 4)
        self.assertEqual(len(metrics), 8)


if __name__ == "__main__":
    unittest.main()
