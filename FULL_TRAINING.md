# Train NAP + LSC+ with negative loss

This guide reproduces the package's negative-loss pairwise experiment for
Python. Run every command from the repository root in the same environment.
For another language, replace both `Python` and `python` consistently.

The workflow is expensive: it runs StarCoder2-3B for negative loss and NAP,
then trains Qwen2.5-0.5B-Instruct with LoRA. The recorded experiments used an
NVIDIA A100 80 GB. The paper does not report wall-clock runtime.

## 1. Install the environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Download the public data

```bash
python prepare_dataset.py \
  --language Python \
  --output-dir data/python
```

This creates `data/python/train.parquet` and
`data/python/validation.parquet`.

## 3. Create the training-only calibration split

```bash
python -m TriMIA.deployable_judge.prepare_calibration \
  --source-train data/python/train.parquet \
  --output-dir data/python_calibration \
  --folds 5 \
  --calibration-fold 0 \
  --seed 42
```

The split uses 80% of the labelled training files for fitting and 20% for
calibration, grouped by content as described in the paper.

## 4. Compute negative loss for the full data

```bash
python -m Negative_Loss_Augmentation.extract_loss \
  --dataset-dir data/python \
  --output-dir outputs/python/full_loss \
  --device cuda \
  --dtype bfloat16

python -m Negative_Loss_Augmentation.prepare_inputs \
  --dataset-dir data/python \
  --train-features outputs/python/full_loss/train_a_scores.parquet \
  --validation-features outputs/python/full_loss/validation_a_scores.parquet \
  --output-dir outputs/python/full_inputs
```

## 5. Compute negative loss for the calibration data

```bash
python -m Negative_Loss_Augmentation.extract_loss \
  --dataset-dir data/python_calibration \
  --output-dir outputs/python/calibration_loss \
  --device cuda \
  --dtype bfloat16

python -m Negative_Loss_Augmentation.prepare_inputs \
  --dataset-dir data/python_calibration \
  --train-features outputs/python/calibration_loss/train_a_scores.parquet \
  --validation-features outputs/python/calibration_loss/validation_a_scores.parquet \
  --output-dir outputs/python/calibration_inputs
```

## 6. Train NAP for validation

```bash
python -m NAP.train \
  --input-dir outputs/python/full_inputs/M3 \
  --language Python \
  --train-per-class 10000 \
  --eval-all-rows \
  --max-length 1024 \
  --candidate-layer-count 8 \
  --top-k 5 \
  --weighting-mode code-ngrams \
  --include-a-score \
  --device cuda \
  --dtype bfloat16 \
  --seed 42 \
  --output-dir outputs/python/full_nap
```

## 7. Train NAP for held-out calibration

```bash
python -m NAP.train \
  --input-dir outputs/python/calibration_inputs/M3 \
  --language Python \
  --train-per-class 10000 \
  --eval-all-rows \
  --max-length 1024 \
  --candidate-layer-count 8 \
  --top-k 5 \
  --weighting-mode code-ngrams \
  --include-a-score \
  --device cuda \
  --dtype bfloat16 \
  --seed 42 \
  --output-dir outputs/python/calibration_nap
```

## 8. Train LSC+ for validation

```bash
python -m LSC_plus.train \
  --input-dir data/python \
  --language Python \
  --output-dir outputs/python/full_lsc_plus \
  --aux-train-predictions outputs/python/full_loss/train_a_scores.parquet \
  --aux-validation-predictions outputs/python/full_loss/validation_a_scores.parquet \
  --aux-train-column a_score \
  --aux-validation-column a_score \
  --auxiliary-score-name "StarCoder2-3B negative-loss score" \
  --dtype bfloat16 \
  --resume
```

## 9. Train LSC+ for held-out calibration

```bash
python -m LSC_plus.train \
  --input-dir data/python_calibration \
  --language Python \
  --output-dir outputs/python/calibration_lsc_plus \
  --aux-train-predictions outputs/python/calibration_loss/train_a_scores.parquet \
  --aux-validation-predictions outputs/python/calibration_loss/validation_a_scores.parquet \
  --aux-train-column a_score \
  --aux-validation-column a_score \
  --auxiliary-score-name "StarCoder2-3B negative-loss score" \
  --dtype bfloat16 \
  --resume
```

## 10. Fit and evaluate NAP + LSC+

```bash
python -m TriMIA.fuse_nap_lsc_plus \
  --calibration-nap outputs/python/calibration_nap/final_evaluation_predictions.csv \
  --calibration-lsc-plus outputs/python/calibration_lsc_plus/validation_predictions.csv \
  --validation-nap outputs/python/full_nap/final_evaluation_predictions.csv \
  --validation-lsc-plus outputs/python/full_lsc_plus/validation_predictions.csv \
  --output-dir outputs/python/nap_lsc_plus
```

The final directory contains:

- `predictions.csv`: NAP, LSC+, and fused scores;
- `metrics.csv`: validation metrics on visible labels;
- `fusion.joblib`: frozen percentile calibrators and logistic fusion.

Validation labels are used to report metrics, not to fit the judges or fusion.
The public validation results remain exploratory, as stated in the paper.
