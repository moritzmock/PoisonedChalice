# Calibrated multi-signal attack (ICSE 2027 example)

## Python-only implementation in this folder

This folder now includes a standalone, resumable **StarCoder2-3B / Python-only**
experiment. See **[RUNNING.md](RUNNING.md)** for setup, GPU cluster submission,
saved-data formats, signal inspection and CPU-only post-hoc ablations. The
[approved plan](PLAN.md) records the scope. Raw dataset snapshots, all 57 numeric
features, checkpoints, models, diagnostics and results stay under this folder by
default. No GPU extraction is implied by the presence of the implementation.
See [STATUS.md](STATUS.md) for the saved dataset counts and verification performed.

The remainder of this README documents the **original archived submission**;
its multi-language results and commands refer to `../PoisonedChalice_Submission`,
not to the new Python-only experiment.

## Purpose and provenance

This directory documents the **52-signal Poisoned Chalice ICSE 2027 example submission**. It is a supervised attack that extracts many model-response statistics from each file, rescales them using the unlabeled evaluation batch, and combines them with a classifier trained on public labels. A future agent should be able to enumerate the signals, understand precisely how a score is made, reproduce the archived tables when features are available, and identify limits before adapting the method.

The original material is in this repository:

| Artifact | Repository-relative path from this README | Role |
| --- | --- | --- |
| Original package guide | [`../PoisonedChalice_Submission/README.md`](../PoisonedChalice_Submission/README.md) | Authors' setup, reproduction instructions, and limitations |
| Paper PDF and source | [`../PoisonedChalice_Submission/paper/`](../PoisonedChalice_Submission/paper/) | Method, evaluation, and LaTeX source |
| Signal extraction | [`../PoisonedChalice_Submission/pc_attack/features.py`](../PoisonedChalice_Submission/pc_attack/features.py) | Defines and computes all features |
| Calibration and application | [`../PoisonedChalice_Submission/pc_attack/classifier.py`](../PoisonedChalice_Submission/pc_attack/classifier.py) | Per-batch normalization, feature groups, classifier application |
| Inference command | [`../PoisonedChalice_Submission/run_attack.py`](../PoisonedChalice_Submission/run_attack.py) | Loads data/model and writes `sample_id,score` |
| Feature extraction command | [`../PoisonedChalice_Submission/extract_features.py`](../PoisonedChalice_Submission/extract_features.py) | Sharded offline extraction with labels for evaluation |
| Experiment script | [`../PoisonedChalice_Submission/evaluate.py`](../PoisonedChalice_Submission/evaluate.py) | Baselines, cross-validation, ablations, transfer, and saved model |
| Fitted attack and saved tables | [`../PoisonedChalice_Submission/models/`](../PoisonedChalice_Submission/models/), [`../PoisonedChalice_Submission/results/`](../PoisonedChalice_Submission/results/) | `attack.joblib` and reported outputs |
| Kaggle-ready copy | [`../PoisonedChalice_Submission/kaggle_dataset/`](../PoisonedChalice_Submission/kaggle_dataset/) | Duplicated code and fitted classifier for upload |

Absolute original path in this workspace: `/Users/moritzmock/PycharmProjects/starterkit-ICSE2027/PoisonedChalice_Submission/`. The source files in `kaggle_dataset/pc_attack/` matched the main `pc_attack/` files at inspection time. This is a different approach from the 2026 SERSEM/LUMIA reference in the sibling method directory: its main classifier consumes output-distribution statistics and one gradient statistic, not pooled hidden-layer activations.

## Problem and score flow

For each code file, return a continuous score where **higher means more likely to be a training member**. The attack has access to the target causal language model and its token logits. It also tries to calculate a gradient through the model's last decoder block. A classifier trained once on labeled **StarCoder2-3B** examples combines these measurements; it is then applied to new files, including files evaluated with other target models.

The implementation has four stages:

1. **Extract per-file measurements.** Tokenize at most 2,048 tokens, subject to the model and tokenizer's shorter context limits. A forward pass provides next-token logits. The code calculates the loss gradient with respect to the final decoder block if that block can be identified; this adds a backward computation. It freezes all other model parameters and never updates the target model.
2. **Compute prefix statistics.** The model is causal, so statistics for the first 512 and 1,024 tokens can be obtained from that same forward pass, along with the 2,048-token statistics. For short files, the prefixes may refer to the same available tokens and therefore be redundant.
3. **Calibrate without evaluation labels.** Each numeric feature is transformed and standardized to zero mean/unit variance **within the current batch, separately for each language**, then clipped to `[-6, 6]`. Missing values are filled by the batch median or zero. This makes feature scales more comparable across target models.
4. **Apply the saved classifier.** A fitted histogram gradient-boosting classifier combines the calibrated features into a member-like score. `run_attack.py` writes `sample_id,score`; it does not read membership labels at inference time.

“Label-free” in the original README describes **feature extraction and inference**. The classifier itself was trained using membership labels, so the overall method is supervised.

## Exact feature inventory: 52 signals plus 5 length fields

`features.py` defines prefix lengths `L = 512, 1024, 2048`. For each prefix it emits **17 statistics**:

| Per-prefix statistic | Count | Output names, with `_<L>` suffix | Interpretation |
| --- | ---: | --- | --- |
| Mean negative log probability | 1 | `loss` | Ordinary next-token prediction loss; lower often suggests member |
| Min-K% log probabilities | 5 | `mink5`, `mink10`, `mink20`, `mink30`, `mink50` | Mean of the least likely 5/10/20/30/50% of observed tokens |
| Min-K%++ normalized scores | 3 | `minkpp10`, `minkpp20`, `minkpp50` | Lowest normalized observed-token scores relative to each position's full predicted distribution |
| Mean normalized score | 1 | `zscore` | Mean of those position-wise normalized observed-token scores |
| Compression-normalized loss | 1 | `zlib` | Sum of negative log probabilities divided by compressed prefix size in bits |
| Distribution and rank statistics | 6 | `ent`, `top1`, `top5`, `lpstd`, `lpq10`, `lpq50` | Mean entropy; fraction of correct tokens ranked first/in top five; spread and quantiles of observed-token log probabilities |

Thus `17 × 3 = 51` prefix statistics, plus **`gnorm`**, the L2 norm of the cross-entropy gradient for the final decoder block, equals **52 signals**. `gnorm` is `NaN` if that block is unavailable or the gradient calculation fails. The code catches a gradient-path runtime failure by rerunning a forward pass without gradients; “one forward pass” is the normal path, not an unconditional guarantee.

The extractor also emits **five length-related fields**: `nchar`, `ntok_total`, `ntok_512`, `ntok_1024`, and `ntok_2048`. The fitted final attack uses **all 57 numeric columns** (`52 + 5`). The paper describes these as “52 signals plus two length covariates”; the actual selected feature set has five columns representing character count, total token count, and three capped token counts. The three capped counts are closely related to total token count.

Many of the 52 statistics are correlated. Different `k` values and prefix lengths are variants of the same underlying token probabilities. Feature count therefore does not mean 52 independent sources of membership evidence.

## Training, evaluation, and transfer

The public release used here is `Poisoned-Chalice/ICSE-2027-public`, with five case-sensitive language configurations: `Go`, `Java`, `Python`, `Ruby`, `Rust`. The archived summary reports **49,040 training files**, **2,500 validation files with visible labels**, and **2,500 masked validation files**. Labels are Stack-corpus overlap proxies, not verification that every tested model trained on each labeled file.

`evaluate.py` compares five candidate classifiers using **five-fold cross-validation on the training split**. Candidates include logistic regression and histogram gradient boosting, each with or without length information. The selected model is **histogram gradient boosting, depth 4, 300 iterations, learning rate 0.04, with all 57 features**. Its reported mean training cross-validation AUC is **0.6504**. The final `models/attack.joblib` contains this fitted model and its ordered feature names.

The labeled validation half is used for the paper's performance table. The masked half is scored without using its labels. Separate features from three other target models are used to test transfer of the **same classifier**, not to retrain it: StarCoder2-7B, Mellum-4B, and DeepSeek-Coder-1.3B. The method's score on another model depends on its logits and evaluation-batch calibration; the target model's own training data may differ from the Stack-overlap labels.

## Archived results and their meaning

The `results/` directory contains generated CSV tables, `summary.json`, and masked validation predictions. On the labeled validation half, `table_main.csv` reports the mean **per-language** AUC shown below (the mean of five language AUCs, not one pooled AUC):

| Method | Mean AUC |
| --- | ---: |
| Final 57-field boosted classifier | **0.6522** |
| zlib ratio | 0.5970 |
| Min-K%++ (`k=20`) | 0.5918 |
| Min-K% (`k=20`) | 0.5715 |
| Loss | 0.5636 |

The reported 95% bootstrap interval for the final mean is **0.6304–0.6722**. `table_heldout_models.csv` reports mean AUC **0.6605** on StarCoder2-7B, **0.7041** on Mellum-4B, and **0.6002** on DeepSeek-Coder-1.3B. These are checks on public validation files, not a Stage-2 competition score. The paper states that the competition's novelty term was not evaluated.

The ablations are informative: the gradient alone is close to chance (about **0.51** in the linear group ablation), and removing it from the **linear** attack changes mean AUC from **0.6321** to **0.6259**. The first-512-token linear attack has mean AUC **0.6282**, versus **0.6215** for the first-2,048-token version. These ablations do not show that the same changes help or hurt the final boosted classifier; their code deliberately uses logistic regression for a simpler comparison.

The archived extracted feature Parquet files are **omitted**, so the tables cannot be recomputed offline from this folder alone. Regenerate the features with `extract_features.py` and the original model/dataset, or obtain the missing feature files. The supplied fitted classifier, results tables, and prediction CSV are present; these are reported artifacts, not an independent rerun in this workspace.

The paper source still contains a placeholder for the Kaggle Stage-1 leaderboard score. Do not present the validation AUC above as a leaderboard result.

## How to run and reproduce

Install the original package's `requirements.txt` with a PyTorch build suited to the CUDA host. The authors report Python 3.12, transformers 4.52.4, and PyTorch 2.14.1+cu130 on an aarch64 GPU node. The package has **not** been tested in the organisers' container, on an A100, or on Kaggle. A model download and a sufficiently large GPU are needed for live extraction.

From the original package directory, the inference command has this shape:

```bash
python run_attack.py \
  --model bigcode/starcoder2-3b \
  --dataset Poisoned-Chalice/ICSE-2027-public \
  --config Python,Go,Java,Ruby,Rust \
  --split validation \
  --out predictions.csv
```

`--model` also accepts a local model directory, and `--dataset` accepts a local Parquet/JSON/JSONL file. `--features-out` writes extracted feature rows for inspection. The included notebook and `kaggle_dataset/` are intended as submission wrappers. `extract_features.py` shards public data across workers; `evaluate.py` expects those feature Parquet files and regenerates tables and the fitted classifier. The exact commands are in the original package README linked above.

Once the original feature files have been regenerated under `features/`, the archived paper tables can be regenerated from the original package directory with:

```bash
python evaluate.py \
  --features 'features/sc2-3b_s*.parquet' \
  --heldout 'sc2-7b=features/sc2-7b_s*.parquet' \
  --heldout 'mellum4b=features/mellum4b_s*.parquet' \
  --heldout 'dsc13b=features/dsc13b_s*.parquet' \
  --out results --models-dir models
```

This command **overwrites** the original `results/` tables and `models/attack.joblib`; use a separate output and model directory when preserving the archived artifacts matters.

**Batch dependence:** `prepare()` computes each feature's mean and standard deviation from the **current evaluation set**. Scoring one file by itself makes its standardized features zero, producing a largely constant score. Keep a meaningful evaluation batch (ideally hundreds of files per language) together and record its composition; changing the batch can change a file's score. When using a local mixed-language file without `--config`, `run_attack.py` labels the whole batch `all`, so per-language calibration is lost unless the loader is adapted.

**Failure behavior:** An out-of-memory file is reduced to length fields; missing signal columns are imputed at application time. A file with fewer than two tokens similarly has only length fields. The last-block gradient is optional. Count and report these cases before comparing AUCs.

## Starting points for a future agent

1. Decide whether the objective is to **reuse the 57-field submitted attack**, **study the 52 raw signals**, or **build a leaner method**. Preserve the original package as a reference.
2. To compare methods, use identical files, model checkpoints, token limits, and language splits. Keep validation labels out of feature extraction and batch calibration. Preserve the same orientation: higher score means more likely member.
3. Run group ablations for the **final boosted model** if claiming that a particular signal group helps it. The archived group-ablation table applies to a linear model.
4. Check transfer with a truly unseen model and report per-language AUC and confidence intervals. Public-validation transfer is evidence, not a guarantee on the hidden competition model.
5. Measure extraction cost including the backward gradient step and feature-table memory; “one forward pass” alone understates that cost.
6. Keep metadata about model revision, precision, tokenizer, context cap, dataset revision, batch composition, and missing-feature counts. Scores depend on these choices.

Original research artifacts remain at the package paths above. The standalone
Python-only implementation added here is documented in [RUNNING.md](RUNNING.md).
