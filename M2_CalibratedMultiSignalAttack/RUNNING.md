# Full Python / StarCoder2-3B experiment

**Current default:** fit the fixed reference depth-4 boosted classifier on the
entire training split and evaluate on the existing validation split. No internal
training split is made (`--folds 0`). `--ablations` retrains every subset on all
training files and compares validation scores. Validation permutation importance
is saved as `diagnostics/validation_permutation_importance.csv`. Training-CV
selection, held-out-fold importance and CV ablations described below are optional
and require `--folds 5`. Repeated validation comparisons are exploratory.


All code is self-contained in this folder. The original submission in the parent
directory is untouched. Default paths are relative to this folder's absolute
location, not the shell's working directory. There is no language/model sweep.
Commands below assume the repository root unless they explicitly change directory.

## Setup

Use the cluster's existing virtual environment with a CUDA-compatible PyTorch
build, then install these additional requirements without replacing that build:

```bash
python -m pip install -r M2_CalibratedMultiSignalAttack/requirements.txt
```

The code records installed versions and pins model/dataset commits at the first
run. Bounds in requirements express compatibility, not an exact environment lock;
the recorded environment is checked before adding features to an existing run.
GPU extraction requires gradients and a full-precision or bf16/fp16 model; it does
not use quantization, adapters or model updates.

## Submit on the cluster

Submit from M2 so that even Slurm's initial output/error files stay here:

```bash
cd M2_CalibratedMultiSignalAttack
sbatch run_python.batch
```

The script also resolves its code root when invoked from the repository root,
but Slurm's initial output/error files then follow that submission directory. The batch file
matches the parent's `gpu-pre` / `ml-vuln` setup, one A100 80 GB, eight CPUs and
80 GB RAM. It retains the example's 20-day wall-time request; override it to match
your allocation's limit, for example `sbatch --time=1-00:00:00 ...`.

The venv defaults to `/data/users/momock/PoisonedChalice/env`. Configure it or the
code root at submission if your checkout is elsewhere:

```bash
sbatch --export=ALL,PC_VENV_PATH=/path/to/env,PC_CODE_ROOT=/path/to/M2_CalibratedMultiSignalAttack \
  --chdir=M2_CalibratedMultiSignalAttack \
  M2_CalibratedMultiSignalAttack/run_python.batch
```

By default the job extracts **every Python train and validation row**, then fits
the baselines and computes training-only diagnostics/permutation importance.
Group/prefix ablations are optional, to keep later analysis independent:

```bash
sbatch --chdir=M2_CalibratedMultiSignalAttack --export=ALL,PC_RUN_ABLATIONS=1 \
  M2_CalibratedMultiSignalAttack/run_python.batch
```

Default output locations:

| Path in M2 | Contents |
| --- | --- |
| `cache/` | Hugging Face model/dataset cache and plotting cache |
| `runs/python_full/dataset/` | Complete Python input snapshots, including source code and original labels |
| `runs/python_full/features/` | Raw 57-field Parquet shards and integrity sidecars |
| `runs/python_full/extraction.json` | Immutable model/data commits, split counts, settings and environment |
| `runs/python_full/coverage.json` | Extraction/gradient statuses, missingness and timing |
| `runs/python_full/duplicates.json` | Exact duplicates, train overlap and contradictory labels |
| `runs/python_full/analysis_<job-id>/` | Fitted models, normalizers, diagnostics, predictions and metrics |
| `logs/job_<job-id>.log` | Combined cluster stdout/stderr after setup |
| `verification/offline-*/` | Clearly synthetic local smoke-test artifacts, never experimental results |

Slurm also creates its standard initial `.out` / `.err` files in the submission
directory. Submit from M2 to keep those here too. Cache, runs and logs are ignored
by git, but remain on disk. Set `PC_OUTPUT_PATH`, `PC_HF_HOME` or
`PC_ANALYSIS_PATH` only if an explicit location override is needed.

The default dataset is `Poisoned-Chalice/ICSE-2027-public`. This may be smaller
than the full competition release. The job records available and selected row
counts for each split; it never silently limits the full run. An alternative
dataset can be specified with `PC_DATASET_ID` if it exposes the same `Python`
configuration, splits, `content` and membership schema. No private competition
data is assumed or downloaded without an accessible dataset identifier.

## Run directly and resume

From the repository root:

```bash
python M2_CalibratedMultiSignalAttack/extract_python.py
python M2_CalibratedMultiSignalAttack/analyze_python.py
```

There are no labels in the model's inputs. A scorer sees only the source string.
One forward pass normally yields the prefix measurements, plus a backward
computation for the final-block gradient norm. Prefixes are capped at 2,048
tokens; **all files** are processed, not all tokens of arbitrarily long files.

Resubmit the same batch file after interruption. Stable paths and verified
checkpoints let it skip committed rows. An interrupted uncommitted shard is
recomputed. Extraction settings, code, dataset snapshots and dependency versions
must match; otherwise use a new output directory. Run only one extractor per
directory; an advisory lock enforces this.

Per-row failures are stored, not dropped. Five hard failures in a session stop
the job after checkpointing. Short files and unavailable gradients are separately
reported. Inspect errors before resuming; already committed failure rows are
retained, so use a fresh run if a correction requires re-extracting them.

Snapshot the input data without loading model weights:

```bash
python M2_CalibratedMultiSignalAttack/extract_python.py --snapshot-only
```

A snapshot prepared locally can be copied to the cluster with the code: the
extraction environment is recorded when GPU extraction first starts, separately
from the environment that prepared the snapshot.

For an actual two-row-per-split GPU smoke test, use a **different** run directory:

```bash
python M2_CalibratedMultiSignalAttack/extract_python.py --limit 2 \
  --output-dir M2_CalibratedMultiSignalAttack/runs/python_smoke
```

This tiny extraction verifies the model path; it cannot support meaningful
cross-validation. Smoke and full-run shards cannot be mixed.

## Inspect useful and redundant signals

Each analysis saves training-only diagnostics under `diagnostics/`:

| Artifact | Question it helps answer |
| --- | --- |
| `single_signal_auc.csv` | Does a feature separate labels by itself? What direction works on training data? |
| `signal_distributions.pdf` | How do member/non-member values differ across all 57 features? |
| `signal_summary.csv`, `histogram_bins.parquet` | What are the numerical class distributions? |
| `spearman_correlations.csv` | Which features contain similar ranking information? |
| `normalized_pearson_correlations.csv` | Which features correlate after the actual preprocessing? |
| `permutation_importance.csv`, `permutation_importance_folds.csv` | How much does shuffling a feature hurt a model on held-out training folds? |

Individual AUCs are descriptive training statistics, not independent test results.
Permutation importance uses the full-feature boosted model on held-out folds;
negative drops are possible. Correlated features can substitute for each other,
so low importance alone does not justify removal. Retrained ablations are the
stronger comparison. The five length columns are identified separately from the
52 model-response signals. Plots use `log1p` for lengths and gradient norm, while
Parquet always preserves raw values.

## Post-hoc ablations without the GPU

The analysis script imports no torch/transformers feature-extraction code and
never loads model weights. Run on a CPU host with the saved run directory:

```bash
python M2_CalibratedMultiSignalAttack/analyze_python.py \
  --run-dir M2_CalibratedMultiSignalAttack/runs/python_full \
  --output-dir M2_CalibratedMultiSignalAttack/runs/python_full/ablation_01 \
  --ablations
```

The command trains each subset afresh in the same grouped training folds:

- All 57 fields, each of the seven groups alone, and each group removed.
- Each prefix alone, retaining gradient plus relevant length fields.
- Each prefix without gradients, including a cheap 512-token candidate.

For individual-signal removal or arbitrary combinations, supply a JSON config.
The included `ablation_example.json` demonstrates one-signal removal and a
one-signal-only model:

```bash
python M2_CalibratedMultiSignalAttack/analyze_python.py \
  --output-dir M2_CalibratedMultiSignalAttack/runs/python_full/custom_ablation_01 \
  --ablations --ablation-config M2_CalibratedMultiSignalAttack/ablation_example.json
```

Each custom name maps to either `{"include": ["feature", ...]}` or
`{"exclude": ["feature", ...]}`. The script rejects labels/metadata and empty
feature sets. Custom sets join the built-in training-CV ablations and are included
in saved provenance; they reach validation only if explicitly shortlisted.

`ablation_cv.csv` records feature names, fold AUCs and paired fold differences
against the full-feature model. `training_oof_predictions.parquet` preserves
per-file scores for further paired analyses. Hyperparameters are held fixed to
the boosted candidate selected using full-feature training CV; subsets are not
individually retuned. The best candidate across all five original candidate
families is separately saved as `selected.joblib`, so it is distinguishable from
the explicitly boosted `full.joblib` ablation reference.

The default validation shortlist is **full only** (plus the selected candidate
and single-signal baselines). If decided **before inspecting validation**, add
predeclared subset evaluations:

```bash
python M2_CalibratedMultiSignalAttack/analyze_python.py \
  --output-dir M2_CalibratedMultiSignalAttack/runs/python_full/predeclared_01 \
  --ablations --validation-shortlist full,without_gradient,prefix_512_no_gradient
```

Output folders must be empty, preventing accidental overwrites. Repeated
validation inspection is exploratory, not a fresh confirmatory test. For a
cluster analysis-only run:

```bash
sbatch --export=ALL,PC_ANALYSIS_ONLY=1,PC_RUN_ABLATIONS=1 \
  --chdir=M2_CalibratedMultiSignalAttack \
  M2_CalibratedMultiSignalAttack/run_python.batch
```

This skips all GPU/model work, although that batch file still requests a GPU.
Use the direct command under a CPU allocation to avoid reserving an idle GPU.

## Evaluation and saved transformations

Five fixed candidates are compared using five-fold stratified **content-grouped**
training CV: LR (`C=0.1`) with/without length, boosted depth 3 with/without length,
and boosted depth 4 with length. Compared with the reference, LR is not separately
tuned and normalization is recomputed within each fold's fit and held-out batch.
Exact duplicate content stays within one fold. Fold assignments, random seeds,
all preprocessing statistics and fitted final models are saved.

Normalization follows M2: `log1p` for gradient/length, per-batch median imputation,
mean/std normalization and clipping to [-6, 6]. Validation normalization uses the
**whole validation batch, including masked rows**, without labels. Changes to
batch composition can change scores; one-file scoring is not meaningful. The
term calibration describes feature scaling, not validated probability calibration.

`validation_predictions.parquet` / `.csv` retain every validation file, masked
labels, extraction status, metric exclusion reason and every evaluated score.
Metrics use visible labels, exclude exact train overlaps and count repeated
validation content once. Contradictory labels on identical content stop analysis.
Coverage reports make extraction failures visible; those rows are retained and
imputed. Near-duplicates are not detected.

`validation_metrics.csv` reports ROC-AUC, empirical TPR at FPR <= 1%, and 95%
stratified bootstrap intervals. Bootstrap draws are shared between methods for
paired AUC differences against the full-feature boosted attack. Bootstrap
intervals condition on the fitted models and fixed original calibration
batch; they do not include uncertainty from refitting or changing that batch.
Training-CV selection estimates have selection optimism; validation is the performance
assessment. These outputs concern this dataset's labels for StarCoder2-3B, not
proof of membership for other models or a competition leaderboard score.

## Offline verification

```bash
MPLCONFIGDIR=M2_CalibratedMultiSignalAttack/cache/matplotlib \
  python -m unittest discover -s M2_CalibratedMultiSignalAttack -p 'test_*.py' -v
bash -n M2_CalibratedMultiSignalAttack/run_python.batch
```

Tests check all 57 fields against the archived formulas when available, no model
updates, short inputs, missing gradients, batch dependence, label exclusion,
interrupted checkpoint recovery, corruption rejection, content-grouped folds,
masked validation, paired metrics, model replay and an end-to-end saved-feature
analysis with all ablations. Fixtures are synthetic; they do not substitute for
a StarCoder2 GPU run. They do not download or evaluate another target model.
