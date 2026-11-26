# Python weighted-activation probes

This is an initial Python-only implementation for the ICSE 2027 membership-
inference task. It is inspired by SERSEM's weighting idea but is implemented
independently. Tree-sitter marks Python comments, long strings, and identifiers;
special TODO/FIXME/HACK tags receive the largest weights. Each selected decoder
layer produces a plain token mean and a weighted token mean. A standardized
logistic-regression probe learns from their concatenation.

The public `train` split is deduplicated and divided into three content-disjoint,
stratified subsets: 60% probe fitting, 20% regularization validation, and 20%
layer selection. Exact content also present in public `validation` is removed
from training. The public `validation` split remains outside all probe fitting,
hyperparameter tuning, and layer selection; it is used only for the final
reported evaluation ROC-AUC.

## Local command

The command below downloads StarCoder2-3B and the public dataset when needed.
It is a real GPU experiment, not the lightweight synthetic smoke test.

```bash
python train_weighted_activation_probe.py \
  --device cuda \
  --dtype bfloat16 \
  --output-dir artifacts/weighted_activation_probe
```

Defaults use 500 training files and 250 validation files from each membership
class, a 1,024-token limit, eight evenly spaced candidate layers, and an
ensemble of the five layers with the highest selection AUC. The public dataset
and StarCoder2 model default to immutable revisions shared with the repository's
existing experiments. Outputs are:

- `python_weighted_probe.joblib`: fitted scalers, linear probes, layer choices,
  model identifier, context length, and syntax-weight configuration;
- `final_evaluation_predictions.csv`: public sample IDs, labels, and scores;
- `metrics.json`: split sizes, candidate/selected layers, and ROC-AUC.

Run `python train_weighted_activation_probe.py --help` for all controls.

## GPU cluster

Install or refresh the existing cluster environment once:

```bash
source /data/users/momock/PoisonedChalice/env/bin/activate
python -m pip install -r requirements-cluster.txt
```

Then submit from the repository root:

```bash
sbatch run_weighted_activation_probe.batch
```

The batch file follows the repository's existing cluster setup and requests one
80 GB A100. Paths and experiment sizes can be overridden without editing it:

```bash
sbatch --export=ALL,PC_TRAIN_PER_CLASS=1000,PC_EVAL_PER_CLASS=500 \
  run_weighted_activation_probe.batch
```

## Current boundary

This version deliberately supports only Python and StarCoder/GPT-like decoder
layer layouts. It does not reproduce last year's nonlinear MLP, output-logit
Z-score claim, language-agnostic regex fallback, or five-language experiment.
The synthetic tests do not establish attack effectiveness; the untouched final
evaluation ROC-AUC from a real run is the first effectiveness check.
