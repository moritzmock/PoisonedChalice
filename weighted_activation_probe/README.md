# Python weighted-activation probes

This is a Python-only implementation for the ICSE 2027 membership-inference
task. It is inspired by SERSEM's activation-pooling idea but learns its token
regions independently from labeled public training data. Exact StarCoder2 token
n-grams are compared by smoothed document-level log odds. Each selected decoder
layer produces a plain token mean, a member-enriched n-gram mean, and a
non-member-enriched n-gram mean. A standardized logistic-regression probe learns
from their concatenation.

The default `code-ngrams` mode removes common license/provenance phrases before
ranking features. `unrestricted-ngrams` retains those phrases as an explicit
dataset-provenance ablation. `syntax` preserves the earlier fixed Tree-sitter
weights as a legacy ablation. N-gram discovery sees only the 60% probe-fitting
subset; regularization validation, layer selection, and final evaluation do not
contribute labels or counts.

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

Run the provenance-sensitive and legacy ablations without changing code:

```bash
python train_weighted_activation_probe.py --weighting-mode unrestricted-ngrams
python train_weighted_activation_probe.py --weighting-mode syntax
```

The n-gram defaults consider sizes 1–10, require at least eight probe-fit
documents in total and two in each class, and retain at most 5,000 features per
direction. Matching uses exact token IDs. At inference, the longest selected
window wins and overlapping subwindows are not stacked repeatedly.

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

For the unrestricted provenance ablation, use a separate output directory:

```bash
sbatch --export=ALL,PC_WEIGHTING_MODE=unrestricted-ngrams,\
PC_OUTPUT_PATH=/data/users/momock/PoisonedChalice/data/results/weighted_activation_probe/unrestricted \
  run_weighted_activation_probe.batch
```

## Output-head ablation

`run_weighted_probe_ablation.py` compares six independently fitted output
heads while sharing the same extracted activations, data splits, learned
n-grams, and untouched final evaluation set:

- equal mean of the five selected linear probes;
- a learned static linear stacker;
- a static stacker augmented with n-gram coverage metadata;
- a sample-dependent softmax gate over layer scores;
- a low-rank nonlinear residual on each layer's pooled representation;
- a direct one-hidden-layer MLP on each layer's pooled representation.

Meta-head training uses cross-fitted layer scores so that a stacker or gate
does not train on in-sample base-probe predictions. Run locally with
`python run_weighted_probe_ablation.py --help`, or submit the isolated cluster
job with:

```bash
sbatch run_weighted_probe_ablation.batch
```

The 2026-11-30 run on 490 balanced Python evaluation examples produced:

| Head | ROC-AUC | Delta vs. equal mean | Paired 95% delta interval |
|---|---:|---:|---:|
| Equal mean | 0.7105 | 0.0000 | [0.0000, 0.0000] |
| Static stacker | 0.7020 | -0.0085 | [-0.0223, 0.0053] |
| Metadata stacker | 0.5834 | -0.1272 | [-0.1790, -0.0761] |
| Dynamic gate | 0.6701 | -0.0405 | [-0.0709, -0.0100] |
| Low-rank residual | 0.7080 | -0.0026 | [-0.0283, 0.0233] |
| Direct MLP | 0.6997 | -0.0108 | [-0.0409, 0.0191] |

These are exploratory comparisons on the public validation split, not repeated
seed estimates. The paired intervals quantify evaluation-sample uncertainty;
they do not include training-seed or data-split variation.

## Current boundary

This version deliberately supports only Python and StarCoder/GPT-like decoder
layer layouts. It does not reproduce last year's nonlinear MLP, output-logit
Z-score claim, or five-language experiment. The direct-MLP ablation matches the
archived one-hidden-layer head architecture, but uses this experiment's data,
features, split, and context length; it is therefore a controlled head ablation,
not a reproduction of last year's full pipeline.
