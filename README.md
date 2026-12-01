# ICSE 2027 MIA starter kit

This folder contains a small, notebook-first membership-inference baseline for [`bigcode/starcoder2-3b`](https://huggingface.co/bigcode/starcoder2-3b). [`mia_starter.ipynb`](mia_starter.ipynb) loads the public [`Poisoned-Chalice/ICSE-2027-public`](https://huggingface.co/datasets/Poisoned-Chalice/ICSE-2027-public) dataset directly, computes a negative-loss score, reports ROC-AUC, and saves predictions and a ROC curve.

The public dataset has five case-sensitive configurations: `Go`, `Java`, `Python`, `Ruby`, and `Rust`. Each contains `train` and `validation` splits with two columns: `content` and `membership`.

## Documented reference approaches

- [SERSEM: code-weighted activation probes](sersem_weighted_activation_probes/README.md) documents the 2026 paper and replication package, including the implemented LUMIA-style scoring path, saved results, and paper–code differences.
- [Calibrated multi-signal attack](calibrated_multi_signal_attack/README.md) documents the ICSE 2027 example's 52 signals, five length fields, fitted classifier, calibration, evaluation, and reproduction paths.

The original research packages remain in `lastYear/` and `PoisonedChalice_Submission/`; each method README links to its source artifacts.

## Setup

Python 3.10–3.12 is recommended.

```bash
cd "starter kit"
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name poisoned-chalice-icse27 --display-name "Poisoned Chalice ICSE27"
jupyter lab mia_starter.ipynb
```

With `uv`, the first three commands can instead be:

```bash
cd "starter kit"
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Run all notebook cells from top to bottom. Change `LANGUAGE`, `SPLIT`, `SAMPLE_LIMIT`, and `MAX_LENGTH` in the first code cell. The notebook downloads `bigcode/starcoder2-3b`, automatically uses a selected GPU when available, and writes:

- `artifacts/predictions.csv`
- `artifacts/roc_curve.png`

## Kaggle with a GPU

1. Upload `mia_starter.ipynb` to Kaggle.
2. In **Notebook options**, choose a GPU accelerator. CPU execution is possible with enough memory but will be very slow.
3. If needed, install the packages from `requirements-kaggle.txt` without replacing Kaggle's preinstalled PyTorch build.
4. Enable Internet so the notebook can download the public dataset and model, or attach both as Kaggle Inputs and adapt their paths.

On Kaggle, do not replace the preinstalled PyTorch build because it is paired with the notebook image's CUDA runtime. Outputs are written to `/kaggle/working/artifacts` when the notebook starts in Kaggle's standard working directory.

## Moving beyond the smoke test

In the notebook configuration cell:

1. Choose a `LANGUAGE` and `SPLIT`.
2. Increase `SAMPLE_LIMIT` or set it to `None` for the full split.
3. Increase `MAX_LENGTH` if available GPU memory allows it; StarCoder2 supports up to 16,384 tokens.
4. Replace `membership_score()` with the participant's attack.

The baseline uses negative language-model loss. Higher scores always mean “more likely to be a member.” Labels are used only for evaluation, never by the attack.

For the three-person MAT, vulnerable, and Python scoring experiment, see
[the exploration instructions](explore/README.md). They include individual runs
and a single cluster batch job for Moritz, Refat, and Barbara.

The dataset's labels describe overlap with the Stack corpora; they do not prove that an arbitrary model trained on a particular file. The final competition submission schema may differ from `predictions.csv`.
