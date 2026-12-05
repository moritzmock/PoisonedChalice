# Poisoned Chalice replication package

This is the official replication package for the ICSE 2027 Competition Track
paper by Moritz Mock, Refat Othman, and Barbara Russo. The complete paper title
and BibTeX entry are provided in the [Citation](#citation) section.

The package reproduces file-level membership-inference experiments for
StarCoder2-3B on the public Poisoned Chalice dataset. It includes source code,
development-set predictions, metrics, figures, and saved model states for Go,
Java, Python, Ruby, and Rust.

## Paper result represented here

The paper studies three complementary judges:

- **NAP:** an n-gram-weighted hidden-activation probe;
- **MSP:** model-output and gradient statistics;
- **LSC and LSC+:** LoRA-based semantic classifiers.

**TriMIA** is the complete fusion of NAP, MSP, and LSC. The strongest pairwise
fusion in the paper's enhanced comparison is **NAP + LSC+**, with average
ROC-AUC 0.855 and average TPR 0.219 at 1% FPR. Full TriMIA obtains 0.857 and
0.202, respectively.

The package also contains the paper's negative-loss experiment. With negative
loss, NAP + LSC+ obtains average ROC-AUC 0.856 and average TPR 0.238 at 1% FPR.
The paper does **not** claim that negative loss is consistently better; it did
not consistently improve the evaluated configurations.

These are exploratory results on public development labels. The labels
represent overlap with the competition's reference Stack corpus. They do not
prove that StarCoder2 was trained on an individual file.

## Choose how to use the package

### A. Verify the included paper artifacts

This is the fastest route. It does not train models or perform a new forward
pass:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verify_saved_artifacts.py --language python
```

Replace `python` with `go`, `java`, `ruby`, or `rust`. The command loads the
saved NAP, LSC+, and fusion states and recomputes the reported NAP + LSC+
metrics from the included validation predictions. Successful output contains:

```text
"status": "verified"
```

### B. Train LSC+ only

This downloads the public dataset and Qwen2.5-0.5B-Instruct, trains the exact
LSC+ architecture from the paper, and evaluates the visible validation labels:

```bash
python -m LSC_plus.train \
  --language Python \
  --output-dir outputs/python/lsc_plus \
  --dtype bfloat16 \
  --resume
```

Valid language names are `Go`, `Java`, `Python`, `Ruby`, and `Rust`.

### C. Train NAP + LSC+ with negative loss

Follow [FULL_TRAINING.md](FULL_TRAINING.md). It gives complete commands for
downloading the data, creating the 80/20 training-calibration split, computing
negative loss, training both judges, and fitting the pairwise fusion.

## Requirements

- Python 3.10--3.12;
- Linux or macOS for artifact verification;
- a CUDA GPU for practical full training;
- Internet access for the public dataset and Hugging Face model downloads.

The recorded GPU jobs requested one NVIDIA A100 80 GB, eight CPU cores, and
80 GB system memory. This is the recorded experimental allocation, not a
minimum requirement established by the paper. The paper does not report
wall-clock runtime, so this package does not provide an unsupported estimate.

The included saved states use about 95 MB. Results and figures use about 4 MB.
Base-model downloads and generated features require additional space.

## Included outputs

`results/negative_loss_augmented/<language>/` contains:

- `metrics.csv`: ROC-AUC, TPR at 1% FPR, and bootstrap intervals;
- `predictions.csv`: aligned scores for each judge and fusion.

| Result column | Paper name |
|---|---|
| `m1` | NAP |
| `m2` | MSP |
| `m3` | LSC+ |
| `learned_m1_m3` | NAP + LSC+ |
| `learned_logistic` | TriMIA |

`artifacts/panel_c_nap_lsc_plus_roc/` contains the data and figure for Part C.

## Repository map

- `NAP/`: n-gram-weighted activation probes;
- `MSP/`: model-response and gradient statistics;
- `LSC/`: baseline semantic classifier;
- `LSC_plus/`: fixed enhanced semantic-classifier configuration;
- `Negative_Loss_Augmentation/`: negative-loss extraction and alignment;
- `TriMIA/`: score calibration and fusion;
- `saved_models/`: paper-run NAP, LSC+, and fusion states;
- `results/`: final predictions and metrics;
- `artifacts/`: paper figure and plotting data.

No cluster account, scheduler, or private filesystem path is required.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
python -m unittest discover -s LSC -p 'test_*.py'
python -m unittest Negative_Loss_Augmentation.test_negative_loss_input
python -m unittest TriMIA.deployable_judge.test_deployable_judge
```

## Citation

Use [CITATION.bib](CITATION.bib):

```bibtex
@misc{mock2027training,
  author = {Mock, Moritz and Othman, Refat and Russo, Barbara},
  title = {Was This Code in the Training Set? A Multi-View Approach for Membership Inference Attacks},
  year = {2027},
  note = {ICSE 2027 Competition Track}
}
```

The paper source does not yet provide final proceedings metadata. Update the
entry when a DOI, page range, and final venue record become available.
