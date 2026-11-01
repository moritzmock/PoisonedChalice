# Explore membership scores

Moritz, Refat, and Barbara each receive 90 distinct inputs: 30 MAT functions,
30 vulnerable functions, and 30 Python files. Run your own allocation or score
all three people together. All commands below start in the repository root and
use the Python environment installed for the starter kit.

## What the score means

`membership_score(text)` uses `bigcode/starcoder2-3b` to predict successive
tokens in the input. The model computes the average next-token loss; the
function returns its negative. A score closer to zero means the model predicts
that input more easily. The score is not a membership probability or a
vulnerability prediction.

The scoring calculation is unchanged from the notebook. By default, the
tokenizer keeps at most 1,024 tokens, so long files are scored using their
truncated input. Inputs with fewer than two tokens receive `NaN`.

## Input groups

| CSV | Dataset | Split | Selection and scored field |
| --- | --- | --- | --- |
| `mat.csv` | `NLBSE/nlbse27-code-comment-classification` | `train` | `Label == [0, 1]`; score `Function` |
| `vulnerable.csv` | Same NLBSE dataset | `train` | `Label == [1, 0]`; score `Function` |
| `python.csv` | `Poisoned-Chalice/ICSE-2027-public`, `Python` | `validation` | Score `content`; preserve `sample_id` and `membership` |

The MAT and vulnerable mappings follow this experiment's requested labels.
They are kept separate from membership labels. Some Python validation rows
have masked membership labels; these remain empty in the CSV and are still
scored. This experiment exports scores without computing ROC-AUC.

## Reproducible allocations

The program pins both dataset snapshots and the model revision. It removes
empty inputs and duplicate exact text within each group, and excludes text
that appears in multiple groups. It then sorts each pool by its content hash,
shuffles with seed `42`, and assigns these slices from every group:

| Person | Slice | Rows per group | Total rows |
| --- | --- | ---: | ---: |
| Moritz | `[0:30]` | 30 | 90 |
| Refat | `[30:60]` | 30 | 90 |
| Barbara | `[60:90]` | 30 | 90 |

Every invocation prepares and checks all three allocations before loading the
model. Running people separately or in a different order selects the same
inputs. All 270 selected inputs have different exact text. A group with fewer
than 90 eligible unique inputs causes a clear error before model loading.

## Run locally

Choose one person:

```bash
python explore/local.py --person Moritz
python explore/local.py --person Refat
python explore/local.py --person Barbara
```

Or run all three in one process, loading the model once:

```bash
python explore/local.py --person all
```

The first run downloads the pinned datasets and model. Device selection uses
CUDA when available, then Apple MPS, then CPU. The default precision is
float16 on accelerators and float32 on CPU. CPU scoring can take a long time.
Use `--device cpu`, `--device cuda`, or `--device mps` to select a device
explicitly. Run `python explore/local.py --help` for the other options.

Outputs default to the script's directory, independently of the current working
directory. Each person gets a folder named `Moritz`, `Refat`, or `Barbara`
containing `mat.csv`, `vulnerable.csv`, and `python.csv`, with 30 rows each.
For example, Moritz's MAT results are written to `explore/Moritz/mat.csv`.
Use `--output-dir /path/to/results` to choose another parent directory.
Repeating a run replaces that person's three CSVs.

Each row includes the full original input, original label or membership,
sample ID, source metadata, content hash, person, seed, and `score`. Model
revision, token limit, device, and precision are recorded as well. The stored
input is complete even when tokenization truncates it for scoring.

## Run all three on the cluster

Install the cluster requirements in the existing cluster environment:

```bash
source /data/users/momock/PoisonedChalice/env/bin/activate
python -m pip install -r requirements-cluster.txt
```

This requirements file pins `torch==2.14.1+cu126`, the CUDA 12.6 build, so V100
GPUs remain supported. Use it for future dependency updates on the cluster as
well. A default PyPI installation can select CUDA 13 builds without V100 kernels.
The build choices are listed in the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).
PyTorch's [Volta support notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
explains why the CUDA 12.6 build and a PyTorch version below 2.15 are needed.

Then submit all three runs:

```bash
sbatch explore/run_membership_scores.batch
```

The batch file follows the Min-K job's cluster settings: `gpu-pre`, account
`ml-vuln`, one GPU, eight CPUs, 80 GB RAM, and the existing Python
3.10.8/CUDA 11.8 modules. It activates the existing project virtual environment
and runs `--person all --device cuda` once. The generic GPU request can allocate
a V100. It does not install dependencies.

Before downloading datasets or loading the model, the program prints the GPU,
its compute capability, and the installed PyTorch CUDA runtime and architectures,
then launches a tiny CUDA kernel. An incompatible installation fails here with
the V100 reinstall command. CUDA availability alone does not verify that kernels
can run. Loading a different CUDA module does not replace the installed PyTorch
wheel; the wheel also needs a compatible NVIDIA driver on the compute node.

Storage defaults to `/data/users/momock/PoisonedChalice`, with the environment
under `env`, the Hugging Face cache under `data/huggingface`, and outputs under
`data/results/membership_scores/<job-id>`. That output directory contains all
three person folders. Job logs are written in the submission directory.

Submit from the repository root or its `explore` directory. If code or storage
lives elsewhere, set the supported overrides when submitting:

```bash
sbatch --export=ALL,PC_CODE_ROOT=/path/to/repo,PC_PROJECT_ROOT=/path/to/storage explore/run_membership_scores.batch
```

`PC_VENV_PATH`, `PC_HF_HOME`, and `PC_OUTPUT_PATH` can also override the
environment, cache, and output parent directory independently.

## Offline checks

```bash
python3 -m unittest discover -s explore -p 'test_local.py' -v
bash -n explore/run_membership_scores.batch
```

The tests use synthetic inputs and a lightweight scorer, without downloading
datasets or model weights. They check counts, distinct inputs, repeatable
allocations, filtering, and CSV exports.
