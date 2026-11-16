# Token removal exploration

`token_ablation.py` analyzes the full `train` split of the public Poisoned Chalice dataset separately for Go, Java, Python, Ruby, and Rust. It uses the pinned `bigcode/starcoder2-3b` model and tokenizer. Each language has three modes: `ngrams`, `parent-blocks`, and `nested-blocks`. The Slurm script runs those modes in that order on one GPU, with one submission per language.

## Definitions

- **N-gram:** Every contiguous sequence of 1 through 10 tokenizer IDs in a source. Special tokens are excluded. Overlapping occurrences count separately.
- **Parent block:** A selected Tree-sitter block node with no selected block ancestor. **Nested block:** A selected block node with at least one selected block ancestor. The outermost block in a function may therefore be a parent block, and a block inside it is nested. Java class bodies can be parent blocks. The selected node types are in `BLOCK_TYPES` in the script. Blocks containing a parse error are omitted; `functions.csv` records whether the source had any parse error.
- **Block token span:** All complete tokenizer tokens whose character offsets overlap the block's UTF-8 byte span. A token crossing a block boundary is included. Syntax parsing only identifies boundaries; removal always uses tokenizer IDs.
- **Ablation:** For each distinct ID sequence in a function, remove all its non-overlapping occurrences that fit wholly within the scored prefix. Overlapping matches use the leftmost available occurrence. For blocks, the same rule applies if identical block token sequences overlap. The ablated sequence is passed directly to the model as `input_ids`; it is never decoded and retokenized.
- **Loss:** Mean next-token cross-entropy on at most `--max-length` IDs, default 1,024. The MIA score is `-loss`. `delta_negative_loss = ablated_negative_loss - original_negative_loss`; positive values mean the ablated source scores more like a member under the baseline. This is a *within-function score change*, not a measured change in MIA accuracy.

Counting covers the **whole source**; loss scoring covers only the first `--max-length` IDs. Units occurring only after that prefix get `outside_scored_prefix`, with no ablated loss. A removal leaving fewer than two IDs gets `ablated_too_short`. Neither case counts as an observed loss change.

## Outputs

All CSVs use `;` and preserve decoded token text, including whitespace and newlines. The adjacent JSON `token_ids` column uniquely identifies the actual tokenizer sequence; distinct sequences can have the same decoded text. Files live in `<output-dir>/<Language>/<mode>/`:

| File | Contents |
| --- | --- |
| `frequency.csv` | One row per distinct tokenizer sequence and block kind, with total occurrences, functions containing it, number of scored ablations, changed scores, and mean score change overall and by membership label. Written when a mode finishes. |
| `per_function.csv` | One row per function and distinct sequence, with function ID, occurrence counts, original and ablated losses, score deltas, and status. Streamed after each function. |
| `functions.csv` | One row per function with original loss, token counts, truncation, parse errors, and status. Streamed after each function. |
| `state.sqlite` | Checkpoint and exact global counts. Keep it to resume a timed-out job. |

`loss_changed_gt_1e_6` uses an absolute score difference greater than `1e-6` as a practical floating-point threshold. The numeric delta is always saved, so another threshold can be applied later. `membership` is metadata for analysis and is never used in ablation or model scoring.

## Cluster setup and submission

The block modes need one **additional package**: `tree-sitter-language-pack==0.10.0` (and its pip dependencies) for the five language parsers. It is scoped to this experiment in `explore/requirements-token-ablation.txt`. Install it **once in the existing cluster virtual environment** before submitting jobs; installing it in a local laptop environment does not install it on the cluster:

```bash
module load python/3.10.8-gcc-12.1.0-linux-ubuntu22.04-zen2
source /data/users/momock/PoisonedChalice/env/bin/activate
python -m pip install -r explore/requirements-token-ablation.txt
python -c 'import tree_sitter_language_pack; print("tree-sitter parser available")'
```

Run these from the repository root on the cluster login node. The batch job checks the activated environment and prints the install command if the package is missing. The batch job does not run pip itself because the five submissions share one virtual environment.

From the repository root, submit one job per language:

```bash
sbatch --export=ALL,PC_LANGUAGE=Go explore/run_token_ablation.batch
sbatch --export=ALL,PC_LANGUAGE=Java explore/run_token_ablation.batch
sbatch --export=ALL,PC_LANGUAGE=Python explore/run_token_ablation.batch
sbatch --export=ALL,PC_LANGUAGE=Ruby explore/run_token_ablation.batch
sbatch --export=ALL,PC_LANGUAGE=Rust explore/run_token_ablation.batch
```

The default output root is `/data/users/momock/PoisonedChalice/data/results/token_ablation`. Set `PC_OUTPUT_PATH` to change it. The path is deliberately stable across Slurm job IDs: resubmitting a timed-out language resumes from the last committed function. A completed mode is skipped. Do not run two jobs for the same language and mode against the same output directory at the same time. To change model, tokenizer, token limit, or other analysis settings, use a fresh output directory.

Each mode is also directly startable:

```bash
python explore/token_ablation.py --language Python --mode ngrams --device cuda
python explore/token_ablation.py --language Python --mode parent-blocks --device cuda
python explore/token_ablation.py --language Python --mode nested-blocks --device cuda
```

The `ngram` mode is exhaustive: a 1,024-token source generates about 10,000 candidate positions, and each distinct sequence inside the scoring prefix requires an additional model forward pass. The complete five-language run can take far longer than one 20-day Slurm allocation and produce very large CSVs and SQLite databases. Progress is committed after each function; resubmit the same command to continue. This implementation deliberately does not sample or silently cap the candidate set.

## Offline checks

```bash
python -m unittest explore.test_token_ablation -v
bash -n explore/run_token_ablation.batch
```

The checks use synthetic sources and a tiny fake model. They do not download the public dataset or StarCoder2 weights.
