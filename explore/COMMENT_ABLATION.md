# SATD and vulnerable comment ablation

This repeats the NLBSE part of the earlier `explore/local.py` run: the same
30 `mat` (`Label == [0, 1]`) and 30 `vulnerable` (`Label == [1, 0]`) functions
for each of Moritz, Refat, and Barbara. The selection was checked against the
existing Excel workbooks and matches all 180 NLBSE functions. The script loads
only the pinned NLBSE **train** split; it does not use a validation split or
the separate Python membership group.

For each SATD-labelled `mat` function it scores three versions in order:

1. `original`: the current function, unchanged.
2. `satd_removed`: only comments containing `TODO`, `FIXME`, `HACK`, `XXX`,
   `TBD`, or `WORKAROUND` (case-insensitive) are removed.
3. `all_comments_removed`: every parsed comment is removed.

For each `vulnerable` comparison function it scores `original` and
`all_comments_removed`. That gives 450 scored variants in total. The score is
the same negative next-token loss used by `explore/local.py`, with the same
pinned StarCoder2 revision and a 16,384-token limit. `delta_score_from_original`
is the score change within the same function; a positive value means the
modified text is easier for the model to predict.

The NLBSE labels identify functions, not the exact SATD comment span. The
SATD-only stage therefore uses the conservative marker rule above. When no
matching comment is found, that stage retains the original text and records
`no_satd_marker_comment`. If several comments match, all matching comments
are removed. Tree-sitter identifies C/C++ comment spans so marker-like text
inside a string literal is preserved. Removal replaces comment bytes with
one separator space while preserving newlines and code separation. The detected spans and
comment texts are saved in `comments.json` for each function.

In the selected 90 SATD-labelled functions, 75 have a marker comment and 15
do not. Of the 90 vulnerable comparison functions, 14 contain any parsed
comment. Unchanged variants are still scored and marked in the output.

## Cluster setup and submission

From the repository root on the cluster, install the parser once in the
existing project environment:

```bash
source /data/users/momock/PoisonedChalice/env/bin/activate
python -m pip install -r explore/requirements-token-ablation.txt
```

Submit one GPU job for all three people and both groups:

```bash
sbatch explore/run_comment_ablation.batch
```

The batch script uses the existing `gpu-pre` partition, `ml-vuln` account,
eight CPUs, 80 GB RAM, and one GPU. It checks for
`tree-sitter-language-pack==0.10.0` before loading the model. Set
`PC_PROJECT_ROOT`, `PC_CODE_ROOT`, `PC_VENV_PATH`, `PC_HF_HOME`, or
`PC_OUTPUT_PATH` when submitting if the cluster layout differs. The default
output is `/data/users/momock/PoisonedChalice/data/results/comment_ablation`.
It is stable across job IDs: resubmit the **same command** after a timeout to
resume at the next unfinished function. Do not run two jobs into that output
directory concurrently.

## Outputs

`scores.xlsx` opens on the **Comparison** sheet, with one row per function.
Its explicit `score_original`, `score_without_satd_comments`, and
`score_without_all_comments` columns make the three values directly
comparable. Adjacent delta columns show the change from the original score.
The SATD columns are blank for vulnerable functions, which have only the two
requested versions. The same wide table is saved as `comparison.csv` with
`;` separators.

Three distribution worksheets show the original, SATD-comment-removed, and
all-comment-removed scores for the same SATD-labelled functions. Each contains
a labelled plot with black absolute counts above the bars and a count table.
The plots use shared, left-closed 0.1-wide score bins and the same vertical
scale. To refresh the plots in an existing workbook and export the standalone
PNGs, run:

```bash
python -m explore.comment_score_distributions data/results/comment_ablation/scores.xlsx
```

The workbook's **Variants** sheet and `scores.csv` contain one row per scored
version, with additional forward time and GFLOP columns. Every version's exact source is saved in
`sources/<Person>/<Group>/<Sample ID>/<Variant>.txt`; adjacent
`comments.json` lists detected comment spans and marker matches. Completed
functions are checkpointed under `records/`, and `config.json` prevents a
resume with different model or scoring settings.

Run the offline checks with the project environment:

```bash
python -m unittest explore.test_comment_ablation -v
bash -n explore/run_comment_ablation.batch
```
