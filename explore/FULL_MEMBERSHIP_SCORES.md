# Full training-split membership scores

`full_membership_scores.py` computes the standard negative-loss membership
score for **every source row** in the pinned public Poisoned Chalice `train`
split. Its score is exactly `-model(..., labels=input_ids).loss.item()`; labels
are recorded for analysis and are not used in scoring. The `validation` split
is not loaded.

The pinned training data has 49,040 rows in total: 10,000 each for Go, Java,
Python, and Ruby, and 9,040 for Rust. This is roughly 50K across the five
languages, rather than 50K per language. The job loads StarCoder2-3B once and
uses the same pinned model revision and 16,384-token maximum as the earlier
30-instance cluster run. Inputs longer than that maximum are scored on their
first 16,384 tokens.

## Cluster command

From the repository root on the cluster, with the existing project environment
installed:

```bash
sbatch explore/run_full_membership_scores.batch
```

The batch file uses `gpu-pre`, account `ml-vuln`, one GPU, eight CPUs, and
80 GB RAM. Its default output is
`/data/users/momock/PoisonedChalice/data/results/full_membership_scores`.
Each source row is committed to SQLite before the next one starts. If a job
times out, submit the **same command** again to resume without rescoring
completed rows. Do not run two jobs against the same output directory at once.

`PC_PROJECT_ROOT`, `PC_CODE_ROOT`, `PC_VENV_PATH`, `PC_HF_HOME`, and
`PC_OUTPUT_PATH` can override the cluster paths. `PC_MAX_LENGTH` defaults to
16,384 and `PC_DTYPE` to `float16`. Changing scoring settings requires a new
`PC_OUTPUT_PATH`, because existing checkpoints reject different settings.

## Output

`all_languages.xlsx` has data worksheets named `Go`, `Java`, `Python`, `Ruby`,
and `Rust`, with one row per dataset source. Each data worksheet is followed by
a `<Language> score chart` worksheet. Each chart has two lines for member and
non-member negative-loss scores, sorted independently from smallest to largest
against rank within its class. The Excel charts have visible numeric rank and
score axes; XlsxWriter is required to create them. Rows without a finite score
are excluded from the charts. The main data columns are
`membership`, `label`, `loss`, `score`, `confidence`, `token_count`, and
`status`. Provenance includes the source row, stable sample ID, SHA-256 hash,
dataset and model revisions, device, precision, and maximum token length.

Each language chart worksheet also has a stacked count chart below its rank
chart. It groups scores into shared 0.2-wide intervals, stacks member and
non-member counts, and labels each nonempty segment with its absolute count in
black. The interval start and both counts are listed in columns E–G below the
charts.

Each `<Language>/scores.csv` contains the corresponding worksheet rows with
semicolon (`;`) separators. Each language also has a `state.sqlite` checkpoint
and `summary.json` with status counts. The top-level `status.json` records the
current language, rows completed, and any failure; the SLURM log shows a
per-language progress bar. `content_preview_json` shows the first
300 source characters with whitespace escaped. The full source is available
by `source_row` in the pinned dataset; it is not duplicated in the workbook.

To add or refresh the charts in an already downloaded workbook without running
the model again:

```bash
python -m explore.membership_score_charts data/results/full_membership_scores/all_languages.xlsx
```

If a source has fewer than two scored tokens, it remains in the output with
`status=too_short` and no numeric score. Unexpected membership labels stop
the run so they cannot silently change the evaluation population.

Run the offline checks with the project Python environment:

```bash
python -m unittest explore.test_full_membership_scores -v
bash -n explore/run_full_membership_scores.batch
```
