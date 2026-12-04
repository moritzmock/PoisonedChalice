# M5: explicit target-model negative-loss input

M5 adds the same scalar target-model signal to each of the three existing
approaches without changing M1, M2, or M3:

```text
a_score = -loss(bigcode/starcoder2-3b, source)
```

`loss` is the mean next-token loss over the **entire source when it
fits**. If it does not fit, it covers every source token available under the
configured StarCoder2/context limit. The run manifest must record that limit
and the number of scored tokens. Fixed prefixes such as `loss_1024` and
`loss_2048` remain supported only through the explicit `--loss-column` option;
M5 never silently substitutes one for the full-available default.

Higher `a_score` means lower StarCoder2 loss and is therefore more
member-like. Both `loss` and `a_score` are retained wherever possible so
the sign convention is directly auditable.

## Approach contracts

- **M1 — weighted activation probes:** call `augment_m1_features` on both the
  probe-training and evaluation `features_by_layer` dictionaries before
  `fit_weighted_probes`/`predict_scores`. It appends `a_score` to every layer's
  activation vector. Use the generated `M1/*_a_scores.parquet` sidecars and
  align them by `sample_key` before sampling rows.
- **M2 — calibrated multi-signal attack:** use the generated
  `M2/*_features.parquet` files and the feature contract returned by
  `m2_feature_columns(M2.schema.FEATURES)`. This deliberately includes
  `a_score`. M2's existing fixed-prefix loss columns remain present for
  comparison, but do not replace the full-available default.
- **M3 — LoRA detector:** use the generated `M3/train.parquet` and
  `M3/validation.parquet`. Format the detector input with `m3_input_prefix` so
  the prompt states that the value is A's negative-loss score, rather than the
  existing M3 wording for an M2 combined-attack score.

The adapters reject missing, duplicate, non-finite, or misaligned scores.
Training labels are never used to calculate `a_score`; it is a direct
per-sample output of A. Consequently it does not need an out-of-fold fitted
model, unlike M2's learned auxiliary score.

## Prepare aligned inputs

The feature files must contain `sample_key` and `loss`. In M5 input tables,
`loss` is the positive raw mean negative log-likelihood; it must not be confused
with M2's validation-prediction column named `loss`, which is already the
negated fixed-prefix baseline. The files may
contain all other M2 feature columns as well. Until an older extraction has
been regenerated with full-available loss, it can be used deliberately—but
not presented as the default—with `--loss-column loss_2048` (or
`loss_1024`).

```bash
python -m M5_NegativeLossInput.prepare_inputs \
  --dataset-dir M2_CalibratedMultiSignalAttack/runs/python_full/dataset \
  --train-features /path/to/train_features.parquet \
  --validation-features /path/to/validation_features.parquet \
  --output-dir M5_NegativeLossInput/runs/python
```

This writes three independently consumable input families plus a manifest:

```text
runs/python/
├── M1/train_a_scores.parquet
├── M1/validation_a_scores.parquet
├── M2/train_features.parquet
├── M2/validation_features.parquet
├── M3/train.parquet
├── M3/validation.parquet
└── manifest.json
```

Run the unit tests with:

```bash
python -m unittest M5_NegativeLossInput/test_negative_loss_input.py
```

## Full five-language +loss study

`run_multilanguage_ablation.batch` trains only the variants requested for M5;
it does not repeat the baseline M1–M3 jobs. Each array task waits for and reuses
one language's completed M2 extraction from the existing M4 result tree, then:

1. extracts full-available `loss` and `a_score = -loss` once;
2. trains M1 with `a_score` appended to every layer feature vector;
3. trains M2 with `a_score` appended to its numeric feature contract; and
4. trains all four M3 architecture variants with `a_score` explicitly labeled
   in the detector prompt.

Submit it after the existing five-language baseline array succeeds:

```bash
M5_JOB=$(sbatch --parsable --dependency=afterok:${BASELINE_JOB} \
  M5_NegativeLossInput/run_multilanguage_ablation.batch)
echo "$M5_JOB"
```

Each submission gets a new root at
`/data/users/momock/PoisonedChalice/data/results/m5_negative_loss_2027/job_<array-job-id>`.
Every language task aborts if its target directory already exists. Existing
baseline artifacts are opened only as inputs; the M5 job contains no deletion
command and never writes inside the baseline result tree.
