# M4: tri-view membership ensemble

M4 combines three independently trained membership signals without modifying
their source experiments:

- **M1**: equal mean of selected n-gram-weighted StarCoder2 activation probes;
- **M2**: the nonlinear probe over all 52 output/gradient signals, with the
  gradient-free forward-20 classifier as an efficiency variant;
- **M3**: the Qwen2.5-0.5B LoRA semantic membership probability. The primary
  detector now uses 1,024-token head-tail truncation and LoRA on every linear
  attention/MLP projection; this was the strongest Python ablation (AUC
  0.8148 versus 0.6961 for M2 full).

The primary fusion is deliberately small: convert each expert score to a
percentile and take an equal mean. This follows the current M1 result, where
learned stackers and dynamic gates underperformed equal averaging.

## Full five-language ablation study

`run_multilanguage_ablation.batch` runs one resumable A100 task for each public
configuration: `Go`, `Java`, `Python`, `Ruby`, and `Rust`. Every task uses the
same pinned dataset and StarCoder2 revisions and performs:

1. complete M2 52-signal extraction on all train and validation rows;
2. five-fold training-only M2 predictions plus every M2 feature ablation;
3. full-training M1 code-ngram weighted activation scoring;
4. all five M3 variants: head versus head-tail, 1,024 versus 2,048 tokens,
   Q/V-only versus all-linear LoRA, and the OOF-M2-score combined detector;
5. M4 standalone, leave-one-view-out, and M3-substitution fusion ablations.

Every equal-mean pair/triple can also be evaluated with a TriMIA-style learned
logistic fusion by supplying `--calibration-m1`, `--calibration-m2`, and
`--calibration-m3` to the `multilanguage language` command. The three files
must contain scores on a labeled, held-out portion of the training split for
all experts and M3 variants. M4 fits each expert ECDF and selects logistic
regularization with stratified cross-validation on those rows only, then
freezes the transformation and coefficients before scoring validation. The
learned methods use the corresponding mean method name plus `__linear`.
Supplying only some calibration files is rejected; validation labels are never
used to fit a fusion.

Within-language percentile calibration never uses labels. Metrics use only
visible validation labels, while all masked rows remain in prediction files.
The dependent aggregation job reports pooled paired bootstrap intervals and
macro mean/std/min/max across the five languages.

```bash
mkdir -p /data/users/momock/PoisonedChalice/data/logs
ARRAY_JOB=$(sbatch --parsable M4_TriViewEnsemble/run_multilanguage_ablation.batch)
sbatch --dependency=afterok:${ARRAY_JOB} \
  M4_TriViewEnsemble/aggregate_multilanguage_ablation.batch
```

The stable output root is
`/data/users/momock/PoisonedChalice/data/results/m4_multilanguage_ablation_2027`.
Resubmitting the array resumes M2 extraction and completed M3 variants.

## Immediate saved-run exploration

From the repository root:

```bash
python -m M4_TriViewEnsemble.compare_saved \
  --output-dir M4_TriViewEnsemble/results/saved_comparison
```

The defaults point to the completed M1, M2 and M3 prediction artifacts in this
workspace. The command aligns rows by `sample_id`, verifies labels, computes
Spearman correlations, and compares:

1. M1 alone;
2. M2 52-signal probe alone;
3. M2 forward-20 alone;
4. M3 alone;
5. M1 + M2 (also triple without M3);
6. M1 + M3 (also triple without M2);
7. M2 + M3 (also triple without M1);
8. M1 + M2 + M3;
9. M1 + M2-forward20 + M3.

Saved outputs include predictions, paired bootstrap metrics, correlations, an
alignment audit, source paths and source checksums. The current comparison is
explicitly exploratory: these public validation labels have already been
inspected, and percentile calibration uses the label-free evaluation-batch
score distribution.

The saved-artifact run currently aligns 490 balanced visible validation rows.
Its principal exploratory results are:

| Method | ROC-AUC | Difference vs. M1 | Paired 95% interval |
|---|---:|---:|---:|
| M1 | 0.7105 | 0.0000 | [0.0000, 0.0000] |
| M1 + M2 | 0.7452 | +0.0347 | [+0.0057, +0.0643] |
| M1 + M3 | 0.7444 | +0.0339 | [+0.0043, +0.0642] |
| M1 + M2 + M3 | 0.7550 | +0.0444 | [+0.0095, +0.0795] |
| M1 + M2-forward20 + M3 | **0.7566** | **+0.0460** | **[+0.0118, +0.0802]** |

These numbers establish that the implementation exposes complementary rankings;
they are not a new unbiased performance estimate.

## Leakage-safe future evaluation

For a new study, each expert should produce one out-of-fold score for every
training file. Store a standardized OOF table with:

```text
sample_key,label,is_out_of_fold,m1,m2,m2_forward20,m3
```

The disjoint evaluation table uses the same columns except
`is_out_of_fold`; `label` may be missing for masked rows. Then run:

```bash
python -m M4_TriViewEnsemble.compare_oof \
  --oof path/to/training_oof.parquet \
  --evaluation path/to/evaluation_experts.parquet \
  --output-dir M4_TriViewEnsemble/results/oof_comparison
```

This mode refuses non-OOF calibration rows and train/evaluation key overlap.
Each ECDF is fitted exclusively on training OOF scores. Masked evaluation rows
receive every fused prediction but never enter metrics.

## Full GPU validation check

`run_full_validation.batch` retrains M1 at full scale using all 5,000 member and
5,000 non-member training rows. Its n-gram learning, regularization and layer
selection remain inside the training split. It then scores all 1,000 validation
rows and fuses those frozen predictions with M2 and M3, whose saved experts
were already trained on the same 10,000 training rows. Metrics use only the 500
rows with visible labels; the other 500 masked rows remain in prediction files.

```bash
sbatch M4_TriViewEnsemble/run_full_validation.batch
```

The job never supplies validation rows or labels to an optimizer, n-gram
learner, preprocessor, early-stopping decision or layer-selection decision.

## Metrics and interpretation

Every method is evaluated on identical visible rows using ROC-AUC, average
precision, empirical TPR at 1% FPR, log loss and Brier score. A stratified
paired bootstrap reports uncertainty and the AUC difference from M1.

The result measures statistical discrimination under the public overlap-proxy
labels; it does not establish that an individual file was memorized. M3 can
learn dataset provenance or semantic shortcuts, so leave-one-expert-out results
and score correlations are required outputs rather than optional diagnostics.

## Tests

```bash
python -m unittest discover -s M4_TriViewEnsemble -p 'test_*.py' -v
```

The tests cover alignment, label agreement, batch-rank and training-only ECDF
calibration, all predeclared comparisons, paired metrics, masked rows, OOF flags
and end-to-end artifact creation.
