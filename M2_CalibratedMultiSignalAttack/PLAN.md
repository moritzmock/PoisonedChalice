# Approved experiment plan

Approved by the user in this conversation on 2026-11-26, including the cluster job.
Implementation, input data, model cache, features, diagnostics and results belong
in this M2 directory. Preserve the original submission package as a reference.

1. Target **bigcode/starcoder2-3b only**, using **Python only** and all rows of
   the chosen dataset's train and validation splits. Record the actual counts
   and immutable dataset/model revisions; distinguish the public release from
   the larger competition dataset. Masked labels are retained, never inferred.
2. Persist original input snapshots (including code), stable IDs, content hashes,
   all **52 raw signals + five length fields**, failures and extraction timing.
   Use atomic Parquet checkpoints and safe resumption, with provenance metadata.
3. Verify the feature formulas, failure behavior, sample alignment, checkpoint
   integrity and resumption offline before the full GPU extraction.
4. Fit the original family of linear/boosted candidates on training data; select
   with grouped training cross-validation. Compare loss, Min-K%, Min-K%++, zlib
   and length-only baselines on visible validation labels. Save all predictions,
   models, normalizers, seeds, folds, AUC/TPR metrics and uncertainty estimates.
5. Inspect all signals with training-only class distributions, individual AUCs,
   correlations, missingness and held-out-fold permutation importance.
6. Support CPU-only, post-hoc **retrained boosted-model ablations** from the saved
   features: group-only, leave-one-group-out, prefix length, gradient and length.
   Explore subsets in training folds; predeclare any validation shortlist.
7. Supply a Slurm batch job matching the parent examples: `gpu-pre`, `ml-vuln`,
   one A100 80 GB, eight CPUs, 80 GB RAM, existing Python/CUDA modules and venv.
   Keep outputs/cache inside M2 by default; support resume and analysis-only runs.
8. Reduce the feature set with nested, content-grouped training CV: rank features
   inside each outer training partition, remove absolute-Spearman redundancies,
   compare fixed 5/10/20-feature budgets, and choose the smallest set within a
   predeclared AUC margin. Keep extraction duration outside the reference attack;
   analyze raw and token-length-adjusted time as a separately labelled diagnostic.

Exact duplicate content is grouped within CV. All files receive predictions, but
validation metrics exclude train overlap and repeated validation content, with
explicit exclusion reasons. Near-duplicate detection is outside this version.

The archive's 270 files were an exploratory step, not its final evaluation size.
Full dataset means all rows in the chosen dataset configuration; it does not mean
all tokens in each file. M2 retains its 2,048-token extraction cap.
