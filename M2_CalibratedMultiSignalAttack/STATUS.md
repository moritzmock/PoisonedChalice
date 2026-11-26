# Prepared experiment status

Prepared on 2026-11-26. Code, input data and verification artifacts are saved in
this folder. The original submission package remains unchanged.

## Input data saved and audited

`runs/python_full/dataset/train.parquet` contains all **10,000** public Python
training files, balanced 5,000/5,000. `validation.parquet` contains all **1,000**
validation files: 245 visible members, 255 visible non-members, and 500 masked
labels. Both snapshots include complete source text, original sample IDs, stable
row keys, exact content hashes and labels. No row limit was applied.

- Dataset: `Poisoned-Chalice/ICSE-2027-public`.
- Pinned dataset commit: `65da2b20d2460959d387bb4b54763f4cf0b6c022`.
- Target: `bigcode/starcoder2-3b` only.
- Pinned model commit: `733247c55e3f73af49ce8e9c7949bf14af205928`.
- Exact duplicates within either split: zero.
- Exact train/validation overlap: zero.
- Contradictory labels on identical content: zero.
- Every input content hash and both Parquet checksums verified.

The audit is saved in `verification/input_audit.json`. This is the entire public
Python release, which is smaller than the separate competition release.

## Verification performed

`verification/tests.log` records **13 passing offline tests**, including formula
agreement for all 57 fields, no target-model updates, short/missing-feature
behavior, crash recovery, corrupted-checkpoint rejection, masked labels,
duplicate-aware evaluation, paired metrics, full saved-feature analysis,
held-out permutation importance, all 21 built-in ablations plus a custom
individual-signal removal, and fitted-model prediction replay.

The cluster script passes `bash -n`; its parent-folder path resolution and
analysis-only command are also exercised with stand-in cluster commands. Python
compilation and `git diff --check` succeeded. The latest end-to-end synthetic
artifacts are under `verification/offline-sqwbp1rr/analysis/`. Earlier offline
test artifacts are retained separately. These scores are **synthetic fixtures**,
not membership-inference results.

## Full GPU extraction remains to run

This workspace has no CUDA device or `sbatch`. No full StarCoder2 forward/backward
extraction, real feature table, trained Python attack or validation performance
claim has been produced here. GPU model weights will be cached under this folder
when the cluster job starts. Input preparation is portable: its environment is
recorded separately from the environment pinned at the first extraction.

On the cluster, with the environment and this folder available:

```bash
cd M2_CalibratedMultiSignalAttack
sbatch run_python.batch
```

See [RUNNING.md](RUNNING.md) for environment setup, overrides, resuming and
CPU-only post-hoc ablations, including arbitrary individual-signal subsets.

The default was subsequently changed to full-train / validation evaluation, with
no internal split. A regression test checks that no fold creation or CV occurs.
Cluster deployment is authorized; the initial local-only status above records
the preparation stage.
