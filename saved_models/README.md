# Saved paper states

Each language directory contains the negative-loss-augmented NAP state, the
LSC+ adapter configuration and weights, and the frozen fusion state.

Verify one language from the repository root:

```bash
python verify_saved_artifacts.py --language python
```

Valid choices are `go`, `java`, `python`, `ruby`, and `rust`.

This command checks that all three states can be read and recomputes the paper
metrics from the included predictions. It does not perform new StarCoder2 or
Qwen inference. Use `FULL_TRAINING.md` for a new end-to-end run.

Joblib uses Python object deserialization. Load these files only from a trusted
copy of this replication package.

`SHA256SUMS` records the expected digest of every saved state. The verification
command checks these digests before loading joblib data.
