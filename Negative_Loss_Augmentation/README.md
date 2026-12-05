# Negative-loss augmentation

The score is the negative mean next-token loss from StarCoder2-3B. Higher
values mean that a file looks more like a training member.

After extracting scores with `extract_loss`, create aligned inputs with:

```bash
python -m Negative_Loss_Augmentation.prepare_inputs \
  --dataset-dir data/python \
  --train-features outputs/python/negative_loss/train_a_scores.parquet \
  --validation-features outputs/python/negative_loss/validation_a_scores.parquet \
  --output-dir outputs/python/negative_loss_inputs
```

The output contains separate `M1`, `M2`, and `M3` input families. The `M3`
files are also the source tables accepted by the NAP command in the root
README.
