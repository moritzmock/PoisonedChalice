"""Materialize the same explicit A score for the M1, M2, and M3 inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from .negative_loss_input import A_SCORE_COLUMN, DEFAULT_LOSS_COLUMN, align_a_scores
except ImportError:  # Allow direct execution from this folder.
    from negative_loss_input import A_SCORE_COLUMN, DEFAULT_LOSS_COLUMN, align_a_scores


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def prepare_split(
    rows: pd.DataFrame,
    features: pd.DataFrame,
    output_dir: Path,
    split: str,
    *,
    loss_column: str = DEFAULT_LOSS_COLUMN,
) -> dict[str, Path]:
    """Write approach-specific inputs aligned to the dataset's sample order."""
    augmented_rows = align_a_scores(rows, features, loss_column=loss_column)
    feature_columns = [column for column in features.columns if column != "sample_key"]
    aligned_features = rows[["sample_key"]].merge(
        features[["sample_key", *feature_columns]],
        on="sample_key",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if aligned_features[loss_column].isna().any():
        raise ValueError("M2 features do not cover every dataset row")
    aligned_features[A_SCORE_COLUMN] = augmented_rows[A_SCORE_COLUMN].to_numpy()

    paths = {
        "m1": output_dir / "M1" / f"{split}_a_scores.parquet",
        "m2": output_dir / "M2" / f"{split}_features.parquet",
        "m3": output_dir / "M3" / f"{split}.parquet",
    }
    _write_parquet(augmented_rows[["sample_key", A_SCORE_COLUMN]], paths["m1"])
    _write_parquet(aligned_features, paths["m2"])
    _write_parquet(augmented_rows, paths["m3"])
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--loss-column", default=DEFAULT_LOSS_COLUMN)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    feature_paths = {
        "train": args.train_features,
        "validation": args.validation_features,
    }
    outputs = {}
    for split, feature_path in feature_paths.items():
        dataset_path = args.dataset_dir / f"{split}.parquet"
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Missing dataset split: {dataset_path}")
        if not feature_path.is_file():
            raise FileNotFoundError(f"Missing feature input: {feature_path}")
        written = prepare_split(
            pd.read_parquet(dataset_path),
            pd.read_parquet(feature_path),
            args.output_dir,
            split,
            loss_column=args.loss_column,
        )
        outputs[split] = {name: str(path) for name, path in written.items()}
    manifest = {
        "definition": f"{A_SCORE_COLUMN} = -{args.loss_column}",
        "target_model": "bigcode/starcoder2-3b",
        "outputs": outputs,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
