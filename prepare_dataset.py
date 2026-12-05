"""Download one public language and save stable Parquet snapshots."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from datasets import load_dataset


REVISION = "65da2b20d2460959d387bb4b54763f4cf0b6c022"
LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=LANGUAGES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        "Poisoned-Chalice/ICSE-2027-public", args.language,
        revision=REVISION, cache_dir=args.cache_dir,
    )
    labels = {"non-member": 0, "member": 1}
    for split in ("train", "validation"):
        rows = []
        for index, row in enumerate(dataset[split]):
            content = str(row["content"])
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            membership = row.get("membership")
            rows.append({
                **dict(row),
                "sample_key": str(row.get("sample_key") or f"{args.language}:{split}:{index:08d}"),
                "sample_id": str(row.get("sample_id") or f"{args.language.lower()}-{digest}"),
                "content_sha256": digest,
                "y": labels.get(str(membership).lower()),
            })
        pd.DataFrame(rows).to_parquet(args.output_dir / f"{split}.parquet", index=False)
        print(f"Saved {len(rows)} {split} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
