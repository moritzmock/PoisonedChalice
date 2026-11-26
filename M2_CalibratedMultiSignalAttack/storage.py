"""Atomic local artifacts and integrity-checked, append-only feature checkpoints."""

import hashlib
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def environment():
    packages = {}
    for name in ("torch", "transformers", "datasets", "huggingface-hub", "numpy", "pandas", "pyarrow", "scikit-learn", "matplotlib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


class FeatureStore:
    """One writer per run. A shard without its checksum sidecar is uncommitted."""

    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        manifest = self.root / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError("Extraction settings/data/code changed. Choose a new run directory.")
        else:
            if list(self.root.glob("part-*")):
                raise ValueError("Feature shards exist without an extraction manifest.")
            write_json(manifest, identity)
        self.completed = set()
        self.status_counts = {}
        self.parts = []
        for sidecar in sorted(self.root.glob("part-*.json")):
            info = json.loads(sidecar.read_text())
            parquet = sidecar.with_suffix(".parquet")
            if not parquet.exists() or sha256_file(parquet) != info["sha256"]:
                raise ValueError(f"Corrupt checkpoint: {parquet}")
            rows = pd.read_parquet(parquet, columns=["sample_key", "status"])
            keys = rows.sample_key.tolist()
            if len(keys) != info["rows"] or len(set(keys)) != len(keys) or self.completed.intersection(keys):
                raise ValueError(f"Duplicate or inconsistent checkpoint: {parquet}")
            self.completed.update(keys)
            for key, count in rows.status.value_counts().items():
                self.status_counts[key] = self.status_counts.get(key, 0) + int(count)
            self.parts.append(parquet)

    def append(self, records):
        if not records:
            return
        frame = pd.DataFrame(records)
        keys = frame.sample_key.tolist()
        if len(set(keys)) != len(keys) or self.completed.intersection(keys):
            raise ValueError("Refusing duplicate feature records")
        parquet = self.root / f"part-{len(self.parts):06d}.parquet"
        write_parquet(parquet, frame)
        write_json(parquet.with_suffix(".json"), {"rows": len(frame), "sha256": sha256_file(parquet)})
        self.parts.append(parquet)
        self.completed.update(keys)
        for key, count in frame.status.value_counts().items():
            self.status_counts[key] = self.status_counts.get(key, 0) + int(count)

    def read(self):
        if not self.parts:
            raise ValueError("No committed feature shards")
        return pd.concat([pd.read_parquet(p) for p in self.parts], ignore_index=True)
