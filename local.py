from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
LANGUAGE = "Python"       # Go, Java, Python, Ruby, or Rust
SPLIT = "train"      # train or validation
MODEL_ID = "bigcode/starcoder2-3b"
SAMPLE_LIMIT = None          # use None for the full split
MAX_LENGTH = 1024            # StarCoder2 supports up to 16,384 tokens
OUTPUT_DIR = Path("artifacts")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32

print(f"Using {DEVICE} with {DTYPE}")
if DEVICE.type == "cpu":
    print("Warning: StarCoder2-3B is much faster on a GPU.")

dataset = load_dataset(DATASET_ID, LANGUAGE, split=SPLIT)
# print(dataset.features) # {'sample_id': Value('large_string'), 'content': Value('large_string'), 'membership': Value('large_string')}
# print(dataset[0]) # {'sample_id': '...', 'content': '...', 'membership': 'member'}
# dataset = dataset.add_column("sample_id", range(len(dataset))) # not needed

# print(f"Dataset of {len(dataset):,} {LANGUAGE} with files")

dataset = dataset.filter(
    lambda row: row["membership"] in {"non-member", "member"}
)

# print(f"Filtered to {len(dataset):,} {LANGUAGE} files with known membership")

if SAMPLE_LIMIT is not None:
    dataset = dataset.shuffle(seed=42)
    dataset = dataset.select(range(min(SAMPLE_LIMIT, len(dataset))))

data = dataset.to_pandas()[["sample_id", "content", "membership"]]
data["label"] = data["membership"].map({"non-member": 0, "member": 1})
if data["label"].isna().any():
    raise ValueError(f"Unexpected labels: {sorted(data.loc[data['label'].isna(), 'membership'].unique())}")

print(f"Loaded {len(data):,} {LANGUAGE} files from {SPLIT!r}")
data[["sample_id", "membership", "content"]].head()
data = data[0:3]
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE).to(DEVICE).eval()

# function header needs to stay
# only this function is to modified to use the model for scoring
# no additional input allowed
@torch.inference_mode()
def membership_score(function):
    tokens = tokenizer(
        function, return_tensors="pt", truncation=True, max_length=MAX_LENGTH
    ).to(DEVICE)
    if tokens["input_ids"].shape[1] < 2:
        return np.nan
    loss = model(**tokens, labels=tokens["input_ids"], use_cache=False).loss
    return -loss.item()

data["score"] = [membership_score(function) for function in tqdm(data["content"], desc="Scoring")]
print(data[["sample_id", "membership", "score"]].head())

evaluated = data.dropna(subset=["score"])
auc = roc_auc_score(evaluated["label"], evaluated["score"])
fpr, tpr, _ = roc_curve(evaluated["label"], evaluated["score"])
print(f"ROC-AUC: {auc:.4f}")

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, label=f"negative loss (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "--", color="0.5", label="random")
ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title=f"{LANGUAGE} membership inference")
ax.grid(alpha=0.25)
ax.legend(loc="lower right")
fig.tight_layout()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
data[["sample_id", "membership", "score"]].to_csv(OUTPUT_DIR / "predictions.csv", index=False)
fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=160)
print(f"Saved results to {OUTPUT_DIR.resolve()}")
plt.show()