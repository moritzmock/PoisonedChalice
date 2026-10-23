#!/bin/bash

#SBATCH --job-name=PoisonedChalice
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu-pre
#SBATCH --account=ml-vuln
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=20-0:00:00
#SBATCH --gres=gpu:a100-sxm4-80gb:1

set -euo pipefail

# Override any value with: sbatch --export=ALL,PROJECT_ROOT=/path,... <file>
PROJECT_ROOT="${PROJECT_ROOT:-/data/users/momock/PoisonedChalice}"
ENVIRONMENT="${ENVIRONMENT:-${PROJECT_ROOT}/env}"
HF_HOME="${HF_HOME:-${PROJECT_ROOT}/data/huggingface}"
OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/data/results/loss_threshold/${SLURM_JOB_ID}}"
MODEL_PATH="${MODEL_PATH:-bigcode/starcoder2-3b}"
DATASET_ID="${DATASET_ID:-Poisoned-Chalice/ICSE-2027-public}"
LANGUAGE="${LANGUAGE:-Python}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
EVAL_SPLIT="${EVAL_SPLIT:-validation}"
TARGET_FPR="${TARGET_FPR:-0.01}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
DTYPE="${DTYPE:-bfloat16}"
SEED="${SEED:-42}"

mkdir -p "$HF_HOME" "$OUTPUT_PATH"
cd "$PROJECT_ROOT"

module purge
module load python/3.10.8-gcc-12.1.0-linux-ubuntu22.04-zen2
module load cuda/11.8
source "$ENVIRONMENT/bin/activate"

export HF_HOME
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Project:      $PROJECT_ROOT"
echo "Environment:  $ENVIRONMENT"
echo "Dataset:      $DATASET_ID"
echo "Language:     $LANGUAGE"
echo "Train split:  $TRAIN_SPLIT"
echo "Eval split:   $EVAL_SPLIT"
echo "Target FPR:   $TARGET_FPR"
echo "Model:        $MODEL_PATH"
echo "Max length:   $MAX_LENGTH"
echo "Dtype:        $DTYPE"
echo "Output:       $OUTPUT_PATH"

nvidia-smi
python --version
python -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
python -c 'import torch; print(f"PyTorch: {torch.__version__}"); print(f"PyTorch CUDA runtime: {torch.version.cuda}"); print(f"CUDA available: {torch.cuda.is_available()}"); assert torch.cuda.is_available(), "PyTorch cannot access the allocated GPU"; assert torch.version.cuda and torch.version.cuda.startswith("11.8"), f"Expected a CUDA 11.8 PyTorch build, got {torch.version.cuda}"'

srun python -u loss_threshold.py \
    --dataset-id "$DATASET_ID" \
    --language "$LANGUAGE" \
    --train-split "$TRAIN_SPLIT" \
    --eval-split "$EVAL_SPLIT" \
    --target-fpr "$TARGET_FPR" \
    --model-id "$MODEL_PATH" \
    --max-length "$MAX_LENGTH" \
    --seed "$SEED" \
    --device cuda \
    --dtype "$DTYPE" \
    --output-dir "$OUTPUT_PATH"

echo "Completed. Results are in $OUTPUT_PATH"
