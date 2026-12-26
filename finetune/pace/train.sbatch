#!/bin/bash
#SBATCH --job-name=verifier-lora
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/train-%j.out

set -euo pipefail

if [ -z "${BASE_MODEL:-}" ]; then
    echo "set BASE_MODEL to the model id" >&2
    exit 2
fi

mkdir -p logs data/adapter
source .venv-train/bin/activate
python -m finetune.train_lora --base-model "$BASE_MODEL" --out data/adapter
