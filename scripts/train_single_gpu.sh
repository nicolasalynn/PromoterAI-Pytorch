#!/bin/bash
#SBATCH --job-name=promoterai_1gpu
#SBATCH --output=logs/%j_%x.out
#SBATCH --error=logs/%j_%x.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00

# ============================================================
# PromoterAI Single-GPU Training Script
# ============================================================
# Usage:
#   sbatch scripts/train_single_gpu.sh
#   OR run directly: bash scripts/train_single_gpu.sh
# ============================================================

set -e

# Parse arguments
WITH_MLM=""
if [[ "$1" == "--with-mlm" ]]; then
    WITH_MLM="--with_mlm"
    echo "Training WITH MLM objective"
fi

mkdir -p logs

# Paths
PROJECT_DIR="/tamir2/nicolaslynn/projects/PromoterAI"
DATA_DIR="${PROJECT_DIR}/data"
OUTPUT_DIR="${PROJECT_DIR}/output/run_single_$(date +%Y%m%d_%H%M%S)"

# Reference genome
FASTA_FILE="/tamir2/nicolaslynn/data/genomes/grch38/full/hg38.fa"

# Data files
TSS_FILE="${DATA_DIR}/annotation/tss_hg38.tsv"
BIGWIG_FILE="${DATA_DIR}/bigwig/hg38.tsv"
BIGWIG_DIR="${DATA_DIR}/bigwig/files"

mkdir -p "${OUTPUT_DIR}"

echo "Output dir: ${OUTPUT_DIR}"

cd "${PROJECT_DIR}"

python promoterai_pytorch/train.py \
    --tss_file "${TSS_FILE}" \
    --fasta_file "${FASTA_FILE}" \
    --bigwig_file "${BIGWIG_FILE}" \
    --bigwig_dir "${BIGWIG_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_blocks 24 \
    --model_dim 1024 \
    --input_length 20480 \
    --output_length 4096 \
    --batch_size 4 \
    --epochs 100 \
    --lr 5e-4 \
    --num_workers 2 \
    ${WITH_MLM}

echo "Done! Output: ${OUTPUT_DIR}"
