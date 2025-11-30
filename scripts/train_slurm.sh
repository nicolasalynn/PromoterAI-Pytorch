#!/bin/bash

#SBATCH --partition=gpu-general-pool
#SBATCH --mem=128G
#SBATCH --job-name=promoterai
#SBATCH --ntasks=12
#SBATCH --time=120:00:00
#SBATCH --output=logs/%j_%x.out
#SBATCH --error=logs/%j_%x.err
#SBATCH --gres=gpu:4 -A gpu-general-users_v2
##SBATCH --exclude=compute-0-53,compute-0-52,compute-0-58,compute-0-332,compute-0-333,compute-0-377,compute-0-300,compute-0-390,compute-0-420,compute-0-333,compute-0-390
##SBATCH --nodelist=compute-0-100
#SBATCH -A tamirtul-users_v2
#SBATCH --qos=public
source ~/.bashrc
# ============================================================
# PromoterAI Training Script for SLURM
# ============================================================
# Usage:
#   sbatch scripts/train_slurm.sh [--with-mlm]
#
# To run with MLM: sbatch scripts/train_slurm.sh --with-mlm
# ============================================================

set -e

# Parse arguments
WITH_MLM=""
if [[ "$1" == "--with-mlm" ]]; then
    WITH_MLM="--with_mlm"
    echo "Training WITH MLM objective"
else
    echo "Training WITHOUT MLM objective (track only)"
fi

# Create log directory
mkdir -p logs

# Set paths - EDIT THESE FOR YOUR SETUP
PROJECT_DIR="/tamir2/nicolaslynn/projects/PromoterAI"
DATA_DIR="${PROJECT_DIR}/data"
OUTPUT_DIR="${PROJECT_DIR}/output/run_$(date +%Y%m%d_%H%M%S)"

# Reference genome
FASTA_FILE="/tamir2/nicolaslynn/data/genomes/grch38/full/hg38.fa"

# Data files
TSS_FILE="${DATA_DIR}/annotation/tss_hg38.tsv"
BIGWIG_FILE="${DATA_DIR}/bigwig/bigwig_paths.tsv"
BIGWIG_DIR="${DATA_DIR}/bigwig/files"  # Directory containing downloaded bigwig files

# Verify files exist
if [[ ! -f "${TSS_FILE}" ]]; then
    echo "ERROR: TSS file not found: ${TSS_FILE}"
    exit 1
fi

if [[ ! -f "${FASTA_FILE}" ]]; then
    echo "ERROR: FASTA file not found: ${FASTA_FILE}"
    exit 1
fi

if [[ ! -d "${BIGWIG_DIR}" ]]; then
    echo "WARNING: Bigwig directory not found: ${BIGWIG_DIR}"
    echo "Run 'bash scripts/setup_data.sh --bigwig-only' to download bigwig files"
fi

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Print configuration
echo "============================================"
echo "Configuration:"
echo "  TSS file:     ${TSS_FILE}"
echo "  FASTA file:   ${FASTA_FILE}"
echo "  Bigwig file:  ${BIGWIG_FILE}"
echo "  Output dir:   ${OUTPUT_DIR}"
echo "  GPUs:         ${SLURM_GPUS_ON_NODE:-4}"
echo "============================================"

# Activate conda environment (adjust for your setup)
# Source conda.sh directly instead of using conda init (which is for interactive shells)
source /tamir2/nicolaslynn/home/miniconda3/etc/profile.d/conda.sh

conda activate genomics_dl310

# Set CUDA
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Prevent OMP warning - set threads per process for distributed training
export OMP_NUM_THREADS=2

# Multi-GPU training with torchrun
NGPUS=$(nvidia-smi -L | wc -l)
echo "Detected ${NGPUS} GPUs"

cd "${PROJECT_DIR}"

torchrun \
    --standalone \
    --nproc_per_node=${NGPUS} \
    promoterai_pytorch/train.py \
    --tss_file "${TSS_FILE}" \
    --fasta_file "${FASTA_FILE}" \
    --bigwig_file "${BIGWIG_FILE}" \
    --bigwig_dir "${BIGWIG_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_blocks 24 \
    --model_dim 1024 \
    --input_length 20480 \
    --output_length 4096 \
    --batch_size 8 \
    --epochs 100 \
    --lr 1e-3 \
    --weight_decay 0.01 \
    --grad_clip 0.1 \
    --epoch_fraction 0.1 \
    --num_workers 4 \
    --amp \
    --compile \
    --grad_checkpoint \
    --grad_accum 4 \
    --wandb \
    --wandb_project promoterai \
    ${WITH_MLM}

echo "Training complete. Output saved to: ${OUTPUT_DIR}"
