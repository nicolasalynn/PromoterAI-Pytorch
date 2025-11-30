#!/bin/bash
# ============================================================
# Data Setup Script for PromoterAI
# ============================================================
# This script downloads/prepares all required data:
# 1. Reference genome (hg38)
# 2. Bigwig files from ENCODE
#
# Usage: bash scripts/setup_data.sh [OPTIONS]
#   --genome-only     Only download reference genome
#   --bigwig-only     Only download bigwig files
#   --genome-dir DIR  Where to store genome (default: data/genome)
#   --bigwig-dir DIR  Where to store bigwig files (default: data/bigwig/files)
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GENOME_DIR="${PROJECT_DIR}/data/genome"
BIGWIG_DIR="${PROJECT_DIR}/data/bigwig/files"
DO_GENOME=true
DO_BIGWIG=true

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --genome-only) DO_BIGWIG=false; shift ;;
        --bigwig-only) DO_GENOME=false; shift ;;
        --genome-dir) GENOME_DIR="$2"; shift 2 ;;
        --bigwig-dir) BIGWIG_DIR="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "============================================"
echo "PromoterAI Data Setup"
echo "  Project dir: ${PROJECT_DIR}"
echo "  Genome dir:  ${GENOME_DIR}"
echo "  Bigwig dir:  ${BIGWIG_DIR}"
echo "============================================"

# Download reference genome
if [[ "${DO_GENOME}" == "true" ]]; then
    echo ""
    echo "=== Downloading hg38 reference genome ==="
    mkdir -p "${GENOME_DIR}"
    cd "${GENOME_DIR}"

    if [[ -f "hg38.fa" ]]; then
        echo "hg38.fa already exists, skipping download"
    else
        echo "Downloading hg38 from UCSC..."
        wget -c "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
        echo "Extracting..."
        gunzip -k hg38.fa.gz
        echo "Indexing with samtools (if available)..."
        samtools faidx hg38.fa 2>/dev/null || echo "samtools not found, skipping indexing"
    fi

    echo "Reference genome ready: ${GENOME_DIR}/hg38.fa"
fi

# Download bigwig files
if [[ "${DO_BIGWIG}" == "true" ]]; then
    echo ""
    echo "=== Downloading ENCODE bigwig files ==="
    echo "WARNING: This will download ~498 bigwig files (~100+ GB total)"
    echo "This may take several hours depending on your connection."
    read -p "Continue? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        mkdir -p "${BIGWIG_DIR}"
        cd "${PROJECT_DIR}"

        python scripts/download_bigwig.py \
            --bigwig_tsv "data/bigwig/hg38.tsv" \
            --output_dir "${BIGWIG_DIR}" \
            --workers 8

        echo "Bigwig files downloaded to: ${BIGWIG_DIR}"
        echo "Updated paths file: ${BIGWIG_DIR}/bigwig_paths.tsv"

        # Copy the paths file to expected location
        cp "${BIGWIG_DIR}/bigwig_paths.tsv" "${PROJECT_DIR}/data/bigwig/bigwig_paths.tsv"
    else
        echo "Skipping bigwig download"
    fi
fi

echo ""
echo "============================================"
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit scripts/train_slurm.sh to set FASTA_FILE path"
echo "2. Submit training job: sbatch scripts/train_slurm.sh"
echo "============================================"
