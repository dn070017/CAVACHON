#!/usr/bin/env bash
# Download the TF lists and write the TF / RNA-WO-TF modalities of the
# three datasets (scripts/PREPARE_DATASET.md §5), plus the 10x RNA without
# the TF split.
#
#   10x Multiome (human): Lambert et al. (2018), "The Human Transcription
#       Factors", v1.01 (humantfs.ccbr.utoronto.ca), 1,639 TFs
#   SNARE-seq, SHARE-seq (mouse): the pySCENIC mouse list allTFs_mm.txt
#       (resources.aertslab.org/cistarget/tf_lists), 1,860 TFs
#
# Each list is downloaded once into sample_data/Glue/tf_lists/ and reused
# from there afterwards. --skip-atac-output keeps the existing
# *-ATAC-Selected.h5ad (the trained models use them); only the RNA and TF
# outputs are (re)written, next to each input:
#   <stem>-TF-Selected.h5ad, <stem>-WO-TF-Selected.h5ad (with --tf)
#   <stem>-Selected.h5ad                                (without --tf)
#
# Usage (from the repository root):
#   bash scripts/prepare_tf_datasets.sh            # all three datasets
#   bash scripts/prepare_tf_datasets.sh 10x snare  # some of them

set -euo pipefail

cd "$(dirname "$0")/.."

GLUE=sample_data/Glue
TF_LISTS=$GLUE/tf_lists
PY=(pixi run --frozen python)

prepare_10x() {
    local dir=$GLUE/10x-multiome
    local rna=$dir/10x-Multiome-Pbmc10k-RNA.h5ad
    local atac=$dir/10x-Multiome-Pbmc10k-ATAC.h5ad
    echo "=== 10x: Lambert (2018) human TFs"
    "${PY[@]}" scripts/prepare_tf_list.py --source lambert2018 --rna "$rna" --outdir "$TF_LISTS"
    # ATAC, TF -> RNA: TF and RNA-WO-TF
    "${PY[@]}" scripts/prepare_dataset.py --rna "$rna" --atac "$atac" \
        --tf "$TF_LISTS/lambert2018_tfs_in_10x-Multiome-Pbmc10k-RNA.txt" \
        --skip-atac-output
    # decomposition and ATAC -> RNA: all genes (no TF split)
    "${PY[@]}" scripts/prepare_dataset.py --rna "$rna" --atac "$atac" \
        --skip-atac-output
}

prepare_snare() {
    local dir=$GLUE/snare-seq
    local rna=$dir/Chen-2019-RNA.h5ad
    echo "=== SNARE: pySCENIC mouse TFs"
    "${PY[@]}" scripts/prepare_tf_list.py --source scenic_mm --rna "$rna" --outdir "$TF_LISTS"
    "${PY[@]}" scripts/prepare_dataset.py --rna "$rna" --atac "$dir/Chen-2019-ATAC.h5ad" \
        --tf "$TF_LISTS/scenic_mm_tfs_in_Chen-2019-RNA.txt" \
        --skip-atac-output
}

prepare_share() {
    local dir=$GLUE/share-seq
    local rna=$dir/Ma-2020-RNA.h5ad
    echo "=== SHARE: pySCENIC mouse TFs"
    "${PY[@]}" scripts/prepare_tf_list.py --source scenic_mm --rna "$rna" --outdir "$TF_LISTS"
    "${PY[@]}" scripts/prepare_dataset.py --rna "$rna" --atac "$dir/Ma-2020-ATAC.h5ad" \
        --batch-key batch \
        --tf "$TF_LISTS/scenic_mm_tfs_in_Ma-2020-RNA.txt" \
        --skip-atac-output
}

datasets=("$@")
if [ ${#datasets[@]} -eq 0 ]; then
    datasets=(10x snare share)
fi
for dataset in "${datasets[@]}"; do
    case "$dataset" in
        10x) prepare_10x ;;
        snare) prepare_snare ;;
        share) prepare_share ;;
        *) echo "unknown dataset: $dataset (10x, snare or share)" >&2; exit 1 ;;
    esac
done
