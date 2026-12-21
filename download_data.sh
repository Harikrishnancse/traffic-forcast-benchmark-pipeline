#!/usr/bin/env bash
# Download datasets and OpenCity checkpoints from Hugging Face into this repo (run on the GPU machine).
#
# Usage (from anywhere):
#   bash download_data.sh                    # PEMS07M + OpenCity Plus/Base/Mini weights
#   bash download_data.sh PEMS07M METR_LA    # these datasets + weights
#
# Datasets: https://huggingface.co/datasets/hkuds/OpenCity-dataset
#   PEMS07M PEMS04 PEMS08 METR_LA PEMS_BAY CD_DIDI SZ_DIDI NYC_TAXI CHI_TAXI NYC_BIKE-3
#   TrafficCD TrafficHZ TrafficJN TrafficNJ TrafficSH TrafficTJ TrafficZZ
# Result: data/<NAME>/...,  model_weights/OpenCity/OpenCity-{plus,base,mini}.pth
#         and model_weights/Chronos/{chronos-2,chronos-3-base,chronos-bolt-base}/{config.json,model.safetensors}
# Files that already exist are skipped.

set -euo pipefail
cd "$(dirname "$0")"

DATASETS=("${@:-PEMS07M}")
HF=https://huggingface.co

fetch() {   # fetch <url> <output file>
    echo "  downloading $(basename "$2") ..."
    curl -fL --retry 3 --progress-bar -o "$2.part" "$1" && mv "$2.part" "$2"
}

echo "=== Datasets -> data/"
mkdir -p data
for NAME in "${DATASETS[@]}"; do
    if [ -d "data/$NAME" ]; then echo "  data/$NAME exists, skipping"; continue; fi
    fetch "$HF/datasets/hkuds/OpenCity-dataset/resolve/main/$NAME.zip" "data/$NAME.zip"
    unzip -q -o "data/$NAME.zip" -d data/ && rm "data/$NAME.zip"
    echo "  -> data/$NAME/: $(ls "data/$NAME" | tr '\n' ' ')"
done

echo "=== OpenCity checkpoints -> model_weights/OpenCity/"
mkdir -p model_weights/OpenCity
for M in Plus Base Mini; do
    FILE="OpenCity-$(echo "$M" | tr '[:upper:]' '[:lower:]').pth"
    if [ -f "model_weights/OpenCity/$FILE" ]; then echo "  $FILE exists, skipping"; continue; fi
    fetch "$HF/hkuds/OpenCity-$M/resolve/main/$FILE" "model_weights/OpenCity/$FILE"
done

echo "=== Chronos checkpoints -> model_weights/Chronos/"
for M in chronos-2 chronos-3-base chronos-bolt-base; do
    mkdir -p "model_weights/Chronos/$M"
    for F in config.json model.safetensors; do
        if [ -f "model_weights/Chronos/$M/$F" ]; then echo "  $M/$F exists, skipping"; continue; fi
        fetch "$HF/amazon/$M/resolve/main/$F" "model_weights/Chronos/$M/$F"
    done
done

echo "=== Done"
ls -la data/*/ model_weights/OpenCity/ model_weights/Chronos/*/
