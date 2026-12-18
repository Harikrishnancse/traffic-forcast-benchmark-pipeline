#!/usr/bin/env bash
# Run the full PEMS07M benchmark on one GPU (288 -> 288, OpenCity's default in conf/general_conf/pretrain.conf).
#
# Usage (from the repo root, with the venv active):
#   bash run_all.sh                 # baselines + OpenCity zero-shot
#   FINETUNE=1 bash run_all.sh      # also OpenCity linear-probe fine-tuning ("-mode eval")
#   EPOCHS=30 GPU=0 bash run_all.sh # defaults shown
#   BASELINES="STGCN MTGNN" bash run_all.sh   # choose baselines (default: STGCN AGCRN GWN)
#
# Needs: data/PEMS07M/ and model_weights/OpenCity/OpenCity-{plus,base,mini}.pth  ->  bash download_data.sh
# Logs:  logs/<run>.log  (each ends with "Average Horizon, MAE: ..., RMSE: ..., MAPE: ...")
# Predictions: results/PEMS07M/<run>/predictions.npy (every test window), then analysis/compare.py
#              writes results/PEMS07M/summary.csv and per_horizon.csv

set -u
EPOCHS="${EPOCHS:-30}"
GPU="${GPU:-0}"
FINETUNE="${FINETUNE:-0}"
BASELINES="${BASELINES:-STGCN AGCRN GWN}"   # all available: STGCN TGCN AGCRN GWN MTGNN ASTGCN STSGCN MSDR PDFormer STWA

cd "$(dirname "$0")"
mkdir -p logs
LOGS="$(pwd)/logs"
cd model
export CUDA_VISIBLE_DEVICES="$GPU"   # one GPU; otherwise the code uses DataParallel over all GPUs

run() {   # run <log name> <Run.py args...>
    local name="$1"; shift
    echo "=== $name  ($(date '+%F %T'))"
    python Run.py "$@" -run_name "$name" 2>&1 | tee "$LOGS/$name.log"
}

# 1. Baselines: train + test
for M in $BASELINES; do
    run "$M" -mode ori -model "$M" --real_value False --epochs "$EPOCHS"
done

# 2. OpenCity: zero-shot (and optionally linear-probe fine-tuning)
for SIZE in plus base mini; do
    case $SIZE in
        plus) DIMS="--embed_dim 512 --skip_dim 512 --enc_depth 6" ;;
        base) DIMS="--embed_dim 256 --skip_dim 256 --enc_depth 3" ;;
        mini) DIMS="--embed_dim 128 --skip_dim 128 --enc_depth 3" ;;
    esac
    run "OpenCity-$SIZE-zeroshot" -mode test -model OpenCity -load_pretrain_path "OpenCity-$SIZE.pth" $DIMS
    if [ "$FINETUNE" = "1" ]; then
        run "OpenCity-$SIZE-finetune" -mode eval -model OpenCity -load_pretrain_path "OpenCity-$SIZE.pth" \
            -save_pretrain_path "OpenCity-$SIZE-ft.pth" $DIMS --epochs "$EPOCHS"
    fi
done

# 3. Compare all runs from their saved predictions
cd ..
python analysis/compare.py --dataset PEMS07M
