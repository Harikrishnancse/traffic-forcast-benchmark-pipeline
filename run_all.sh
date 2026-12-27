#!/usr/bin/env bash
# Run the benchmark on one GPU (288 -> 288, OpenCity's default in conf/general_conf/pretrain.conf).
# Dataset: PEMS07M by default; DATASET=<NAME> uses data/<NAME>/<NAME>.npz + <NAME>_rn_adj.npy instead.
# Several datasets in one call: DATASET="PEMS07M ECity_speed" runs the selected models on each in turn.
#
# Every run has tags; pick runs by tag or by name (from the repo root, with the venv active):
#   bash run_all.sh                          # default: STGCN AGCRN GWN + OpenCity zero-shot (as before)
#   TAGS=new bash run_all.sh                 # only the newly added models: CustomGCN, CustomGNN, Chronos, OpenCity-ICL
#   TAGS="custom" bash run_all.sh            # CustomGCN + CustomGNN
#   TAGS=core bash run_all.sh                # 10 baselines + CustomGCN + CustomGNN + zero-shot OpenCity-plus and Chronos-3-base
#   TAGS=icl bash run_all.sh                 # OpenCity-plus corrected with its own past errors (static + rolling)
#   TAGS="stfm" bash run_all.sh              # spatio-temporal foundation models (OpenCity + Chronos-2/3)
#   TAGS="new,opencity" bash run_all.sh      # several tags: a run is picked if it has any of them
#   MODELS="CustomGNN Chronos2-zeroshot" bash run_all.sh    # exact run names
#   LIST=1 bash run_all.sh                   # list every run with its tags, run nothing
#   DRY_RUN=1 TAGS=new bash run_all.sh       # print the commands only
#   FINETUNE=1 bash run_all.sh               # default set + OpenCity linear-probe fine-tuning
#   BASELINES="STGCN MTGNN" bash run_all.sh  # change which baselines are in the default set
#   EPOCHS=30 GPU=0 bash run_all.sh          # defaults shown
#   DATASET=ECity_speed TAGS=custom bash run_all.sh            # another dataset (default PEMS07M)
#   DATASET=ECity_speed BATCH_SIZE=32 TAGS=custom bash run_all.sh   # smaller batches for a bigger graph
#   DATASET="PEMS07M ECity_speed" BATCH_SIZE="PEMS07M:64 ECity_speed:32" TAGS=custom bash run_all.sh
#                                            # both datasets, batch size per dataset (a plain number = all datasets)
#
# Tags: default, core, baseline, gcn, gnn, transformer, opencity, stfm, tsfm, chronos, zeroshot, finetune, icl, new, custom
# Needs: data/<DATASET>/ and model_weights/OpenCity/OpenCity-{plus,base,mini}.pth  ->  bash download_data.sh
#        Chronos runs: pip install "chronos-forecasting>=3.0", weights in model_weights/Chronos/<name>/ (download_data.sh)
# Logs:  logs/<DATASET>/<run>.log  (each ends with "Average Horizon, MAE: ..., RMSE: ..., MAPE: ...")
# Weights: not saved (disk space). SAVE_WEIGHTS=1 keeps each trained run's best-validation model in
#          model_weights/<Model>/<DATASET>_<run>.pth
# Predictions: results/<DATASET>/<run>/predictions.npy (every test window), then analysis/compare.py
#              writes results/<DATASET>/summary.csv and per_horizon.csv (all runs saved so far)

set -u
DATASET="${DATASET:-PEMS07M}"   # one or more names, space- or comma-separated
EPOCHS="${EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-}"   # empty: conf/general_conf/global_baselines.conf (64); "32" or "PEMS07M:64 ECity_speed:32"
GPU="${GPU:-0}"
FINETUNE="${FINETUNE:-0}"
BASELINES="${BASELINES:-STGCN AGCRN GWN}" # all available: STGCN TGCN AGCRN GWN MTGNN ASTGCN STSGCN MSDR PDFormer STWA
TAGS="${TAGS:-}"
MODELS="${MODELS:-}"
LIST="${LIST:-0}"
DRY_RUN="${DRY_RUN:-0}"
SAVE_WEIGHTS="${SAVE_WEIGHTS:-0}"

PLUS="--embed_dim 512 --skip_dim 512 --enc_depth 6"
BASE="--embed_dim 256 --skip_dim 256 --enc_depth 3"
MINI="--embed_dim 128 --skip_dim 128 --enc_depth 3"
TRAIN="--real_value False --epochs $EPOCHS"

# run name | tags | Run.py arguments
REGISTRY="
STGCN|core baseline gcn|-mode ori -model STGCN $TRAIN
TGCN|core baseline gcn|-mode ori -model TGCN $TRAIN
AGCRN|core baseline gcn|-mode ori -model AGCRN $TRAIN
ASTGCN|core baseline gcn|-mode ori -model ASTGCN $TRAIN
STSGCN|core baseline gcn|-mode ori -model STSGCN $TRAIN
GWN|core baseline gnn|-mode ori -model GWN $TRAIN
MTGNN|core baseline gnn|-mode ori -model MTGNN $TRAIN
MSDR|core baseline gnn|-mode ori -model MSDR $TRAIN
PDFormer|core baseline transformer|-mode ori -model PDFormer $TRAIN
STWA|core baseline transformer|-mode ori -model STWA $TRAIN
OpenCity-plus-zeroshot|default core opencity stfm zeroshot|-mode test -model OpenCity -load_pretrain_path OpenCity-plus.pth $PLUS
OpenCity-base-zeroshot|default opencity stfm zeroshot|-mode test -model OpenCity -load_pretrain_path OpenCity-base.pth $BASE
OpenCity-mini-zeroshot|default opencity stfm zeroshot|-mode test -model OpenCity -load_pretrain_path OpenCity-mini.pth $MINI
OpenCity-plus-finetune|opencity stfm finetune|-mode eval -model OpenCity -load_pretrain_path OpenCity-plus.pth $PLUS --epochs $EPOCHS
OpenCity-base-finetune|opencity stfm finetune|-mode eval -model OpenCity -load_pretrain_path OpenCity-base.pth $BASE --epochs $EPOCHS
OpenCity-mini-finetune|opencity stfm finetune|-mode eval -model OpenCity -load_pretrain_path OpenCity-mini.pth $MINI --epochs $EPOCHS
CustomGCN|new core custom gcn|-mode ori -model CustomGCN $TRAIN
CustomGNN|new core custom gnn|-mode ori -model CustomGNN $TRAIN
Chronos2-zeroshot|new stfm tsfm chronos zeroshot|-mode test -model Chronos --real_value True --chronos_model chronos-2 --chronos_multivariate True
Chronos3-base-zeroshot|new core stfm tsfm chronos zeroshot|-mode test -model Chronos --real_value True --chronos_model chronos-3-base --chronos_multivariate True
ChronosBolt-base-zeroshot|new tsfm chronos zeroshot|-mode test -model Chronos --real_value True --chronos_model chronos-bolt-base --chronos_multivariate False --chronos_batch_series 512
OpenCity-plus-ICL-static|new opencity stfm icl|-mode test -model OpenCityICL -load_pretrain_path ../OpenCity/OpenCity-plus.pth $PLUS --icl_memory static
OpenCity-plus-ICL-rolling|new opencity stfm icl|-mode test -model OpenCityICL -load_pretrain_path ../OpenCity/OpenCity-plus.pth $PLUS --icl_memory rolling
"

has_word() {   # has_word "<words>" <word>
    case " $(echo "$1" | tr ',' ' ') " in *" $2 "*) return 0 ;; esac
    return 1
}

selected() {   # selected <name> <tags>
    local name="$1" tags="$2" t
    if [ -n "$MODELS" ]; then has_word "$MODELS" "$name"; return; fi
    if [ -n "$TAGS" ]; then
        for t in $(echo "$TAGS" | tr ',' ' '); do has_word "$tags" "$t" && return 0; done
        return 1
    fi
    has_word "$BASELINES" "$name" && has_word "$tags" baseline && return 0
    has_word "$tags" default && return 0
    [ "$FINETUNE" = "1" ] && has_word "$tags" finetune && return 0
    return 1
}

cd "$(dirname "$0")"
if [ "$LIST" = "1" ]; then
    printf '%-28s %s\n' RUN TAGS
    echo "$REGISTRY" | while IFS='|' read -r name tags rest; do
        [ -n "$name" ] && printf '%-28s %s\n' "$name" "$tags"
    done
    exit 0
fi

DATASETS="$(echo "$DATASET" | tr ',' ' ')"

save_args() {   # save_args <dataset> <run>: no checkpoints unless SAVE_WEIGHTS=1, then one file per dataset and run
    if [ "$SAVE_WEIGHTS" = "1" ]; then echo "-save_model True -save_pretrain_path ${1}_$2.pth"; else echo "-save_model False"; fi
}

batch_for() {   # batch_for <dataset>: batch size from BATCH_SIZE ("32" for all, or "NAME:32 ..."), empty = config default
    local tok size=""
    for tok in $(echo "$BATCH_SIZE" | tr ',' ' '); do
        case "$tok" in
            "$1":*) echo "${tok#*:}"; return ;;
            *:*) ;;
            *) size="$tok" ;;
        esac
    done
    echo "$size"
}

# check every dataset before running anything
missing=0
for D in $DATASETS; do
    if [ ! -f "data/$D/$D.npz" ] || [ ! -f "data/$D/${D}_rn_adj.npy" ]; then
        echo "Missing data/$D/$D.npz or data/$D/${D}_rn_adj.npy"
        missing=1
    fi
done
[ "$missing" = "1" ] && [ "$DRY_RUN" != "1" ] && exit 1

REPO="$(pwd)"
export CUDA_VISIBLE_DEVICES="$GPU"   # one GPU; otherwise the code uses DataParallel over all GPUs

for D in $DATASETS; do
    B="$(batch_for "$D")"
    EXTRA="-dataset $D"
    [ -n "$B" ] && EXTRA="$EXTRA --batch_size $B"
    LOGS="$REPO/logs/$D"
    mkdir -p "$LOGS"
    echo "##### Dataset: $D  (batch size: ${B:-config default})"
    cd "$REPO/model"

    ran=0
    while IFS='|' read -r name tags rest <&3; do
        [ -z "$name" ] && continue
        selected "$name" "$tags" || continue
        ran=$((ran + 1))
        echo "=== $D / $name  [$tags]  ($(date '+%F %T'))"
        if [ "$DRY_RUN" = "1" ]; then
            echo "python Run.py $rest $EXTRA $(save_args "$D" "$name") -run_name $name"
            continue
        fi
        # save_args last so it wins over any -save_pretrain_path in the registry
        # shellcheck disable=SC2086
        python Run.py $rest $EXTRA $(save_args "$D" "$name") -run_name "$name" 2>&1 | tee "$LOGS/$name.log"
    done 3<<EOF
$REGISTRY
EOF

    if [ "$ran" = "0" ]; then
        echo "No run matches TAGS='$TAGS' MODELS='$MODELS'. See: LIST=1 bash run_all.sh"
        exit 1
    fi

    # Compare all saved runs of this dataset from their predictions
    if [ "$DRY_RUN" != "1" ]; then
        cd "$REPO"
        python analysis/compare.py --dataset "$D"
    fi
done
