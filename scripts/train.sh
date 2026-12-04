#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/train.sh {oc20|qm9|md17} {single|ddp|graph} [trainer options]" >&2
    exit 2
}

[[ $# -ge 2 ]] || usage
task=$1
mode=$2
shift 2
case "$mode" in
    single) launcher=(python -m) ;;
    ddp|graph) launcher=(python -m torch.distributed.run --standalone --nproc-per-node=8 -m) ;;
    *) usage ;;
esac

case "$task" in
    oc20)
        batch=2
        [[ "$mode" != graph ]] || batch=16
        module=experiments.oc20.train
        options=(--data-dir "${EQUIFORMER_DATA:-data}/oc20" --profile paper --epochs 20
                 --global-batch-size 32 --micro-batch-size "$batch" --eval-batch-size "$batch"
                 --print-every 10)
        ;;
    qm9|md17)
        if [[ "$task" == qm9 ]]; then
            epochs=300
            global_batch=128
            micro_batch=32
        else
            epochs=1500
            global_batch=8
            micro_batch=8
        fi
        module=experiments.molecular.train
        options=(--data "${EQUIFORMER_DATA:-data}/molecular" --task "$task" --dtype float64
                 --epochs "$epochs" --global-batch-size "$global_batch" --micro-batch-size "$micro_batch"
                 --eval-batch-size 32 --print-every 25)
        ;;
    *) usage ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
exec "${launcher[@]}" "$module" "${options[@]}" --mode "$mode" --seed 42 \
    --output "${EQUIFORMER_RUNS:-runs}/$task/$mode" "$@"
