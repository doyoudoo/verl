#!/usr/bin/env bash
# Kimi-K3 FSDP-Turbo separate_async on one node: 8 training + 8 rollout NPUs.
# Reuse the shared launcher for model preparation, training and weight sync.
#
# Usage (inside the Ascend training container):
#   bash run_kimi_k3_fsdpturbo_separate_async_single.sh
#   MODEL_PATH=/path/to/model bash run_kimi_k3_fsdpturbo_separate_async_single.sh
# Environment variables and trailing Hydra overrides are forwarded to the launcher.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RUN_SCRIPT="$SCRIPT_DIR/run_kimi_k3_fsdpturbo_separate_async.sh"

# Explicitly reset node counts inherited from a multi-node launch.
export KIMI_RUN_MODE=single
export NNODES=1
export TRAINER_NNODES=1
export ROLLOUT_NNODES=1
export SPLIT_TRAIN_GPUS=${SPLIT_TRAIN_GPUS:-8}
export SPLIT_ROLLOUT_GPUS=${SPLIT_ROLLOUT_GPUS:-8}
for name in SPLIT_TRAIN_GPUS SPLIT_ROLLOUT_GPUS; do
    if [[ ! "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer, got ${!name}" >&2
        exit 2
    fi
done

total_npus=$((SPLIT_TRAIN_GPUS + SPLIT_ROLLOUT_GPUS))
export NPUS_PER_NODE=${NPUS_PER_NODE:-$total_npus}
if [[ "$NPUS_PER_NODE" != "$total_npus" ]]; then
    echo "NPUS_PER_NODE=$NPUS_PER_NODE must equal train + rollout ($total_npus)" >&2
    exit 2
fi
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 "$((total_npus - 1))")}
IFS=',' read -r -a visible_devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
if ((${#visible_devices[@]} != total_npus)) || [[ "$ASCEND_RT_VISIBLE_DEVICES" == *, ]]; then
    echo "ASCEND_RT_VISIBLE_DEVICES must contain $total_npus distinct device IDs, got $ASCEND_RT_VISIBLE_DEVICES" >&2
    exit 2
fi
declare -A seen_devices=()
for device in "${visible_devices[@]}"; do
    if [[ ! "$device" =~ ^(0|[1-9][0-9]*)$ || -n "${seen_devices[$device]:-}" ]]; then
        echo "Invalid or duplicate device ID in ASCEND_RT_VISIBLE_DEVICES: $device" >&2
        exit 2
    fi
    seen_devices[$device]=1
done

export TURBO_EP_SIZE=${TURBO_EP_SIZE:-$SPLIT_TRAIN_GPUS}
export ROLLOUT_TP=${ROLLOUT_TP:-$SPLIT_ROLLOUT_GPUS}
export ROLLOUT_EP=${ROLLOUT_EP:-$ROLLOUT_TP}
export TQ_STORAGE_UNITS=${TQ_STORAGE_UNITS:-$SPLIT_TRAIN_GPUS}

# Ray reserves disjoint device pools for trainer and standalone rollout.
# Disable lending the training pool to rollout between training steps.
echo "single-node separate_async: train=$SPLIT_TRAIN_GPUS rollout=$SPLIT_ROLLOUT_GPUS total=$NPUS_PER_NODE"
echo "visible_devices=$ASCEND_RT_VISIBLE_DEVICES trainer_EP=$TURBO_EP_SIZE rollout_TP=$ROLLOUT_TP rollout_EP=$ROLLOUT_EP"
exec bash "$RUN_SCRIPT" \
    trainer.v1.separate_async.hybrid_rollout.enable_switch=False \
    "$@"
