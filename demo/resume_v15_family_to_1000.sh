#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/srv/AI_projects/zyongjay/PPO_v10"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
TARGET_EPISODE=1000
STATUS_LOG="${PROJECT_DIR}/training_results_v15_ablation/resume_to_1000_status.log"
PID_FILE="${PROJECT_DIR}/training_results_v15_ablation/resume_to_1000.pid"
LOCK_FILE="${PROJECT_DIR}/training_results_v15_ablation/resume_to_1000.lock"

mkdir -p "${PROJECT_DIR}/training_results_v15_ablation"
cd "${PROJECT_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo "A resume-to-1000 runner is already active." >&2
    exit 1
fi

echo "$$" >"${PID_FILE}"
trap 'rm -f "${PID_FILE}"' EXIT

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.8"

log_status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" >>"${STATUS_LOG}"
}

checkpoint_episode() {
    "${PYTHON_BIN}" -c \
        'import sys, torch; print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("metadata", {}).get("episode", 0)))' \
        "$1"
}

run_model() {
    local model_name="$1"
    local train_script="$2"
    local output_dir="$3"
    local latest_checkpoint="${output_dir}/latest_model.pt"
    local initial_checkpoint="${output_dir}/model_episode_300.pt"
    local final_checkpoint="${output_dir}/model_episode_${TARGET_EPISODE}.pt"
    local train_log="${output_dir}/resume_to_1000.log"
    local checkpoint
    local current_episode
    local remaining_episodes

    if [[ -f "${final_checkpoint}" ]]; then
        current_episode="$(checkpoint_episode "${final_checkpoint}")"
        if [[ "${current_episode}" -eq "${TARGET_EPISODE}" ]]; then
            log_status "SKIP ${model_name}: episode ${TARGET_EPISODE} already complete"
            return 0
        fi
    fi

    if [[ -f "${latest_checkpoint}" ]]; then
        checkpoint="${latest_checkpoint}"
    else
        checkpoint="${initial_checkpoint}"
    fi
    if [[ ! -f "${checkpoint}" ]]; then
        log_status "FAIL ${model_name}: missing resume checkpoint ${checkpoint}"
        return 1
    fi

    current_episode="$(checkpoint_episode "${checkpoint}")"
    if [[ "${current_episode}" -lt 300 || "${current_episode}" -gt "${TARGET_EPISODE}" ]]; then
        log_status "FAIL ${model_name}: invalid checkpoint episode ${current_episode}"
        return 1
    fi
    if [[ "${current_episode}" -eq "${TARGET_EPISODE}" ]]; then
        log_status "SKIP ${model_name}: latest checkpoint is already episode ${TARGET_EPISODE}"
        return 0
    fi

    remaining_episodes=$((TARGET_EPISODE - current_episode))
    log_status "START ${model_name}: resume episode ${current_episode}, train ${remaining_episodes} episodes"
    "${PYTHON_BIN}" -u "${train_script}" \
        --episodes "${remaining_episodes}" \
        --resume "${checkpoint}" \
        --output-dir "${output_dir}" \
        --device cuda \
        >>"${train_log}" 2>&1

    if [[ ! -f "${final_checkpoint}" ]]; then
        log_status "FAIL ${model_name}: final checkpoint was not created"
        return 1
    fi
    current_episode="$(checkpoint_episode "${final_checkpoint}")"
    if [[ "${current_episode}" -ne "${TARGET_EPISODE}" ]]; then
        log_status "FAIL ${model_name}: final checkpoint metadata says episode ${current_episode}"
        return 1
    fi
    log_status "DONE ${model_name}: episode ${TARGET_EPISODE}"
}

log_status "RUNNER START pid=$$ mode=sequential target_episode=${TARGET_EPISODE}"

run_model \
    "v15-nodeonly" \
    "${PROJECT_DIR}/demo/train_v15_nodeonly.py" \
    "${PROJECT_DIR}/training_results_v15_nodeonly"

run_model \
    "GAT-Unsigned" \
    "${PROJECT_DIR}/demo/train_v15_gat_unsigned.py" \
    "${PROJECT_DIR}/training_results_v15_ablation/GAT-Unsigned"

run_model \
    "Relation-GAT-Unsigned" \
    "${PROJECT_DIR}/demo/train_v15_relation_gat_unsigned.py" \
    "${PROJECT_DIR}/training_results_v15_ablation/Relation-GAT-Unsigned"

run_model \
    "v15" \
    "${PROJECT_DIR}/demo/train_v15.py" \
    "${PROJECT_DIR}/training_results_v15"

log_status "RUNNER DONE: all four models reached episode ${TARGET_EPISODE}"
