#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/srv/AI_projects/zyongjay/PPO_v10"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
TARGET_EPISODE=1000
QUEUE_DIR="${PROJECT_DIR}/training_results_v15_ablation"
STATUS_LOG="${QUEUE_DIR}/sequential_resume_to_1000_status.log"
LOCK_FILE="${QUEUE_DIR}/sequential_resume_to_1000.lock"

cd "${PROJECT_DIR}"
exec 9>"${LOCK_FILE}"
flock -n 9 || {
    echo "A sequential resume queue is already running." >&2
    exit 1
}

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

wait_for_nodeonly() {
    local checkpoint="${PROJECT_DIR}/training_results_v15_nodeonly/model_episode_${TARGET_EPISODE}.pt"
    log_status "WAIT NodeOnly completion"
    while true; do
        if [[ -f "${checkpoint}" ]] && [[ "$(checkpoint_episode "${checkpoint}")" -eq "${TARGET_EPISODE}" ]]; then
            log_status "DONE NodeOnly episode ${TARGET_EPISODE}"
            return 0
        fi
        sleep 60
    done
}

ensure_not_running() {
    local pattern="$1"
    if pgrep -f "${pattern}" >/dev/null; then
        log_status "FAIL matching training process already exists: ${pattern}"
        return 1
    fi
}

resume_model() {
    local label="$1"
    local script="$2"
    local output_dir="$3"
    local process_pattern="$4"
    local latest_checkpoint="${output_dir}/latest_model.pt"
    local final_checkpoint="${output_dir}/model_episode_${TARGET_EPISODE}.pt"
    local log_file="${output_dir}/sequential_resume_to_1000.log"
    local current_episode
    local remaining

    if [[ -f "${final_checkpoint}" ]] && [[ "$(checkpoint_episode "${final_checkpoint}")" -eq "${TARGET_EPISODE}" ]]; then
        log_status "SKIP ${label}: already at episode ${TARGET_EPISODE}"
        return 0
    fi
    [[ -f "${latest_checkpoint}" ]] || {
        log_status "FAIL ${label}: missing ${latest_checkpoint}"
        return 1
    }
    current_episode="$(checkpoint_episode "${latest_checkpoint}")"
    if [[ "${current_episode}" -lt 1 || "${current_episode}" -ge "${TARGET_EPISODE}" ]]; then
        log_status "FAIL ${label}: invalid resume episode ${current_episode}"
        return 1
    fi
    ensure_not_running "${process_pattern}"
    remaining=$((TARGET_EPISODE - current_episode))
    log_status "START ${label}: resume ${current_episode}, additional ${remaining} episodes"
    "${PYTHON_BIN}" -u "${script}" \
        --episodes "${remaining}" \
        --resume "${latest_checkpoint}" \
        --output-dir "${output_dir}" \
        --device cuda \
        >>"${log_file}" 2>&1
    [[ -f "${final_checkpoint}" ]] || {
        log_status "FAIL ${label}: episode-${TARGET_EPISODE} checkpoint missing"
        return 1
    }
    [[ "$(checkpoint_episode "${final_checkpoint}")" -eq "${TARGET_EPISODE}" ]] || {
        log_status "FAIL ${label}: final checkpoint metadata mismatch"
        return 1
    }
    log_status "DONE ${label}: episode ${TARGET_EPISODE}"
}

log_status "QUEUE START target=${TARGET_EPISODE}"
wait_for_nodeonly
resume_model "GAT-Unsigned" \
    "${PROJECT_DIR}/demo/train_v15_gat_unsigned.py" \
    "${PROJECT_DIR}/training_results_v15_ablation/GAT-Unsigned" \
    "demo/train_v15_gat_unsigned.py"
resume_model "Relation-GAT-Unsigned" \
    "${PROJECT_DIR}/demo/train_v15_relation_gat_unsigned.py" \
    "${PROJECT_DIR}/training_results_v15_ablation/Relation-GAT-Unsigned" \
    "demo/train_v15_relation_gat_unsigned.py"
resume_model "v15" \
    "${PROJECT_DIR}/demo/train_v15.py" \
    "${PROJECT_DIR}/training_results_v15" \
    "demo/train_v15.py"
log_status "QUEUE DONE all models at episode ${TARGET_EPISODE}"
