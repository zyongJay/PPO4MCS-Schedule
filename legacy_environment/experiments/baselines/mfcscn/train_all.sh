#!/usr/bin/env bash
set -euo pipefail
MFC_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MFC_PROJECT_DIR="$(cd -- "${MFC_SCRIPT_DIR}/../../.." && pwd)"
cd -- "${MFC_PROJECT_DIR}"
exec "${MFC_PROJECT_DIR}/.venv/bin/python" -u -m experiments.baselines.mfcscn.launch "$@"
