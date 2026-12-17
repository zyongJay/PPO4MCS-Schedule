#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

restore_file() {
  local target="$1"
  local expected_sha="$2"
  if [ -f "$target" ]; then
    local existing_sha
    existing_sha="$(sha256sum "$target" | awk '{print $1}')"
    if [ "$existing_sha" = "$expected_sha" ]; then
      echo "[OK] $target already exists and matches SHA256."
      return 0
    fi
  fi
  echo "[INFO] Merging ${target}.*.part -> $target ..."
  cat "${target}".*.part > "$target"
  local actual_sha
  actual_sha="$(sha256sum "$target" | awk '{print $1}')"
  if [ "$actual_sha" != "$expected_sha" ]; then
    echo "[ERROR] SHA256 mismatch for $target: expected $expected_sha, got $actual_sha" >&2
    exit 1
  fi
  echo "[OK] Restored and verified $target."
}

restore_file "sa-madrl-m_latest_ep1500.pt" "0f91daf90b86e0dfae1156bf557ad22f6d72e9c1af2f049102995854bcb9b414"
restore_file "gat-d3qn-original_latest_ep1500.pt" "b37a2c823b0814ff142a070a0cbce79a104d305ae94221254af42eccbc786721"
