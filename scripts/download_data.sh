#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"
TARGET_FILE="${DATA_DIR}/criteo-research-uplift-v2.1.csv.gz"
SOURCE_URL="https://go.criteo.net/criteo-research-uplift-v2.1.csv.gz"

mkdir -p "${DATA_DIR}"

if [[ -f "${TARGET_FILE}" ]]; then
  echo "Data file already exists: ${TARGET_FILE}"
  exit 0
fi

echo "Downloading dataset to ${TARGET_FILE}"
curl -L --fail --output "${TARGET_FILE}" "${SOURCE_URL}"
echo "Download complete."
