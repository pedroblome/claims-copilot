#!/usr/bin/env bash
# Downloads the Kaggle "Healthcare Provider Fraud Detection Analysis" dataset into data/raw/fraud/.
# Needs a Kaggle API token in ~/.kaggle/kaggle.json (kaggle.com -> Settings -> API -> Create New Token).
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/raw/fraud
DATASET=rohitrox/healthcare-provider-fraud-detection-analysis
mkdir -p "$DEST"
if ls "$DEST"/Train*.csv >/dev/null 2>&1; then echo "already present in $DEST"; exit 0; fi
if [[ ! -f ~/.kaggle/kaggle.json && ! -f ~/.kaggle/access_token && -z "${KAGGLE_API_TOKEN:-}${KAGGLE_KEY:-}" ]]; then
  cat <<MSG
No Kaggle token found. Either:
  1. Create a token at https://www.kaggle.com/settings (API -> Create New Token),
     save the KGAT_... token to ~/.kaggle/access_token (or legacy kaggle.json) and chmod 600 it
  2. Or download the zip manually from https://www.kaggle.com/datasets/$DATASET
     and unzip it into $DEST/
MSG
  exit 1
fi
.venv/bin/kaggle datasets download -d "$DATASET" -p "$DEST" --unzip
ls -la "$DEST"
