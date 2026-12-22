#!/usr/bin/env bash
# Downloads the Synthea jar (synthetic patient generator, Apache-2.0) and generates
# a reproducible population with CSV export into data/raw/synthea/.
# Usage: ./scripts/download_synthea.sh [population=1000] [seed=42]
set -euo pipefail
cd "$(dirname "$0")/.."
POP=${1:-1000}
SEED=${2:-42}
JAR=tools/synthea-with-dependencies.jar
URL=https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
mkdir -p tools data/raw/synthea
[[ -f "$JAR" ]] || curl -fL --retry 3 -o "$JAR" "$URL"
java -jar "$JAR" -p "$POP" -s "$SEED" -cs "$SEED" \
  --exporter.baseDirectory=data/raw/synthea \
  --exporter.csv.export=true \
  --exporter.fhir.export=false \
  --exporter.hospital.fhir.export=false \
  --exporter.practitioner.fhir.export=false \
  Massachusetts
ls -la data/raw/synthea/csv
