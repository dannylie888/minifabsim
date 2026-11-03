#!/usr/bin/env bash
# Full acceptance demo: bring the stack up, run the scripted scenarios, then the kill-ingest check.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f models/wafermap_cnn.pt ]; then
  echo "WARNING: no trained model; wafer-map checks are skipped (run 'make train' to enable them)"
fi

docker compose down -v --remove-orphans
docker compose up -d --build --wait
docker compose run --rm demo python -m fabsim.demo main || status=$?

echo "== check 7: kill the ingestion consumer mid-run =="
docker compose run --rm demo python -m fabsim.demo ingest-start
docker compose kill ingest
sleep 20
docker compose start ingest
docker compose run --rm demo python -m fabsim.demo ingest-verify || status=$?

exit "${status:-0}"
