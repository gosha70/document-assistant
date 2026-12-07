#!/usr/bin/env bash
# Walk through the API with curl: readiness, upload, job polling, query, streaming query.
# Usage: examples/curl.sh [BASE_URL]   (default http://localhost:8080; needs curl and python3)
set -euo pipefail

BASE_URL="${1:-http://localhost:8080}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CLIENT_ID="curl-example"

json_field() { python3 -c "import json,sys; print(json.load(sys.stdin)$1)"; }

echo "== GET /ready"
curl -sS "$BASE_URL/ready"
echo

echo "== POST /ingest (async job)"
JOB_ID=$(curl -sS -H "X-Client-ID: $CLIENT_ID" \
  -F "files=@$HERE/sample-corpus/document-assistant.md" \
  -F "duplicate_strategy=replace" \
  "$BASE_URL/ingest" | json_field "['job_id']")
echo "job $JOB_ID"

echo "== GET /ingest/$JOB_ID (poll until it finishes)"
for _ in $(seq 1 120); do
  STATUS=$(curl -sS -H "X-Client-ID: $CLIENT_ID" "$BASE_URL/ingest/$JOB_ID" | json_field "['status']")
  echo "  $STATUS"
  case "$STATUS" in succeeded|failed|cancelled) break ;; esac
  sleep 2
done

echo "== POST /query"
curl -sS -H "Content-Type: application/json" -H "X-Client-ID: $CLIENT_ID" \
  -d '{"question": "What does the scaffold command generate?"}' \
  "$BASE_URL/query"
echo

echo "== POST /query/stream (server-sent events)"
curl -sS -N -H "Content-Type: application/json" -H "X-Client-ID: $CLIENT_ID" \
  -d '{"question": "What does the scaffold command generate?",
       "history": [{"role": "user", "content": "I am evaluating document-assistant."},
                   {"role": "assistant", "content": "Happy to help."}]}' \
  "$BASE_URL/query/stream"
echo
