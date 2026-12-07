#!/usr/bin/env bash
# Walk through the API with curl: readiness, upload, job polling, query, streaming query.
# Usage: examples/curl.sh [BASE_URL]   (default http://localhost:8080; needs curl 7.76+ and python3)
# A failed request (HTTP 4xx/5xx) prints its error body and ends the script with a non-zero
# exit, as does an ingest job that does not succeed.
set -euo pipefail

BASE_URL="${1:-http://localhost:8080}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CLIENT_ID="curl-example"
CURL=(curl -sS --fail-with-body)

json_field() { python3 -c "import json,sys; print(json.load(sys.stdin)$1)"; }

echo "== GET /ready"
"${CURL[@]}" "$BASE_URL/ready"
echo

echo "== POST /ingest (async job)"
JOB_ID=$("${CURL[@]}" -H "X-Client-ID: $CLIENT_ID" \
  -F "files=@$HERE/sample-corpus/document-assistant.md" \
  -F "duplicate_strategy=replace" \
  "$BASE_URL/ingest" | json_field "['job_id']")
echo "job $JOB_ID"

echo "== GET /ingest/$JOB_ID (poll until it finishes)"
STATUS=""
for _ in $(seq 1 120); do
  STATUS=$("${CURL[@]}" -H "X-Client-ID: $CLIENT_ID" "$BASE_URL/ingest/$JOB_ID" | json_field "['status']")
  echo "  $STATUS"
  case "$STATUS" in succeeded|failed|cancelled) break ;; esac
  sleep 2
done
if [ "$STATUS" != "succeeded" ]; then
  echo "ingest job $JOB_ID ended as '$STATUS'" >&2
  exit 1
fi

echo "== POST /query"
"${CURL[@]}" -H "Content-Type: application/json" -H "X-Client-ID: $CLIENT_ID" \
  -d '{"question": "What does the scaffold command generate?"}' \
  "$BASE_URL/query"
echo

echo "== POST /query/stream (server-sent events)"
"${CURL[@]}" -N -H "Content-Type: application/json" -H "X-Client-ID: $CLIENT_ID" \
  -d '{"question": "What does the scaffold command generate?",
       "history": [{"role": "user", "content": "I am evaluating document-assistant."},
                   {"role": "assistant", "content": "Happy to help."}]}' \
  "$BASE_URL/query/stream"
echo
