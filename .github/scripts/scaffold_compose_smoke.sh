#!/usr/bin/env bash
# Spec R5.3: scaffold a service, run it with `docker compose up` (engine built from GitHub at
# ENGINE_SHA), point the engine at the deterministic stub LLM, and run the project's smoke.py.
# Always tears the stack down, removing its volumes and the images compose built.
#
# Usage: .github/scripts/scaffold_compose_smoke.sh TARGET_DIR ENGINE_SHA
#   VECTOR_STORE (default qdrant) is the scaffold's --vector-store (qdrant or chroma).
#   SERVICE_PORT (default 18080) is the host port the gateway is published on.
#   READY_TIMEOUT_SECONDS (default 1500) bounds the wait for /ready (the engine image builds first).
#   SMOKE_TIMEOUT_SECONDS (default 900) bounds the smoke check itself.
# Needs: docker compose, python3 with pyyaml, httpx2 and attrs (smoke.py uses the generated client).
set -euo pipefail

TARGET="$1"
ENGINE_SHA="$2"
VECTOR_STORE="${VECTOR_STORE:-qdrant}"
PORT="${SERVICE_PORT:-18080}"
READY_TIMEOUT="${READY_TIMEOUT_SECONDS:-1500}"
SMOKE_TIMEOUT="${SMOKE_TIMEOUT_SECONDS:-900}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STUB="$REPO/src/cli/scaffold/smoke/stub_llm.py"
SMOKE_ENGINE="$REPO/src/cli/scaffold/smoke/engine.yaml"

cd "$REPO"
python3 -m src.cli.main scaffold compose-smoke --out "$TARGET" --engine-ref "$ENGINE_SHA" --vector-store "$VECTOR_STORE"
cd "$TARGET"

# The gateway's host port, and a placeholder key: the openai variant requires one, the stub ignores it.
sed -e 's/^OPENAI_API_KEY=.*/OPENAI_API_KEY=smoke-test-placeholder/' .env.example > .env
echo "SERVICE_PORT=$PORT" >> .env

# Engine: the scaffolded vector store, with the smoke models and the stub as its LLM.
python3 - "$SMOKE_ENGINE" engine/config.yaml <<'PY'
import sys
import yaml

smoke = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
config = yaml.safe_load(open(sys.argv[2], encoding="utf-8"))
config["embedding"] = smoke["embedding"]
config["reranker"] = smoke["reranker"]
config["llm"] = {**smoke["llm"], "base_url": "http://stub-llm:9000/v1"}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, sort_keys=False)
PY

cat > compose.smoke.yml <<YAML
services:
  stub-llm:
    image: python:3.11-slim
    command: ["python", "/stub/stub_llm.py", "--host", "0.0.0.0", "--port", "9000"]
    volumes:
      - "$STUB:/stub/stub_llm.py:ro"
  engine:
    depends_on:
      - stub-llm
YAML

COMPOSE=(docker compose -f docker-compose.yml -f compose.smoke.yml)
teardown() {
  status=$?
  if [ "$status" -ne 0 ]; then
    "${COMPOSE[@]}" logs --no-color --tail 80 || true
  fi
  "${COMPOSE[@]}" down -v --rmi local || true
  exit "$status"
}
trap teardown EXIT

"${COMPOSE[@]}" up --build -d

echo "waiting for http://localhost:$PORT/ready (up to ${READY_TIMEOUT}s)"
start=$(date +%s)
until [ "$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:$PORT/ready" || true)" = "200" ]; do
  if [ $(( $(date +%s) - start )) -gt "$READY_TIMEOUT" ]; then
    echo "the service was not ready within ${READY_TIMEOUT}s" >&2
    exit 1
  fi
  if "${COMPOSE[@]}" ps --format '{{.State}}' | grep -qE 'exited|dead|restarting'; then
    echo "a container stopped before the service was ready" >&2
    "${COMPOSE[@]}" ps >&2
    exit 1
  fi
  sleep 10
done
echo "ready after $(( $(date +%s) - start ))s"

# smoke.py bounds each request; `timeout` (where available, as on CI runners) bounds the whole check.
if command -v timeout > /dev/null; then
  timeout "$SMOKE_TIMEOUT" python3 smoke.py "http://localhost:$PORT"
else
  python3 smoke.py "http://localhost:$PORT"
fi
