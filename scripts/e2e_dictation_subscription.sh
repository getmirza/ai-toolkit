#!/usr/bin/env bash
# End-to-end check of the keyboard subscription: ai-toolkit (this checkout)
# and saas (a checkout you name) run together, with a real MongoDB and real
# HTTP and WebSocket calls between them.
#
#   scripts/e2e_dictation_subscription.sh /path/to/saas-checkout
#
# What is real: the code of both services, their HTTP and WebSocket endpoints,
# MongoDB, the saas reconciler. What is a stand-in (e2e_dictation_subscription/
# stub.py): the identity service (who a key is) and the realtime provider.
#
# Everything runs in containers with a name unique to this run, on a network
# of its own, without volumes. It does not use or touch any other container,
# database or network. All of it is removed at the end, also on failure.
#
# Needs: docker; the images of both services (their code is mounted from the
# checkouts, so the images only supply the dependencies). Takes about 6 min
# (scenario g waits for a 90 s lease to run out).
#
# Settings (environment):
#   TK_IMAGE     image with the ai-toolkit dependencies (mirza-ai-toolkit:latest)
#   SAAS_IMAGE   image with the saas dependencies (the one saas-app-1 runs)
#   E2E_KEEP=1   keep the containers for inspection (remove them by hand)
set -euo pipefail

SAAS_DIR="${1:?usage: $0 /path/to/saas-checkout}"
SAAS_DIR="$(cd "$SAAS_DIR" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TK_DIR="$(cd "$HERE/.." && pwd)"
TK_IMAGE="${TK_IMAGE:-mirza-ai-toolkit:latest}"
SAAS_IMAGE="${SAAS_IMAGE:-$(docker inspect saas-app-1 --format '{{.Image}}' 2>/dev/null || echo mirza-saas)}"
RUN="e2e-dsub-$$-$(date +%s)"
NET="$RUN-net"
STATE="$(mktemp -d "${TMPDIR:-/tmp}/$RUN.XXXXXX")"
chmod 777 "$STATE"
TOOLKIT_KEY='svc:toolkit:manage:finance/*/*'

cleanup() {
  status=$?
  if [ "${E2E_KEEP:-0}" = "1" ]; then
    echo "kept: containers $RUN-* and network $NET"
    exit "$status"
  fi
  docker ps -aq --filter "name=^$RUN-" | xargs -r docker rm -f >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
  rm -rf "$STATE"
  echo "removed: containers $RUN-* and network $NET"
  exit "$status"
}
trap cleanup EXIT

run() { # run <name> <image> [docker args...] -- <command...>
  local name="$1" image="$2"; shift 2
  local args=()
  while [ "$1" != "--" ]; do args+=("$1"); shift; done
  shift
  docker run -d --name "$RUN-$name" --hostname "$name" --network "$NET" \
    --network-alias "$name" "${args[@]}" "$image" "$@" >/dev/null
}

wait_for() { # wait_for <name> <python expression that is true when it is up>
  for _ in $(seq 1 90); do
    if docker exec "$RUN-$1" python -c "$2" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  echo "$1 did not start:"; docker logs --tail 60 "$RUN-$1" || true
  return 1
}

driver() { # driver <phase> [docker args...]
  local phase="$1"; shift
  docker run --rm --name "$RUN-driver-$phase" --network "$NET" "$@" \
    -v "$TK_DIR/app:/app:ro" -v "$HERE/e2e_dictation_subscription:/e2e:ro" \
    -v "$STATE:/state" -w /app \
    -e PYTHONPATH=/app -e PYTHONDONTWRITEBYTECODE=1 \
    -e E2E_SAAS_URL=http://saas:8000/api/saas/v1 \
    -e E2E_TOOLKIT_WS=ws://toolkit:8000/api/ai/v1/transcribes/realtime \
    -e E2E_TOOLKIT_SLOW_WS=ws://toolkit-slow:8000/api/ai/v1/transcribes/realtime \
    -e E2E_MONGO_URI=mongodb://mongo:27017 \
    -e MONGO_URI=mongodb://mongo:27017 -e PROJECT_NAME=ai \
    -e FINANCE_BASE_URL=http://saas:8000/api/saas/v1/ \
    -e FINANCE_API_KEY="$TOOLKIT_KEY" \
    -e USSO_BASE_URL=http://stub:8000 -e OPENAI_API_KEY=e2e \
    "$TK_IMAGE" python /e2e/driver.py "$phase"
}

# The code is mounted read-only; logs go to memory. The mount point must exist
# (app/logs is ignored by git in both repositories).
mkdir -p "$SAAS_DIR/app/logs" "$TK_DIR/app/logs"

echo "run $RUN: saas from $SAAS_DIR ($(git -C "$SAAS_DIR" rev-parse --short HEAD)), ai-toolkit from $TK_DIR ($(git -C "$TK_DIR" rev-parse --short HEAD))"
docker network create "$NET" >/dev/null

run mongo mongo:7.0 --memory 768m -- --wiredTigerCacheSizeGB 0.25
run redis redis:7.4-alpine --
run stub "$TK_IMAGE" -v "$HERE/e2e_dictation_subscription:/e2e:ro" -w /e2e \
  -e PYTHONDONTWRITEBYTECODE=1 -- python -m uvicorn stub:app --host 0.0.0.0 --port 8000
wait_for stub "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

run saas "$SAAS_IMAGE" -v "$SAAS_DIR/app:/app:ro" --tmpfs /app/logs:uid=1000,gid=1000 \
  -e PYTHONDONTWRITEBYTECODE=1 -e PROJECT_NAME=saas -e DEBUG=false \
  -e MONGO_URI=mongodb://mongo:27017 -e REDIS_URI=redis://redis:6379 \
  -e USSO_BASE_URL=http://stub:8000 -e USSO_NAMESPACE=finance \
  -e INVOICE_SCHEDULER_ENABLED=false \
  -e SESSION_RECONCILER_ENABLED=true -e SESSION_RECONCILER_INTERVAL_SECONDS=5 \
  -- python main.py
toolkit() { # toolkit <name> [docker args...]
  local name="$1"; shift
  run "$name" "$TK_IMAGE" -v "$TK_DIR/app:/app:ro" --tmpfs /app/logs:uid=1000,gid=1000 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PROJECT_NAME=ai -e DEBUG=false \
    -e MONGO_URI=mongodb://mongo:27017 -e REDIS_URI=redis://redis:6379 \
    -e USSO_BASE_URL=http://stub:8000 -e USSO_NAMESPACE=ai \
    -e FINANCE_BASE_URL=http://saas:8000/api/saas/v1/ -e FINANCE_API_KEY="$TOOLKIT_KEY" \
    -e SONIOX_API_KEY=e2e -e SONIOX_WS_URL=ws://stub:8000/soniox \
    -e OPENAI_API_KEY=e2e -e TRANSCRIBE_QUEUE_ENABLED=false -e FREE_FALLBACK_ENABLED=false \
    "$@" -- python main.py
}
toolkit toolkit
# The same toolkit, but it never waits for saas when a dictation starts: the
# saas session opens after the toolkit has moved on (review finding 1), and
# its dictations run on the toolkit's own coin path (finding 2).
toolkit toolkit-slow -e DICTATION_SUB_OPEN_TIMEOUT_SECONDS=0.001
HEALTH="import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
wait_for saas "$HEALTH"
wait_for toolkit "$HEALTH"
wait_for toolkit-slow "$HEALTH"

status=0
driver main || status=1
driver ledgers || status=1

# 2C. saas cannot be asked whether it keeps a dictation.
docker stop -t 5 "$RUN-saas" >/dev/null
driver c-down || status=1
docker start "$RUN-saas" >/dev/null
wait_for saas "$HEALTH"
driver c-up || status=1

# 3. saas is down at the moment a dictation ends.
driver i-run -d >/dev/null
for _ in $(seq 1 120); do [ -s "$STATE/i.json" ] && break; sleep 1; done
if [ -s "$STATE/i.json" ]; then
  docker stop -t 5 "$RUN-saas" >/dev/null
  touch "$STATE/saas-down"
  for _ in $(seq 1 90); do [ -e "$STATE/ended" ] && break; sleep 1; done
  docker logs "$RUN-driver-i-run" 2>&1 | grep "^3:" || true
  sleep 8   # saas stays down for a while after the dictation ended
  docker start "$RUN-saas" >/dev/null
  wait_for saas "$HEALTH"
  docker rm -f "$RUN-driver-i-run" >/dev/null 2>&1 || true
  driver i-check || status=1
else
  echo "FAIL  3. the dictation did not reach its first heartbeat"
  docker logs --tail 40 "$RUN-driver-i-run" 2>&1 || true
  status=1
fi

# g. Kill the toolkit in the middle of a dictation.
driver g-run -d >/dev/null
for _ in $(seq 1 120); do [ -s "$STATE/e2e.json" ] && break; sleep 1; done
if [ -s "$STATE/e2e.json" ]; then
  docker logs "$RUN-driver-g-run" 2>&1 | tail -1
  docker kill "$RUN-toolkit" >/dev/null
  echo "g: toolkit killed; waiting for the saas reconciler (the lease is 90 s)"
  docker rm -f "$RUN-driver-g-run" >/dev/null 2>&1 || true
  driver g-check || status=1
else
  echo "FAIL  g. the dictation did not reach its first heartbeat"
  docker logs --tail 40 "$RUN-driver-g-run" 2>&1 || true
  status=1
fi

if [ "$status" != 0 ]; then
  echo "---- saas log (tail)";    docker logs --tail 40 "$RUN-saas" 2>&1 || true
  echo "---- toolkit log (tail)"; docker logs --tail 40 "$RUN-toolkit" 2>&1 || true
fi
exit "$status"
