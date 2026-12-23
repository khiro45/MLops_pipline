#!/usr/bin/env bash
set -euo pipefail

# Canary rollback script
# 1. Stops the promotion script (via flag file + PID kill)
# 2. Resets nginx to stable-only
# 3. Optionally stops the canary container

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPOSE_DIR="${COMPOSE_DIR:-$SCRIPT_DIR/../docker}"
ROLLBACK_FLAG="$SCRIPT_DIR/.canary_rollback"
PID_FILE="$SCRIPT_DIR/.canary_promote.pid"
STABLE_ONLY_CONF="$COMPOSE_DIR/nginx/stable-only.conf"

echo "[rollback] Starting canary rollback..."

# 1. Set rollback flag — promotion script checks this before each bump
touch "$ROLLBACK_FLAG"

# 2. Kill the promotion script if it's running
if [ -f "$PID_FILE" ]; then
    PROMOTE_PID=$(cat "$PID_FILE")
    if kill -0 "$PROMOTE_PID" 2>/dev/null; then
        echo "[rollback] Stopping promotion script (PID: $PROMOTE_PID)"
        kill "$PROMOTE_PID"
    fi
    rm -f "$PID_FILE"
fi

# 3. Reset nginx to stable-only
docker compose -f "$COMPOSE_DIR/docker-compose.yml" cp "$STABLE_ONLY_CONF" nginx:/etc/nginx/conf.d/default.conf
docker compose -f "$COMPOSE_DIR/docker-compose.yml" exec nginx nginx -s reload
echo "[rollback] Nginx reset to stable-only"

# 4. Stop canary container
docker compose -f "$COMPOSE_DIR/docker-compose.yml" --profile canary stop inference-canary
echo "[rollback] Canary container stopped"

echo "[rollback] Rollback complete — 100% traffic on stable"
