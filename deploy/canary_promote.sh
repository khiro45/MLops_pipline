#!/usr/bin/env bash
set -euo pipefail

# Canary promotion script
# Reads schedule from env, loops until 100% or rollback flag is set.
#
# Required env vars:
#   CANARY_STEP_INTERVAL   - seconds between each weight bump (e.g. 1800 = 30min)
#   CANARY_STEP_INCREMENT  - percentage to add each step (e.g. 10)
#
# Optional:
#   CANARY_START_WEIGHT    - initial canary weight (default: 10)
#   COMPOSE_DIR            - path to docker/ directory (default: script's parent ../docker)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPOSE_DIR="${COMPOSE_DIR:-$SCRIPT_DIR/../docker}"
NGINX_CONF="$COMPOSE_DIR/nginx/default.conf"
NGINX_TEMPLATE="$COMPOSE_DIR/nginx/nginx.conf.template"
STABLE_ONLY_CONF="$COMPOSE_DIR/nginx/stable-only.conf"
ROLLBACK_FLAG="$SCRIPT_DIR/.canary_rollback"
PID_FILE="$SCRIPT_DIR/.canary_promote.pid"

CANARY_STEP_INTERVAL="${CANARY_STEP_INTERVAL:?Set CANARY_STEP_INTERVAL (seconds between steps)}"
CANARY_STEP_INCREMENT="${CANARY_STEP_INCREMENT:?Set CANARY_STEP_INCREMENT (percent per step)}"
CANARY_START_WEIGHT="${CANARY_START_WEIGHT:-10}"

# Clean up any previous rollback flag
rm -f "$ROLLBACK_FLAG"

# Write our PID so the rollback script can stop us
echo $$ > "$PID_FILE"

generate_nginx_conf() {
    local canary_weight=$1
    local stable_weight=$((100 - canary_weight))
    sed -e "s/\${STABLE_WEIGHT}/$stable_weight/g" \
        -e "s/\${CANARY_WEIGHT}/$canary_weight/g" \
        "$NGINX_TEMPLATE" > "$NGINX_CONF"
}

reload_nginx() {
    docker compose -f "$COMPOSE_DIR/docker-compose.yml" exec nginx nginx -s reload
}

promote_to_stable() {
    echo "[promote] Canary reached 100% — promoting to stable"

    # Copy canary model files to stable
    cp -r "$COMPOSE_DIR/../models/canary/"* "$COMPOSE_DIR/../models/stable/"

    # Restart stable with the new model
    docker compose -f "$COMPOSE_DIR/docker-compose.yml" up -d inference-stable

    # Wait for stable to be healthy
    echo "[promote] Waiting for stable to pass health check..."
    sleep 10

    # Switch nginx back to stable-only
    cp "$STABLE_ONLY_CONF" "$NGINX_CONF"
    reload_nginx

    # Stop canary
    docker compose -f "$COMPOSE_DIR/docker-compose.yml" --profile canary stop inference-canary

    echo "[promote] Promotion complete — stable is now serving the new model"
    rm -f "$PID_FILE"
}

current_weight=$CANARY_START_WEIGHT

echo "[canary] Starting promotion: ${current_weight}% → 100%"
echo "[canary] Step interval: ${CANARY_STEP_INTERVAL}s, increment: ${CANARY_STEP_INCREMENT}%"

# Initial weight
generate_nginx_conf "$current_weight"

# Mount the generated conf into nginx
docker compose -f "$COMPOSE_DIR/docker-compose.yml" cp "$NGINX_CONF" nginx:/etc/nginx/conf.d/default.conf
reload_nginx
echo "[canary] Weight set to ${current_weight}%"

while [ "$current_weight" -lt 100 ]; do
    sleep "$CANARY_STEP_INTERVAL"

    # Check rollback flag before bumping
    if [ -f "$ROLLBACK_FLAG" ]; then
        echo "[canary] Rollback flag detected — stopping promotion"
        rm -f "$PID_FILE"
        exit 0
    fi

    current_weight=$((current_weight + CANARY_STEP_INCREMENT))
    if [ "$current_weight" -gt 100 ]; then
        current_weight=100
    fi

    generate_nginx_conf "$current_weight"
    docker compose -f "$COMPOSE_DIR/docker-compose.yml" cp "$NGINX_CONF" nginx:/etc/nginx/conf.d/default.conf
    reload_nginx
    echo "[canary] Weight set to ${current_weight}%"
done

promote_to_stable
