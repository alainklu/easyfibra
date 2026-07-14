#!/usr/bin/env bash
set -euo pipefail

: "${AVATAR_STORAGE:=./avatar-data}"
export AVATAR_STORAGE

exec python3 -m uvicorn avatar_orchestrator.api:app --host "${AVATAR_HOST:-127.0.0.1}" --port "${AVATAR_PORT:-8765}"
