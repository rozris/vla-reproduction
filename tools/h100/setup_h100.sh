#!/usr/bin/env bash
# Default is a read-only plan. --apply is required for venv changes.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${H100_BOOTSTRAP_PYTHON:-python3}" "$SCRIPT_DIR/bootstrap.py" "$@"
