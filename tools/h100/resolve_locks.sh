#!/usr/bin/env bash
# Maintainer operation only: uv 0.13.5, CPython 3.10; review lock diffs before use.
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
for role in model simulator; do
  uv pip compile "deploy/h100/requirements/${role}.in" \
    --python "${H100_LOCK_PYTHON:-python3.10}" --python-version 3.10.12 \
    --index-url https://pypi.org/simple --index-strategy unsafe-best-match \
    --emit-index-url --no-header --output-file "deploy/h100/requirements/${role}.lock"
done
