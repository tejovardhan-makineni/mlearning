#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON:-python3}"
WHEEL_DIR="vendor/wheels"

mkdir -p "$WHEEL_DIR"

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip download --dest "$WHEEL_DIR" -r requirements.txt

if [[ -f "requirements-lock.txt" ]]; then
  "$PYTHON_BIN" -m pip download --dest "$WHEEL_DIR" -r requirements-lock.txt
fi

echo "Wheelhouse ready at $WHEEL_DIR"
echo "Offline install command:"
echo "  $PYTHON_BIN -m pip install --no-index --find-links $WHEEL_DIR -r requirements.txt"
echo "Exact offline install command:"
echo "  $PYTHON_BIN -m pip install --no-index --find-links $WHEEL_DIR -r requirements-lock.txt"
