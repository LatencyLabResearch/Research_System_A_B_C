#!/bin/sh
set -eu
mkdir -p /run/ml
chmod 755 /run/ml
rm -f /run/ml/predict.sock
# Uvicorn creates the UDS with accessible permissions; no public TCP listener.
exec python -m uvicorn app:app --uds /run/ml/predict.sock --http h11 --workers 1 --no-access-log --timeout-keep-alive 30
