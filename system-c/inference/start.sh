#!/bin/sh
set -eu
mkdir -p /run/ml
chmod 755 /run/ml
rm -f /run/ml/predict.sock
# Uvicorn creates the UDS with accessible permissions; no public TCP listener.
workers=${C_INFERENCE_WORKERS:-1}
case "$workers" in 1|2) ;; *) echo 'C_INFERENCE_WORKERS must be 1 or 2' >&2; exit 2 ;; esac
concurrency=${C_INFERENCE_MAX_CONCURRENCY:-1}
case "$concurrency" in 1) ;; *) echo 'C_INFERENCE_MAX_CONCURRENCY must be 1 until model thread-safety is verified' >&2; exit 2 ;; esac
exec python -m uvicorn app:app --uds /run/ml/predict.sock --http h11 --workers "$workers" --no-access-log --timeout-keep-alive 30
