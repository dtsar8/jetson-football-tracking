#!/bin/sh
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.vendor${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m uvicorn app.server:app --host 127.0.0.1 --port 8765
