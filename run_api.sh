#!/bin/bash
# API 재시작 (pid 파일). 설정은 .env 에서 읽는다. 사용: bash run_api.sh
cd "$(dirname "$0")"
[ -f uvicorn.pid ] && kill "$(cat uvicorn.pid)" 2>/dev/null; sleep 1
nohup .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8080 > uvicorn.log 2>&1 &
echo $! > uvicorn.pid; sleep 1; echo "started pid $(cat uvicorn.pid) (로딩 10~30초)"
