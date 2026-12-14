#!/bin/sh
set -e
# First start on an empty volume: copy the baked demo indexes in.
if [ -d /seed/demo ] && [ ! -f /data/demo/bm25.sqlite ]; then
  mkdir -p /data/demo && cp -r /seed/demo/. /data/demo/ && echo "seeded demo tenant"
fi
case "$1" in
  api)       exec uvicorn app.api.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 ;;
  dashboard) exec streamlit run dashboard/streamlit_app.py --server.port "${PORT:-8501}" --server.address 0.0.0.0 \
                  --server.headless true --browser.gatherUsageStats false ;;
  *)         exec "$@" ;;
esac
