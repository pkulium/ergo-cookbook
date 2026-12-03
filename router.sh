#!/usr/bin/env bash
# One endpoint on :8000 in front of the two API servers that serve.sh starts (:8100, :8101).
#   ./router.sh
#
# A new session goes to the rank with the fewest active sessions and stays there, so
# the rank's prefix cache serves the rest of the conversation. Clients have to send an
# X-Session-ID header with every request (the notebooks do); without it the router puts
# every chat request on the same rank.
#
# Needs: uv pip install "vllm-router>=0.1.17" (part of requirements.txt)
set -euo pipefail
exec vllm-router \
  --worker-urls http://localhost:8100 http://localhost:8101 \
  --host 0.0.0.0 --port 8000 \
  --policy sticky_least_loaded \
  --request-timeout-secs 14400 --disable-retries \
  --worker-startup-timeout-secs 1800
