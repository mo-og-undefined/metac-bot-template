#!/usr/bin/env bash
# Starts the next heartbeat. Called by the last pause job in heartbeat.yaml.
# Needs GH_TOKEN, GH_REPO and RUN_ID (this heartbeat's run id).
set -euo pipefail

# Safety: if the waits didn't actually happen, stop rather than start
# heartbeats back to back.
created=$(gh api "repos/$GH_REPO/actions/runs/$RUN_ID" --jq .created_at)
waited=$(( $(date -u +%s) - $(date -u -d "$created" +%s) ))
echo "This heartbeat started $(( waited / 60 )) minutes ago."
if [ "$waited" -lt 3600 ]; then
  echo "Less than an hour since this heartbeat started, so the waits didn't work. Not starting another."
  exit 0
fi

# Only one chain should run. If a newer heartbeat is already going, leave the
# chain to it.
newer=$(gh run list --workflow heartbeat.yaml --limit 50 --json databaseId,status \
          --jq "[.[] | select(.status != \"completed\" and .databaseId > $RUN_ID)] | length")
if [ "$newer" -gt 0 ]; then
  echo "A newer heartbeat is already running; leaving the chain to it."
  exit 0
fi

for try in 1 2 3; do
  if gh workflow run heartbeat.yaml --ref main; then
    exit 0
  fi
  sleep 15
done
exit 1
