#!/usr/bin/env bash
# Starts the next heartbeat (last step of heartbeat.yaml).
set -euo pipefail

# stop if the waits didn't work, instead of running back to back
created=$(gh api "repos/$GH_REPO/actions/runs/$RUN_ID" --jq .created_at)
waited=$(( $(date -u +%s) - $(date -u -d "$created" +%s) ))
echo "This heartbeat started $(( waited / 60 )) minutes ago."
if [ "$waited" -lt 3600 ]; then
  echo "Less than an hour since this heartbeat started, so the waits didn't work. Not starting another."
  exit 0
fi

# only one chain at a time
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
