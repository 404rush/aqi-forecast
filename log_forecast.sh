#!/usr/bin/env bash
# Commits today's forecast to the forecast-log branch. The first forecast of a day is never replaced.
set -euo pipefail
src=$(find "$1" -name forecast.csv | head -1)
[ -n "$src" ] || { echo "no forecast to log"; exit 0; }
cp "$src" /tmp/today.csv
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
if git fetch -q origin forecast-log 2>/dev/null; then
  git switch -q -C forecast-log FETCH_HEAD
else
  git switch -q --orphan forecast-log
fi
mkdir -p log
day=$(TZ=Asia/Kolkata date +%F)
[ -f "log/$day.csv" ] || cp /tmp/today.csv "log/$day.csv"
git add log
git diff --cached --quiet || git commit -qm "Forecast $day"
git push -q origin forecast-log
