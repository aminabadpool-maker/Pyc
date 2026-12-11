#!/usr/bin/env bash
set -euo pipefail

rm -f ./upgrade_transb_and_push.sh

make test
make clean

if [ -n "$(git status --porcelain)" ]; then
    git add -A
    git commit -m "chore: sync repository state and clean temporary scripts"
fi

git push origin main

echo "--- Git Status ---"
git status -s
echo "--- Last 3 Commits ---"
git log -n 3 --oneline
