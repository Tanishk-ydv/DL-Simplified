#!/usr/bin/env bash
# Usage: ./apply_and_push.sh /path/to/clone-of-ORG-fork
# Step 7: new branch R42-T035 in YOUR ORG FORK clone (not upstream).
set -euo pipefail
REPO="${1:?path to your clone of s-and-ai-ru-2/DL-Simplified}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO"
git remote -v
read -rp "Is 'origin' the org fork (s-and-ai-ru-2/DL-Simplified)? [y/N] " a; [ "$a" = y ]
git checkout -b R42-T035
cp -r "$HERE/course-labs" "$HERE/work" .
cp -n "$HERE/.gitignore" . 2>/dev/null || true
python3 work/R42-T035/run_checks.py
git add course-labs work .gitignore
git commit -m "R42-T035: SMS spam LSTM preprocessing contract (synthetic fixture)"
git push -u origin R42-T035
echo "Now open the PR on GitHub: base repo = org fork, base = main, compare = R42-T035."
echo "Paste PR_DESCRIPTION.md, link PR in the issue, request instructor review."
