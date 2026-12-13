#!/usr/bin/env bash
# Build the site and publish it to https://senioryearprojects.github.io/adb/
# (folder adb/ of the SeniorYearProjects/senioryearprojects.github.io repo).
set -euo pipefail
cd "$(dirname "$0")/.."

REPO="${PAGES_REPO:-SeniorYearProjects/senioryearprojects.github.io}"
DIR="${PAGES_DIR:-adb}"

${BUILD_CMD:-npm run build}

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
gh repo clone "$REPO" "$tmp" -- --depth 1 --quiet

rm -rf "${tmp:?}/$DIR"
cp -r dist "$tmp/$DIR"
touch "$tmp/.nojekyll"

cd "$tmp"
git add -A
if git diff --cached --quiet; then
  echo "Nothing changed; the live site is already up to date."
  exit 0
fi
git commit --quiet -m "Publish $DIR ($(date -u +%Y-%m-%dT%H:%MZ))"
git push --quiet origin HEAD:main

owner="${REPO%%/*}"
echo "Published: https://${owner,,}.github.io/$DIR/"
