#!/usr/bin/env bash
# Publish the site: copy this folder into explainer-site/ of SeniorYearProjects/adb
# and push to main. The "Explainer site" workflow there builds it and deploys it
# to https://senioryearprojects.github.io/adb/.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO="${SITE_REPO:-SeniorYearProjects/adb}"

npm run build

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
GIT_LFS_SKIP_SMUDGE=1 gh repo clone "$REPO" "$tmp" -- --depth 1 --filter=blob:none --sparse --quiet
git -C "$tmp" sparse-checkout add explainer-site

rm -rf "${tmp:?}/explainer-site"
mkdir "$tmp/explainer-site"
tar --exclude=./node_modules --exclude=./dist -cf - . | tar -C "$tmp/explainer-site" -xf -

cd "$tmp"
git add -A explainer-site
if git diff --cached --quiet; then
  echo "Nothing changed; $REPO already has this version."
  exit 0
fi
git commit --quiet -m "Explainer site: update ($(date -u +%Y-%m-%dT%H:%MZ))"
git push --quiet origin HEAD:main
echo "Pushed to $REPO; its Pages workflow deploys https://senioryearprojects.github.io/adb/"
