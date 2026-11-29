#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v gh >/dev/null || { echo 'Install GitHub CLI (gh), then gh auth login' >&2; exit 1; }
gh auth status
name=${1:-tu116-accelerator}
[[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo 'Use a simple repository name' >&2; exit 2; }
if [[ ! -d .git ]]; then git init -b main; fi
if git remote get-url origin >/dev/null 2>&1; then echo 'Origin already exists; refusing to publish automatically' >&2; exit 1; fi
git add README.md .gitignore scripts docs tests
git diff --cached --quiet || git commit -m 'Initialize TU116 acceleration research and reproducible benchmarks'
gh repo create "$name" --private --source=. --remote=origin --push
