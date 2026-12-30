#!/usr/bin/env bash
# Build report.pdf. Needs pandoc, Google Chrome and the pipeline outputs (dvc pull).
set -euo pipefail
cd "$(dirname "$0")"
html=$(mktemp --suffix=.html)
trap 'rm -f "$html"' EXIT
pandoc report.md --standalone --embed-resources --css style.css --output "$html"
google-chrome --headless --no-pdf-header-footer --print-to-pdf=report.pdf "file://$html"
