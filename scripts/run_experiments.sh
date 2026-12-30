#!/usr/bin/env bash
# Rerun every experiment in the report. Results go to MLflow; pipeline outputs are untouched.
set -euo pipefail
cd "$(dirname "$0")/.."

train="uv run python src/train.py --multirun"
repeat_splits="uv run python src/repeat_splits.py --multirun"
v1=data/v1/bbc-text.csv
v2=data/raw/bbc-text.csv

$train model=logreg model.C=0.5,2,8,32
$train model=naive_bayes model.alpha=0.01,0.02,0.05,0.1,1
$train model=lstm model.units=64,128 model.learning_rate=0.001,0.002

$repeat_splits model=logreg model.C=2 preprocessing.letters_only=false,true data.raw_path=$v1,$v2
$repeat_splits model=naive_bayes model.alpha=1 preprocessing.letters_only=false,true data.raw_path=$v1,$v2

$repeat_splits model=logreg model.C=8,32
$repeat_splits model=naive_bayes model.alpha=0.01,0.02,0.05,0.1

uv run dvc exp run --temp --force --name letters-only \
  -S 'conf/preprocessing/default.yaml:letters_only=true' evaluate@logreg evaluate@naive_bayes
uv run dvc exp run --temp --force --name logreg-c32 \
  -S 'conf/model/logreg.yaml:C=32' evaluate@logreg
uv run dvc exp run --temp --force --name naive-bayes-alpha002 \
  -S 'conf/model/naive_bayes.yaml:alpha=0.02' evaluate@naive_bayes
